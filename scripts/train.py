# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright 2026 Nick Stracke et al., CompVis @ LMU Munich
"""Stage I training of the motion tokenizer.

Stage I-A (clean latents, encoder + decoder):
    torchrun --nproc-per-node 8 -m scripts.train --stage a --backbone ltx2 --train_shards "/data/ltx2/*.tar"

Stage I-B (one-step predictions, noise-level conditioned encoder, frozen decoder):
    torchrun --nproc-per-node 8 -m scripts.train --stage b --backbone ltx2 --train_shards "/data/ltx2_x0/*.tar" \
        --init_checkpoint outputs/stage_a/checkpoints/checkpoint_0300000.pt
"""

import copy
import logging
import os
import random
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from tqdm.auto import tqdm

from lma.data import LatentClipDataset, make_loader
from lma.model import COGVIDEOX_LATENT_SCALING_FACTOR, MotionTokenizer, build_motion_tokenizer


@torch.no_grad()
def ema_update(ema_model: torch.nn.Module, model: torch.nn.Module, beta: float):
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        if p.requires_grad:
            p_ema.lerp_(p, 1 - beta)


def load_init_checkpoint(model: MotionTokenizer, path: str, logger: logging.Logger):
    """Initialize from a previous stage. Stage I-B swaps the encoder's RMSNorms for noise-level
    conditioned AdaRMSNorms, so those (and the new time embedding) are freshly initialized."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    state = state.get("ema", state.get("model", state))
    missing, unexpected = model.load_state_dict(state, strict=False)
    logger.info(f"Initialized from {path}: {len(missing)} missing, {len(unexpected)} unexpected keys.")
    if any(not k.startswith("encoder.") for k in missing):
        raise RuntimeError(
            f"Decoder weights missing from {path}: {[k for k in missing if not k.startswith('encoder.')]}"
        )


def train(
    # General
    out_dir: str = "outputs/train",
    stage: Literal["a", "b"] = "a",
    backbone: Literal["ltx2", "cogvideox"] = "ltx2",
    load_checkpoint: str | None = None,
    init_checkpoint: str | None = None,
    checkpoint_freq: int = 10_000,
    max_steps: int | None = None,
    # Data
    train_shards: str = "data/latents/*.tar",
    clip_length: int = 2,
    num_workers: int = 16,
    # Training
    local_batch_size: int = 64,
    lr: float | None = None,
    warmup_steps: int = 300,
    clip_grad_norm: float = 1.0,
    ema_beta: float = 0.9999,
    precision: torch.dtype = torch.bfloat16,
    cond_dropout: float = 0.1,
    encoder_augmentation_prob: float = 1.0,
    # Misc
    compile: bool = False,
    enable_wandb: bool = True,
):
    train_params = locals()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(__name__)
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s][%(name)s][%(levelname)s] %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(out_dir / "train.log")],
    )

    # Distributed init & handling of single-GPU case
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    is_distributed = world_size > 1
    if is_distributed:
        dist.init_process_group()
        rank, local_rank = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
        device = torch.device(f"cuda:{local_rank}")
        torch.cuda.set_device(device)
    else:
        rank = 0
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if rank != 0:
        logger.setLevel(logging.WARNING)
    barrier = dist.barrier if is_distributed else (lambda: None)

    # Stage defaults from the paper
    if lr is None:
        lr = 1e-4 if stage == "a" else 5e-5
    if max_steps is None:
        max_steps = 330_000 if stage == "a" else 50_000

    if enable_wandb and rank == 0:
        import wandb

        wandb.init(
            project="latent-motion-alignment",
            config=train_params | {"global_batch_size": local_batch_size * world_size},
            dir=out_dir,
        )

    checkpoint = torch.load(load_checkpoint, map_location="cpu", weights_only=True) if load_checkpoint else None
    start_step = checkpoint["step"] if checkpoint is not None else 0

    seed = 42 + rank + start_step
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    # Model, data, optimizer
    model = build_motion_tokenizer(
        backbone,
        x0_cond=stage == "b",
        freeze_decoder=stage == "b",
        cond_dropout=cond_dropout,
        encoder_augmentation_prob=encoder_augmentation_prob,
    )
    if init_checkpoint is not None and checkpoint is None:
        load_init_checkpoint(model, init_checkpoint, logger)
    model = model.to(device)
    ema_model = copy.deepcopy(model).requires_grad_(False)

    dataset = LatentClipDataset(
        train_shards,
        clip_length=clip_length,
        with_x0=stage == "b",
        scale=COGVIDEOX_LATENT_SCALING_FACTOR if backbone == "cogvideox" else 1.0,
    )
    loader = make_loader(dataset, batch_size=local_batch_size, num_workers=num_workers)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), fused=device.type == "cuda")
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1.0, (step + 1) / warmup_steps))
    logger.info(
        f"Total params: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M"
        f" ({sum(p.numel() for p in params) / 1e6:.1f}M trainable)"
    )

    if checkpoint is not None:
        model.load_state_dict(checkpoint["model"])
        ema_model.load_state_dict(checkpoint["ema"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        logger.info(f"Resumed from {load_checkpoint} @ step {start_step}.")

    train_model = DDP(model, device_ids=[device.index], static_graph=True) if is_distributed else model
    if compile:
        train_model = torch.compile(train_model)
    barrier()

    # Training loop
    model.train()
    step = start_step
    pbar = tqdm(loader, desc="Training", initial=start_step, disable=rank != 0)
    for batch in pbar:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.autocast(device.type, dtype=precision):
            loss_dict, metrics = train_model(**batch)
            loss = sum(loss_dict.values())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(params, clip_grad_norm)
        optimizer.step()
        scheduler.step()
        ema_update(ema_model, model, ema_beta)
        step += 1

        log = {"loss": loss.detach(), "grad_norm": grad_norm} | loss_dict | metrics
        if is_distributed:
            for v in log.values():
                dist.all_reduce(v.detach(), op=dist.ReduceOp.AVG)
        log = {k: v.item() for k, v in log.items()} | {"lr": scheduler.get_last_lr()[0]}
        pbar.set_postfix(log)
        if enable_wandb and rank == 0:
            wandb.log({f"train/{k}": v for k, v in log.items()}, step=step)

        done = step >= max_steps
        if rank == 0 and (done or step % checkpoint_freq == 0):
            ckpt_dir = out_dir / "checkpoints"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model": model.state_dict(),
                    "ema": ema_model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "step": step,
                },
                ckpt_dir / f"checkpoint_{step:07}.pt",
            )
            logger.info(f"Saved checkpoint at step {step}.")
        if done:
            break

    barrier()
    logger.info("Training finished.")


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    import fire

    try:
        fire.Fire(train)
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
