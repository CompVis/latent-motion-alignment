# Copyright 2025 The HuggingFace Team.
# All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Modified in 2026 by Nick Stracke et al. (CompVis @ LMU Munich): condensed from diffusers'
# examples/cogvideo/train_cogvideox_image_to_video_lora.py to train on precomputed latent shards
# with mixed text/image-to-video conditioning and the motion alignment loss (Stage II).
"""Stage II for CogVideoX: LoRA fine-tuning of CogVideoX-5B-I2V with the motion alignment loss.

Each training sample is a precomputed latent clip (see ``prepare_latents.py``). The first latent
frame is used as image conditioning, dropped (zeroed) with probability ``--image_dropout`` so the
same LoRA serves text-to-video (zero image latents) and text+image-to-video. The loss is

    L = || v_pred - v ||^2 + lambda_align * mean_pairs || E(x_pred_t, x_pred_t+1) - E(x_t, x_t+1) ||^2

with the one-step clean prediction ``x_pred`` recovered from the velocity prediction ``v_pred``
and the frozen CogVideoX motion encoder ``E``.

Launch with ``accelerate launch stage2/cogvideox/train_lora.py --train_shards '...' ...``.
"""

import argparse
import glob
import io
import json
import logging
import random
from pathlib import Path

import torch
import torch.nn.functional as F
import webdataset as wds
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import DistributedDataParallelKwargs, ProjectConfiguration, set_seed
from diffusers import CogVideoXDPMScheduler, CogVideoXImageToVideoPipeline, CogVideoXTransformer3DModel
from diffusers.models.embeddings import get_3d_rotary_pos_embed
from diffusers.optimization import get_scheduler
from diffusers.pipelines.cogvideo.pipeline_cogvideox import get_resize_crop_region_for_grid
from einops import rearrange
from peft import LoraConfig, get_peft_model_state_dict
from torch.utils.checkpoint import checkpoint

from lma import MotionAlignmentLoss, load_motion_encoder

logger = get_logger(__name__)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--pretrained_model", default="zai-org/CogVideoX-5b-I2V")
    p.add_argument("--train_shards", nargs="+", required=True, help="Latent shard globs, e.g. 'data/*.tar'.")
    p.add_argument("--output_dir", default="outputs/cogvideox_lma_lora")
    p.add_argument("--motion_encoder", required=True, help="CogVideoX motion encoder (.safetensors).")
    p.add_argument("--motion_loss_weight", type=float, default=4.0)
    p.add_argument("--motion_pairs_per_chunk", type=int, default=2, help="Pairs per checkpointed encoder call.")
    p.add_argument("--image_dropout", type=float, default=0.5, help="Probability of zero image conditioning.")
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--width", type=int, default=720)
    p.add_argument("--rank", type=int, default=128)
    p.add_argument("--lora_alpha", type=float, default=128.0)
    p.add_argument("--learning_rate", type=float, default=1e-4)
    p.add_argument("--lr_warmup_steps", type=int, default=200)
    p.add_argument("--max_train_steps", type=int, default=8500)
    p.add_argument("--train_batch_size", type=int, default=1)
    p.add_argument("--gradient_accumulation_steps", type=int, default=1)
    p.add_argument("--adam_beta1", type=float, default=0.9)
    p.add_argument("--adam_beta2", type=float, default=0.95)
    p.add_argument("--adam_weight_decay", type=float, default=1e-4)
    p.add_argument("--adam_epsilon", type=float, default=1e-8)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--gradient_checkpointing", action="store_true")
    p.add_argument("--checkpointing_steps", type=int, default=1000)
    p.add_argument("--dataloader_num_workers", type=int, default=8)
    p.add_argument("--mixed_precision", default="bf16", choices=["no", "fp16", "bf16"])
    p.add_argument("--report_to", default=None, help="e.g. 'wandb' or 'tensorboard'.")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if not 0.0 <= args.image_dropout <= 1.0:
        raise ValueError("--image_dropout must be in [0, 1].")
    return args


# ----------------------------------------------------------------------------------------------
# Data: webdataset shards of {key}.pt = {"latents": [C, F, H, W], "prompt_embeds": [226, 4096]}
# ----------------------------------------------------------------------------------------------


def _decode(sample: dict) -> dict:
    data = torch.load(io.BytesIO(sample["pt"]), map_location="cpu", weights_only=True)
    return {"latents": data["latents"], "prompt_embeds": data["prompt_embeds"]}


def make_dataloader(shard_globs: list[str], batch_size: int, num_workers: int, seed: int):
    shards = sorted(path for pattern in shard_globs for path in glob.glob(pattern))
    if not shards:
        raise FileNotFoundError(f"No shards match {shard_globs}")
    dataset = wds.DataPipeline(
        wds.ResampledShards(shards, seed=seed),  # infinite, independently shuffled per worker
        wds.tarfile_to_samples(handler=wds.warn_and_continue),
        wds.shuffle(1000),
        wds.map(_decode),
        wds.batched(batch_size, partial=False),
    )
    return wds.WebLoader(dataset, batch_size=None, num_workers=num_workers, pin_memory=True)


def conditioning_latents(video: torch.Tensor, dropout: float) -> torch.Tensor:
    """First latent frame followed by zeros; all zeros (text-to-video) with probability ``dropout``."""
    image = torch.zeros_like(video)
    for i in range(video.shape[0]):
        if random.random() >= dropout:
            image[i, :1] = video[i, :1]
    return image


# ----------------------------------------------------------------------------------------------
# CogVideoX helpers (from the diffusers example)
# ----------------------------------------------------------------------------------------------


def rotary_embeddings(height, width, num_frames, transformer_config, vae_scale_factor_spatial, device):
    patch = transformer_config.patch_size
    grid_height = height // (vae_scale_factor_spatial * patch)
    grid_width = width // (vae_scale_factor_spatial * patch)
    base_width = 720 // (vae_scale_factor_spatial * patch)
    base_height = 480 // (vae_scale_factor_spatial * patch)
    crops = get_resize_crop_region_for_grid((grid_height, grid_width), base_width, base_height)
    return get_3d_rotary_pos_embed(
        embed_dim=transformer_config.attention_head_dim,
        crops_coords=crops,
        grid_size=(grid_height, grid_width),
        temporal_size=num_frames,
        device=device,
    )


def x0_from_velocity(v_pred, z, timesteps, alphas_cumprod):
    """One-step clean prediction for DDPM velocity parameterization: x0 = sqrt(a) z - sqrt(1 - a) v."""
    alpha = alphas_cumprod[timesteps].to(z.dtype).view(-1, 1, 1, 1, 1)
    return alpha.sqrt() * z - (1 - alpha).sqrt() * v_pred


def motion_alignment_loss(align: MotionAlignmentLoss, x_pred, x_clean, pairs_per_chunk: int) -> torch.Tensor:
    """Pairwise alignment loss over all ``T - 1`` latent pairs, recomputing each chunk in backward."""
    x_pred = rearrange(x_pred, "b f c h w -> b f h w c")
    x_clean = rearrange(x_clean, "b f c h w -> b f h w c")
    num_pairs = x_pred.shape[1] - 1
    chunks = []
    for start in range(0, num_pairs, pairs_per_chunk):
        end = min(start + pairs_per_chunk, num_pairs)
        chunks.append(checkpoint(align, x_pred[:, start : end + 1], x_clean[:, start : end + 1], use_reentrant=False))
    return torch.cat(chunks, dim=1).mean()


# ----------------------------------------------------------------------------------------------


def main(args):
    output_dir = Path(args.output_dir)
    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        log_with=args.report_to,
        project_config=ProjectConfiguration(project_dir=output_dir, logging_dir=output_dir / "logs"),
        kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=False)],
    )
    logging.basicConfig(format="%(asctime)s - %(levelname)s - %(name)s - %(message)s", level=logging.INFO)
    set_seed(args.seed + accelerator.process_index)
    if accelerator.is_main_process:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "training_args.json").write_text(json.dumps(vars(args), indent=2))
    weight_dtype = {"no": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[args.mixed_precision]
    device = accelerator.device

    # Models: LoRA on the transformer; frozen motion encoder. VAE/T5 are not needed (latents and
    # prompt embeddings are precomputed).
    transformer = CogVideoXTransformer3DModel.from_pretrained(
        args.pretrained_model, subfolder="transformer", torch_dtype=weight_dtype
    )
    scheduler = CogVideoXDPMScheduler.from_pretrained(args.pretrained_model, subfolder="scheduler")
    if scheduler.config.prediction_type != "v_prediction":
        raise ValueError("Expected a v-prediction CogVideoX checkpoint.")
    alphas_cumprod = scheduler.alphas_cumprod.to(device)
    vae_scale_factor_spatial = 8

    transformer.requires_grad_(False)
    transformer.add_adapter(
        LoraConfig(
            r=args.rank,
            lora_alpha=args.lora_alpha,
            init_lora_weights=True,
            target_modules=["to_k", "to_q", "to_v", "to_out.0"],
        )
    )
    for param in transformer.parameters():  # LoRA weights in fp32
        if param.requires_grad:
            param.data = param.data.float()
    if args.gradient_checkpointing:
        transformer.enable_gradient_checkpointing()
    transformer.to(device)

    align = None
    if args.motion_loss_weight > 0:
        encoder = load_motion_encoder(args.motion_encoder, backbone="cogvideox")
        align = MotionAlignmentLoss(encoder.to(device, dtype=weight_dtype))

    params = [p for p in transformer.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        params,
        lr=args.learning_rate,
        betas=(args.adam_beta1, args.adam_beta2),
        weight_decay=args.adam_weight_decay,
        eps=args.adam_epsilon,
    )
    lr_scheduler = get_scheduler(
        "constant_with_warmup",
        optimizer=optimizer,
        num_warmup_steps=args.lr_warmup_steps * accelerator.num_processes,
        num_training_steps=args.max_train_steps * accelerator.num_processes,
    )
    dataloader = make_dataloader(
        args.train_shards, args.train_batch_size, args.dataloader_num_workers, args.seed + accelerator.process_index
    )
    transformer, optimizer, lr_scheduler = accelerator.prepare(transformer, optimizer, lr_scheduler)
    model_config = accelerator.unwrap_model(transformer).config
    if accelerator.is_main_process and args.report_to:
        accelerator.init_trackers("cogvideox-lma", config=vars(args))

    def save_lora(path: Path):
        model = accelerator.unwrap_model(transformer)
        model = model._orig_mod if hasattr(model, "_orig_mod") else model
        CogVideoXImageToVideoPipeline.save_lora_weights(path, transformer_lora_layers=get_peft_model_state_dict(model))

    global_step = 0
    transformer.train()
    data_iter = iter(dataloader)
    while global_step < args.max_train_steps:
        batch = next(data_iter)
        with accelerator.accumulate(transformer):
            video = rearrange(batch["latents"], "b c f h w -> b f c h w").to(device, dtype=weight_dtype)
            prompt_embeds = batch["prompt_embeds"].to(device, dtype=weight_dtype)
            image = conditioning_latents(video, args.image_dropout)
            bsz, num_frames = video.shape[:2]

            timesteps = torch.randint(0, scheduler.config.num_train_timesteps, (bsz,), device=device).long()
            noise = torch.randn_like(video)
            z = scheduler.add_noise(video, noise, timesteps)
            rotary = (
                rotary_embeddings(args.height, args.width, num_frames, model_config, vae_scale_factor_spatial, device)
                if model_config.use_rotary_positional_embeddings
                else None
            )
            v_pred = transformer(
                hidden_states=torch.cat([z, image], dim=2),
                encoder_hidden_states=prompt_embeds,
                timestep=timesteps,
                image_rotary_emb=rotary,
                return_dict=False,
            )[0]
            v_target = scheduler.get_velocity(video, noise, timesteps)
            diffusion_loss = F.mse_loss(v_pred.float(), v_target.float())

            motion_loss = torch.zeros((), device=device)
            if align is not None:
                x_pred = x0_from_velocity(v_pred, z, timesteps, alphas_cumprod).to(weight_dtype)
                motion_loss = motion_alignment_loss(align, x_pred, video, args.motion_pairs_per_chunk)
            loss = diffusion_loss + args.motion_loss_weight * motion_loss

            accelerator.backward(loss)
            if accelerator.sync_gradients:
                accelerator.clip_grad_norm_(params, args.max_grad_norm)
            optimizer.step()
            lr_scheduler.step()
            optimizer.zero_grad()

        if accelerator.sync_gradients:
            global_step += 1
            logs = {
                "loss": loss.detach().item(),
                "diffusion_loss": diffusion_loss.detach().item(),
                "motion_loss": motion_loss.detach().item(),
                "lr": lr_scheduler.get_last_lr()[0],
            }
            accelerator.log(logs, step=global_step)
            if accelerator.is_main_process and (global_step % 50 == 0 or global_step == 1):
                logger.info(f"step {global_step}: " + ", ".join(f"{k} {v:.4g}" for k, v in logs.items()))
            if accelerator.is_main_process and global_step % args.checkpointing_steps == 0:
                save_lora(output_dir / f"checkpoint-{global_step}")

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        save_lora(output_dir)
        logger.info(f"Saved LoRA weights to {output_dir}")
    accelerator.end_training()


if __name__ == "__main__":
    main(parse_args())
