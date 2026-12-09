# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright 2026 Nick Stracke et al., CompVis @ LMU Munich
"""Encode videos into CogVideoX latent shards for Stage I and Stage II training.

Input: a ``.csv`` (columns ``video,caption``) or ``.jsonl`` (keys ``video``, ``caption``) file.
Output: webdataset shards whose ``{key}.pt`` holds

    latents        [16, F, 60, 90]  VAE latents x scaling_factor (the transformer's input space)
    prompt_embeds  [226, 4096]      T5 embeddings of the caption (Stage II)
    x0_pred        [16, F, 60, 90]  one-step clean prediction of a frozen backbone (only --x0_model)
    x0_timestep    []               DDPM timestep of that prediction (only --x0_model)

Clips are resampled to ``--fps``, resized to cover ``--height x --width``, center cropped and cut
to ``--num_frames`` frames (49 frames -> 13 latent frames). Shorter videos are skipped.
"""

import argparse
import csv
import io
import json
from pathlib import Path

import imageio.v3 as iio
import torch
import webdataset as wds
from diffusers import AutoencoderKLCogVideoX, CogVideoXDPMScheduler, CogVideoXTransformer3DModel
from einops import rearrange
from torchvision.transforms.functional import InterpolationMode, center_crop, resize
from train_lora import rotary_embeddings, x0_from_velocity
from transformers import T5EncoderModel, T5Tokenizer


def read_index(path: str) -> list[dict]:
    if path.endswith(".jsonl"):
        return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def load_clip(path: str, num_frames: int, fps: float, height: int, width: int) -> torch.Tensor | None:
    """[3, F, H, W] in [-1, 1], or None if the video is too short."""
    source_fps = iio.immeta(path, plugin="pyav")["fps"]
    frames = iio.imread(path, plugin="pyav")  # [F, H, W, 3] uint8
    frames = frames[:: max(1, round(source_fps / fps))][:num_frames]
    if len(frames) < num_frames:
        return None
    frames = rearrange(torch.from_numpy(frames).float(), "f h w c -> f c h w") / 127.5 - 1
    scale = max(height / frames.shape[2], width / frames.shape[3])
    size = [max(height, round(frames.shape[2] * scale)), max(width, round(frames.shape[3] * scale))]
    frames = center_crop(resize(frames, size, interpolation=InterpolationMode.BICUBIC), [height, width])
    return rearrange(frames.clamp(-1, 1), "f c h w -> c f h w")


@torch.inference_mode()
def main(args):
    device, dtype = torch.device("cuda"), torch.bfloat16
    vae = AutoencoderKLCogVideoX.from_pretrained(args.pretrained_model, subfolder="vae", torch_dtype=dtype).to(device)
    vae.enable_slicing()
    vae.enable_tiling()
    tokenizer = T5Tokenizer.from_pretrained(args.pretrained_model, subfolder="tokenizer")
    text_encoder = T5EncoderModel.from_pretrained(args.pretrained_model, subfolder="text_encoder", torch_dtype=dtype)
    text_encoder.to(device)
    transformer = scheduler = None
    if args.x0_model:
        transformer = CogVideoXTransformer3DModel.from_pretrained(
            args.x0_model, subfolder="transformer", torch_dtype=dtype
        ).to(device)
        if transformer.config.in_channels != vae.config.latent_channels:
            raise ValueError("--x0_model must be a text-to-video CogVideoX checkpoint (e.g. zai-org/CogVideoX-5b).")
        scheduler = CogVideoXDPMScheduler.from_pretrained(args.x0_model, subfolder="scheduler")
    generator = torch.Generator(device).manual_seed(args.seed)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with wds.ShardWriter(args.output, maxcount=args.samples_per_shard) as sink:
        for i, row in enumerate(read_index(args.index)):
            clip = load_clip(row["video"], args.num_frames, args.fps, args.height, args.width)
            if clip is None:
                print(f"skip (too short): {row['video']}")
                continue
            latents = vae.encode(clip[None].to(device, dtype)).latent_dist.sample(generator=generator)
            latents = latents * vae.config.scaling_factor  # [1, C, F, H, W]
            tokens = tokenizer(
                [row["caption"]], padding="max_length", max_length=226, truncation=True, return_tensors="pt"
            )
            prompt_embeds = text_encoder(tokens.input_ids.to(device))[0]
            payload = {"latents": latents[0].cpu(), "prompt_embeds": prompt_embeds[0].cpu()}

            if transformer is not None:
                video = rearrange(latents, "b c f h w -> b f c h w")
                t = torch.randint(0, scheduler.config.num_train_timesteps, (1,), device=device, generator=generator)
                noise = torch.randn(video.shape, device=device, dtype=dtype, generator=generator)
                z = scheduler.add_noise(video, noise, t)
                rotary = rotary_embeddings(args.height, args.width, video.shape[1], transformer.config, 8, device)
                v_pred = transformer(
                    hidden_states=z, encoder_hidden_states=prompt_embeds, timestep=t, image_rotary_emb=rotary
                ).sample
                x0 = x0_from_velocity(v_pred, z, t, scheduler.alphas_cumprod.to(device))
                payload["x0_pred"] = rearrange(x0[0], "f c h w -> c f h w").cpu()
                payload["x0_timestep"] = t[0].cpu()

            buffer = io.BytesIO()
            torch.save(payload, buffer)
            sink.write({"__key__": f"{i:09d}", "pt": buffer.getvalue(), "json": {"caption": row["caption"]}})
            written += 1
    print(f"wrote {written} clips")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--index", required=True, help=".csv or .jsonl with video paths and captions")
    p.add_argument("--output", required=True, help="shard pattern, e.g. data/cogvideox/shard-%%06d.tar")
    p.add_argument("--pretrained_model", default="zai-org/CogVideoX-5b-I2V", help="VAE and T5 source")
    p.add_argument("--x0_model", default=None, help="add backbone x0 predictions, e.g. zai-org/CogVideoX-5b")
    p.add_argument("--num_frames", type=int, default=49)
    p.add_argument("--fps", type=float, default=12.0)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--width", type=int, default=720)
    p.add_argument("--samples_per_shard", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    main(p.parse_args())
