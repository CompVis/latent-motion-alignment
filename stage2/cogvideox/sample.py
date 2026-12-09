# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright 2026 Nick Stracke et al., CompVis @ LMU Munich
"""Sample CogVideoX-5B-I2V with a Stage II LoRA, as text-to-video or text+image-to-video.

The LoRA is trained with image-conditioning dropout, so a single checkpoint does both: with
``--image`` the first frame is conditioned on that image, without it the image latents are zero
(text-to-video), exactly as during training.

    python stage2/cogvideox/sample.py --lora path/to/lora --prompt "..." [--image first_frame.png]

``--lora`` is a local directory or file, or ``<hf_repo_id>/<file>`` on the Hugging Face Hub, e.g. the released
``CompVis/latent-motion-alignment/lora_cogvideox_5b_i2v.safetensors``.
"""

import argparse
from pathlib import Path

import torch
from diffusers import CogVideoXDPMScheduler, CogVideoXImageToVideoPipeline
from diffusers.utils import export_to_video, load_image
from PIL import Image


def zero_image_latents(pipe: CogVideoXImageToVideoPipeline):
    """Make the pipeline condition on all-zero image latents (text-to-video)."""
    prepare_latents = pipe.prepare_latents

    def wrapped(*args, **kwargs):
        latents, image_latents = prepare_latents(*args, **kwargs)
        return latents, torch.zeros_like(image_latents)

    pipe.prepare_latents = wrapped


def resolve_lora(lora: str) -> str:
    """Local path, or ``<hf_repo_id>/<file>`` downloaded from the Hugging Face Hub."""
    if Path(lora).exists():
        return lora
    from huggingface_hub import hf_hub_download

    org, repo, filename = lora.split("/", 2)
    return hf_hub_download(f"{org}/{repo}", filename)


def main(args):
    pipe = CogVideoXImageToVideoPipeline.from_pretrained(args.pretrained_model, torch_dtype=torch.bfloat16)
    pipe.scheduler = CogVideoXDPMScheduler.from_config(pipe.scheduler.config)
    if args.lora:
        pipe.load_lora_weights(resolve_lora(args.lora), adapter_name="mota")
        pipe.set_adapters(["mota"], [args.lora_scale])
    if args.cpu_offload:
        pipe.enable_model_cpu_offload()
    else:
        pipe.to("cuda")
    pipe.vae.enable_slicing()
    pipe.vae.enable_tiling()

    if args.image:
        image = load_image(args.image)
    else:
        image = Image.new("RGB", (args.width, args.height))  # placeholder; its latents are replaced by zeros
        zero_image_latents(pipe)

    frames = pipe(
        image=image,
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        height=args.height,
        width=args.width,
        num_frames=args.num_frames,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance_scale,
        use_dynamic_cfg=False,
        generator=torch.Generator("cuda").manual_seed(args.seed),
    ).frames[0]
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    export_to_video(frames, args.output, fps=args.fps)
    print(f"saved {args.output}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--prompt", required=True)
    p.add_argument("--image", default=None, help="first frame; omit for text-to-video")
    p.add_argument("--lora", default=None, help="Stage II LoRA: local directory/file or <hf_repo_id>/<file>")
    p.add_argument("--lora_scale", type=float, default=1.0)
    p.add_argument("--pretrained_model", default="zai-org/CogVideoX-5b-I2V")
    p.add_argument("--negative_prompt", default="worst quality, inconsistent motion, blurry, jittery, distorted")
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--width", type=int, default=720)
    p.add_argument("--num_frames", type=int, default=49)
    p.add_argument("--fps", type=int, default=12, help="the LoRA is trained on 12 fps clips")
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--guidance_scale", type=float, default=6.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu_offload", action="store_true")
    p.add_argument("--output", default="outputs/sample.mp4")
    main(p.parse_args())
