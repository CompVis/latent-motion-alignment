# Latent Motion Alignment for Video Diffusion

[![NeurIPS 2026](https://img.shields.io/badge/NeurIPS-2026-6f42c1)](https://neurips.cc/Conferences/2026)
[![arXiv](https://img.shields.io/badge/arXiv-TBD-b31b1b)](#)
[![Weights](https://img.shields.io/badge/HuggingFace-Weights-orange)](https://huggingface.co/CompVis/latent-motion-alignment)

<div align="center">
  <a href="https://nickstracke.dev" target="_blank">Nick Stracke</a><sup>*</sup> · 
  <a href="https://koljabauer.com" target="_blank">Kolja Bauer</a><sup>*</sup> · 
  <a href="https://ommer-lab.com" target="_blank">Björn Ommer</a>
</div>
<p align="center">
  <b>CompVis @ LMU Munich, MCML</b><br/>
  <sup>*</sup>equal contribution
</p>

<p align="center">
  <img src="docs/static/images/teaser.png" alt="MoTA teaser figure">
</p>

Video diffusion models often fail in precisely the dimension that distinguishes videos from images: motion. Standard reconstruction and flow-matching objectives in pixel or VAE-latent space are dominated by appearance, so visually similar clips can be treated as close even when their underlying dynamics differ. We introduce **MoTA (Motion Token Alignment)**, a training-time loss that compares predicted and ground-truth videos in a learned motion space. The motion encoder is used only during training and adds no inference-time cost.

## ✨ Highlights

- A compact motion tokenizer learned directly in the latent space of a video diffusion backbone: one 128-d token per pair of adjacent latent frames, trained so that a conditional transition decoder can model `x[t] → x[t+1]` from it.
- The encoder is adapted to the backbone's one-step clean-latent predictions, conditioned on the noise level, so it gives meaningful tokens for the imperfect predictions seen during fine-tuning.
- Frozen, the encoder defines an auxiliary loss that aligns the motion of predicted and ground-truth videos. No VAE decoding, no extra cost at sampling time.
- Backbone-agnostic: we apply it to LTX-2 and CogVideoX.

## 🚀 Usage

### 📦 Released Weights

All weights are on [Hugging Face](https://huggingface.co/CompVis/latent-motion-alignment):

| File | Content |
|------|---------|
| `lora_ltx2_19b_dev.safetensors` | LTX-2 (19B, dev) fine-tuned with MoTA on general video (LoRA, rank 256); text-to-video and text+image-to-video |
| `lora_cogvideox_5b_i2v.safetensors` | CogVideoX-5B-I2V fine-tuned with MoTA on general video (LoRA, rank 128); text-to-video and text+image-to-video |
| `motion_encoder_ltx2.safetensors` | frozen motion encoder for MoTA on LTX-2 (Stage I-B, noise-level conditioned) |
| `motion_encoder_cogvideox.safetensors` | frozen motion encoder for MoTA on CogVideoX |
| `motion_tokenizer_{ltx2,cogvideox}.safetensors` | the same encoders together with their transition decoders |

The LTX-2 LoRA is in the format of the LTX-2 trainer and loads into the official [LTX-2 inference pipelines](https://github.com/Lightricks/LTX-2/tree/main/packages/ltx-pipelines) with `--lora lora_ltx2_19b_dev.safetensors` on top of the LTX-2 19B dev checkpoint. Paper sampling settings: 89 frames at 768×448 and 25 fps, 30 steps, guidance 4, STG scale 1 on block 29, the start frame as image conditioning for text+image-to-video.

Sample from the fine-tuned CogVideoX model (see [Stage II](#cogvideox) for setup):

```bash
python stage2/cogvideox/sample.py --lora CompVis/latent-motion-alignment/lora_cogvideox_5b_i2v.safetensors \
  --prompt "A skateboarder performs a kickflip down a flight of stairs." [--image first_frame.png]
```

The defaults (30 steps, guidance 6, 49 frames at 480×720, 12 fps) are the paper's sampling settings. Add `--vae_tiling` or `--cpu_offload` if you run out of GPU memory; tiling decodes slightly different pixels.

### 🔥 Torch Hub

```python
import torch

repo = "CompVis/latent-motion-alignment"

# Frozen motion encoder for the MoTA loss
encoder = torch.hub.load(repo, "motion_encoder", backbone="ltx2")  # or "cogvideox"

# Encoder + transition decoder, e.g. to re-generate a clip from its motion tokens
tokenizer = torch.hub.load(repo, "motion_tokenizer", backbone="ltx2")
```

All models take channel-last latent videos `[B, T, H, W, C]` in the latent space of the respective backbone and return one token per adjacent frame pair, `[B, T - 1, 128]`:

| Backbone  | Latent channels | Expected input                                                     |
|-----------|-----------------|--------------------------------------------------------------------|
| LTX-2     | 128             | per-channel normalized VAE latents, as fed to the LTX-2 transformer |
| CogVideoX | 16              | VAE latents × `vae.config.scaling_factor`, as fed to the CogVideoX transformer |

In both cases, pass exactly the latents the video transformer operates on.

The released LTX-2 encoder is noise-level conditioned (Stage I-B): its input `t_x0` is the LTX-2 noise level `sigma ∈ [0, 1]` of the prediction, `0` for clean latents. The released CogVideoX encoder is not noise-level conditioned and ignores `t_x0`.

```python
x = ...                                        # [B, T, H, W, C] clean latents
tokens = encoder(x, t_x0=torch.zeros(len(x)))  # [B, T - 1, 128]

# Long clips: chunked with one frame of overlap, identical result
tokens = encoder.encode_long_video(x, t_x0=torch.zeros(len(x)), pairs_per_chunk=8)
```

Local checkpoints load with `mota.load_motion_encoder(path, backbone)`.

### 🎯 MoTA Loss

[`mota/loss.py`](mota/loss.py) wraps the frozen encoder. Inside the training step of a flow-matching video model (`z = (1 - τ) ε + τ x`, velocity prediction):

```python
from mota import MoTALoss

align = MoTALoss(encoder)                     # frozen, stays in eval mode

v_pred = backbone(z, tau, ...)
x_pred = z + (1 - tau) * v_pred               # one-step clean-latent prediction
loss_video = (v_pred - (x - eps)).square().mean()
loss_align = align(x_pred, x, t_x0=1 - tau).mean()  # noise level, 0 = clean
loss = loss_video + lambda_align * loss_align       # lambda_align = 8 (LTX-2), 4 (CogVideoX)
```

Gradients only flow into the prediction; the clean target tokens are computed without gradients.

### 🛠️ Manual Setup

```bash
git clone https://github.com/CompVis/latent-motion-alignment.git
cd latent-motion-alignment

conda create -n mota python=3.11 -y
conda activate mota
pip install -e ".[train]"            # Stage I; add ",cogvideox" for the CogVideoX Stage II scripts
```

## 🔧 Training the Motion Tokenizer (Stage I)

**Data.** Training runs on pre-encoded latents stored as [`webdataset`](https://github.com/webdataset/webdataset) shards. Each sample holds one `.pt` file with a dict:

```python
{
    "latents": Tensor[C, T, H, W],   # latents of the clip, in the backbone's transformer input space (see table above)
    "x0_pred": Tensor[C, T, H, W],   # Stage I-B only: one-step clean prediction of the frozen backbone
    "x0_timestep": scalar Tensor,    # Stage I-B only: noise level used for x0_pred (0 = clean)
}
```

For Stage I-B, noise the clean latents at a noise level drawn from the backbone's native training schedule, run the frozen backbone once, and store its one-step clean-latent prediction together with that noise level. We trained on Pexels and Koala-36M clips, filtered for strong motion (top 10% RAFT flow magnitude) and aesthetic score > 4.5.

For CogVideoX, [`stage2/cogvideox/prepare_latents.py`](stage2/cogvideox/prepare_latents.py) writes shards in exactly this format from a list of videos and captions (`--x0_model zai-org/CogVideoX-5b` adds the Stage I-B predictions; the shards also carry the T5 prompt embeddings used in Stage II). For LTX-2, encode clips with the VAE of the [LTX-2 trainer](https://github.com/Lightricks/LTX-2/tree/main/packages/ltx-trainer).

**Stage I-A** trains encoder and transition decoder on clean latent pairs:

```bash
torchrun --nnodes 1 --nproc-per-node 8 -m scripts.train \
  --stage a --backbone ltx2 \
  --train_shards "/path/to/ltx2_latents/*.tar" \
  --out_dir outputs/stage_a
```

**Stage I-B** freezes the decoder and adapts a noise-level conditioned encoder to one-step predictions. The decoder and encoder weights are initialized from Stage I-A:

```bash
torchrun --nnodes 1 --nproc-per-node 8 -m scripts.train \
  --stage b --backbone ltx2 \
  --train_shards "/path/to/ltx2_latents_with_x0/*.tar" \
  --init_checkpoint outputs/stage_a/checkpoints/checkpoint_0330000.pt \
  --out_dir outputs/stage_b
```

Training can be resumed with `--load_checkpoint`. All arguments in [`scripts/train.py`](scripts/train.py) are exposed through the CLI via `fire`.

## 🎬 Fine-tuning Video Diffusion Models (Stage II)

Both integrations train a LoRA on mixed text-to-video and text+image-to-video data (the first frame is used as conditioning for half of the samples) with the MoTA loss and the frozen motion encoder.

### LTX-2

[`stage2/ltx2/mota`](stage2/ltx2/mota) is a training strategy for the official [LTX-2 trainer](https://github.com/Lightricks/LTX-2/tree/main/packages/ltx-trainer). It extends the trainer's `flexible` strategy (data, conditioning, LoRA, validation and checkpointing are unchanged) with the MoTA loss. Install it by copying the folder into the trainer, which registers strategies automatically:

```bash
git clone https://github.com/Lightricks/LTX-2.git && cd LTX-2 && uv sync
uv pip install -e /path/to/latent-motion-alignment
cp -r /path/to/latent-motion-alignment/stage2/ltx2/mota \
  packages/ltx-trainer/src/ltx_trainer/training_strategies/
```

Preprocess your videos with the trainer's own tools, fill in the paths in [`stage2/ltx2/ti2v_mota_lora.yaml`](stage2/ltx2/ti2v_mota_lora.yaml) (LoRA rank 256, 15k steps at a global batch size of 32, `λ_align = 8`), and train as described in the LTX-2 trainer docs with that config. The resulting LoRA is used with the standard LTX-2 inference pipelines. We used the LTX-2 (19B, dev) checkpoint; the motion encoder is trained on its VAE latents.

### CogVideoX

[`stage2/cogvideox`](stage2/cogvideox) fine-tunes CogVideoX-5B-I2V with `diffusers` (LoRA rank 128, 8.5k steps at a global batch size of 32, i.e. 32 GPUs × 1 clip, `λ_align = 4`). Image conditioning is dropped for half of the samples, so one LoRA serves both text-to-video and text+image-to-video.

```bash
pip install -e ".[cogvideox]"

# 1. latents + prompt embeddings (49 frames at 12 fps, 480x720)
python stage2/cogvideox/prepare_latents.py --index videos.csv --output "data/cogvideox/shard-%06d.tar"

# 2. LoRA training with the MoTA loss
accelerate launch stage2/cogvideox/train_lora.py \
  --train_shards "data/cogvideox/*.tar" \
  --motion_encoder /path/to/motion_encoder_cogvideox.safetensors \
  --gradient_checkpointing --output_dir outputs/cogvideox_mota_lora

# 3. sampling: with --image for text+image-to-video, without for text-to-video
python stage2/cogvideox/sample.py --lora outputs/cogvideox_mota_lora \
  --prompt "A skateboarder performs a kickflip down a flight of stairs." [--image first_frame.png]
```

## 🗂️ Repository Layout

```text
mota/
  model.py     # motion encoder, transition decoder, Stage I objective, presets, checkpoint loading
  loss.py      # MoTA loss (Stage II)
  layers.py    # transformer building blocks (axial RoPE, AdaRMSNorm, ...)
  data.py      # webdataset loader for pre-encoded latents

scripts/
  train.py     # Stage I-A / I-B training

stage2/
  ltx2/        # MoTA strategy for the LTX-2 trainer + config
  cogvideox/   # latent preprocessing, LoRA training and sampling for CogVideoX-5B-I2V

hubconf.py     # Torch Hub entry points
```

## ⚙️ How It Works

![Method overview](docs/static/images/method.png)

**Stage I-A** learns a latent motion space. A ViT-L encoder `E` maps each pair of adjacent VAE latents `(x[t], x[t+1])` to a motion token `m`. A conditional flow-matching decoder `D` generates `x[t+1]` from noise, given `x[t]` and `m`, which pressures the token to encode the transition.

**Stage I-B** freezes `D` and adapts `E` to one-step clean-latent predictions `x̂(τ)` of a frozen video backbone, conditioning it on the backbone noise level `τ`. The decoder still reconstructs the clean transition, so tokens of noisy predictions stay in the clean motion space.

**Stage II** freezes `E` and fine-tunes the video backbone with an additional loss between the motion tokens of its one-step predictions and those of the clean video.

## 📄 License

The code is released under the [MIT License](LICENSE), except [`stage2/cogvideox/train_lora.py`](stage2/cogvideox/train_lora.py), which is derived from a `diffusers` example and licensed under Apache 2.0. Weights fine-tuned from a video backbone, and their use, are subject to that backbone's license ([LTX-2 Community License](https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2), [CogVideoX License](https://huggingface.co/zai-org/CogVideoX-5b-I2V/blob/main/LICENSE)).

## 🎓 Citation

If you find this code or model useful, please cite:

```bibtex
@inproceedings{stracke2026mota,
  title     = {Latent Motion Alignment for Video Diffusion},
  author    = {Stracke, Nick and Bauer, Kolja and Ommer, Bj{\"o}rn},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026}
}
```
