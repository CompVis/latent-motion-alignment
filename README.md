# Latent Motion Alignment for Video Diffusion

[![Project Page](https://img.shields.io/badge/Project-Page-blue)](https://compvis.github.io/latent-motion-alignment)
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
  <img src="docs/static/images/teaser.png" alt="Latent Motion Alignment teaser figure">
</p>

Video diffusion models often fail in precisely the dimension that distinguishes videos from images: motion. Standard reconstruction and flow-matching objectives in pixel or VAE-latent space are dominated by appearance, so visually similar clips can be treated as close even when their underlying dynamics differ. **Latent Motion Alignment** is a training-time objective that compares predicted and ground-truth videos in a learned motion space. The motion encoder is used only during training and adds no inference-time cost.

## ✨ Highlights

- A compact motion tokenizer learned directly in the latent space of a video diffusion backbone: one 128-d token per pair of adjacent latent frames, trained so that a conditional transition decoder can model `x[t] → x[t+1]` from it.
- The encoder is adapted to the backbone's one-step clean-latent predictions, conditioned on the noise level, so it gives meaningful tokens for the imperfect predictions seen during fine-tuning.
- Frozen, the encoder defines an auxiliary loss that aligns the motion of predicted and ground-truth videos. No VAE decoding, no extra cost at sampling time.
- Backbone-agnostic: we apply it to LTX-2 and CogVideoX.

## 🚀 Usage

### 🔥 Torch Hub

> **Note:** weights are not uploaded yet.

```python
import torch

repo = "CompVis/latent-motion-alignment"

# Frozen, noise-level conditioned motion encoder (Stage I-B) for the alignment loss
encoder = torch.hub.load(repo, "lma_motion_encoder", backbone="ltx2")  # or "cogvideox"

# Encoder + transition decoder, e.g. to re-generate a clip from its motion tokens
tokenizer = torch.hub.load(repo, "lma_motion_tokenizer", backbone="ltx2")
```

All models take channel-last latent videos `[B, T, H, W, C]` in the latent space of the respective backbone and return one token per adjacent frame pair, `[B, T - 1, 128]`:

| Backbone  | Latent channels | Latent preprocessing                                   |
|-----------|-----------------|--------------------------------------------------------|
| LTX-2     | 128             | per-channel normalized VAE latents (as used by LTX-2)  |
| CogVideoX | 16              | VAE latents × VAE scaling factor (`0.7`)               |

The encoder's noise-level input `t_x0` follows the backbone's native convention, where `0` means clean (LTX-2: `sigma ∈ [0, 1]`; CogVideoX: DDPM timestep `∈ [0, 1000)`). Use zeros for clean latents.

```python
x = ...                                        # [B, T, H, W, C] clean latents
tokens = encoder(x, t_x0=torch.zeros(len(x)))  # [B, T - 1, 128]

# Long clips: chunked with one frame of overlap, identical result
tokens = encoder.encode_long_video(x, t_x0=torch.zeros(len(x)), pairs_per_chunk=8)
```

### 🎯 Motion Alignment Loss

[`lma/loss.py`](lma/loss.py) wraps the frozen encoder. Inside the training step of a flow-matching video model (`z = (1 - τ) ε + τ x`, velocity prediction):

```python
from lma import MotionAlignmentLoss

align = MotionAlignmentLoss(encoder)          # frozen, stays in eval mode

v_pred = backbone(z, tau, ...)
x_pred = z + (1 - tau) * v_pred               # one-step clean-latent prediction
loss_video = (v_pred - (x - eps)).square().mean()
loss_align = align(x_pred, x, t_x0=sigma).mean()  # sigma: noise level in the backbone's convention
loss = loss_video + lambda_align * loss_align       # lambda_align = 8 (LTX-2), 4 (CogVideoX)
```

Gradients only flow into the prediction; the clean target tokens are computed without gradients.

### 🛠️ Manual Setup

```bash
git clone https://github.com/CompVis/latent-motion-alignment.git
cd latent-motion-alignment

conda create -n lma python=3.11 -y
conda activate lma
pip install -r requirements.txt
```

## 🔧 Training the Motion Tokenizer (Stage I)

**Data.** Training runs on pre-encoded latents stored as [`webdataset`](https://github.com/webdataset/webdataset) shards. Each sample holds one `.pt` file with a dict:

```python
{
    "latents": Tensor[C, T, H, W],   # VAE latents of the clip
    "x0_pred": Tensor[C, T, H, W],   # Stage I-B only: one-step clean prediction of the frozen backbone
    "x0_timestep": scalar Tensor,    # Stage I-B only: noise level used for x0_pred (0 = clean)
}
```

For Stage I-B, noise the clean latents at a noise level drawn from the backbone's native training schedule, run the frozen backbone once, and store its one-step clean-latent prediction together with that noise level. We trained on Pexels and Koala-36M clips, filtered for strong motion (top 10% RAFT flow magnitude) and aesthetic score > 4.5.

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

*Coming soon.* We will release the Stage II integration for

- **LTX-2**: a training strategy for the official LTX-2 trainer (LoRA rank 256, 15k steps, `λ_align = 8`).
- **CogVideoX-5b-I2V**: a LoRA fine-tuning script based on `diffusers` (LoRA rank 128, 8.5k steps, `λ_align = 4`).

## 🗂️ Repository Layout

```text
lma/
  model.py     # motion encoder, transition decoder, Stage I objective, presets
  loss.py      # motion alignment loss (Stage II)
  layers.py    # transformer building blocks (axial RoPE, AdaRMSNorm, ...)
  data.py      # webdataset loader for pre-encoded latents

scripts/
  train.py     # Stage I-A / I-B training

hubconf.py     # Torch Hub entry points
requirements.txt
```

## ⚙️ How It Works

![Method overview](docs/static/images/method.png)

**Stage I-A** learns a latent motion space. A ViT-L encoder `E` maps each pair of adjacent VAE latents `(x[t], x[t+1])` to a motion token `m`. A conditional flow-matching decoder `D` generates `x[t+1]` from noise, given `x[t]` and `m`, which pressures the token to encode the transition.

**Stage I-B** freezes `D` and adapts `E` to one-step clean-latent predictions `x̂(τ)` of a frozen video backbone, conditioning it on the backbone noise level `τ`. The decoder still reconstructs the clean transition, so tokens of noisy predictions stay in the clean motion space.

**Stage II** freezes `E` and fine-tunes the video backbone with an additional loss between the motion tokens of its one-step predictions and those of the clean video.

## 🎓 Citation

If you find this code or model useful, please cite:

```bibtex
@article{stracke2026latentmotionalignment,
  title   = {Latent Motion Alignment for Video Diffusion},
  author  = {Stracke, Nick and Bauer, Kolja and Ommer, Bj{\"o}rn},
  journal = {arXiv preprint},
  year    = {2026}
}
```
