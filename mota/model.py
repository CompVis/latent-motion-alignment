# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright 2026 Nick Stracke et al., CompVis @ LMU Munich
"""Stage I motion tokenizer: pairwise motion encoder E and conditional transition decoder D.

All tensors are channel-last latent videos ``[B, T, H, W, C]`` in the latent space of the video
diffusion backbone. For a clip of ``T`` frames the encoder returns ``K = T - 1`` motion tokens, one
per adjacent frame pair. The decoder models ``x[t] -> x[t+1]`` with conditional flow matching,
given the source frame and the motion token of that pair.

Flow-time convention: ``tau = 0`` is noise, ``tau = 1`` is clean data
(``z_tau = (1 - tau) * eps + tau * x``), matching the paper.
"""

from pathlib import Path

import torch
import torch.nn.functional as F
from einops import rearrange, repeat
from jaxtyping import Float
from torch import nn

from mota.layers import (
    MappingSpec,
    SimpleProj,
    TimeEmbedding,
    TokenMerge,
    TokenSplitLast2D,
    Transformer,
    make_grid_2d,
    make_grid_2dt,
)


class MotionEncoder(nn.Module):
    """E_psi: encode each adjacent latent-frame pair into one motion token.

    With ``x0_cond=True`` (Stage I-B), the encoder is additionally conditioned on the noise level
    of its inputs through adaptive RMSNorm, so it can be applied to one-step clean-latent
    predictions of a video diffusion backbone. ``t_x0`` uses the backbone's native noise-level
    convention, where ``0`` means clean (LTX-2: sigma in [0, 1]; CogVideoX: DDPM timestep in
    [0, 1000)).
    """

    def __init__(
        self,
        in_features: int = 128,
        patch_size: tuple[int, int, int] = (1, 1, 1),
        model_dim: int = 1024,
        depth: int = 24,
        motion_dim: int = 128,
        x0_cond: bool = False,
        only_pool_relevant_frame: bool = True,
        pool_motion_spatially: bool = True,
    ):
        super().__init__()
        self.motion_dim = motion_dim
        self.only_pool_relevant_frame = only_pool_relevant_frame
        self.pool_motion_spatially = pool_motion_spatially
        self.x0_cond = x0_cond

        time_spec = MappingSpec() if x0_cond else None
        self.backbone = Transformer(
            merge=TokenMerge(in_features, model_dim, patch_size),
            split=SimpleProj(model_dim, model_dim),
            width=model_dim,
            depth=depth,
            d_cond_norm=time_spec.width if time_spec else None,
            temporal_rope=True,
        )
        self.norm = nn.LayerNorm(model_dim)
        self.out_proj = nn.Linear(model_dim, motion_dim)
        if time_spec is not None:
            # Registered on the encoder itself (not a submodule) to match checkpoint keys.
            time_emb = TimeEmbedding(time_spec)
            self.flow_time_emb = time_emb.flow_time_emb
            self.flow_time_in_proj = time_emb.flow_time_in_proj
            self.flow_time_mapping = time_emb.flow_time_mapping

    def _time_cond(self, t_x0: torch.Tensor | None, batch: int, num_pairs: int) -> torch.Tensor | None:
        if not self.x0_cond:
            return None
        if t_x0 is None:
            raise ValueError("This encoder is noise-level conditioned; pass t_x0 (use zeros for clean latents).")
        t_x0 = t_x0.to(self.flow_time_in_proj.weight.dtype)
        if t_x0.ndim == 1:
            t_x0 = repeat(t_x0, "b -> b k", k=num_pairs)
        t = rearrange(t_x0, "b k -> (b k)")
        return self.flow_time_mapping(self.flow_time_in_proj(self.flow_time_emb(t[:, None])))

    def forward_features(
        self,
        frames: Float[torch.Tensor, "B T H W C"],
        t_x0: torch.Tensor | None = None,
    ) -> Float[torch.Tensor, "B K 2 h w D"]:
        b, num_frames, h, w, _ = frames.shape
        if num_frames < 2:
            raise ValueError(f"Need at least 2 frames, got {num_frames}.")
        k = num_frames - 1
        pairs = torch.stack((frames[:, :-1], frames[:, 1:]), dim=2)
        pairs = rearrange(pairs, "b k s h w c -> (b k) s h w c")
        pos = make_grid_2dt(b * k, 2, h, w, device=frames.device).to(frames.dtype)
        tokens = self.backbone(pairs, pos=pos, cond_norm=self._time_cond(t_x0, b, k))
        return rearrange(tokens, "(b k) s h w d -> b k s h w d", b=b, k=k)

    def forward(
        self,
        frames: Float[torch.Tensor, "B T H W C"],
        t_x0: torch.Tensor | None = None,
    ) -> Float[torch.Tensor, "B K D"]:
        """Return one motion token per adjacent pair: ``[B, T - 1, motion_dim]``.

        With ``pool_motion_spatially=False`` a token grid ``[B, T - 1, h, w, motion_dim]`` is returned.
        """
        tokens = self.forward_features(frames, t_x0=t_x0)
        tokens = tokens[:, :, -1] if self.only_pool_relevant_frame else tokens.mean(dim=2)
        if self.pool_motion_spatially:
            tokens = tokens.mean(dim=(2, 3))
        return self.out_proj(self.norm(tokens))

    @torch.no_grad()
    def encode_long_video(
        self,
        frames: Float[torch.Tensor, "B T H W C"],
        t_x0: torch.Tensor | None = None,
        pairs_per_chunk: int = 8,
    ) -> Float[torch.Tensor, "B K D"]:
        """Memory-friendly encoding of long clips: chunks overlap by one frame, so the result
        equals ``self(frames)``."""
        out = []
        for start in range(0, frames.shape[1] - 1, pairs_per_chunk):
            out.append(self(frames[:, start : start + pairs_per_chunk + 1], t_x0=t_x0))
        return torch.cat(out, dim=1)


class TransitionDecoder(nn.Module):
    """D_omega: conditional flow-matching model for ``x[t+1]`` given ``x[t]`` and a motion token.

    The noisy target and the clean source frame are concatenated along channels. Flow time and
    motion token are summed into one conditioning vector for adaptive RMSNorm.
    """

    def __init__(
        self,
        in_features: int = 128,
        patch_size: tuple[int, int] = (1, 1),
        model_dim: int = 1024,
        depth: int = 24,
        motion_dim: int = 128,
        train_timestep_logit_mean: float = -0.7,
    ):
        super().__init__()
        self.motion_dim = motion_dim
        self.train_timestep_logit_mean = train_timestep_logit_mean

        time_spec = MappingSpec()
        self.backbone = Transformer(
            merge=TokenMerge(in_features * 2, model_dim, patch_size),
            split=TokenSplitLast2D(model_dim, in_features, patch_size),
            width=model_dim,
            depth=depth,
            d_cond_norm=time_spec.width,
            temporal_rope=False,
        )
        time_emb = TimeEmbedding(time_spec)
        self.flow_time_emb = time_emb.flow_time_emb
        self.flow_time_in_proj = time_emb.flow_time_in_proj
        self.flow_time_mapping = time_emb.flow_time_mapping
        self.motion_cond_proj = nn.Linear(motion_dim, time_spec.width, bias=False)

    def sample_train_t(self, batch: int, num_pairs: int, device: torch.device) -> Float[torch.Tensor, "B K 1 1 1"]:
        """Logit-normal flow times, biased towards noise (mean ``train_timestep_logit_mean``)."""
        return torch.sigmoid(torch.randn((batch, num_pairs, 1, 1, 1), device=device) + self.train_timestep_logit_mean)

    def forward(
        self,
        motion: torch.Tensor,
        start_frame: Float[torch.Tensor, "B K H W C"],
        target_noised: Float[torch.Tensor, "B K H W C"],
        flow_t: Float[torch.Tensor, "B K 1 1 1"],
    ) -> Float[torch.Tensor, "B K H W C"]:
        """Predict the flow-matching velocity for the noisy target frames."""
        b, k, h, w, _ = start_frame.shape
        t = rearrange(flow_t, "b k 1 1 1 -> (b k) 1")
        cond = self.flow_time_mapping(self.flow_time_in_proj(self.flow_time_emb(t)))
        motion_cond = self.motion_cond_proj(rearrange(motion, "b k ... d -> (b k) ... d"))
        if motion_cond.ndim == 4:  # spatial motion grid [(b k), h, w, d]
            cond = rearrange(cond, "n d -> n 1 1 d")
        cond = cond + motion_cond

        x = torch.cat((target_noised, start_frame), dim=-1)
        x = rearrange(x, "b k h w c -> (b k) h w c")
        pos = make_grid_2d(b * k, h, w, device=x.device).to(x.dtype)
        pred = self.backbone(x, pos=pos, cond_norm=cond)
        return rearrange(pred, "(b k) h w c -> b k h w c", b=b, k=k)


class MotionTokenizer(nn.Module):
    """Encoder + decoder with the Stage I training objective.

    Stage I-A: ``model(x)`` trains E and D jointly on clean latents.
    Stage I-B: ``model(x, x0=x0_pred, x0_t=t)`` with ``freeze_decoder=True`` and an
    ``x0_cond`` encoder: E sees one-step predictions of a frozen video backbone, D still
    reconstructs the clean transition.
    """

    def __init__(
        self,
        encoder: MotionEncoder,
        decoder: TransitionDecoder,
        cond_dropout: float = 0.1,
        start_frame_dropout: float = 0.0,
        encoder_augmentation_prob: float = 0.0,
        encoder_crop_scale_min: float = 0.75,
        encoder_rotation_degrees: float = 30.0,
        target_center_crop_size: tuple[int, int] | None = None,
        freeze_decoder: bool = False,
    ):
        super().__init__()
        if encoder.motion_dim != decoder.motion_dim:
            raise ValueError(f"motion_dim mismatch: {encoder.motion_dim} vs {decoder.motion_dim}")
        self.encoder = encoder
        self.decoder = decoder
        self.cond_dropout = cond_dropout
        self.start_frame_dropout = start_frame_dropout
        self.encoder_augmentation_prob = encoder_augmentation_prob
        self.encoder_crop_scale_min = encoder_crop_scale_min
        self.encoder_rotation_degrees = encoder_rotation_degrees
        self.target_center_crop_size = None if target_center_crop_size is None else tuple(target_center_crop_size)
        self.freeze_decoder = freeze_decoder
        if freeze_decoder:
            self.decoder.requires_grad_(False)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_decoder:
            self.decoder.eval()
        return self

    # ------------------------------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------------------------------

    def _crop_slices(self, h: int, w: int) -> tuple[slice, slice]:
        if self.target_center_crop_size is None:
            return slice(None), slice(None)
        ch, cw = self.target_center_crop_size
        if (h - ch) % 2 or (w - cw) % 2 or ch > h or cw > w:
            raise ValueError(f"Center crop {self.target_center_crop_size} does not fit symmetrically into {(h, w)}.")
        top, left = (h - ch) // 2, (w - cw) // 2
        return slice(top, top + ch), slice(left, left + cw)

    def _crop(self, x: torch.Tensor) -> torch.Tensor:
        hs, ws = self._crop_slices(*x.shape[-3:-1])
        return x[..., hs, ws, :]

    def _zero_outside_crop(self, x: torch.Tensor) -> torch.Tensor:
        if self.target_center_crop_size is None:
            return x
        hs, ws = self._crop_slices(*x.shape[-3:-1])
        y = torch.zeros_like(x)
        y[..., hs, ws, :] = x[..., hs, ws, :]
        return y

    def _augment(self, x: Float[torch.Tensor, "B T H W C"]) -> Float[torch.Tensor, "B T H W C"]:
        """Random zoom-in + rotation, shared across the frames of a clip (encoder input only)."""
        if not self.training or self.encoder_augmentation_prob == 0:
            return x
        b, t, h, w, c = x.shape
        dev = x.device
        scale = self.encoder_crop_scale_min + (1.0 - self.encoder_crop_scale_min) * torch.rand(b, device=dev)
        angle = (2 * torch.rand(b, device=dev) - 1) * torch.deg2rad(
            torch.tensor(self.encoder_rotation_degrees, device=dev)
        )
        cos, sin = angle.cos(), angle.sin()
        theta = torch.zeros(b, 2, 3, device=dev)
        theta[:, 0, 0], theta[:, 0, 1] = scale * cos, -scale * sin
        theta[:, 1, 0], theta[:, 1, 1] = scale * sin, scale * cos
        max_shift = (1.0 - scale).clamp_min(0)
        theta[:, 0, 2] = (2 * torch.rand(b, device=dev) - 1) * max_shift
        theta[:, 1, 2] = (2 * torch.rand(b, device=dev) - 1) * max_shift
        if self.encoder_augmentation_prob < 1:
            keep = torch.rand(b, 1, 1, device=dev) < self.encoder_augmentation_prob
            theta = torch.where(keep, theta, torch.eye(2, 3, device=dev).expand(b, -1, -1))

        frames = rearrange(x, "b t h w c -> (b t) c h w")
        grid = F.affine_grid(theta.repeat_interleave(t, dim=0), size=list(frames.shape), align_corners=False)
        frames = F.grid_sample(frames.float(), grid, mode="bilinear", padding_mode="border", align_corners=False)
        return rearrange(frames.to(x.dtype), "(b t) c h w -> b t h w c", b=b)

    def _dropout_mask(self, p: float, batch: int, ndim: int, device: torch.device) -> torch.Tensor | None:
        if not self.training or p == 0:
            return None
        return torch.rand((batch,) + (1,) * (ndim - 1), device=device) >= p

    # ------------------------------------------------------------------------------------------
    # API
    # ------------------------------------------------------------------------------------------

    def encode(self, x: Float[torch.Tensor, "B T H W C"], t_x0: torch.Tensor | None = None) -> torch.Tensor:
        return self.encoder(x, t_x0=t_x0)

    def forward(
        self,
        x: Float[torch.Tensor, "B T H W C"],
        x0: Float[torch.Tensor, "B T H W C"] | None = None,
        x0_t: torch.Tensor | None = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Stage I training step. Returns ``(losses, metrics)``.

        Args:
            x: clean latents.
            x0: optional one-step clean-latent predictions of a video backbone for the same clip
                (Stage I-B). If given, the encoder sees ``x0`` instead of ``x``; the decoder target
                is always the clean ``x``.
            x0_t: noise level of ``x0`` in the backbone's convention (``0`` = clean).
        """
        motion = self.encoder(self._augment(x if x0 is None else x0), t_x0=x0_t)
        keep_motion = self._dropout_mask(self.cond_dropout, motion.shape[0], motion.ndim, x.device)
        if keep_motion is not None:
            motion = torch.where(keep_motion, motion, torch.zeros_like(motion))

        start, target = x[:, :-1], x[:, 1:]
        keep_start = self._dropout_mask(self.start_frame_dropout, start.shape[0], start.ndim, x.device)
        if keep_start is not None:
            start = torch.where(keep_start, start, torch.zeros_like(start))

        b, k = target.shape[:2]
        flow_t = self.decoder.sample_train_t(b, k, device=x.device)
        target = self._zero_outside_crop(target)
        noise = self._zero_outside_crop(torch.randn_like(target))
        noised = (1 - flow_t) * noise + flow_t * target

        pred_v = self.decoder(motion=motion, start_frame=start, target_noised=noised, flow_t=flow_t)
        target_v = target - noise
        pred_x = noised + (1 - flow_t) * pred_v

        loss = (self._crop(pred_v) - self._crop(target_v)).float().square().mean()
        metrics = {"x1_l1": (self._crop(pred_x) - self._crop(target)).float().abs().mean().detach()}
        return {"flow_matching": loss}, metrics

    @torch.no_grad()
    def sample_next(
        self,
        start_frame: Float[torch.Tensor, "B K H W C"],
        motion: torch.Tensor,
        steps: int = 50,
        cfg_scale: float = 1.0,
    ) -> Float[torch.Tensor, "B K H W C"]:
        """Euler sampling of ``x[t+1]`` given ``x[t]`` and the motion token of that pair.

        ``cfg_scale != 1`` applies classifier-free guidance w.r.t. the motion token (the model is
        trained with ``cond_dropout``, which zeroes the token).
        """
        b, k = start_frame.shape[:2]
        sample = self._zero_outside_crop(torch.randn_like(start_frame))
        for i in range(steps):
            t = torch.full((b, k, 1, 1, 1), i / steps, device=start_frame.device, dtype=start_frame.dtype)
            v = self.decoder(motion=motion, start_frame=start_frame, target_noised=sample, flow_t=t)
            if cfg_scale != 1.0:
                v_uncond = self.decoder(
                    motion=torch.zeros_like(motion), start_frame=start_frame, target_noised=sample, flow_t=t
                )
                v = v_uncond + cfg_scale * (v - v_uncond)
            sample = self._zero_outside_crop(sample + v / steps)
        return sample

    @torch.no_grad()
    def reconstruct(
        self,
        x: Float[torch.Tensor, "B T H W C"],
        steps: int = 50,
        autoregressive: bool = False,
        t_x0: torch.Tensor | None = None,
    ) -> Float[torch.Tensor, "B T H W C"]:
        """Re-generate a clip from its first frame and its motion tokens.

        With ``autoregressive=False`` every transition is decoded from the ground-truth source
        frame (teacher forcing); otherwise each prediction becomes the next source frame.
        """
        motion = self.encoder(x, t_x0=t_x0)
        if not autoregressive:
            return torch.cat((x[:, :1], self.sample_next(x[:, :-1], motion, steps=steps)), dim=1)
        frames = [x[:, :1]]
        for i in range(motion.shape[1]):
            frames.append(self.sample_next(frames[-1], motion[:, i : i + 1], steps=steps))
        return torch.cat(frames, dim=1)


# ----------------------------------------------------------------------------------------------
# Presets
# ----------------------------------------------------------------------------------------------

# Latent-space configurations of the two video backbones used in the paper.
#   LTX-2:     128 channels, per-channel normalized VAE latents, 1x1 patches. The released encoder
#              is noise-level conditioned (Stage I-B, ``t_x0`` = the backbone's sigma, 0 = clean).
#   CogVideoX: 16 channels, VAE latents x vae.config.scaling_factor (as fed to the transformer),
#              2x2 patches. The decoder loss is restricted to a 52x74 center crop of the 60x90 grid.
#              The released encoder is not noise-level conditioned.
BACKBONES = {
    "ltx2": dict(
        in_features=128,
        encoder_patch_size=(1, 1, 1),
        decoder_patch_size=(1, 1),
        target_center_crop_size=None,
        encoder_x0_cond=True,
    ),
    "cogvideox": dict(
        in_features=16,
        encoder_patch_size=(1, 2, 2),
        decoder_patch_size=(2, 2),
        target_center_crop_size=(52, 74),
        encoder_x0_cond=False,
    ),
}


def build_motion_encoder(backbone: str = "ltx2", x0_cond: bool | None = None, **kwargs) -> MotionEncoder:
    """Motion encoder for ``backbone``; ``x0_cond`` defaults to the released encoder's setting."""
    cfg = BACKBONES[backbone]
    return MotionEncoder(
        in_features=cfg["in_features"],
        patch_size=cfg["encoder_patch_size"],
        x0_cond=cfg["encoder_x0_cond"] if x0_cond is None else x0_cond,
        **kwargs,
    )


def load_state_dict_file(path: str | Path) -> dict[str, torch.Tensor]:
    """Load a ``.safetensors`` file or a training checkpoint (uses its ``"ema"`` weights if present)."""
    path = Path(path)
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        return load_file(path)
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    for key in ("ema", "state_dict", "model"):
        if isinstance(ckpt, dict) and isinstance(ckpt.get(key), dict):
            ckpt = ckpt[key]
            break
    return {k: v for k, v in ckpt.items() if torch.is_tensor(v)}


def load_motion_encoder(path: str | Path, backbone: str = "ltx2", x0_cond: bool | None = None) -> MotionEncoder:
    """Frozen motion encoder from an encoder or full tokenizer checkpoint."""
    state_dict = load_state_dict_file(path)
    if any(k.startswith("encoder.") for k in state_dict):
        state_dict = {k.removeprefix("encoder."): v for k, v in state_dict.items() if k.startswith("encoder.")}
    if x0_cond is None:
        x0_cond = any(k.startswith("flow_time_emb.") for k in state_dict)
    encoder = build_motion_encoder(backbone, x0_cond=x0_cond)
    encoder.load_state_dict(state_dict)
    return encoder.eval().requires_grad_(False)


def build_motion_tokenizer(
    backbone: str = "ltx2",
    x0_cond: bool = False,
    model_dim: int = 1024,
    depth: int = 24,
    motion_dim: int = 128,
    **kwargs,
) -> MotionTokenizer:
    cfg = BACKBONES[backbone]
    kwargs.setdefault("target_center_crop_size", cfg["target_center_crop_size"])
    encoder = MotionEncoder(
        in_features=cfg["in_features"],
        patch_size=cfg["encoder_patch_size"],
        model_dim=model_dim,
        depth=depth,
        motion_dim=motion_dim,
        x0_cond=x0_cond,
    )
    decoder = TransitionDecoder(
        in_features=cfg["in_features"],
        patch_size=cfg["decoder_patch_size"],
        model_dim=model_dim,
        depth=depth,
        motion_dim=motion_dim,
    )
    return MotionTokenizer(encoder, decoder, **kwargs)
