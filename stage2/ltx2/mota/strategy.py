# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright 2026 Nick Stracke et al., CompVis @ LMU Munich
"""Stage II for LTX-2: the ``flexible`` LTX-2 trainer strategy plus the MoTA (Motion Token Alignment) loss.

Everything except the loss (data, conditioning, LoRA, validation, checkpointing) is inherited
unchanged from :class:`FlexibleStrategy`. Per training sample, the strategy

1. recovers the clean latents ``x`` and the one-step clean prediction ``x_pred`` from the
   noisy latents ``z``, the velocity target ``eps - x`` and the prediction ``v``
   (``z = (1 - sigma) x + sigma eps``, so ``x = z - sigma (eps - x)`` and ``x_pred = z - sigma v``,
   with the per-token sigma, which is 0 for clean conditioning tokens),
2. encodes adjacent latent-frame pairs of both with the frozen Stage I-B motion encoder, and
3. adds ``mota_weight * mean_pairs || E(x_pred; sigma) - E(x; 0) ||^2`` to the flow matching loss
   (optionally weighted by ``1 - sigma`` via ``mota_sigma_weighting``; the paper model was trained without it).
"""

from typing import Any, Literal

import torch
from einops import rearrange
from pydantic import Field
from torch import Tensor

from mota import MoTALoss, load_motion_encoder
from ltx_trainer.training_strategies.flexible.config import FlexibleStrategyConfig, ReferenceConditionConfig
from ltx_trainer.training_strategies.flexible.strategy import FlexibleStrategy, ModelInputs
from ltx_trainer.training_strategies.registry import register_strategy
from ltx_trainer.training_strategies.types import MetricValue, ModelBundle


class MoTAStrategyConfig(FlexibleStrategyConfig):
    """``flexible`` strategy config plus the MoTA (Motion Token Alignment) loss settings."""

    name: Literal["mota"] = "mota"

    motion_encoder_path: str = Field(
        description="Stage I-B LTX-2 motion encoder: a released .safetensors file or a Stage I training checkpoint.",
    )
    mota_weight: float = Field(default=8.0, ge=0.0, description="lambda_align.")
    mota_sigma_weighting: bool = Field(
        default=False,
        description="Weight each sample's motion loss by (1 - sigma), emphasizing low-noise steps. "
        "Off for the paper model.",
    )
    mota_distance: Literal["l2", "l1", "cos"] = Field(default="l2")


@register_strategy("mota", MoTAStrategyConfig)
class MoTAStrategy(FlexibleStrategy):
    config: MoTAStrategyConfig

    def __init__(self, config: MoTAStrategyConfig) -> None:
        super().__init__(config)
        if config.video is None or not config.video.is_generated:
            raise ValueError("The motion alignment loss needs a generated video modality.")
        if any(isinstance(c, ReferenceConditionConfig) for c in config.video.conditions):
            raise NotImplementedError("Reference (IC-LoRA) video conditions are not supported.")
        encoder = load_motion_encoder(config.motion_encoder_path, backbone="ltx2")
        # Kept outside the ModelBundle: it is frozen, never checkpointed, and must not be wrapped.
        self._mota = MoTALoss(encoder, distance=config.mota_distance)
        self._video_grid: tuple[int, int, int] | None = None
        self._last_mota_loss: Tensor | None = None

    def _prepare_training_inputs(self, batch: dict[str, Any]) -> ModelInputs:
        self._video_grid = tuple(batch["video_latents"]["latents"].shape[2:])  # (f, h, w)
        return super()._prepare_training_inputs(batch)

    def _combine_modality_losses(
        self, video_pred: Tensor | None, audio_pred: Tensor | None, inputs: ModelInputs
    ) -> Tensor:
        loss = super()._combine_modality_losses(video_pred, audio_pred, inputs)
        if self.config.mota_weight == 0 or video_pred is None:
            return loss
        mota_loss = self._mota_loss(video_pred, inputs)
        self._last_mota_loss = mota_loss.detach()
        return loss + self.config.mota_weight * mota_loss

    def _mota_loss(self, video_pred: Tensor, inputs: ModelInputs) -> Tensor:
        f, h, w = self._video_grid
        n = f * h * w
        if f < 2:
            return video_pred.new_zeros(video_pred.shape[0], dtype=torch.float32)
        video = inputs.video
        z = video.latent[:, -n:].float()
        v = video_pred[:, -n:].float()
        token_sigma = video.timesteps.per_token()[:, -n:].float()  # [B, n, 1], 0 for conditioning tokens
        x_clean = z - token_sigma * inputs.video_targets[:, -n:].float()
        x_pred = z - token_sigma * v

        sigma = video.sigma.float().flatten(1).amax(dim=1) if video.sigma.ndim > 1 else video.sigma.float()
        to_frames = lambda x: rearrange(x, "b (f h w) c -> b f h w c", f=f, h=h, w=w)  # noqa: E731
        self._mota.to(z.device)
        with torch.autocast(device_type=z.device.type, dtype=torch.bfloat16):
            per_pair = self._mota(to_frames(x_pred), to_frames(x_clean), t_x0=sigma)  # [B, f - 1]
        per_sample = per_pair.float().mean(dim=1)
        if self.config.mota_sigma_weighting:
            per_sample = per_sample * (1.0 - sigma).clamp(0.0, 1.0)
        return per_sample

    def _compute_loss(self, batch: object, models: ModelBundle) -> tuple[Tensor, dict[str, float | MetricValue]]:
        self._last_mota_loss = None
        loss, metrics = super()._compute_loss(batch, models)
        if self._last_mota_loss is not None:
            metrics["train/mota_loss"] = MetricValue(
                value=self._last_mota_loss.mean().item(),
                weight=float(self._last_mota_loss.numel()),
                reduction="mean",
            )
        return loss, metrics
