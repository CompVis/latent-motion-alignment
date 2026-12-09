# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright 2026 Nick Stracke et al., CompVis @ LMU Munich
"""Stage II for LTX-2: the ``flexible`` LTX-2 trainer strategy plus the motion alignment loss.

Everything except the loss (data, conditioning, LoRA, validation, checkpointing) is inherited
unchanged from :class:`FlexibleStrategy`. Per training sample, the strategy

1. recovers the clean latents ``x`` and the one-step clean prediction ``x_pred`` from the
   noisy latents ``z``, the velocity target ``eps - x`` and the prediction ``v``
   (``z = (1 - sigma) x + sigma eps``, so ``x = z - sigma (eps - x)`` and ``x_pred = z - sigma v``,
   with the per-token sigma, which is 0 for clean conditioning tokens),
2. encodes adjacent latent-frame pairs of both with the frozen Stage I-B motion encoder, and
3. adds ``motion_loss_weight * (1 - sigma) * mean_pairs || E(x_pred; sigma) - E(x; 0) ||^2``
   to the flow matching loss.
"""

from typing import Any, Literal

import torch
from einops import rearrange
from pydantic import Field
from torch import Tensor

from lma import MotionAlignmentLoss, load_motion_encoder
from ltx_trainer.training_strategies.flexible.config import FlexibleStrategyConfig, ReferenceConditionConfig
from ltx_trainer.training_strategies.flexible.strategy import FlexibleStrategy, ModelInputs
from ltx_trainer.training_strategies.registry import register_strategy
from ltx_trainer.training_strategies.types import MetricValue, ModelBundle


class MotionAlignmentStrategyConfig(FlexibleStrategyConfig):
    """``flexible`` strategy config plus the motion alignment loss settings."""

    name: Literal["motion_alignment"] = "motion_alignment"

    motion_encoder_path: str = Field(
        description="Stage I-B LTX-2 motion encoder: a released .safetensors file or a Stage I training checkpoint.",
    )
    motion_loss_weight: float = Field(default=8.0, ge=0.0, description="lambda_align.")
    motion_loss_sigma_weighting: bool = Field(
        default=True,
        description="Weight each sample's motion loss by (1 - sigma), emphasizing low-noise steps.",
    )
    motion_loss_distance: Literal["l2", "l1", "cos"] = Field(default="l2")


@register_strategy("motion_alignment", MotionAlignmentStrategyConfig)
class MotionAlignmentStrategy(FlexibleStrategy):
    config: MotionAlignmentStrategyConfig

    def __init__(self, config: MotionAlignmentStrategyConfig) -> None:
        super().__init__(config)
        if config.video is None or not config.video.is_generated:
            raise ValueError("The motion alignment loss needs a generated video modality.")
        if any(isinstance(c, ReferenceConditionConfig) for c in config.video.conditions):
            raise NotImplementedError("Reference (IC-LoRA) video conditions are not supported.")
        encoder = load_motion_encoder(config.motion_encoder_path, backbone="ltx2")
        # Kept outside the ModelBundle: it is frozen, never checkpointed, and must not be wrapped.
        self._motion_loss = MotionAlignmentLoss(encoder, distance=config.motion_loss_distance)
        self._video_grid: tuple[int, int, int] | None = None
        self._last_motion_loss: Tensor | None = None

    def _prepare_training_inputs(self, batch: dict[str, Any]) -> ModelInputs:
        self._video_grid = tuple(batch["video_latents"]["latents"].shape[2:])  # (f, h, w)
        return super()._prepare_training_inputs(batch)

    def _combine_modality_losses(
        self, video_pred: Tensor | None, audio_pred: Tensor | None, inputs: ModelInputs
    ) -> Tensor:
        loss = super()._combine_modality_losses(video_pred, audio_pred, inputs)
        if self.config.motion_loss_weight == 0 or video_pred is None:
            return loss
        motion_loss = self._motion_alignment_loss(video_pred, inputs)
        self._last_motion_loss = motion_loss.detach()
        return loss + self.config.motion_loss_weight * motion_loss

    def _motion_alignment_loss(self, video_pred: Tensor, inputs: ModelInputs) -> Tensor:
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
        self._motion_loss.to(z.device)
        with torch.autocast(device_type=z.device.type, dtype=torch.bfloat16):
            per_pair = self._motion_loss(to_frames(x_pred), to_frames(x_clean), t_x0=sigma)  # [B, f - 1]
        per_sample = per_pair.float().mean(dim=1)
        if self.config.motion_loss_sigma_weighting:
            per_sample = per_sample * (1.0 - sigma).clamp(0.0, 1.0)
        return per_sample

    def _compute_loss(self, batch: object, models: ModelBundle) -> tuple[Tensor, dict[str, float | MetricValue]]:
        self._last_motion_loss = None
        loss, metrics = super()._compute_loss(batch, models)
        if self._last_motion_loss is not None:
            metrics["train/motion_loss"] = MetricValue(
                value=self._last_motion_loss.mean().item(),
                weight=float(self._last_motion_loss.numel()),
                reduction="mean",
            )
        return loss, metrics
