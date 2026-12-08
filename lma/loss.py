# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright 2026 Nick Stracke et al., CompVis @ LMU Munich
"""Stage II: motion alignment loss for fine-tuning a video diffusion backbone.

The frozen Stage I-B encoder maps adjacent frame pairs of the backbone's one-step clean-latent
prediction to motion tokens and compares them with the tokens of the clean video:

    L = L_video + lambda_align * || E(x_pred_t, x_pred_t+1; tau) - E(x_t, x_t+1; clean) ||^2

Typical use inside a backbone training step (velocity prediction, ``z = (1 - tau) eps + tau x``)::

    align = MotionAlignmentLoss(encoder)                 # frozen, eval mode
    x_pred = z + (1 - tau) * v_pred                      # one-step clean prediction
    loss = loss_video + 8.0 * align(x_pred, x, t_x0=sigma).mean()

where ``sigma`` is the noise level in the backbone's own convention (``0`` = clean).
"""

from typing import Literal

import torch
from einops import rearrange
from jaxtyping import Float
from torch import nn

from lma.model import MotionEncoder


class MotionAlignmentLoss(nn.Module):
    def __init__(self, encoder: MotionEncoder, distance: Literal["l2", "l1", "cos"] = "l2"):
        super().__init__()
        self.encoder = encoder.eval().requires_grad_(False)
        self.distance = distance

    def train(self, mode: bool = True):
        # The encoder stays frozen and in eval mode regardless of the surrounding module.
        super().train(mode)
        self.encoder.eval()
        return self

    def forward(
        self,
        x_pred: Float[torch.Tensor, "B T H W C"],
        x_clean: Float[torch.Tensor, "B T H W C"],
        t_x0: torch.Tensor | None = None,
    ) -> Float[torch.Tensor, "B K"]:
        """Per-pair alignment loss ``[B, T - 1]``; gradients flow into ``x_pred`` only.

        ``t_x0`` is the per-sample noise level of ``x_pred`` (required for a noise-level
        conditioned encoder). Clean targets are always encoded with ``t_x0 = 0``.
        """
        clean_t = None if t_x0 is None else torch.zeros_like(t_x0)
        with torch.no_grad():
            m_target = self.encoder(x_clean, t_x0=clean_t)
        m_pred = self.encoder(x_pred, t_x0=t_x0)

        if m_pred.ndim == 5:  # spatial token grid
            m_pred = rearrange(m_pred, "b k h w d -> b k (h w d)")
            m_target = rearrange(m_target, "b k h w d -> b k (h w d)")
        m_pred, m_target = m_pred.float(), m_target.float()

        if self.distance == "l2":
            return (m_pred - m_target).square().mean(dim=-1)
        if self.distance == "l1":
            return (m_pred - m_target).abs().mean(dim=-1)
        if self.distance == "cos":
            return 1 - torch.nn.functional.cosine_similarity(m_pred, m_target, dim=-1, eps=1e-8)
        raise ValueError(f"Unknown distance {self.distance!r}")
