# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright 2026 Nick Stracke et al., CompVis @ LMU Munich
"""Transformer building blocks shared by the motion encoder and the transition decoder.

Positions are plain tensors with one trailing axis per coordinate: ``(y, x)`` for 2D token
grids and ``(t, y, x)`` for 2D+time grids. Module and parameter names follow the internal
training code so that released checkpoints load with ``strict=True``.
"""

import math
from dataclasses import dataclass
from functools import reduce

import torch
import torch.nn.functional as F
from einops import rearrange
from einops import reduce as einops_reduce
from torch import nn


# ----------------------------------------------------------------------------------------------
# Positions
# ----------------------------------------------------------------------------------------------


def centers(start: float, stop: float, num: int, device: torch.device | None = None) -> torch.Tensor:
    edges = torch.linspace(start, stop, steps=num + 1, dtype=torch.float32, device=device)
    return (edges[:-1] + edges[1:]) / 2


def make_grid_2d(b: int, h: int, w: int, device: torch.device | None = None) -> torch.Tensor:
    """Pixel-center positions in [-1, 1] along the longer side, shape ``[b, h, w, 2]`` as ``(y, x)``."""
    aspect = w / h
    y_lim = 1 / aspect if aspect > 1 else 1.0
    x_lim = aspect if aspect < 1 else 1.0
    y = centers(-y_lim, y_lim, h, device=device)
    x = centers(-x_lim, x_lim, w, device=device)
    grid = torch.stack(torch.meshgrid(y, x, indexing="ij"), dim=-1)
    return grid[None].expand(b, h, w, 2)


def make_grid_2dt(b: int, t: int, h: int, w: int, device: torch.device | None = None) -> torch.Tensor:
    """Positions of shape ``[b, t, h, w, 3]`` as ``(t, y, x)``; time is the integer frame index."""
    yx = make_grid_2d(b, h, w, device=device)[:, None].expand(b, t, h, w, 2)
    tt = torch.arange(t, dtype=torch.float32, device=device)[None, :, None, None, None].expand(b, t, h, w, 1)
    return torch.cat((tt, yx), dim=-1)


# ----------------------------------------------------------------------------------------------
# Norms, feed-forward, mapping network
# ----------------------------------------------------------------------------------------------


def zero_init(layer: nn.Module) -> nn.Module:
    nn.init.zeros_(layer.weight)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)
    return layer


def rms_norm(x: torch.Tensor, scale: torch.Tensor, eps: float) -> torch.Tensor:
    dtype = reduce(torch.promote_types, (x.dtype, scale.dtype, torch.float32))
    mean_sq = torch.mean(x.to(dtype) ** 2, dim=-1, keepdim=True)
    scale = scale.to(dtype) * torch.rsqrt(mean_sq + eps)
    return x * scale.to(x.dtype)


def scale_for_cosine_sim(
    q: torch.Tensor, k: torch.Tensor, scale: torch.Tensor, eps: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    dtype = reduce(torch.promote_types, (q.dtype, k.dtype, scale.dtype, torch.float32))
    sum_sq_q = torch.sum(q.to(dtype) ** 2, dim=-1, keepdim=True)
    sum_sq_k = torch.sum(k.to(dtype) ** 2, dim=-1, keepdim=True)
    sqrt_scale = torch.sqrt(scale.to(dtype))
    scale_q = sqrt_scale * torch.rsqrt(sum_sq_q + eps)
    scale_k = sqrt_scale * torch.rsqrt(sum_sq_k + eps)
    return q * scale_q.to(q.dtype), k * scale_k.to(k.dtype)


class LinearSwiGLU(nn.Linear):
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__(in_features, out_features * 2, bias=bias)
        self.out_features = out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, gate = F.linear(x, self.weight, self.bias).chunk(2, dim=-1)
        return x * F.silu(gate)


class RMSNorm(nn.Module):
    def __init__(self, features: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(features))

    def forward(self, x: torch.Tensor, cond: torch.Tensor | None = None) -> torch.Tensor:
        return rms_norm(x, self.scale, self.eps)


class AdaRMSNorm(nn.Module):
    def __init__(self, features: int, cond_features: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.linear = zero_init(nn.Linear(cond_features, features, bias=False))

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        scale = self.linear(cond) + 1
        while scale.ndim < x.ndim:
            scale = scale.unsqueeze(1)
        return rms_norm(x, scale, self.eps)


def make_norm(features: int, cond_features: int | None) -> nn.Module:
    return AdaRMSNorm(features, cond_features) if cond_features is not None else RMSNorm(features)


class FeedForwardBlock(nn.Module):
    def __init__(self, d_model: int, d_ff: int, d_cond_norm: int | None = None, dropout: float = 0.0):
        super().__init__()
        self.norm = make_norm(d_model, d_cond_norm)
        self.up_proj = LinearSwiGLU(d_model, d_ff, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.down_proj = zero_init(nn.Linear(d_ff, d_model, bias=False))

    def forward(self, x: torch.Tensor, cond_norm: torch.Tensor | None = None) -> torch.Tensor:
        skip = x
        x = self.norm(x, cond_norm)
        x = self.down_proj(self.dropout(self.up_proj(x)))
        return x + skip


@dataclass
class MappingSpec:
    depth: int = 2
    width: int = 256
    d_ff: int = 768
    dropout: float = 0.0


class MappingNetwork(nn.Module):
    def __init__(self, n_layers: int, d_model: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        self.in_norm = RMSNorm(d_model)
        self.blocks = nn.ModuleList([FeedForwardBlock(d_model, d_ff, dropout=dropout) for _ in range(n_layers)])
        self.out_norm = RMSNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.in_norm(x)
        for block in self.blocks:
            x = block(x)
        return self.out_norm(x)


class FourierFeatures(nn.Module):
    def __init__(self, in_features: int, out_features: int, std: float = 1.0):
        super().__init__()
        assert out_features % 2 == 0
        self.register_buffer("weight", torch.randn([out_features // 2, in_features]) * std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = 2 * math.pi * x @ self.weight.T
        return torch.cat([f.cos(), f.sin()], dim=-1)


class TimeEmbedding(nn.Module):
    """Scalar time -> conditioning vector (Fourier features, projection, small MLP)."""

    def __init__(self, spec: MappingSpec):
        super().__init__()
        self.flow_time_emb = FourierFeatures(1, spec.width)
        self.flow_time_in_proj = nn.Linear(spec.width, spec.width, bias=False)
        self.flow_time_mapping = MappingNetwork(spec.depth, spec.width, spec.d_ff, spec.dropout)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return self.flow_time_mapping(self.flow_time_in_proj(self.flow_time_emb(t[:, None].float())))


# ----------------------------------------------------------------------------------------------
# Axial RoPE
# ----------------------------------------------------------------------------------------------


def _axis_freqs(min_freq: float, max_freq: float, n_heads: int, d_axis: int) -> torch.Tensor:
    freqs = torch.linspace(math.log(min_freq), math.log(max_freq), n_heads * d_axis + 1)[:-1].exp()
    return rearrange(freqs, "(d nh) -> nh d", nh=n_heads).contiguous()


class AxialRoPE(nn.Module):
    """Axial rotary embedding over ``(y, x)`` or ``(t, y, x)`` positions.

    Spatial axes use relative frequencies in ``[pi, 10 pi]`` for positions in ``[-1, 1]``. The time
    axis uses absolute frequencies in ``[1, 1/100]`` for integer frame indices.
    """

    def __init__(self, d_head: int, n_heads: int, temporal: bool):
        super().__init__()
        self.axes = ("t", "h", "w") if temporal else ("h", "w")
        # Spatial-only: rotate half of the head dims; spatio-temporal: rotate 3/4 of them.
        d_axis = d_head // 2 // 4
        for axis in self.axes:
            min_freq, max_freq = (1.0, 1.0 / 100) if axis == "t" else (math.pi, 10.0 * math.pi)
            self.register_buffer(f"freqs_{axis}", _axis_freqs(min_freq, max_freq, n_heads, d_axis))

    def forward(self, pos: torch.Tensor) -> torch.Tensor:
        """``pos: [..., n_axes]`` -> ``theta: [..., n_heads, d_rot]``."""
        thetas = [pos[..., i, None, None] * getattr(self, f"freqs_{a}").to(pos.dtype) for i, a in enumerate(self.axes)]
        return torch.cat(thetas, dim=-1)

    @staticmethod
    def apply_emb(x: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        dtype = reduce(torch.promote_types, (x.dtype, theta.dtype, torch.float32))
        d = theta.shape[-1]
        x1, x2, x3 = x[..., :d], x[..., d : d * 2], x[..., d * 2 :]
        x1, x2, theta = x1.to(dtype), x2.to(dtype), theta.to(dtype)
        cos, sin = torch.cos(theta), torch.sin(theta)
        y1 = x1 * cos - x2 * sin
        y2 = x2 * cos + x1 * sin
        return torch.cat((y1.to(x.dtype), y2.to(x.dtype), x3), dim=-1)


# ----------------------------------------------------------------------------------------------
# Attention / transformer layer
# ----------------------------------------------------------------------------------------------


class AttentionBlock(nn.Module):
    """Pre-norm self-attention with cosine-similarity attention and axial RoPE."""

    def __init__(self, d_model: int, d_head: int = 64, d_cond_norm: int | None = None, temporal_rope: bool = False):
        super().__init__()
        self.d_head = d_head
        self.n_heads = d_model // d_head
        self.norm = make_norm(d_model, d_cond_norm)
        self.qkv_proj = nn.Linear(d_model, d_model * 3, bias=False)
        self.scale = nn.Parameter(torch.full([self.n_heads], 10.0))
        self.out_proj = zero_init(nn.Linear(d_model, d_model, bias=False))
        self.eps = 1e-6
        self.pos_emb = AxialRoPE(d_head, self.n_heads, temporal=temporal_rope)

    def forward(self, x: torch.Tensor, pos: torch.Tensor, cond_norm: torch.Tensor | None = None) -> torch.Tensor:
        skip = x
        x = self.norm(x, cond_norm)
        qkv = self.qkv_proj(rearrange(x, "b ... d -> b (...) d"))
        q, k, v = rearrange(qkv, "b l (qkv nh e) -> qkv b nh l e", qkv=3, e=self.d_head)
        q, k = scale_for_cosine_sim(q, k, self.scale[:, None, None], torch.tensor(self.eps, device=x.device))

        pos = rearrange(pos.to(qkv.dtype), "b ... a -> b (...) a")
        theta = rearrange(self.pos_emb(pos), "b l nh d -> b nh l d")
        q = self.pos_emb.apply_emb(q, theta)
        k = self.pos_emb.apply_emb(k, theta)

        x = F.scaled_dot_product_attention(q, k, v, scale=1.0)
        x = self.out_proj(rearrange(x, "b nh l e -> b l (nh e)"))
        return x.reshape(skip.shape) + skip  # restore the token-grid axes


class TransformerLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_head: int = 64,
        d_cond_norm: int | None = None,
        ff_expand: int = 3,
        temporal_rope: bool = False,
    ):
        super().__init__()
        self.self_attn = AttentionBlock(d_model, d_head, d_cond_norm, temporal_rope=temporal_rope)
        self.ff = FeedForwardBlock(d_model, d_model * ff_expand, d_cond_norm)

    def forward(self, x: torch.Tensor, pos: torch.Tensor, cond_norm: torch.Tensor | None = None) -> torch.Tensor:
        x = self.self_attn(x, pos=pos, cond_norm=cond_norm)
        return self.ff(x, cond_norm=cond_norm)


# ----------------------------------------------------------------------------------------------
# Patching
# ----------------------------------------------------------------------------------------------


class TokenMerge(nn.Module):
    """Patchify the trailing ``(t, h, w)`` or ``(h, w)`` axes of a channel-last tensor."""

    def __init__(self, in_features: int, out_features: int, patch_size: tuple[int, ...]):
        super().__init__()
        self.patch_size = tuple(patch_size)
        self.proj = nn.Linear(in_features * math.prod(self.patch_size), out_features, bias=False)

    def forward(self, x: torch.Tensor, pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if len(self.patch_size) == 3:
            nt, nh, nw = self.patch_size
            x = rearrange(x, "... (t nt) (h nh) (w nw) e -> ... t h w (nt nh nw e)", nt=nt, nh=nh, nw=nw)
            pos = einops_reduce(pos, "... (t nt) (h nh) (w nw) a -> ... t h w a", "mean", nt=nt, nh=nh, nw=nw)
        else:
            nh, nw = self.patch_size
            x = rearrange(x, "... (h nh) (w nw) e -> ... h w (nh nw e)", nh=nh, nw=nw)
            pos = einops_reduce(pos, "... (h nh) (w nw) a -> ... h w a", "mean", nh=nh, nw=nw)
        return self.proj(x), pos


class SimpleProj(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.proj = nn.Linear(in_features, out_features, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class TokenSplitLast2D(nn.Module):
    """Final norm + linear unpatchify back to the latent grid (zero-initialized)."""

    def __init__(self, in_features: int, out_features: int, patch_size: tuple[int, int]):
        super().__init__()
        self.h, self.w = patch_size
        self.norm = RMSNorm(in_features)
        self.proj = zero_init(nn.Linear(in_features, out_features * self.h * self.w, bias=False))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(self.norm(x))
        return rearrange(x, "... h w (nh nw e) -> ... (h nh) (w nw) e", nh=self.h, nw=self.w)


class Transformer(nn.Module):
    """Patch embedding -> ``depth`` transformer layers -> output projection.

    Attribute names (``mid_merge``, ``mid_level``, ``mid_split``) match the internal checkpoints.
    """

    def __init__(self, merge: nn.Module, split: nn.Module, width: int, depth: int, **layer_kwargs):
        super().__init__()
        self.mid_merge = merge
        self.mid_level = nn.ModuleList([TransformerLayer(width, **layer_kwargs) for _ in range(depth)])
        self.mid_split = split

    def forward(self, x: torch.Tensor, pos: torch.Tensor, cond_norm: torch.Tensor | None = None) -> torch.Tensor:
        x, pos = self.mid_merge(x, pos)
        for layer in self.mid_level:
            x = layer(x, pos=pos, cond_norm=cond_norm)
        return self.mid_split(x)
