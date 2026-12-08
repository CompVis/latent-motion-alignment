# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright 2026 Nick Stracke et al., CompVis @ LMU Munich
"""WebDataset loader for pre-encoded latent videos.

Each sample in a ``.tar`` shard holds one ``.pt`` file with a dict::

    {
        "latents": Tensor[C, T, H, W],      # VAE latents of the clip, in the backbone's latent space
        "x0_pred": Tensor[C, T, H, W],      # optional (Stage I-B): one-step clean prediction of the backbone
        "x0_timestep": scalar Tensor,       # optional (Stage I-B): its noise level (0 = clean)
    }

Batches are dicts with ``x`` (and ``x0``, ``x0_t`` if present) in channel-last ``[B, T, H, W, C]``
layout, ready to be passed as ``model(**batch)``.
"""

import glob
import io
import random
from collections.abc import Iterator

import torch
import webdataset as wds
from einops import rearrange
from torch.utils.data import default_collate


def expand_shards(patterns: str | list[str]) -> list[str]:
    patterns = [patterns] if isinstance(patterns, str) else patterns
    shards = sorted({path for pattern in patterns for path in glob.glob(pattern)})
    if not shards:
        raise FileNotFoundError(f"No shards found for {patterns}")
    return shards


class LatentClipDataset:
    def __init__(
        self,
        shards: str | list[str],
        clip_length: int = 2,
        latent_key: str = "pt",
        with_x0: bool = False,
        scale: float = 1.0,
        shuffle: int = 100,
    ):
        """
        Args:
            shards: glob pattern(s) of ``.tar`` shards.
            clip_length: number of latent frames per training clip (``clip_length - 1`` pairs).
            latent_key: file extension of the per-sample payload inside the shards.
            with_x0: also return ``x0`` / ``x0_t`` (Stage I-B).
            scale: multiplier applied to ``latents`` and ``x0_pred`` (e.g. a VAE scaling factor).
            shuffle: shuffle buffer size in samples.
        """
        self.clip_length = clip_length
        self.latent_key = latent_key
        self.with_x0 = with_x0
        self.scale = scale
        self.pipeline = wds.DataPipeline(
            wds.ResampledShards(expand_shards(shards)),  # infinite, independently resampled per worker/rank
            wds.tarfile_to_samples(handler=wds.warn_and_continue),
            wds.shuffle(shuffle),
            self._decode,
        )

    def _decode(self, samples: Iterator[dict]) -> Iterator[dict]:
        for sample in samples:
            if self.latent_key not in sample:
                continue
            payload = torch.load(io.BytesIO(sample[self.latent_key]), map_location="cpu", weights_only=True)
            latents = payload["latents"]
            num_frames = latents.shape[1]
            if num_frames < self.clip_length:
                continue
            start = random.randint(0, num_frames - self.clip_length)
            window = slice(start, start + self.clip_length)

            out = {"x": rearrange(latents[:, window], "c t h w -> t h w c").float() * self.scale}
            if self.with_x0:
                x0 = payload["x0_pred"]
                out["x0"] = rearrange(x0[:, window], "c t h w -> t h w c").float() * self.scale
                out["x0_t"] = torch.as_tensor(payload["x0_timestep"], dtype=torch.float32).flatten()[0]
            yield out

    def __iter__(self):
        return iter(self.pipeline)


def make_loader(dataset: LatentClipDataset, batch_size: int, num_workers: int = 8) -> wds.WebLoader:
    return wds.WebLoader(
        dataset.pipeline.compose(wds.batched(batch_size, collation_fn=default_collate, partial=False)),
        batch_size=None,
        num_workers=num_workers,
        pin_memory=True,
    )
