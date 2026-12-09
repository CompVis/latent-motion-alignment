# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright 2026 Nick Stracke et al., CompVis @ LMU Munich
from typing import Literal

dependencies = ["einops", "huggingface_hub", "jaxtyping", "safetensors", "torch"]

# TODO: upload weights and fill in file names.
_HF_REPO_ID = "CompVis/latent-motion-alignment"
_MODEL_FILES = {
    ("encoder", "ltx2"): "motion_encoder_ltx2.safetensors",
    ("encoder", "cogvideox"): "motion_encoder_cogvideox.safetensors",
    ("tokenizer", "ltx2"): "motion_tokenizer_ltx2.safetensors",
    ("tokenizer", "cogvideox"): "motion_tokenizer_cogvideox.safetensors",
}


def _load_state_dict(kind: str, backbone: str) -> dict:
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from torch.hub import get_dir

    return load_file(hf_hub_download(_HF_REPO_ID, _MODEL_FILES[(kind, backbone)], cache_dir=get_dir()))


def lma_motion_encoder(backbone: Literal["ltx2", "cogvideox"] = "ltx2", pretrained: bool = True):
    """Frozen motion encoder for the motion alignment loss (see the README for its input)."""
    from lma.model import build_motion_encoder

    model = build_motion_encoder(backbone)
    if pretrained:
        model.load_state_dict(_load_state_dict("encoder", backbone))
    return model.eval().requires_grad_(False)


def lma_motion_tokenizer(backbone: Literal["ltx2", "cogvideox"] = "ltx2", pretrained: bool = True, **kwargs):
    """Motion encoder + transition decoder, e.g. for reconstructing clips from motion tokens."""
    from lma.model import BACKBONES, build_motion_tokenizer

    model = build_motion_tokenizer(backbone, x0_cond=BACKBONES[backbone]["encoder_x0_cond"], **kwargs)
    if pretrained:
        model.load_state_dict(_load_state_dict("tokenizer", backbone))
    return model.eval()
