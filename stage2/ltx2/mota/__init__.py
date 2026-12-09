# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright 2026 Nick Stracke et al., CompVis @ LMU Munich
"""MoTA training strategy for the LTX-2 trainer (registers ``mota``)."""

from .strategy import MoTAStrategy, MoTAStrategyConfig

__all__ = ["MoTAStrategy", "MoTAStrategyConfig"]
