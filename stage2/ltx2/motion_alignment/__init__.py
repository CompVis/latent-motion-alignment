# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright 2026 Nick Stracke et al., CompVis @ LMU Munich
"""Motion alignment training strategy for the LTX-2 trainer (registers ``motion_alignment``)."""

from .strategy import MotionAlignmentStrategy, MotionAlignmentStrategyConfig

__all__ = ["MotionAlignmentStrategy", "MotionAlignmentStrategyConfig"]
