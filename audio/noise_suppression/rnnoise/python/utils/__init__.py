# Copyright (c) 2020 - 2026 Renesas Electronics Corporation and/or its affiliates
#
# SPDX-License-Identifier: BSD-3-Clause
"""Project-level helpers for the Arm ML-zoo RNNoise INT8 port.

Currently re-exports the (vendored) DSP front-end so callers can write::

    from utils import RNNoisePreProcess
"""
from .rnnoise_preprocessing import RNNoisePreProcess

__all__ = ["RNNoisePreProcess"]
