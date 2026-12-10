"""
This module only adds:
  1. a single entry point returning (residual, mask) instead of (mask, d0),
  2. the fixed clamp -> [-1,1] rescaling used for feeding the residual into
     the depth branch.
"""

from __future__ import annotations

import os
import sys
from typing import Dict, Tuple

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from check_cylinder_residual import body_mask, detrend_per_row


DEFAULT_CLAMP_MM = 8.0
DEFAULT_BAND_MM = 30.0
DEFAULT_ERODE_PX = 3
DEFAULT_DEG = 2


DEFAULT_CROP_PAD_FRAC = 0.075


def pad_bbox(
    bbox: Tuple[int, int, int, int],
    pad_frac: float = DEFAULT_CROP_PAD_FRAC,
    frame_w: int = 640,
    frame_h: int = 576,
) -> Tuple[int, int, int, int]:
    x0, y0, x1, y1 = bbox
    w, h = x1 - x0, y1 - y0
    px, py = int(round(pad_frac * w)), int(round(pad_frac * h))
    return (
        max(x0 - px, 0),
        max(y0 - py, 0),
        min(x1 + px, frame_w),
        min(y1 + py, frame_h),
    )


def compute_residual(
    depth_mm: np.ndarray,             # (H,W) native resolution, mm
    valid: np.ndarray,                # (H,W) bool, native resolution
    bbox: Tuple[int, int, int, int],  # native-coord analysis bbox (x0,y0,x1,y1)
    band_mm: float = DEFAULT_BAND_MM,
    erode_px: int = DEFAULT_ERODE_PX,
    deg: int = DEFAULT_DEG,
    clamp_mm: float = DEFAULT_CLAMP_MM,
) -> Tuple[np.ndarray, np.ndarray]:
    depth_f = depth_mm.astype(np.float32)
    mask, _d0 = body_mask(depth_f, valid, bbox, band_mm, erode_px)
    if mask is None:
        empty = np.zeros(depth_f.shape, np.float32)
        return empty, np.zeros(depth_f.shape, bool)

    residual = detrend_per_row(depth_f, mask, deg=deg)  # (H,W) float32, 0 outside mask
    residual = np.clip(residual, -clamp_mm, clamp_mm) / clamp_mm  # [-1,1]
    return residual.astype(np.float32), mask


def extract_features(
    extractor: torch.nn.Module,  # models.feature_extractor.MultiModalExtractor
    batch: Dict[str, torch.Tensor],
    device: torch.device,
    depth_repr: str,
) -> Tuple[torch.Tensor, torch.Tensor]:

    rgb = batch["rgb"].to(device)
    if depth_repr == "raw":
        depth = batch["depth"].to(device)
        return extractor(rgb, depth)
    if depth_repr == "residual":
        residual = batch["residual"].to(device)
        dmask = batch["dmask"].to(device)
        return extractor(rgb, residual, valid=dmask)
    raise ValueError(f"depth_repr must be 'raw' or 'residual', got {depth_repr!r}")
