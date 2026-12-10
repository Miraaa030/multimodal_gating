"""
physics-driven sensor confidence map for Azure Kinect ToF.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _smoothstep(edge0: float, edge1: float, x: torch.Tensor) -> torch.Tensor:
    """GLSL smoothstep: smooth Hermite interpolation in [edge0, edge1]."""
    t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0)  # (B,1,H,W)
    return t * t * (3.0 - 2.0 * t)                        # (B,1,H,W)


class ReliabilityPrior(nn.Module):

    def __init__(
        self,
        sat_high:   float = 0.90,   # calibrated (log-IR space)
        sat_margin: float = 0.10,   # ramp: [0.80, 0.90] -> confidence 1->0
        low_thresh: float = 0.30,   # calibrated (log-IR space); table ~0.783 stays reliable
        low_margin: float = 0.10,   # ramp: [0.30, 0.40] -> confidence 0->1
        mode:       str = "full",   # {"full", "valid", "ones"}
    ) -> None:
        super().__init__()
        if mode not in ("full", "valid", "ones"):
            raise ValueError(f"mode must be one of 'full'/'valid'/'ones', got {mode!r}")
        self.sat_high   = sat_high
        self.sat_margin = sat_margin
        self.low_thresh = low_thresh
        self.low_margin = low_margin
        self.mode       = mode

    def forward(
        self,
        valid: torch.Tensor,  # (B, 1, H, W) float32 {0, 1}
        ir:    torch.Tensor,  # (B, 1, H, W) float32 [0, 1]  (log1p-normalised)
    ) -> torch.Tensor:
        if self.mode == "ones":
            return torch.ones_like(valid)
        if self.mode == "valid":
            return valid

        # --- High-end factor: near-saturation ramp 1->0 ---
        high_factor = 1.0 - _smoothstep(
            self.sat_high - self.sat_margin, self.sat_high, ir
        )                                           # (B,1,H,W)

        # --- Low-end factor: weak-return ramp 0->1 ---
        low_factor = _smoothstep(
            self.low_thresh, self.low_thresh + self.low_margin, ir
        )                                           # (B,1,H,W)

        # --- Combine: invalid pixels get R=0 unconditionally ---
        R = valid * high_factor * low_factor        # (B,1,H,W)
        return R

    @staticmethod
    def to_feature_res(
        R: torch.Tensor,        # (B, 1, H, W)
        size: tuple[int, int],  # (h_feat, w_feat)
    ) -> torch.Tensor:
        return F.interpolate(R, size=size, mode="area")  # (B, 1, h_feat, w_feat)
