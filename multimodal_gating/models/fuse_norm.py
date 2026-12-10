"""
shared per-modality anomaly-map fusion normalisation.
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import torch

from models.recon_err import recon_err

REQUIRED_KEYS = ("rgb_mean", "rgb_std", "d_mean", "d_std")


def compute_amaps(
    f_rgb: torch.Tensor,       # (B, in_ch, h, w)
    f_depth: torch.Tensor,     # (B, in_ch, h, w)
    f_rgb_hat: torch.Tensor,   # (B, in_ch, h, w)
    f_depth_hat: torch.Tensor,  # (B, in_ch, h, w)
    R: torch.Tensor,           # (B, 1, h, w)
    recon_loss: str = "mse",   # {"mse", "cosine"} -- see models/recon_err.py
) -> Tuple[torch.Tensor, torch.Tensor]:
    amap_rgb = recon_err(f_rgb_hat, f_rgb, recon_loss)      # (B,1,h,w)
    amap_d = R * recon_err(f_depth_hat, f_depth, recon_loss)  # (B,1,h,w)
    return amap_rgb, amap_d


class FuseNormAccumulator:

    def __init__(self) -> None:
        self.n_rgb = 0
        self.sum_rgb = 0.0
        self.sumsq_rgb = 0.0
        self.n_d = 0
        self.sum_d = 0.0
        self.sumsq_d = 0.0

    def update(self, amap_rgb: torch.Tensor, amap_d: torch.Tensor) -> None:
        r = amap_rgb.detach()
        d = amap_d.detach()
        self.n_rgb += r.numel()
        self.sum_rgb += r.sum().item()
        self.sumsq_rgb += r.pow(2).sum().item()
        self.n_d += d.numel()
        self.sum_d += d.sum().item()
        self.sumsq_d += d.pow(2).sum().item()

    def finalize(self, eps: float = 1e-6) -> Dict[str, float]:
        assert self.n_rgb > 0 and self.n_d > 0, "FuseNormAccumulator: no samples accumulated"
        rgb_mean = self.sum_rgb / self.n_rgb
        rgb_var = max(self.sumsq_rgb / self.n_rgb - rgb_mean ** 2, 0.0)
        d_mean = self.sum_d / self.n_d
        d_var = max(self.sumsq_d / self.n_d - d_mean ** 2, 0.0)
        return {
            "rgb_mean": rgb_mean,
            "rgb_std": max(math.sqrt(rgb_var), eps),
            "d_mean": d_mean,
            "d_std": max(math.sqrt(d_var), eps),
        }


def validate_fuse_norm(fuse_norm) -> Dict[str, float]:

    if fuse_norm is None:
        raise RuntimeError(
            "checkpoint has no 'fuse_norm' entry. This checkpoint predates the "
            "fusion-normalisation fix and cannot be evaluated with "
            "eval.py's normalised fusion -- retrain, or use a checkpoint that "
            "has 'fuse_norm'. Refusing to silently fall back to raw "
            "amap_rgb + lam * amap_d."
        )
    missing = [k for k in REQUIRED_KEYS if k not in fuse_norm]
    if missing:
        raise RuntimeError(f"checkpoint 'fuse_norm' is missing keys: {missing}")
    for k in REQUIRED_KEYS:
        v = fuse_norm[k]
        if not isinstance(v, (int, float)) or not math.isfinite(v):
            raise RuntimeError(f"checkpoint 'fuse_norm[{k}]' = {v!r} is not a finite number")
    if fuse_norm["rgb_std"] <= 0 or fuse_norm["d_std"] <= 0:
        raise RuntimeError(f"checkpoint 'fuse_norm' has non-positive std: {fuse_norm}")
    return {k: float(fuse_norm[k]) for k in REQUIRED_KEYS}


def fuse(
    amap_rgb: torch.Tensor,
    amap_d: torch.Tensor,
    fuse_norm: Dict[str, float],
    lam: float,
) -> torch.Tensor:
    amap_rgb_n = (amap_rgb - fuse_norm["rgb_mean"]) / fuse_norm["rgb_std"]
    amap_d_n = (amap_d - fuse_norm["d_mean"]) / fuse_norm["d_std"]
    return amap_rgb_n + lam * amap_d_n
