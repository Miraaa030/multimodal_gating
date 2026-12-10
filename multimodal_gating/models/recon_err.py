"""
shared per-pixel reconstruction-error formula.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

RECON_LOSS_MODES = ("mse", "cosine")


def recon_err(f_hat: torch.Tensor, f: torch.Tensor, mode: str = "mse") -> torch.Tensor:

    if mode == "mse":
        return (f_hat - f).pow(2).mean(dim=1, keepdim=True)
    if mode == "cosine":
        cos = F.cosine_similarity(f_hat, f, dim=1, eps=1e-8).unsqueeze(1)  # (B,1,h,w)
        return 1.0 - cos
    raise ValueError(f"recon_loss mode must be one of {RECON_LOSS_MODES}, got {mode!r}")
