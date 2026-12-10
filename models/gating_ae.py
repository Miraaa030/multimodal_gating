"""
shared-encoder / per-modality-decoder bottleneck AE with physics-prior reliability gating.
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


class ReliabilityGatedAE(nn.Module):

    def __init__(
        self,
        in_ch:      int = 384,
        fuse_ch:    int = 384,
        bottleneck: int = 48,
    ) -> None:
        super().__init__()

        # --- gate: learns *where* depth is informative, bounded above by R ---
        self.gate_conv = nn.Sequential(
            nn.Conv2d(2 * in_ch, in_ch // 4, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_ch // 4, 1, kernel_size=1, bias=True),
            # no sigmoid here — applied in forward so w3d = R * sigmoid(logits)
        )

        # --- fusion: merge RGB + gated depth into a single representation ---
        self.fuse_conv = nn.Sequential(
            nn.Conv2d(2 * in_ch, fuse_ch, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
        )

        # --- encoder: channel bottleneck — primary capacity limiter ---
        self.encoder = nn.Sequential(
            nn.Conv2d(fuse_ch, bottleneck, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
        )

        # --- per-modality decoders: separate heads prevent identity shortcut ---
        self.dec_rgb   = nn.Conv2d(bottleneck, in_ch, kernel_size=1, bias=True)
        self.dec_depth = nn.Conv2d(bottleneck, in_ch, kernel_size=1, bias=True)

    def forward(
        self,
        f_rgb:   torch.Tensor,  # (B, in_ch, h, w)
        f_depth: torch.Tensor,  # (B, in_ch, h, w)
        R:       torch.Tensor,  # (B, 1,     h, w) reliability prior in [0,1]
    ) -> Dict[str, torch.Tensor]:
        # --- gate: learned confidence, bounded by physical prior ---
        cat_in = torch.cat([f_rgb, f_depth], dim=1)     # (B, 2*in_ch, h, w)
        g = torch.sigmoid(self.gate_conv(cat_in))        # (B, 1, h, w) learned gate
        # Physical prior acts as a hard upper bound: w3d ≤ R element-wise.
        # Even if g=1 the gate is suppressed wherever the sensor is unreliable.
        w3d = R * g                                      # (B, 1, h, w)

        # --- depth modulation: suppress unreliable regions ---
        fd_g = w3d * f_depth                             # (B, in_ch, h, w)

        # --- fusion → shared bottleneck ---
        fused = self.fuse_conv(torch.cat([f_rgb, fd_g], dim=1))  # (B, fuse_ch, h, w)
        z = self.encoder(fused)                                   # (B, bottleneck, h, w)

        # --- per-modality reconstruction ---
        f_rgb_hat   = self.dec_rgb(z)    # (B, in_ch, h, w)
        f_depth_hat = self.dec_depth(z)  # (B, in_ch, h, w)

        return {
            "w3d":        w3d,         # (B,1,h,w)  effective depth gate
            "z":          z,           # (B,bottleneck,h,w)  latent code
            "f_rgb_hat":  f_rgb_hat,   # (B,in_ch,h,w)  RGB reconstruction
            "f_depth_hat": f_depth_hat, # (B,in_ch,h,w)  depth reconstruction
        }
