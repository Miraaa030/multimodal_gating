"""
MultiModalExtractor: frozen dual-branch ResNet18 feature extractor.

Each branch yields a 384-channel feature map at 1/8 input resolution
by concatenating layer2 (128-ch) and layer3 (256-ch, upsampled to layer2 size).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from torchvision.models import ResNet18_Weights


# ImageNet statistics reused as a heuristic for depth (single-channel replicated to 3-ch).
_IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406])  # (3,)
_IMAGENET_STD  = torch.tensor([0.229, 0.224, 0.225])  # (3,)


def _freeze(module: nn.Module) -> nn.Module:
    for p in module.parameters():
        p.requires_grad = False
    module.eval()
    return module


class _ResNet18Backbone(nn.Module):

    def __init__(self) -> None:
        super().__init__()
        base = models.resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        # stem: conv1 → bn1 → relu → maxpool
        self.stem = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool)
        self.layer1 = base.layer1   # 1/4  64-ch
        self.layer2 = base.layer2   # 1/8  128-ch
        self.layer3 = base.layer3   # 1/16 256-ch
        _freeze(self)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (B, 3, H, W)
        x = self.stem(x)            # (B, 64,  H/4,  W/4)
        x = self.layer1(x)          # (B, 64,  H/4,  W/4)
        f2 = self.layer2(x)         # (B, 128, H/8,  W/8)
        f3 = self.layer3(f2)        # (B, 256, H/16, W/16)
        return f2, f3

    def train(self, mode: bool = True) -> "_ResNet18Backbone":
        # Always stay in eval to keep BN statistics frozen.
        return super().train(False)


class MultiModalExtractor(nn.Module):

    def __init__(self) -> None:
        super().__init__()
        self.rgb_backbone   = _ResNet18Backbone()
        self.depth_backbone = _ResNet18Backbone()

        # Register normalisation constants as buffers so they move with .to(device).
        self.register_buffer("_mean", _IMAGENET_MEAN.view(1, 3, 1, 1))
        self.register_buffer("_std",  _IMAGENET_STD.view(1, 3, 1, 1))

    def _normalise(self, x: torch.Tensor) -> torch.Tensor:
        """Apply ImageNet mean/std normalisation. x: (B, 3, H, W) in [0,1]."""
        return (x - self._mean) / self._std                    # (B, 3, H, W)

    def _extract(
        self,
        backbone: _ResNet18Backbone,
        x: torch.Tensor,            # (B, 3, H, W)  already normalised
    ) -> torch.Tensor:
        """Run backbone, upsample layer3 to layer2 size, concat → (B, 384, H/8, W/8)."""
        with torch.no_grad():
            f2, f3 = backbone(x)   # (B,128,H/8,W/8), (B,256,H/16,W/16)
        # Upsample layer3 to layer2 spatial dims before concat.
        f3_up = F.interpolate(
            f3, size=f2.shape[2:], mode="bilinear", align_corners=False
        )                           # (B, 256, H/8, W/8)
        return torch.cat([f2, f3_up], dim=1)                   # (B, 384, H/8, W/8)

    def forward(
        self,
        rgb: torch.Tensor,             # (B, 3, H, W)  float32 [0,1]
        depth: torch.Tensor,           # (B, 1, H, W)  float32 -- see `valid`
        valid: torch.Tensor | None = None,  # (B, 1, H, W) float32 {0,1}, optional
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # --- RGB branch ---
        rgb_norm = self._normalise(rgb)                        # (B, 3, H, W)
        f_rgb = self._extract(self.rgb_backbone, rgb_norm)     # (B, 384, H/8, W/8)

        # --- Depth branch ---
        if valid is None:
            # Replicate single channel to 3 channels; ImageNet stats as a
            # heuristic (no depth-specific normalisation exists for raw depth).
            depth_3ch = depth.expand(-1, 3, -1, -1)               # (B, 3, H, W)  no copy
            # Clamp to [0,1] range before ImageNet normalisation (depth in metres varies widely).
            depth_3ch = depth_3ch.clamp(0.0, 1.0)
            depth_in = self._normalise(depth_3ch)                  # (B, 3, H, W)
        else:
            depth_in = torch.cat([depth, depth, valid], dim=1)    # (B, 3, H, W)
        f_depth = self._extract(self.depth_backbone, depth_in)     # (B, 384, H/8, W/8)

        return f_rgb, f_depth
