"""
MVTec-3D-like loader for reflective food-packaging 2D-3D AD.

  dataset/<category>/<split>/<label>/{rgb,depth,ir,valid}/<idx>.png
  dataset/<category>/test/<defect>/ground_truth/<idx>.png   # test anomaly masks only

"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from models.depth_repr import compute_residual

# Fixed, data-independent IR normalisation denominator: log1p(65535) ~ 11.09.
_IR_LOG_DENOM = float(np.log1p(65535.0))


class PackagingDataset(Dataset):

    def __init__(
        self,
        root: str,
        category: str,
        split: str,                 # "train" or "test"
        img_size: int = 256,
        dummy: bool = False,
        num_dummy: int = 100,
        crop: Optional[Tuple[int, int, int, int]] = None,   # (x0,y0,x1,y1) native coords
        detrend_bbox: Optional[Tuple[int, int, int, int]] = None,  # (x0,y0,x1,y1) native coords
        detrend_clamp_mm: float = 8.0,
    ) -> None:
        super().__init__()
        self.root = Path(root)
        self.category = category
        self.split = split
        self.img_size = img_size
        self.dummy = dummy

        # --- fixed crop box (applied before resize); validate once ---
        if crop is not None:
            x0, y0, x1, y1 = crop
            assert x1 > x0 and y1 > y0, f"crop must satisfy x1>x0, y1>y0; got {crop}"
            self.crop: Optional[Tuple[int, int, int, int]] = (int(x0), int(y0), int(x1), int(y1))
        else:
            self.crop = None

        # --- geometry-detrended depth residual (ablation E, models/depth_repr.py) ---
        # Native-coord analysis bbox for body_mask/detrend_per_row; independent
        # of `crop` above (that's a broad frame-level crop, this is the tight
        # per-object analysis box). Both are applied to the residual in the
        # same order as every other modality: native -> crop -> resize.
        if detrend_bbox is not None:
            x0, y0, x1, y1 = detrend_bbox
            assert x1 > x0 and y1 > y0, f"detrend_bbox must satisfy x1>x0, y1>y0; got {detrend_bbox}"
            self.detrend_bbox: Optional[Tuple[int, int, int, int]] = (int(x0), int(y0), int(x1), int(y1))
        else:
            self.detrend_bbox = None
        self.detrend_clamp_mm = detrend_clamp_mm

        if dummy:
            self._samples: List[Dict] = self._build_dummy_samples(num_dummy)
        else:
            self._samples = self._scan_disk()

    # ------------------------------------------------------------------
    # Disk scan
    # ------------------------------------------------------------------

    def _scan_disk(self) -> List[Dict]:
        base = self.root / self.category / self.split
        samples: List[Dict] = []

        for label_dir in sorted(base.iterdir()):
            if not label_dir.is_dir():
                continue
            label_name = label_dir.name
            # "good" -> 0, any defect label -> 1
            label_int = 0 if label_name == "good" else 1

            rgb_dir = label_dir / "rgb"
            if not rgb_dir.is_dir():
                continue

            for rgb_path in sorted(rgb_dir.iterdir()):
                if rgb_path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
                    continue
                idx = rgb_path.stem
                gt_path: Optional[Path] = None
                if self.split == "test" and label_int == 1:
                    candidate = label_dir / "ground_truth" / f"{idx}.png"
                    if candidate.exists():
                        gt_path = candidate

                samples.append(
                    {
                        "rgb": rgb_path,
                        "depth": label_dir / "depth" / f"{idx}.png",
                        "ir": label_dir / "ir" / f"{idx}.png",
                        "valid": label_dir / "valid" / f"{idx}.png",
                        "mask": gt_path,
                        "label": label_int,
                    }
                )
        return samples

    # ------------------------------------------------------------------
    # Dummy mode
    # ------------------------------------------------------------------

    def _build_dummy_samples(self, n: int) -> List[Dict]:
        samples = []
        for _ in range(n):
            label = 0 if random.random() < 0.8 else 1
            samples.append({"dummy": True, "label": label})
        return samples

    def _dummy_item(self, label: int) -> Dict:
        H = W = self.img_size
        rgb = torch.rand(3, H, W, dtype=torch.float32)
        depth = torch.rand(1, H, W, dtype=torch.float32)
        ir = torch.rand(1, H, W, dtype=torch.float32)
        # binary valid mask -- roughly 80 % valid
        valid = (torch.rand(1, H, W) > 0.2).float()
        mask = torch.zeros(1, H, W, dtype=torch.float32)
        # residual/dmask: only meaningful when detrend_bbox is set (real data);
        # zero-filled placeholders here so the batch dict schema is stable.
        residual = torch.zeros(1, H, W, dtype=torch.float32)
        dmask = torch.zeros(1, H, W, dtype=torch.float32)
        return {
            "rgb": rgb,
            "depth": depth,
            "ir": ir,
            "valid": valid,
            "residual": residual,
            "dmask": dmask,
            "label": label,
            "mask": mask,
            "path": "<dummy>",
        }

    # ------------------------------------------------------------------
    # Image I/O helpers
    # ------------------------------------------------------------------

    def _read_rgb(self, path: Path) -> np.ndarray:
        """Return (H, W, 3) uint8 RGB."""
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Cannot read RGB: {path}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def _read_uint16(self, path: Path) -> np.ndarray:
        """Return (H, W) uint16 -- for depth and IR, must stay 16-bit."""
        img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise FileNotFoundError(f"Cannot read 16-bit image: {path}")
        if img.dtype != np.uint16:
            img = img.astype(np.uint16)
        return img

    def _read_gray(self, path: Path) -> np.ndarray:
        """Return (H, W) uint8 -- for valid mask."""
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Cannot read grayscale: {path}")
        return img

    def _apply_crop(self, img: np.ndarray) -> np.ndarray:
        """Fixed rectangular crop before resize. Works for (H,W) and (H,W,C)."""
        if self.crop is None:
            return img
        x0, y0, x1, y1 = self.crop
        return img[y0:y1, x0:x1]

    def _resize(
        self, img: np.ndarray, interp: int, dtype: type = np.float32
    ) -> np.ndarray:
        resized = cv2.resize(
            img.astype(np.float32), (self.img_size, self.img_size),
            interpolation=interp
        )
        return resized.astype(dtype)

    # ------------------------------------------------------------------
    # Dataset protocol
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, idx: int) -> Dict:
        meta = self._samples[idx]

        if self.dummy:
            return self._dummy_item(meta["label"])

        label: int = meta["label"]
        path_str: str = str(meta["rgb"])

        # --- RGB: uint8 BGR->RGB, crop, bilinear resize, /255 ---
        rgb_np = self._read_rgb(meta["rgb"])                             # (H,W,3) uint8
        rgb_np = self._apply_crop(rgb_np)                               # fixed crop
        rgb_np = self._resize(rgb_np, cv2.INTER_LINEAR)                  # (img_size,img_size,3)
        rgb_t = torch.from_numpy(rgb_np / 255.0).permute(2, 0, 1).float()  # (3,H,W)

        # --- Depth: uint16 mm, crop, INTER_NEAREST, /1000 -> metres ---
        depth_np_native = self._read_uint16(meta["depth"])              # (H,W) uint16, native res
        depth_np = self._apply_crop(depth_np_native)                   # fixed crop
        depth_f = self._resize(depth_np, cv2.INTER_NEAREST)            # (img_size,img_size) float32
        depth_t = torch.from_numpy(depth_f / 1000.0).unsqueeze(0).float()  # (1,H,W)

        # --- Residual: geometry-detrended depth (ablation E, models/depth_repr.py) ---
        # Runs body_mask/detrend_per_row on the NATIVE, pre-crop depth+valid --
        # the analysis bbox and per-row fit are only meaningful in native
        # sensor pixels (see models/depth_repr.py). Then the SAME crop+resize
        # pipeline as every other modality is applied to the result.
        if self.detrend_bbox is not None:
            valid_np_native = self._read_gray(meta["valid"]) > 127        # (H,W) bool, native res
            residual_native, dmask_native = compute_residual(
                depth_np_native, valid_np_native, self.detrend_bbox,
                clamp_mm=self.detrend_clamp_mm,
            )                                                             # (H,W) float32, (H,W) bool
            residual_native = self._apply_crop(residual_native)
            dmask_native = self._apply_crop(dmask_native.astype(np.uint8))
            residual_f = self._resize(residual_native, cv2.INTER_NEAREST)  # preserve sharp mask edges
            dmask_f = self._resize(dmask_native.astype(np.float32), cv2.INTER_NEAREST)
            residual_t = torch.from_numpy(residual_f).unsqueeze(0).float()      # (1,H,W) [-1,1]
            dmask_t = torch.from_numpy((dmask_f > 0.5).astype(np.float32)).unsqueeze(0).float()  # (1,H,W) {0,1}
        else:
            residual_t = torch.zeros(1, self.img_size, self.img_size, dtype=torch.float32)
            dmask_t = torch.zeros(1, self.img_size, self.img_size, dtype=torch.float32)

        # --- IR: uint16, crop, bilinear resize, log1p-normalised -> [0,1] ---
        # LOAD-BEARING: linear /65535
        # maps real IR (p50=5922 raw) to ~0.090, collapsing R on valid pixels (18.0%
        # wrongly killed) -> w3d=R*g->0 -> depth loss~=0 -> silent RGB-only collapse.
        # log1p keeps mean_R=0.994 with 0.0% wrongly killed. Do not simplify to /65535.
        ir_np = self._read_uint16(meta["ir"])                           # (H,W) uint16
        ir_np = self._apply_crop(ir_np)                                # fixed crop
        ir_f = self._resize(ir_np, cv2.INTER_LINEAR)                   # (img_size,img_size)
        ir_norm = np.log1p(ir_f) / _IR_LOG_DENOM                       # [0,1]
        ir_t = torch.from_numpy(ir_norm.astype(np.float32)).unsqueeze(0)   # (1,H,W)

        # --- Valid: grayscale 0/255, crop, INTER_NEAREST -> binary {0,1} ---
        valid_np = self._read_gray(meta["valid"])                       # (H,W) uint8
        valid_np = self._apply_crop(valid_np)                         # fixed crop
        valid_f = self._resize(valid_np, cv2.INTER_NEAREST)           # (img_size,img_size)
        valid_t = torch.from_numpy((valid_f > 127).astype(np.float32)).unsqueeze(0)  # (1,H,W)

        # --- Mask: pixel-level GT (test anomaly only), else zeros ---
        if meta["mask"] is not None:
            mask_np = self._read_gray(meta["mask"])                     # (H,W) uint8
            mask_np = self._apply_crop(mask_np)                       # fixed crop (same box!)
            mask_f = self._resize(mask_np, cv2.INTER_NEAREST)
            mask_t = torch.from_numpy((mask_f > 127).astype(np.float32)).unsqueeze(0)
        else:
            mask_t = torch.zeros(1, self.img_size, self.img_size, dtype=torch.float32)

        return {
            "rgb": rgb_t,       # (3,H,W) float32 [0,1]
            "depth": depth_t,   # (1,H,W) float32 metres
            "ir": ir_t,         # (1,H,W) float32 [0,1]  (log1p-normalised)
            "valid": valid_t,   # (1,H,W) float32 {0,1}
            "residual": residual_t,  # (1,H,W) float32 [-1,1], 0 if detrend_bbox unset
            "dmask": dmask_t,         # (1,H,W) float32 {0,1}, 0 if detrend_bbox unset
            "label": label,     # int  0=normal 1=anomaly
            "mask": mask_t,     # (1,H,W) float32 {0,1}
            "path": path_str,
        }
