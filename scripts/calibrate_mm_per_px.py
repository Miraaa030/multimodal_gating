"""
direct mm/px calibration (no camera intrinsics)
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import os
import subprocess
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from check_cylinder_residual import body_mask, load_u16
from geo_probe import solid_silhouette


def per_row_widths(folder: str, bbox: tuple, max_frames: int = 140):
    x0, y0, x1, y1 = bbox
    paths = sorted(glob.glob(os.path.join(folder, "rgb", "*.png")))[:max_frames]
    wsum = vsum = None
    n = 0
    for p in paths:
        name = os.path.basename(p)
        depth = load_u16(os.path.join(folder, "depth", name)).astype(np.float32)
        valid = cv2.imread(os.path.join(folder, "valid", name), cv2.IMREAD_GRAYSCALE) > 127
        m, _d0 = body_mask(depth, valid, bbox, 30.0, 3)
        if m is None:
            continue
        m_c = m[y0:y1, x0:x1]
        valid_c = valid[y0:y1, x0:x1]
        rv = solid_silhouette(m_c) & valid_c
        if wsum is None:
            wsum = np.zeros(m_c.shape[0])
        wsum += rv.sum(axis=1)
        n += 1
    if n == 0:
        raise RuntimeError(f"no usable frames in {folder} with bbox {bbox}")
    return wsum / n, n


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--bbox", type=int, nargs=4, required=True, metavar=("X0", "Y0", "X1", "Y1"))
    ap.add_argument("--max_frames", type=int, default=140)
    ap.add_argument("--plateau_rows", type=int, nargs=2, default=None,
                     metavar=("ROW_LO", "ROW_HI"),
                     help="crop-relative row range (inclusive) identified by eye "
                          "from the full table as the stable equator plateau")
    ap.add_argument("--diameter_mm", type=float, default=None,
                     help="independently-measured physical diameter of the object")
    args = ap.parse_args()

    bbox = tuple(args.bbox)
    widths, n = per_row_widths(args.folder, bbox, args.max_frames)
    y0 = bbox[1]

    print(f"[cfg] folder={args.folder}  bbox={bbox}  n_frames={n}")
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        ).decode().strip()
    except Exception:
        commit = "N/A"
    print(f"[provenance] git HEAD={commit}  argv={sys.argv}")
    # dataset/<category>/<split>/<label>/{rgb,...} -> dataset/<category>/metadata.csv
    meta_path = os.path.join(args.folder, "..", "..", "metadata.csv")
    meta_path = os.path.normpath(meta_path)
    if os.path.exists(meta_path):
        print(f"[provenance] {meta_path} sha256={_sha256(meta_path)}")
    else:
        print(f"[provenance] no metadata.csv found at {meta_path}")

    print(f"\n{'crop_row':>9}{'depth_y':>9}{'width_px':>10}")
    for i, w in enumerate(widths):
        if w > 0:
            print(f"{i:>9}{i + y0:>9}{w:>10.2f}")

    if args.plateau_rows is not None:
        lo, hi = args.plateau_rows
        band = widths[lo:hi + 1]
        band = band[band > 0]
        if band.size == 0:
            print(f"\n[error] no nonzero widths in rows [{lo},{hi}]")
            return
        med = float(np.median(band))
        std = float(band.std())
        print(f"\nplateau rows [{lo},{hi}] (crop-relative): "
              f"median_width_px={med:.2f}  std_px={std:.2f}  n_rows={band.size}")
        if args.diameter_mm is not None:
            mm_per_px = args.diameter_mm / med
            print(f"diameter_mm={args.diameter_mm}  ->  mm_per_px={mm_per_px:.4f}")


if __name__ == "__main__":
    main()
