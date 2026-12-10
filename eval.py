"""
Evaluation script for ReliabilityGatedAE.

Metrics
-------
I-AUROC : image-level ROC AUC              (sklearn)
P-AUROC : pixel-level ROC AUC             (sklearn)
AUPRO   : per-region overlap AUC          (anomalib); graceful fallback if unavailable

"""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets.packaging_dataset import PackagingDataset
from models.depth_repr import extract_features, pad_bbox
from models.feature_extractor import MultiModalExtractor
from models.fuse_norm import compute_amaps, fuse as fuse_amaps, validate_fuse_norm
from models.gating_ae import ReliabilityGatedAE
from models.reliability import ReliabilityPrior

# AUPRO — use anomalib implementation; no hand-rolled fallback
try:
    from anomalib.metrics import AUPRO as AnomalibAUPRO
    _AUPRO_AVAILABLE = True
except Exception:
    _AUPRO_AVAILABLE = False


def compute_aupro(
    gt_masks: np.ndarray,       # (N, H, W) binary float
    amaps:    np.ndarray,       # (N, H, W) float scores
) -> float | str:
    if not _AUPRO_AVAILABLE:
        return "N/A (anomalib not available)"
    metric = AnomalibAUPRO()
    metric.update(
        torch.from_numpy(amaps).unsqueeze(1),    # (N,1,H,W)
        torch.from_numpy(gt_masks).unsqueeze(1), # (N,1,H,W)
    )
    return metric.compute().item()


# Args

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate ReliabilityGatedAE")
    p.add_argument("--root",       default="dataset")
    p.add_argument("--category",   default="chips_bag")
    p.add_argument("--img_size",   type=int,   default=256)
    p.add_argument("--batch_size", type=int,   default=4)
    p.add_argument("--lam",        type=float, default=1.0)
    p.add_argument("--sigma",      type=float, default=4.0,
                   help="Gaussian smoothing sigma on anomaly map")
    p.add_argument("--num_workers",type=int,   default=0)
    p.add_argument("--ckpt",       default="checkpoints/last.pth",
                   help="eval protocol uses last.pth, not best.pth -- "
                        "picking the lowest-train-loss checkpoint on an "
                        "unsupervised problem is a covert form of model "
                        "selection")
    p.add_argument("--results_dir",default="results")
    # model architecture (must match training)
    p.add_argument("--in_ch",      type=int,   default=384)
    p.add_argument("--fuse_ch",    type=int,   default=384)
    p.add_argument("--bottleneck", type=int,   default=48)
    # reliability thresholds
    p.add_argument("--sat_high",   type=float, default=0.90)
    p.add_argument("--sat_margin", type=float, default=0.10)
    p.add_argument("--low_thresh",   type=float, default=0.30)
    p.add_argument("--low_margin",   type=float, default=0.10)
    # ablation switches -- MUST match the checkpoint's training config
    # (control-variable rule: only the ablated dimension differs between runs)
    p.add_argument("--r_mode",     choices=["full", "valid", "ones"], default="full",
                   help="reliability prior mode: full=IR ramp+valid, "
                        "valid=binary mask only, ones=gating disabled")
    p.add_argument("--recon_loss", choices=["mse", "cosine"], default="mse",
                   help="per-pixel reconstruction error; must match training")
    p.add_argument("--depth_repr", choices=["raw", "residual"], default="raw",
                   help="ablation E; MUST match training (models/depth_repr.py)")
    p.add_argument("--detrend_bbox", type=int, nargs=4, default=None,
                   metavar=("X0", "Y0", "X1", "Y1"),
                   help="native-coord analysis bbox; required with "
                        "--depth_repr residual, must match training")
    p.add_argument("--detrend_clamp_mm", type=float, default=8.0)
    p.add_argument("--crop_pad_frac", type=float, default=None,
                   help="MUST match training -- see train.py's --crop_pad_frac")
    # dev
    p.add_argument("--dummy",      action="store_true")
    p.add_argument("--num_dummy",  type=int,   default=40)
    return p.parse_args()


# Helpers

def normalise_amap(amap: np.ndarray) -> np.ndarray:
    """Min-max normalise to [0, 255] uint8 for visualisation."""
    lo, hi = amap.min(), amap.max()
    if hi - lo < 1e-8:
        return np.zeros_like(amap, dtype=np.uint8)
    return ((amap - lo) / (hi - lo) * 255).astype(np.uint8)


def overlay_heatmap(rgb_hw3: np.ndarray, amap_hw: np.ndarray) -> np.ndarray:
    """Return BGR overlay: JET heatmap alpha-blended onto RGB."""
    heat = cv2.applyColorMap(normalise_amap(amap_hw), cv2.COLORMAP_JET)  # (H,W,3) BGR
    rgb_bgr = cv2.cvtColor(rgb_hw3, cv2.COLOR_RGB2BGR)
    return cv2.addWeighted(rgb_bgr, 0.5, heat, 0.5, 0)


# Main

def evaluate(cfg: argparse.Namespace) -> None:
    if cfg.depth_repr == "residual" and cfg.detrend_bbox is None:
        raise ValueError("--depth_repr residual requires --detrend_bbox X0 Y0 X1 Y1")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}  |  checkpoint: {cfg.ckpt}")

    # Object crop, derived from --detrend_bbox (padded) -- MUST match training,
    # see train.py for the rationale.
    crop = None
    if cfg.detrend_bbox is not None:
        crop = pad_bbox(tuple(cfg.detrend_bbox)) if cfg.crop_pad_frac is None else \
            pad_bbox(tuple(cfg.detrend_bbox), pad_frac=cfg.crop_pad_frac)
    print(f"derived crop: {crop}")

    # --- Dataset ---
    ds = PackagingDataset(
        root=cfg.root,
        category=cfg.category,
        split="test",
        img_size=cfg.img_size,
        dummy=cfg.dummy,
        num_dummy=cfg.num_dummy,
        crop=crop,
        detrend_bbox=tuple(cfg.detrend_bbox) if cfg.detrend_bbox else None,
        detrend_clamp_mm=cfg.detrend_clamp_mm,
    )
    loader = DataLoader(
        ds, batch_size=cfg.batch_size, shuffle=False,
        num_workers=cfg.num_workers, pin_memory=device.type == "cuda",
    )
    print(f"test samples: {len(ds)}")

    # --- Models ---
    extractor = MultiModalExtractor().to(device).eval()

    reliability = ReliabilityPrior(
        sat_high=cfg.sat_high, sat_margin=cfg.sat_margin,
        low_thresh=cfg.low_thresh, low_margin=cfg.low_margin,
        mode=cfg.r_mode,
    ).to(device)

    gated_ae = ReliabilityGatedAE(
        in_ch=cfg.in_ch, fuse_ch=cfg.fuse_ch, bottleneck=cfg.bottleneck,
    ).to(device)

    # Load checkpoint (skip if absent — dummy mode without prior training)
    ckpt_path = Path(cfg.ckpt)
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        gated_ae.load_state_dict(ckpt["model"])
        print(f"Loaded checkpoint (epoch={ckpt.get('epoch')}, loss={ckpt.get('loss'):.4f})")
        # Hard-require matching fuse-norm constants -- never silently fall back
        # to an unnormalised amap_rgb + lam*amap_d (see models/fuse_norm.py).
        fuse_norm = validate_fuse_norm(ckpt.get("fuse_norm"))
        print(f"fuse_norm (from checkpoint): {fuse_norm}")
    else:
        print(f"[WARN] Checkpoint not found at {ckpt_path}. Running with random weights.")
        print("[WARN] No checkpoint -> no measured fuse_norm; using identity "
              "(mean=0, std=1) for this dev/dummy run only. Any real eval "
              "run MUST load a checkpoint with a measured 'fuse_norm'.")
        fuse_norm = {"rgb_mean": 0.0, "rgb_std": 1.0, "d_mean": 0.0, "d_std": 1.0}

    gated_ae.eval()

    # --- Results dir ---
    out_dir = Path(cfg.results_dir) / cfg.category
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- Inference ---
    all_labels:  list[int]        = []
    all_scores:  list[float]      = []
    all_amaps:   list[np.ndarray] = []   # (H,W) smoothed, full image-size
    all_gt:      list[np.ndarray] = []   # (H,W) binary GT mask
    all_rgb_vis: list[np.ndarray] = []   # (H,W,3) uint8 RGB for overlay
    all_paths:   list[str]        = []

    with torch.no_grad():
        for batch in tqdm(loader, desc="Inference"):
            rgb   = batch["rgb"].to(device)     # (B,3,H,W)
            ir    = batch["ir"].to(device)      # (B,1,H,W)
            valid = batch["valid"].to(device)   # (B,1,H,W)
            labels = batch["label"]             # (B,) int
            masks  = batch["mask"]              # (B,1,H,W) float
            paths  = batch["path"]

            # Feature extraction (ablation E: raw depth vs geometry residual)
            f_rgb, f_depth = extract_features(extractor, batch, device, cfg.depth_repr)  # (B,384,h,w)

            # Reliability map at feature resolution
            R_full = reliability(valid, ir)                  # (B,1,H,W)
            R = ReliabilityPrior.to_feature_res(R_full, f_rgb.shape[2:])  # (B,1,h,w)

            # Gated AE
            out = gated_ae(f_rgb, f_depth, R)

            # --- Anomaly maps at feature resolution ---
            # RGB: unweighted reconstruction error, channel-reduced.
            # Depth: R-weighted to suppress false positives in unreliable regions.
            amap_rgb, amap_d = compute_amaps(
                f_rgb, f_depth, out["f_rgb_hat"], out["f_depth_hat"], R,
                recon_loss=cfg.recon_loss,
            )                                                                        # (B,1,h,w) each

            # z-score each modality with train/good stats before summing --
            # otherwise `lam` is not the real fusion weight (models/fuse_norm.py).
            amap_feat = fuse_amaps(amap_rgb, amap_d, fuse_norm, cfg.lam)             # (B,1,h,w)

            # Upsample to image resolution
            amap_full = F.interpolate(
                amap_feat, size=(cfg.img_size, cfg.img_size),
                mode="bilinear", align_corners=False,
            ).squeeze(1)    # (B,H,W)

            # Per-sample post-processing on CPU
            amap_np  = amap_full.cpu().numpy()                      # (B,H,W)
            rgb_np   = (rgb.cpu().numpy().transpose(0, 2, 3, 1)     # (B,H,W,3)
                        * 255).clip(0, 255).astype(np.uint8)
            mask_np  = masks.squeeze(1).cpu().numpy()               # (B,H,W)

            for i in range(amap_np.shape[0]):
                sm = gaussian_filter(amap_np[i], sigma=cfg.sigma)   # (H,W) smoothed
                score = float(sm.max())

                all_labels.append(int(labels[i].item()))
                all_scores.append(score)
                all_amaps.append(sm)
                all_gt.append(mask_np[i])
                all_rgb_vis.append(rgb_np[i])
                all_paths.append(paths[i])

    # --- Visualisation ---
    for i, (sm, rgb_vis, path) in enumerate(zip(all_amaps, all_rgb_vis, all_paths)):
        vis = overlay_heatmap(rgb_vis, sm)
        fname = Path(path).stem if path != "<dummy>" else f"dummy_{i:04d}"
        cv2.imwrite(str(out_dir / f"{fname}_heatmap.png"), vis)

    print(f"Heatmaps saved to {out_dir}/")

    # --- Per-frame score export (image-level anomaly score, not just the
    # aggregated AUROC) -- so downstream stratification by defect severity
    # or spatial scale doesn't require rerunning inference. ---
    scores_csv = out_dir / "scores.csv"
    with open(scores_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "defect_type", "label", "score"])
        for path, label, score in zip(all_paths, all_labels, all_scores):
            # dataset/<category>/test/<defect_type>/rgb/<idx>.png -> "<defect_type>"
            defect_type = Path(path).parts[-3] if path != "<dummy>" else "<dummy>"
            writer.writerow([path, defect_type, label, f"{score:.6f}"])
    print(f"Per-frame scores saved to {scores_csv}")

    # --- Metrics ---
    labels_arr = np.array(all_labels, dtype=np.int32)
    scores_arr = np.array(all_scores, dtype=np.float32)
    amaps_arr  = np.stack(all_amaps,  axis=0)   # (N, H, W)
    gt_arr     = np.stack(all_gt,     axis=0)   # (N, H, W)

    print("\n" + "=" * 50)
    print(f"{'Metric':<12}  {'Value':>10}")
    print("-" * 50)

    # I-AUROC
    try:
        i_auroc = roc_auc_score(labels_arr, scores_arr)
        print(f"{'I-AUROC':<12}  {i_auroc:>10.4f}")
    except ValueError as e:
        print(f"{'I-AUROC':<12}  {'N/A':>10}  ({e})")
        print("  [NOTE] dummy mode contains no real anomalies — "
              "I-AUROC requires both classes to be present.")

    # P-AUROC
    try:
        p_auroc = roc_auc_score(gt_arr.flatten(), amaps_arr.flatten())
        if np.isnan(p_auroc):
            raise ValueError("roc_auc_score returned NaN -- all GT pixels may be the same class")
        print(f"{'P-AUROC':<12}  {p_auroc:>10.4f}")
    except ValueError as e:
        print(f"{'P-AUROC':<12}  {'N/A':>10}  ({e})")
        print("  [NOTE] dummy mode uses all-zero masks -- "
              "P-AUROC requires positive pixels in GT.")

    # AUPRO
    try:
        aupro_val = compute_aupro(gt_arr, amaps_arr)
        if isinstance(aupro_val, str):
            print(f"{'AUPRO':<12}  {aupro_val}")
        else:
            print(f"{'AUPRO':<12}  {aupro_val:>10.4f}")
    except Exception as e:
        print(f"{'AUPRO':<12}  {'N/A':>10}  ({e})")

    print("=" * 50)
    print(f"\nCategory: {cfg.category}  |  test samples: {len(ds)}")
    print("Done.")


if __name__ == "__main__":
    cfg = parse_args()
    evaluate(cfg)
