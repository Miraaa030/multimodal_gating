"""
Pipeline:
  MultiModalExtractor (frozen)
    → ReliabilityPrior (no params)
      → ReliabilityGatedAE (only trainable part)
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets.packaging_dataset import PackagingDataset
from models.depth_repr import extract_features, pad_bbox
from models.feature_extractor import MultiModalExtractor
from models.fuse_norm import FuseNormAccumulator, compute_amaps
from models.gating_ae import ReliabilityGatedAE
from models.recon_err import recon_err
from models.reliability import ReliabilityPrior


# Config

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train ReliabilityGatedAE")
    p.add_argument("--root",       default="dataset")
    p.add_argument("--category",   default="chips_bag")
    p.add_argument("--img_size",   type=int, default=256)
    p.add_argument("--epochs",     type=int, default=50)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--lr",         type=float, default=1e-3)
    p.add_argument("--lam",        type=float, default=1.0,
                   help="weight for depth reconstruction loss")
    p.add_argument("--num_workers",type=int, default=0)
    p.add_argument("--seed",       type=int, default=42)
    p.add_argument("--ckpt_dir",   default="checkpoints")
    # model
    p.add_argument("--in_ch",      type=int, default=384)
    p.add_argument("--fuse_ch",    type=int, default=384)
    p.add_argument("--bottleneck", type=int, default=48)
    # reliability thresholds (log-IR space, calibrated from real histograms)
    p.add_argument("--sat_high",   type=float, default=0.90)
    p.add_argument("--sat_margin", type=float, default=0.10)
    p.add_argument("--low_thresh",   type=float, default=0.30)
    p.add_argument("--low_margin",   type=float, default=0.10)
    # ablation switches (paper's ablation configs A-D)
    p.add_argument("--r_mode",     choices=["full", "valid", "ones"], default="full",
                   help="reliability prior mode: full=IR ramp+valid, "
                        "valid=binary mask only, ones=gating disabled")
    p.add_argument("--recon_loss", choices=["mse", "cosine"], default="mse",
                   help="per-pixel reconstruction error used in both the "
                        "training loss and (via the saved checkpoint) eval "
                        "anomaly maps")
    p.add_argument("--depth_repr", choices=["raw", "residual"], default="raw",
                   help="ablation E: raw metric depth vs geometry-detrended "
                        "residual (models/depth_repr.py). 'residual' requires "
                        "--detrend_bbox")
    p.add_argument("--detrend_bbox", type=int, nargs=4, default=None,
                   metavar=("X0", "Y0", "X1", "Y1"),
                   help="native-coord (640x576) analysis bbox for "
                        "--depth_repr residual, e.g. redbull's 299 241 358 390")
    p.add_argument("--detrend_clamp_mm", type=float, default=8.0,
                   help="fixed global clamp for the residual, see "
                        "models/depth_repr.py DEFAULT_CLAMP_MM")
    p.add_argument("--crop_pad_frac", type=float, default=None,
                   help="when --detrend_bbox is given, derive the dataset "
                        "`crop` by padding it by this fraction of its own "
                        "w/h on each side (models.depth_repr.pad_bbox); "
                        "default None uses pad_bbox's own default "
                        "(DEFAULT_CROP_PAD_FRAC). Applied regardless of "
                        "--depth_repr so raw-vs-residual (ablation E) stays "
                        "a controlled comparison. Without --detrend_bbox, "
                        "no cropping happens (full frame, prior behaviour).")
    # dev
    p.add_argument("--dummy",      action="store_true",
                   help="use dummy dataset (no real data needed)")
    p.add_argument("--num_dummy",  type=int, default=200)
    return p.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@torch.no_grad()
def compute_fuse_norm(
    extractor: MultiModalExtractor,
    reliability: ReliabilityPrior,
    gated_ae: ReliabilityGatedAE,
    stats_loader: DataLoader,
    device: torch.device,
    recon_loss: str = "mse",
    depth_repr: str = "raw",
) -> dict:
    gated_ae.eval()
    acc = FuseNormAccumulator()
    for batch in stats_loader:
        ir    = batch["ir"].to(device)
        valid = batch["valid"].to(device)

        f_rgb, f_depth = extract_features(extractor, batch, device, depth_repr)
        R_full = reliability(valid, ir)
        R = ReliabilityPrior.to_feature_res(R_full, f_rgb.shape[2:])

        out = gated_ae(f_rgb, f_depth, R)
        amap_rgb, amap_d = compute_amaps(
            f_rgb, f_depth, out["f_rgb_hat"], out["f_depth_hat"], R,
            recon_loss=recon_loss,
        )
        acc.update(amap_rgb, amap_d)
    return acc.finalize()


# Training loop

def train(cfg: argparse.Namespace) -> None:
    if cfg.depth_repr == "residual" and cfg.detrend_bbox is None:
        raise ValueError("--depth_repr residual requires --detrend_bbox X0 Y0 X1 Y1")

    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Object crop, derived from --detrend_bbox (padded) so the object fills a
    # meaningful fraction of the resized frame instead of the full
    # illumination-border-to-illumination-border 640x576 native frame.
    # Applied regardless of --depth_repr so ablation E (raw vs residual)
    # stays a controlled comparison.
    crop = None
    if cfg.detrend_bbox is not None:
        pad_frac = cfg.crop_pad_frac if cfg.crop_pad_frac is not None else None
        crop = pad_bbox(tuple(cfg.detrend_bbox)) if pad_frac is None else \
            pad_bbox(tuple(cfg.detrend_bbox), pad_frac=pad_frac)

    print("=" * 60)
    print("CONFIG")
    print(json.dumps(vars(cfg), indent=2))
    print(f"device: {device}")
    print(f"derived crop: {crop}")
    print("=" * 60)

    # --- Dataset / DataLoader ---
    ds = PackagingDataset(
        root=cfg.root,
        category=cfg.category,
        split="train",
        img_size=cfg.img_size,
        dummy=cfg.dummy,
        num_dummy=cfg.num_dummy,
        crop=crop,
        detrend_bbox=tuple(cfg.detrend_bbox) if cfg.detrend_bbox else None,
        detrend_clamp_mm=cfg.detrend_clamp_mm,
    )
    loader = DataLoader(
        ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=device.type == "cuda",
        drop_last=len(ds) >= cfg.batch_size,
    )
    # Unshuffled, drop_last=False: used only to measure fuse-norm stats
    # (amap_rgb / amap_d mean+std) over the *entire* train/good set with a
    # fixed model snapshot, once per epoch. See models/fuse_norm.py.
    stats_loader = DataLoader(
        ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=device.type == "cuda",
        drop_last=False,
    )
    print(f"dataset: {len(ds)} samples  |  batches/epoch: {len(loader)}")

    # --- Models ---
    extractor = MultiModalExtractor().to(device)
    extractor.eval()                             # BN always in eval (frozen backbone)

    reliability = ReliabilityPrior(
        sat_high=cfg.sat_high,
        sat_margin=cfg.sat_margin,
        low_thresh=cfg.low_thresh,
        low_margin=cfg.low_margin,
        mode=cfg.r_mode,
    ).to(device)

    gated_ae = ReliabilityGatedAE(
        in_ch=cfg.in_ch,
        fuse_ch=cfg.fuse_ch,
        bottleneck=cfg.bottleneck,
    ).to(device)

    # --- Optimizer: only gated_ae parameters ---
    optimizer = torch.optim.Adam(gated_ae.parameters(), lr=cfg.lr)

    # Sanity-check: extractor must contribute zero trainable params to optimiser.
    extractor_ids = {id(p) for p in extractor.parameters()}
    for pg in optimizer.param_groups:
        for p in pg["params"]:
            assert id(p) not in extractor_ids, \
                "BUG: extractor parameter leaked into optimiser"
    print(f"Trainable params (gated_ae only): "
          f"{sum(p.numel() for p in gated_ae.parameters() if p.requires_grad):,}")

    # --- Checkpoint dir ---
    ckpt_dir = Path(cfg.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    best_loss = float("inf")

    # --- Epoch loop ---
    for epoch in range(1, cfg.epochs + 1):
        gated_ae.train()
        sum_loss = sum_lrgb = sum_ldepth = 0.0
        n_batches = 0

        pbar = tqdm(loader, desc=f"Epoch {epoch:03d}/{cfg.epochs}", leave=False)
        for batch in pbar:
            ir    = batch["ir"].to(device)     # (B,1,H,W)
            valid = batch["valid"].to(device)  # (B,1,H,W)

            # --- Feature extraction (no grad, frozen backbone) ---
            with torch.no_grad():
                f_rgb, f_depth = extract_features(extractor, batch, device, cfg.depth_repr)  # (B,384,h,w)

            # --- Reliability map ---
            with torch.no_grad():
                R_full = reliability(valid, ir)          # (B,1,H,W)
            R = ReliabilityPrior.to_feature_res(
                R_full, f_rgb.shape[2:]
            )                                            # (B,1,h,w)

            # --- Gated AE forward ---
            out = gated_ae(f_rgb, f_depth, R)

            # --- Loss ---
            # RGB: unweighted reconstruction error (anchor modality, always reliable)
            err_rgb = recon_err(out["f_rgb_hat"], f_rgb, cfg.recon_loss)  # (B,1,h,w)
            L_rgb = err_rgb.mean()

            # Depth: weighted by fixed physical prior R.
            # Using R (not w3d) prevents lazy-gate collapse where the network
            # could zero the gate to trivially zero the depth loss.
            err_d = recon_err(out["f_depth_hat"], f_depth, cfg.recon_loss)  # (B,1,h,w)
            L_depth = (R * err_d).sum() / (R.sum() + 1e-6)

            loss = L_rgb + cfg.lam * L_depth

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            sum_loss   += loss.item()
            sum_lrgb   += L_rgb.item()
            sum_ldepth += L_depth.item()
            n_batches  += 1
            pbar.set_postfix(
                loss=f"{loss.item():.4f}",
                L_rgb=f"{L_rgb.item():.4f}",
                L_d=f"{L_depth.item():.4f}",
            )

        avg_loss   = sum_loss   / n_batches
        avg_lrgb   = sum_lrgb   / n_batches
        avg_ldepth = sum_ldepth / n_batches

        print(
            f"Epoch {epoch:03d}/{cfg.epochs}  "
            f"loss={avg_loss:.4f}  L_rgb={avg_lrgb:.4f}  L_depth={avg_ldepth:.4f}"
        )

        # --- fuse_norm for THIS epoch's weights (needed by last.pth every
        # epoch, and by best.pth whenever it improves) ---
        fuse_norm = compute_fuse_norm(
            extractor, reliability, gated_ae, stats_loader, device,
            recon_loss=cfg.recon_loss, depth_repr=cfg.depth_repr,
        )
        ckpt = {
            "epoch":     epoch,
            "loss":      avg_loss,
            "model":     gated_ae.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config":    vars(cfg),
            "fuse_norm": fuse_norm,
        }

        # --- Save last checkpoint (every epoch) ---
        # Eval protocol uses last.pth, NOT best.pth: on an unsupervised
        # problem with no validation labels, picking the lowest-train-loss
        # checkpoint is a covert form of model selection.
        torch.save(ckpt, ckpt_dir / "last.pth")
        print(f"  → saved last.pth   (loss={avg_loss:.4f})  fuse_norm={fuse_norm}")

        # --- Save best checkpoint (kept for reference only, not for eval) ---
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(ckpt, ckpt_dir / "best.pth")
            print(f"  → saved best.pth  (loss={best_loss:.4f})")

    print(f"\nTraining done. Final (last) loss: {avg_loss:.4f}  Best loss: {best_loss:.4f}")
    print(f"Eval checkpoint (protocol): {ckpt_dir / 'last.pth'}")
    print(f"Reference-only checkpoint: {ckpt_dir / 'best.pth'}")


if __name__ == "__main__":
    cfg = parse_args()
    train(cfg)
