"""
1. Run every train/good frame through the frozen RGB backbone -> patch
   features (h*w vectors of dim 384 per frame) -> raw memory bank.
2. Greedy k-center coreset subsampling of the memory bank down to
   `--coreset_frac` of its size. Distances during greedy selection are
   computed in a random-projected (`--proj_dim`) space for speed (standard
   PatchCore practice, e.g. SparseRandomProjection in the official repo);
   the coreset vectors stored for scoring are the original 384-dim vectors.
3. Test: per-patch anomaly score = distance (in the ORIGINAL 384-dim space)
   from that patch's feature vector to its nearest neighbour in the coreset
   (k=1). Image-level score = max over patches.
4. I-AUROC via sklearn on the same test split eval.py uses.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from datasets.packaging_dataset import PackagingDataset
from models.depth_repr import pad_bbox
from models.feature_extractor import MultiModalExtractor


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="RGB-only PatchCore baseline")
    p.add_argument("--root", default="dataset")
    p.add_argument("--category", default="redbull")
    p.add_argument("--img_size", type=int, default=256)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--detrend_bbox", type=int, nargs=4, default=[299, 241, 358, 390],
                   help="native-coord object bbox, padded by pad_bbox to derive "
                        "the dataset crop -- same crop the main result trains on")
    p.add_argument("--coreset_frac", type=float, default=0.10,
                   help="fraction of the raw memory bank kept after greedy "
                        "coreset subsampling")
    p.add_argument("--proj_dim", type=int, default=128,
                   help="random-projection dim used only for greedy-selection "
                        "distances; stored/scoring vectors stay 384-dim")
    p.add_argument("--k", type=int, default=1, help="kNN for the patch anomaly score")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2],
                   help="coreset random seeds (random projection + greedy start point)")
    return p.parse_args()


@torch.no_grad()
def extract_patch_features(extractor: MultiModalExtractor, loader: DataLoader,
                            device: torch.device) -> tuple[np.ndarray, np.ndarray, list[int]]:
    frame_idx = []
    labels = []
    frame_counter = 0
    for batch in loader:
        rgb = batch["rgb"].to(device)
        depth = batch["depth"].to(device)          # required by forward(), unused output
        f_rgb, _f_depth = extractor(rgb, depth)     # (B,384,h,w)
        B, C, h, w = f_rgb.shape
        feats = f_rgb.permute(0, 2, 3, 1).reshape(B, h * w, C).cpu().numpy()  # (B,hw,384)
        for i in range(B):
            all_feats.append(feats[i])                          # (hw,384)
            frame_idx.append(np.full(h * w, frame_counter, dtype=np.int32))
            labels.append(int(batch["label"][i].item()))
            frame_counter += 1
    feats_arr = np.concatenate(all_feats, axis=0).astype(np.float32)   # (N_patches,384)
    idx_arr = np.concatenate(frame_idx, axis=0)                        # (N_patches,)
    return feats_arr, idx_arr, labels


def greedy_coreset(bank: np.ndarray, m: int, proj_dim: int, seed: int) -> np.ndarray:
    rng = np.random.RandomState(seed)
    n, d = bank.shape
    proj = rng.normal(size=(d, proj_dim)).astype(np.float32) / np.sqrt(proj_dim)
    bank_p = bank @ proj                                        # (n, proj_dim)

    bank_p_t = torch.from_numpy(bank_p)
    selected = np.empty(m, dtype=np.int64)
    first = int(rng.randint(n))
    selected[0] = first
    min_dist = torch.cdist(bank_p_t, bank_p_t[first:first + 1]).squeeze(1)  # (n,)
    for i in range(1, m):
        nxt = int(torch.argmax(min_dist).item())
        selected[i] = nxt
        d_new = torch.cdist(bank_p_t, bank_p_t[nxt:nxt + 1]).squeeze(1)
        min_dist = torch.minimum(min_dist, d_new)
    return selected


def knn_scores(coreset: np.ndarray, query: np.ndarray, k: int, chunk: int = 2048) -> np.ndarray:
    coreset_t = torch.from_numpy(coreset)
    out = np.empty(query.shape[0], dtype=np.float32)
    for s in range(0, query.shape[0], chunk):
        q = torch.from_numpy(query[s:s + chunk])
        dist = torch.cdist(q, coreset_t)               # (chunk, n_coreset)
        topk = torch.topk(dist, k, dim=1, largest=False).values  # (chunk,k)
        out[s:s + chunk] = topk.mean(dim=1).numpy()
    return out


def main() -> None:
    cfg = parse_args()
    device = torch.device("cpu")
    crop = pad_bbox(tuple(cfg.detrend_bbox))
    print(f"crop (derived from --detrend_bbox via pad_bbox): {crop}")

    extractor = MultiModalExtractor().to(device).eval()

    train_ds = PackagingDataset(root=cfg.root, category=cfg.category, split="train",
                                 img_size=cfg.img_size, crop=crop)
    test_ds = PackagingDataset(root=cfg.root, category=cfg.category, split="test",
                                img_size=cfg.img_size, crop=crop)
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False)
    print(f"train/good: {len(train_ds)} frames | test: {len(test_ds)} frames")

    t0 = time.time()
    train_bank, _train_idx, _train_labels = extract_patch_features(extractor, train_loader, device)
    print(f"raw memory bank: {train_bank.shape}  ({time.time() - t0:.1f}s)")

    t0 = time.time()
    test_feats, test_frame_idx, test_labels = extract_patch_features(extractor, test_loader, device)
    n_test_frames = len(test_labels)
    print(f"test patch features: {test_feats.shape}  n_test_frames={n_test_frames}  ({time.time() - t0:.1f}s)")

    m = max(1, int(round(cfg.coreset_frac * train_bank.shape[0])))
    print(f"coreset size: {m} ({cfg.coreset_frac * 100:.1f}% of {train_bank.shape[0]})  k={cfg.k}")

    aurocs = []
    for seed in cfg.seeds:
        t0 = time.time()
        sel = greedy_coreset(train_bank, m, cfg.proj_dim, seed)
        coreset = train_bank[sel]
        t1 = time.time()
        patch_scores = knn_scores(coreset, test_feats, cfg.k)          # (N_test_patches,)
        image_scores = np.zeros(n_test_frames, dtype=np.float32)
        np.maximum.at(image_scores, test_frame_idx, patch_scores)
        auroc = roc_auc_score(np.array(test_labels), image_scores)
        aurocs.append(auroc)
        print(f"seed={seed}  coreset_time={t1 - t0:.1f}s  score_time={time.time() - t1:.1f}s  I-AUROC={auroc:.4f}")

    aurocs = np.array(aurocs)
    print("=" * 50)
    print(f"PatchCore (RGB-only, coreset={cfg.coreset_frac*100:.1f}%, k={cfg.k}): "
          f"I-AUROC mean={aurocs.mean():.4f}  std={aurocs.std():.4f}  values={list(aurocs)}")


if __name__ == "__main__":
    main()
