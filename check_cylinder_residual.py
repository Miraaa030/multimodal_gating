from __future__ import annotations

import argparse
import glob
import os
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAVE_MPL = True
except Exception:
    HAVE_MPL = False


# I/O

def load_u16(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)
    return img


def pick_bbox(bgr: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    vis = cv2.resize(bgr, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_NEAREST)
    r = cv2.selectROI("drag box on CYLINDER BODY only (Enter=ok, c=redo)",
                      vis, showCrosshair=True)
    cv2.destroyAllWindows()
    x, y, w, h = [int(v / 2) for v in r]
    if w <= 0 or h <= 0:
        return None
    return (x, y, x + w, y + h)


# 物体掩码:框内 + 深度带 + 腐蚀

def _nearest_depth_mode(
    depth_vals: np.ndarray,
    bin_mm: float = 5.0,
    min_frac: float = 0.05,
    smooth_bins: int = 3,
) -> float:
    
    lo, hi = float(depth_vals.min()), float(depth_vals.max())
    if hi <= lo:
        return lo
    n_bins = max(3, int(round((hi - lo) / bin_mm)))
    counts, edges = np.histogram(depth_vals, bins=n_bins, range=(lo, hi))
    counts_f = counts.astype(np.float64)
    if smooth_bins > 1:
        counts_f = np.convolve(counts_f, np.ones(smooth_bins) / smooth_bins, mode="same")
    thresh = min_frac * depth_vals.size
    for i in range(len(counts_f)):
        left = counts_f[i - 1] if i > 0 else -1.0
        right = counts_f[i + 1] if i < len(counts_f) - 1 else -1.0
        if counts_f[i] >= left and counts_f[i] >= right and counts[i] >= thresh:
            lo_i, hi_i = edges[max(i - 1, 0)], edges[min(i + 2, len(edges) - 1)]
            band = depth_vals[(depth_vals >= lo_i) & (depth_vals < hi_i)]
            return float(np.median(band)) if band.size else float((edges[i] + edges[i + 1]) / 2)
    return float(np.median(depth_vals))  # degenerate: no bin clears min_frac, keep old behaviour


def body_mask(
    depth: np.ndarray,                       # (H,W) uint16 mm
    valid: np.ndarray,                       # (H,W) bool
    bbox: Tuple[int, int, int, int],
    band_mm: float = 30.0,
    erode_px: int = 3,
) -> Tuple[Optional[np.ndarray], float]:
    """返回 (mask (H,W) bool, d0)。"""
    H, W = depth.shape
    x0, y0, x1, y1 = bbox
    roi = np.zeros((H, W), bool)
    roi[max(y0, 0):min(y1, H), max(x0, 0):min(x1, W)] = True

    v = valid & roi
    if v.sum() < 200:
        return None, float("nan")
    d0 = _nearest_depth_mode(depth[v])

    m = (v & (np.abs(depth.astype(np.float32) - d0) < band_mm)).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    if erode_px > 0:
        ke = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * erode_px + 1, 2 * erode_px + 1))
        m = cv2.erode(m, ke)
    m = m.astype(bool) & valid & (depth > 0)
    if m.sum() < 200:
        return None, d0
    return m, d0


# 去趋势变体

def detrend_per_row(
    depth_mm: np.ndarray,     # (H,W) float32
    mask: np.ndarray,         # (H,W) bool
    deg: int = 2,
    mad_k: float = 2.5,
    min_pts: int = 10,
) -> np.ndarray:
    H, W = depth_mm.shape
    resid = np.zeros((H, W), np.float32)
    for y in range(H):
        xs = np.nonzero(mask[y])[0]                   # (k,)
        if xs.size < min_pts:
            continue
        d = depth_mm[y, xs].astype(np.float64)        # (k,)
        c = np.polyfit(xs, d, deg)
        r = d - np.polyval(c, xs)
        med = np.median(r)
        mad = np.median(np.abs(r - med)) + 1e-6
        keep = np.abs(r - med) <= mad_k * mad
        if int(keep.sum()) >= min_pts:
            c = np.polyfit(xs[keep], d[keep], deg)
            r = d - np.polyval(c, xs)
        resid[y, xs] = r.astype(np.float32)
    return resid


def build_canonical_profile(
    depths: List[np.ndarray],     # 每帧 (H,W) float32
    masks: List[np.ndarray],      # 每帧 (H,W) bool
    n_bins: int = 64,
) -> np.ndarray:
    acc = np.zeros(n_bins, np.float64)
    cnt = np.zeros(n_bins, np.float64)
    for dep, m in zip(depths, masks):
        H = dep.shape[0]
        for y in range(H):
            xs = np.nonzero(m[y])[0]
            if xs.size < 10:
                continue
            d = dep[y, xs].astype(np.float64)
            d = d - np.median(d)
            t = (xs - xs.min()) / max(xs.max() - xs.min(), 1)     # (k,) in [0,1]
            idx = np.clip((t * (n_bins - 1)).astype(int), 0, n_bins - 1)
            np.add.at(acc, idx, d)
            np.add.at(cnt, idx, 1.0)
    prof = np.where(cnt > 0, acc / np.maximum(cnt, 1), 0.0)
    return prof.astype(np.float32)


def detrend_canonical(
    depth_mm: np.ndarray,
    mask: np.ndarray,
    profile: np.ndarray,
) -> np.ndarray:
    H, W = depth_mm.shape
    n_bins = profile.size
    resid = np.zeros((H, W), np.float32)
    for y in range(H):
        xs = np.nonzero(mask[y])[0]
        if xs.size < 10:
            continue
        d = depth_mm[y, xs].astype(np.float64)
        d = d - np.median(d)
        t = (xs - xs.min()) / max(xs.max() - xs.min(), 1)
        idx = np.clip((t * (n_bins - 1)).astype(int), 0, n_bins - 1)
        resid[y, xs] = (d - profile[idx]).astype(np.float32)
    return resid


# 合成凹陷注入

def inject_dent(
    depth_mm: np.ndarray,      # (H,W) float32
    mask: np.ndarray,          # (H,W) bool
    width_frac: float,         # 凹陷宽度 / 行宽
    depth_mm_amp: float,       # 凹陷深度(mm),正数表示凹进去
) -> Tuple[np.ndarray, np.ndarray]:
    ys, xs = np.nonzero(mask)
    cy, cx = int(np.median(ys)), int(np.median(xs))
    row_w = float(np.median([np.count_nonzero(mask[y]) for y in np.unique(ys)]))
    sigma = max(row_w * width_frac / 2.0, 1.5)

    H, W = depth_mm.shape
    yy, xx = np.mgrid[0:H, 0:W]
    g = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma ** 2)))
    out = depth_mm.copy()
    out[mask] = out[mask] + (depth_mm_amp * g[mask])      # 深度变大 = 凹进去(远离相机)
    dent_region = mask & (g > 0.25)
    return out, dent_region


def stats(x: np.ndarray) -> Dict[str, float]:
    if x.size == 0:
        return {"std": float("nan"), "p95": float("nan"), "p99": float("nan")}
    a = np.abs(x)
    return {"std": float(x.std()),
            "p95": float(np.percentile(a, 95)),
            "p99": float(np.percentile(a, 99))}


def banding_score(resid: np.ndarray, mask: np.ndarray) -> Tuple[float, float]:
    rows = []
    for y in range(resid.shape[0]):
        xs = np.nonzero(mask[y])[0]
        if xs.size >= 10:
            rows.append(float(resid[y, xs].mean()))
    if len(rows) < 5:
        return float("nan"), float("nan")
    r = np.array(rows)
    return float(r.std()), float(np.percentile(np.abs(np.diff(r)), 99))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", help="dataset/<cat>/train/good")
    ap.add_argument("--bbox", type=int, nargs=4, default=None,
                    metavar=("X0", "Y0", "X1", "Y1"))
    ap.add_argument("--pick", action="store_true", help="在第一帧上画框")
    ap.add_argument("--max_frames", type=int, default=20)
    ap.add_argument("--band_mm", type=float, default=30.0)
    ap.add_argument("--erode_px", type=int, default=3)
    ap.add_argument("--max_std", type=float, default=3.0,
                    help="PASS 条件:正常残差 std 上限(mm)")
    ap.add_argument("--min_k", type=float, default=0.95,
                help="PASS 条件:合成凹陷的像素级可分性 AUC 下限")
    ap.add_argument("--save_vis", action="store_true")
    args = ap.parse_args()

    paths = sorted(glob.glob(os.path.join(args.folder, "rgb", "*.png")))
    if not paths:
        print(f"[error] no rgb/*.png under {args.folder}")
        return
    paths = paths[:args.max_frames]

    bbox = tuple(args.bbox) if args.bbox else None
    if bbox is None:
        if not args.pick:
            print("[error] 需要 --bbox 或 --pick")
            return
        first = cv2.imread(paths[0], cv2.IMREAD_COLOR)
        bbox = pick_bbox(first)
        if bbox is None:
            print("[error] 未画框")
            return
        print(f"[bbox] {bbox}  下次可用 --bbox {bbox[0]} {bbox[1]} {bbox[2]} {bbox[3]}\n")

    depths: List[np.ndarray] = []
    masks: List[np.ndarray] = []
    spans: List[float] = []
    printed = False

    for p in paths:
        name = os.path.basename(p)
        depth = load_u16(os.path.join(args.folder, "depth", name))
        valid = cv2.imread(os.path.join(args.folder, "valid", name),
                           cv2.IMREAD_GRAYSCALE) > 127
        if not printed:
            print(f"[shapes] depth {depth.shape}/{depth.dtype}")
            printed = True
        m, d0 = body_mask(depth, valid, bbox, args.band_mm, args.erode_px)
        if m is None:
            print(f"[skip] {name}: mask too small")
            continue
        dm = depth.astype(np.float32)
        depths.append(dm)
        masks.append(m)
        dv = dm[m]
        spans.append(float(np.percentile(dv, 99) - np.percentile(dv, 1)))

    if len(depths) < 3:
        print("[error] 可用帧太少,检查 bbox")
        return
    print(f"可用帧 {len(depths)} / {len(paths)}   原始跨度(p1-p99) mean="
          f"{np.mean(spans):.1f}mm\n")

    # ---------- 变体 A: 逐行 ----------
    res_pr = [detrend_per_row(d, m) for d, m in zip(depths, masks)]
    st_pr = stats(np.concatenate([r[m] for r, m in zip(res_pr, masks)]))

    # ---------- 变体 B: 标准剖面 ----------
    prof = build_canonical_profile(depths, masks)
    res_cn = [detrend_canonical(d, m, prof) for d, m in zip(depths, masks)]
    st_cn = stats(np.concatenate([r[m] for r, m in zip(res_cn, masks)]))

    print("=" * 66)
    print("正常样本残差(两种去趋势变体对比)")
    print("=" * 66)
    print(f"  原始深度跨度        : {np.mean(spans):7.2f} mm")
    print(f"  (A) 逐行去趋势  std : {st_pr['std']:7.2f}   p95 {st_pr['p95']:6.2f}   "
          f"p99 {st_pr['p99']:6.2f}")
    print(f"  (B) 标准剖面    std : {st_cn['std']:7.2f}   p95 {st_cn['p95']:6.2f}   "
          f"p99 {st_cn['p99']:6.2f}")
    b1, b2 = banding_score(res_pr[0], masks[0])
    print(f"  banding(变体A)      : 行均值std {b1:.2f}mm  相邻行差分p99 {b2:.2f}mm")
    print("    (若明显大于残差std,说明逐行系数抖动,需跨行平滑)")

    # 用较优变体做注入测试
    use_row = st_pr["std"] <= st_cn["std"]
    tag = "A 逐行" if use_row else "B 标准剖面"
    base_std = min(st_pr["std"], st_cn["std"])
    base_p99 = st_pr["p99"] if use_row else st_cn["p99"]

    # ---------- 合成凹陷注入扫描 ----------
    print("\n" + "=" * 66)
    print(f"合成凹陷注入扫描(用变体 {tag};K = 凹陷区残差p99 / 正常区残差p99)")
    print("=" * 66)
    print(f"{'宽度/行宽':>10} {'深度2mm':>9} {'深度5mm':>9} {'深度10mm':>9}")

    widths = [0.05, 0.10, 0.20, 0.40]
    amps = [2.0, 5.0, 10.0]
    k_table: Dict[Tuple[float, float], float] = {}

    d0f, m0 = depths[0], masks[0]
    for wf in widths:
        row_out = []
        for amp in amps:
            dep_i, dent = inject_dent(d0f, m0, wf, amp)
            r = (detrend_per_row(dep_i, m0) if use_row
                 else detrend_canonical(dep_i, m0, prof))
            if dent.sum() < 10:
                row_out.append(float("nan")); continue
            
            outside = m0 & (~dent)
            # 判据改为像素级可分性(与论文报告的 P-AUROC 同口径)。
            # 原来的 p99/p99 是拿"局部峰值"比"全局尾部",而该尾部由掩码边缘
            # 掠射角像素主导(std 1.74mm 而 p99 6.70mm),不代表表面噪声水平。
            a_d = np.abs(r[dent])
            a_n = np.abs(r[outside])
            # Mann-Whitney U -> AUC:凹陷像素残差高于正常像素的概率
            allv = np.concatenate([a_d, a_n])
            ranks = allv.argsort().argsort().astype(np.float64) + 1
            n_d, n_n = a_d.size, a_n.size
            auc = (ranks[:n_d].sum() - n_d * (n_d + 1) / 2.0) / (n_d * n_n)
            # 同时保留信噪比:凹陷峰值 / 正常残差 std
            snr = float(np.percentile(a_d, 95)) / (float(a_n.std()) + 1e-6)
            k = auc          # 主判据

            k_table[(wf, amp)] = k
            row_out.append(auc)
            print(f"      [w={wf:.2f} amp={amp:.0f}] AUC={auc:.3f}  SNR={snr:.2f}")
        print(f"{wf*100:9.0f}% {row_out[0]:9.2f} {row_out[1]:9.2f} {row_out[2]:9.2f}")

    # 临界宽度
    crit = None
    for wf in widths:
        k = k_table.get((wf, 5.0), float("nan"))
        if np.isfinite(k) and k < args.min_k:
            crit = wf
            break
    print(f"\n  响应崩塌临界宽度(深度5mm, K<{args.min_k}): "
          f"{'未崩塌(<=40%均通过)' if crit is None else f'{crit*100:.0f}% 行宽'}")
    print("  -> 这就是方法的量化适用区间,直接写进论文 limitation。")

    # ---------- PASS / FAIL ----------
    k_ref = k_table.get((0.20, 5.0), float("nan"))
    ok_std = base_std <= args.max_std
    ok_k = np.isfinite(k_ref) and k_ref >= args.min_k
    print("\n" + "=" * 66)
    print(f"正常残差 std = {base_std:.2f}mm  (阈值 <= {args.max_std})  "
          f"{'OK' if ok_std else 'FAIL'}")
    print(f"参考可分性 AUC(20%行宽, 5mm) = {k_ref:.3f}  (阈值 >= {args.min_k})  "
          f"{'OK' if ok_k else 'FAIL'}")
    print(f"\nGATING VALIDATION: {'PASS' if (ok_std and ok_k) else 'FAIL'}")
    if not (ok_std and ok_k):
        print("  -> 现场处理:停止全量采集,只补诊断数据,当晚重新评估主线。")
    else:
        print("  -> 现场处理:继续全量采集。")
    print("=" * 66)

    if args.save_vis and HAVE_MPL:
        out = os.path.join(args.folder, "residual_check.png")
        fig, ax = plt.subplots(1, 3, figsize=(12, 4))
        ax[0].imshow(depths[0], cmap="viridis"); ax[0].set_title("depth")
        ax[1].imshow(np.clip(res_pr[0], -20, 20), cmap="coolwarm",
                     vmin=-20, vmax=20); ax[1].set_title("residual per-row (±20mm)")
        ax[2].imshow(np.clip(res_cn[0], -20, 20), cmap="coolwarm",
                     vmin=-20, vmax=20); ax[2].set_title("residual canonical (±20mm)")
        fig.tight_layout(); fig.savefig(out, dpi=110); plt.close()
        print(f"\n可视化 -> {out}")


if __name__ == "__main__":
    main()
