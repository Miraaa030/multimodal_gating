"""
  python geo_probe.py dataset/redbull/train/good --bbox 299 241 358 390 --task trend
  python geo_probe.py dataset/bottle_water/train/good \
      --bbox 277 348 363 385 --bbox 275 269 360 290 --task trend
  python geo_probe.py dataset/bottle_water/train/good \
      --bbox 277 348 363 385 --task modeb --radius_mm 32
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

# --- 复用被审计过的实现,不重写 ------------------------------------------------
try:
    from check_cylinder_residual import body_mask, detrend_per_row, load_u16
except ImportError as e:
    sys.exit(f"FATAL: 需要与 check_cylinder_residual.py 放在同一目录。({e})")

try:
    from scipy.signal import savgol_filter
    from scipy.stats import rankdata
    HAVE_SCIPY = True
except ImportError:
    HAVE_SCIPY = False

MIN_PTS = 10          # 与 detrend_per_row 默认一致
MAD_K = 2.5
DENT_THRESH = 0.25    # 归一化高斯 > 0.25 判为凹陷区(与原实现一致)
WIDTH_TO_SIGMA = 3.3302   # 直径 = 3.3302 * sigma,闭式反解自 g>0.25


# 掩码:多带并集

def multi_band_mask(
    depth: np.ndarray,
    valid: np.ndarray,
    bboxes: Sequence[Tuple[int, int, int, int]],
    band_mm: float,
    erode_px: int,
    strict_band: bool = False,
) -> Tuple[Optional[np.ndarray], np.ndarray, int]:
    H, W = depth.shape
    roi = np.zeros((H, W), bool)
    parts: List[np.ndarray] = []
    leak = 0
    df = depth.astype(np.float32)
    for (x0, y0, x1, y1) in bboxes:
        roi[max(y0, 0):min(y1, H), max(x0, 0):min(x1, W)] = True
        m, d0 = body_mask(depth, valid, (x0, y0, x1, y1), band_mm, erode_px)
        if m is None:
            continue
        in_band = np.abs(df - d0) < band_mm
        leak += int((m & ~in_band).sum())
        parts.append(m & in_band if strict_band else m)
    if not parts:
        return None, roi, leak
    return np.logical_or.reduce(parts), roi, leak


# 五种趋势模型

def _robust_poly_coeffs(xc: np.ndarray, d: np.ndarray, deg: int) -> np.ndarray:
    c = np.polyfit(xc, d, deg)
    r = d - np.polyval(c, xc)
    med = np.median(r)
    mad = np.median(np.abs(r - med)) + 1e-6
    keep = np.abs(r - med) <= MAD_K * mad
    if int(keep.sum()) >= MIN_PTS:
        c = np.polyfit(xc[keep], d[keep], deg)
    return c


def detrend_rows(
    depth_mm: np.ndarray,
    mask: np.ndarray,
    deg: int,
    smooth: str = "none",
) -> Tuple[np.ndarray, np.ndarray]:
    H, W = depth_mm.shape
    resid = np.zeros((H, W), np.float32)
    fit_ok = np.zeros(H, bool)

    cols = np.nonzero(mask.any(axis=0))[0]
    if cols.size == 0:
        return resid, fit_ok
    x_ref = float(cols.mean())            # 全帧固定参考,跨行可比

    coeffs = np.full((H, deg + 1), np.nan, np.float64)
    xs_all: Dict[int, np.ndarray] = {}

    # --- 第一遍:逐行拟合 ---
    for y in range(H):
        xs = np.nonzero(mask[y])[0]
        if xs.size < MIN_PTS:
            continue
        d = depth_mm[y, xs].astype(np.float64)
        coeffs[y] = _robust_poly_coeffs(xs - x_ref, d, deg)
        fit_ok[y] = True
        xs_all[y] = xs

    # --- 第二遍:跨行平滑系数 ---
    if smooth != "none" and fit_ok.sum() >= 5:
        rows = np.nonzero(fit_ok)[0]
        for j in range(deg + 1):
            seq = coeffs[rows, j]
            if smooth == "median3":
                pad = np.pad(seq, 1, mode="edge")
                seq = np.median(np.stack([pad[:-2], pad[1:-1], pad[2:]]), axis=0)
            elif smooth == "savgol5":
                if not HAVE_SCIPY:
                    raise RuntimeError("savgol5 需要 scipy")
                w = min(5, len(seq) if len(seq) % 2 == 1 else len(seq) - 1)
                if w >= 3:
                    seq = savgol_filter(seq, w, 2)
            else:
                raise ValueError(f"未知 smooth: {smooth}")
            coeffs[rows, j] = seq

    # --- 第三遍:用(可能平滑过的)系数算残差 ---
    for y, xs in xs_all.items():
        d = depth_mm[y, xs].astype(np.float64)
        resid[y, xs] = (d - np.polyval(coeffs[y], xs - x_ref)).astype(np.float32)
    return resid, fit_ok


def detrend_plane_global(depth_mm: np.ndarray, mask: np.ndarray) -> np.ndarray:
    resid = np.zeros_like(depth_mm, np.float32)
    ys, xs = np.nonzero(mask)
    if ys.size < 50:
        return resid
    d = depth_mm[ys, xs].astype(np.float64)
    A = np.stack([xs.astype(np.float64), ys.astype(np.float64),
                  np.ones_like(d)], axis=1)          # (N,3)
    # 稳健:先解一次,剔离群点,再解一次
    coef, *_ = np.linalg.lstsq(A, d, rcond=None)
    r = d - A @ coef
    med = np.median(r)
    mad = np.median(np.abs(r - med)) + 1e-6
    keep = np.abs(r - med) <= MAD_K * mad
    if int(keep.sum()) >= 50:
        coef, *_ = np.linalg.lstsq(A[keep], d[keep], rcond=None)
        r = d - A @ coef
    resid[ys, xs] = r.astype(np.float32)
    return resid


def detrend_highpass(depth_mm: np.ndarray, mask: np.ndarray, k: int = 31) -> np.ndarray:
    mf = mask.astype(np.float32)
    num = cv2.boxFilter(depth_mm * mf, -1, (k, k), normalize=False)
    den = cv2.boxFilter(mf, -1, (k, k), normalize=False)
    low = num / np.maximum(den, 1.0)
    return ((depth_mm - low) * mf).astype(np.float32)


def apply_arm(depth_mm: np.ndarray, mask: np.ndarray, arm: str,
              smooth: str = "none") -> np.ndarray:
    """按臂名分派。arm ∈ {plane_global, deg0, deg1, deg2, highpass}"""
    if arm == "plane_global":
        return detrend_plane_global(depth_mm, mask)
    if arm == "highpass":
        return detrend_highpass(depth_mm, mask)
    if arm.startswith("deg"):
        return detrend_rows(depth_mm, mask, int(arm[3:]), smooth)[0]
    raise ValueError(f"未知 arm: {arm}")


# 指标

def flatness_stats(resid: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
    v = resid[mask]
    out = {
        "std": float(v.std()),
        "p95": float(np.percentile(np.abs(v), 95)),
        "p99": float(np.percentile(np.abs(v), 99)),
    }
    # banding:各行残差均值的抖动 + 相邻行差分
    row_means = np.array([resid[y, mask[y]].mean() if mask[y].sum() >= MIN_PTS
                          else np.nan for y in range(resid.shape[0])])
    rm = row_means[~np.isnan(row_means)]
    out["row_mean_std"] = float(rm.std()) if rm.size > 2 else float("nan")
    out["row_diff_p99"] = (float(np.percentile(np.abs(np.diff(rm)), 99))
                           if rm.size > 3 else float("nan"))
    return out


def auc_mannwhitney(pos: np.ndarray, neg: np.ndarray) -> float:
    if pos.size < 5 or neg.size < 5:
        return float("nan")
    allv = np.concatenate([pos, neg])
    if HAVE_SCIPY:
        r = rankdata(allv, method="average")
    else:                                   # 退化:随机打破并列
        r = np.empty(allv.size, float)
        r[np.argsort(allv, kind="mergesort")] = np.arange(1, allv.size + 1)
    rp = r[:pos.size].sum()
    return float((rp - pos.size * (pos.size + 1) / 2.0) / (pos.size * neg.size))


# 随机多点凹陷注入

def inject_dent_at(
    depth_mm: np.ndarray, mask: np.ndarray,
    cx: int, cy: int, sigma_x: float, sigma_y: float, amp_mm: float,
) -> Tuple[np.ndarray, np.ndarray]:
    H, W = depth_mm.shape
    rx = int(np.ceil(4 * sigma_x)) + 1
    ry = int(np.ceil(4 * sigma_y)) + 1
    x0, x1 = max(cx - rx, 0), min(cx + rx + 1, W)
    y0, y1 = max(cy - ry, 0), min(cy + ry + 1, H)

    yy, xx = np.mgrid[y0:y1, x0:x1]
    g = np.exp(-(((xx - cx) ** 2) / (2 * sigma_x ** 2)
                 + ((yy - cy) ** 2) / (2 * sigma_y ** 2)))      # 峰值 1

    dep = depth_mm.copy()
    sub_m = mask[y0:y1, x0:x1]
    dep[y0:y1, x0:x1] += (g * amp_mm * sub_m).astype(depth_mm.dtype)

    dent = np.zeros_like(mask)
    dent[y0:y1, x0:x1] = sub_m & (g > DENT_THRESH)
    return dep, dent


def solid_silhouette(mask: np.ndarray) -> np.ndarray:
    solid = np.zeros_like(mask)
    for y in range(mask.shape[0]):
        xs = np.nonzero(mask[y])[0]
        if xs.size >= MIN_PTS:
            solid[y, xs.min():xs.max() + 1] = True
    return solid


def sample_positions(mask: np.ndarray, n: int, margin: int,
                     rng: np.random.Generator) -> List[Tuple[int, int]]:
    solid = solid_silhouette(mask)
    for m in (margin, margin // 2, 0):          # 逐级放宽
        if m > 0:
            k = 2 * m + 1
            ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
            inner = cv2.erode(solid.astype(np.uint8), ker).astype(bool)
        else:
            inner = solid
        inner = inner & mask                    # 中心本身必须是有效像素
        ys, xs = np.nonzero(inner)
        if ys.size:
            idx = rng.choice(ys.size, size=min(n, ys.size), replace=False)
            return [(int(xs[i]), int(ys[i])) for i in idx]
    return []


# 数据载入

def crop_bounds(bboxes, H: int, W: int, pad: int = 6):
    x0 = max(min(b[0] for b in bboxes) - pad, 0)
    y0 = max(min(b[1] for b in bboxes) - pad, 0)
    x1 = min(max(b[2] for b in bboxes) + pad, W)
    y1 = min(max(b[3] for b in bboxes) + pad, H)
    return y0, y1, x0, x1


def load_frames(folder: str, bboxes, band_mm: float, erode_px: int,
                max_frames: int, strict_band: bool = False):
    paths = sorted(glob.glob(os.path.join(folder, "rgb", "*.png")))[:max_frames]
    if not paths:
        sys.exit(f"FATAL: {folder}/rgb/ 下没有 png")
    out = []
    leaks: List[int] = []
    n_skip = 0
    for p in paths:
        name = os.path.basename(p)
        depth = load_u16(os.path.join(folder, "depth", name))
        valid = cv2.imread(os.path.join(folder, "valid", name),
                           cv2.IMREAD_GRAYSCALE) > 127
        ir_p = os.path.join(folder, "ir", name)
        ir = load_u16(ir_p) if os.path.isfile(ir_p) else None
        rgb_a = cv2.imread(p)                       # 对齐彩色,与深度同坐标系
        m, roi, leak = multi_band_mask(depth, valid, bboxes, band_mm,
                                       erode_px, strict_band)
        leaks.append(leak)
        if m is None or m.sum() < 200:
            n_skip += 1
            continue
        # 裁剪:逐行去趋势是行独立的,裁剪不改变任何数学结果,
        # 但把每次分配从 1.41 MB 降到几十 KB(空瓶那次 MemoryError 的原因)
        cy0, cy1, cx0, cx1 = crop_bounds(bboxes, *depth.shape)
        out.append((name,
                    depth[cy0:cy1, cx0:cx1].astype(np.float32),
                    m[cy0:cy1, cx0:cx1],
                    valid[cy0:cy1, cx0:cx1],
                    roi[cy0:cy1, cx0:cx1],
                    None if ir is None else ir[cy0:cy1, cx0:cx1],
                    None if rgb_a is None else rgb_a[cy0:cy1, cx0:cx1]))
    print(f"[load] {len(out)} 帧可用 / {len(paths)} 帧读取  (skip {n_skip})")
    if leaks:
        px = np.mean([m.sum() for _, _, m, _, _, _, _ in out]) if out else 1
        print(f"[leak] CLOSE 填回的带外有效像素: 每帧均值 {np.mean(leaks):.1f} px "
              f"(占掩码 {100.0 * np.mean(leaks) / max(px, 1):.2f}%)  "
              f"strict_band={strict_band}")
        if np.mean(leaks) > 0 and not strict_band:
            print("       ^ 这些像素深度离谱但 valid=1,会直接污染残差统计。"
                  "加 --strict_band 排除后对比。")
    if out:
        assert all(len(f) == 7 for f in out), "帧元组长度必须是 7,解包点需同步更新"
        d, m = out[0][1], out[0][2]
        print(f"[shapes] 裁剪后 depth {d.shape}/{d.dtype}  "
              f"mask {m.shape}/{m.dtype}  mask_px={int(m.sum())}")
    return out


# 任务

def task_check(frames) -> None:
    print("\n" + "=" * 74)
    print("CHECK  本脚本 detrend_rows(deg=2, smooth='none') vs 原 detrend_per_row")
    print("=" * 74)
    worst = 0.0
    for name, dep, m, _, _, _, _ in frames[:10]:
        a = detrend_rows(dep, m, 2, "none")[0]
        b = detrend_per_row(dep, m, deg=2)
        diff = float(np.abs(a[m] - b[m]).max())
        worst = max(worst, diff)
        print(f"  {name}  max|Δ| = {diff:.3e} mm")
    ok = worst < 1e-3
    print(f"\n最大偏差 {worst:.3e} mm -> {'PASS 数学等价' if ok else 'FAIL 实现不一致'}")
    if not ok:
        sys.exit(1)


def task_trend(frames, args) -> None:
    arms = ["plane_global", "deg0", "deg1", "deg2", "highpass"]
    smooths = ["none"] if args.no_smooth else (
        ["none", "median3"] + (["savgol5"] if HAVE_SCIPY else []))

    # ---------- 阶段 1:压平性(全部帧) ----------
    print("\n" + "=" * 74)
    print(f"阶段 1  压平性(n={len(frames)} 帧,残差单位 mm,越小越平)")
    print("=" * 74)
    print(f"{'臂':<14}{'平滑':<10}{'std':>8}{'p95':>8}{'p99':>8}"
          f"{'行均值std':>10}{'相邻行p99':>11}{'不可拟合行%':>12}")

    flat: Dict[Tuple[str, str], Dict[str, float]] = {}
    for arm in arms:
        sm_list = smooths if arm.startswith("deg") else ["none"]
        for sm in sm_list:
            acc = {k: [] for k in ("std", "p95", "p99", "row_mean_std",
                                   "row_diff_p99")}
            unfit = []
            for _, dep, m, _, _, _, _ in frames:
                if arm.startswith("deg"):
                    r, fit_ok = detrend_rows(dep, m, int(arm[3:]), sm)
                    n_rows = int((m.sum(axis=1) >= MIN_PTS).sum())
                    unfit.append(0.0 if n_rows == 0
                                 else 100.0 * (n_rows - fit_ok.sum()) / n_rows)
                else:
                    r = apply_arm(dep, m, arm)
                    unfit.append(0.0)
                s = flatness_stats(r, m)
                for k in acc:
                    acc[k].append(s[k])
            row = {k: float(np.nanmean(v)) for k, v in acc.items()}
            flat[(arm, sm)] = row
            print(f"{arm:<14}{sm:<10}{row['std']:>8.2f}{row['p95']:>8.2f}"
                  f"{row['p99']:>8.2f}{row['row_mean_std']:>10.2f}"
                  f"{row['row_diff_p99']:>11.2f}{np.mean(unfit):>12.1f}")

    # ---------- 阶段 2:保真性(子集帧,随机多点) ----------
    sub = frames[:args.dent_frames]
    rng = np.random.default_rng(args.seed)
    print("\n" + "=" * 74)
    print(f"阶段 2  保真性:合成凹陷可分性 AUC"
          f"(n={len(sub)} 帧 × {args.n_pos} 个随机位置,mean±std)")
    print("=" * 74)
    print("  注:AUC 在 |残差| 上按凹陷区 vs 掩码内其余像素计算")
    header = f"{'臂':<14}{'平滑':<10}" + "".join(
        f"{f'{w}px/{a}mm':>14}" for w in args.widths for a in args.amps)
    print(header)

    for arm in arms:
        sm_list = smooths if arm.startswith("deg") else ["none"]
        for sm in sm_list:
            # r0(未注入的基线残差)只依赖 帧×臂×平滑,与宽度/深度/位置无关。
            # 之前写在最内层循环里,每帧被重算 n_w*n_a*n_pos 次。
            base = [apply_arm(dep, m, arm, sm) for _, dep, m, _, _, _, _ in sub]

            cells = []
            for w in args.widths:
                for a in args.amps:
                    sx = w / WIDTH_TO_SIGMA
                    sy = sx if args.iso else args.sigma_y
                    margin = int(np.ceil(2.0 * max(sx, sy))) + 2
                    aucs, rejected = [], 0
                    for fi, (_, dep, m, _, _, _, _) in enumerate(sub):
                        r0 = base[fi]
                        for (cx, cy) in sample_positions(m, args.n_pos,
                                                         margin, rng):
                            dep2, dent = inject_dent_at(dep, m, cx, cy,
                                                        sx, sy, a)
                            if dent.sum() < 10:
                                continue
                            # 注入前对照:该处本来就异常的位置作废
                            if float(np.percentile(np.abs(r0[dent]), 95)) > a:
                                rejected += 1
                                continue
                            r = apply_arm(dep2, m, arm, sm)
                            aucs.append(auc_mannwhitney(
                                np.abs(r[dent]), np.abs(r[m & ~dent])))
                    if aucs:
                        cells.append(f"{np.mean(aucs):.3f}±{np.std(aucs):.3f}")
                    else:
                        cells.append("  n/a  ")
            print(f"{arm:<14}{sm:<10}" + "".join(f"{c:>14}" for c in cells))

    print("\n判读:")
    print("  * deg2 与 deg1/deg0/plane_global 在两个阶段都接近")
    print("    -> 二次项(曲率建模)无实质贡献,贡献 2 降级为'逐行倾斜归一化'")
    print("  * deg2 明显更好 -> 曲率建模成立,可保留方法级主张")
    print("  * 平滑臂在难档上明显改善 banding 而不损失 AUC")
    print("    -> 跨行系数正则化可作为独立的方法级贡献")


def task_erosion(frames_by_erode: Dict[int, list]) -> None:
    print("\n" + "=" * 74)
    print("腐蚀敏感度(掩码碎裂度)")
    print("=" * 74)
    print(f"{'erode_px':>9}{'row_w':>9}{'掩码像素':>10}{'可用帧':>8}")
    rows = []
    for e in sorted(frames_by_erode):
        fr = frames_by_erode[e]
        if not fr:
            print(f"{e:>9}{'-- 可用帧太少 --':>27}")
            continue
        rw, mp = [], []
        for _, _, m, _, _, _, _ in fr:
            cnt = m.sum(axis=1)
            cnt = cnt[cnt >= MIN_PTS]
            if cnt.size:
                rw.append(float(np.median(cnt)))
            mp.append(float(m.sum()))
        rows.append((e, np.mean(rw), np.mean(mp)))
        print(f"{e:>9}{np.mean(rw):>9.1f}{np.mean(mp):>10.1f}{len(fr):>8}")

    if len(rows) >= 2:
        es = np.array([r[0] for r in rows], float)
        ws = np.array([r[1] for r in rows], float)
        slope = float(-np.polyfit(es, ws, 1)[0])
        print(f"\n腐蚀敏感度 = {slope:.2f} px/step   (实心凸掩码理论值 ≈ 2.0)")
        print(f"碎裂倍数 = {slope / 2.0:.1f}×")


def task_modeb(frames, radius_mm: float, tol_mm: float) -> None:
    bands = [5.0, 10.0, 20.0, radius_mm, 2 * radius_mm - tol_mm,
             2 * radius_mm + tol_mm]
    labels = ["+5mm", "+10mm", "+20mm", f"+R({radius_mm:.0f})",
              f"+2R-tol({2 * radius_mm - tol_mm:.0f})",
              f"+2R+tol({2 * radius_mm + tol_mm:.0f})"]

    print("\n" + "=" * 74)
    print(f"几何判据 mode-B   阈值扫描   R={radius_mm} mm  tol={tol_mm} mm")
    print("=" * 74)
    print("残差 = 深度 - 逐行拟合的前表面。轮廓内有效像素中超过各阈值的比例。")

    counts = np.zeros(len(bands), np.int64)
    tot_v = 0
    per_frame = [[] for _ in bands]
    excess: List[float] = []

    for name, dep, m, valid, roi, ir, _rgb in frames:
        H, W = dep.shape
        resid = np.full((H, W), np.nan, np.float32)
        cols = np.nonzero(m.any(axis=0))[0]
        if cols.size == 0:
            continue
        x_ref = float(cols.mean())
        rv = solid_silhouette(m) & valid & roi
        for y in range(H):
            xf = np.nonzero(m[y])[0]
            xe = np.nonzero(rv[y])[0]
            if xf.size < MIN_PTS or xe.size == 0:
                continue
            c = _robust_poly_coeffs(xf - x_ref,
                                    dep[y, xf].astype(np.float64), 2)
            resid[y, xe] = (dep[y, xe] - np.polyval(c, xe - x_ref))
        ok = ~np.isnan(resid)
        n_v = int(ok.sum())
        if n_v == 0:
            continue
        tot_v += n_v
        rr = resid[ok]
        for i, b in enumerate(bands):
            n = int((rr > b).sum())
            counts[i] += n
            per_frame[i].append(100.0 * n / n_v)
        far = rr[rr > bands[2]]
        if far.size:
            excess.append(float(np.median(far)))

    print(f"\n{'阈值':<18}{'像素数':>10}{'占轮廓内有效%':>15}"
          f"{'逐帧均值%':>12}{'逐帧std':>10}")
    for i, lab in enumerate(labels):
        pf = per_frame[i]
        print(f"{lab:<18}{counts[i]:>10}"
              f"{100.0 * counts[i] / max(tot_v, 1):>15.3f}"
              f"{np.mean(pf) if pf else 0:>12.3f}"
              f"{np.std(pf) if pf else 0:>10.3f}")
    print(f"\n轮廓内有效像素总数 = {tot_v}   帧数 = {len(frames)}")
    if excess:
        print(f"超过 +20mm 的残差中位数 = {np.median(excess):.1f} mm")
    print("\n对照:红外判据在三档上实测全为 0.00%。若本表在装水档给出明显非零、")
    print("而在铝罐档接近零,即构成'原生红外无法标记穿透类失效'的直接证据。")


def main() -> None:
    ap = argparse.ArgumentParser(description="几何表示探针")
    ap.add_argument("folder")
    ap.add_argument("--bbox", type=int, nargs=4, action="append", required=True,
                    metavar=("X0", "Y0", "X1", "Y1"),
                    help="可重复给,多个带各自算 d0 后取并集")
    ap.add_argument("--task", required=True,
                    choices=["trend", "erosion", "modeb"])
    ap.add_argument("--band_mm", type=float, default=30.0)
    ap.add_argument("--erode_px", type=int, default=3)
    ap.add_argument("--strict_band", action="store_true",
                    help="形态学后重新与深度带求交,排除 CLOSE 填回的带外像素")
    ap.add_argument("--max_frames", type=int, default=140)
    ap.add_argument("--dent_frames", type=int, default=30)
    ap.add_argument("--n_pos", type=int, default=6)
    ap.add_argument("--widths", type=int, nargs="+", default=[6, 12, 23])
    ap.add_argument("--amps", type=float, nargs="+", default=[5.0, 10.0])
    ap.add_argument("--iso", action="store_true", default=True)
    ap.add_argument("--sigma_y", type=float, default=3.0)
    ap.add_argument("--radius_mm", type=float, default=25.3)
    ap.add_argument("--tol_mm", type=float, default=5.0)
    ap.add_argument("--no_smooth", action="store_true",
                    help="只跑 smooth=none。跨行系数平滑已被实测否决,默认可跳过")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    bboxes = [tuple(b) for b in args.bbox]
    print(f"[cfg] folder={args.folder}")
    print(f"[cfg] 分析带 ×{len(bboxes)}: {bboxes}")
    print(f"[cfg] band_mm={args.band_mm} erode_px={args.erode_px} "
          f"max_frames={args.max_frames} scipy={HAVE_SCIPY}")

    if args.task == "erosion":
        by_e = {}
        for e in [0, 1, 2, 3, 5]:
            by_e[e] = load_frames(args.folder, bboxes, args.band_mm, e,
                                  args.max_frames, args.strict_band)
        task_erosion(by_e)
        return

    frames = load_frames(args.folder, bboxes, args.band_mm, args.erode_px,
                         args.max_frames, args.strict_band)
    if not frames:
        sys.exit("FATAL: 没有可用帧")

    if args.task == "trend":
        task_check(frames)          # 先自检再跑,保证结论可信
        task_trend(frames, args)
    elif args.task == "modeb":
        task_modeb(frames, args.radius_mm, args.tol_mm)


if __name__ == "__main__":
    main()
