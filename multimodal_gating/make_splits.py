"""
----
    python make_splits.py --root dataset --src bottle --dry-run
    python make_splits.py --root dataset --src bottle
    python make_splits.py --root dataset --src bottle --mode copy --force
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# fill_state -> 目标类别目录名。改这里就能改映射。
FILL_STATE_TO_CATEGORY: Dict[str, str] = {
    "water": "bottle_water",
    "empty": "bottle_empty",
}

# 需要一起搬运的模态子目录。脚本会自动检测哪些实际存在。
MODALITY_DIRS: Tuple[str, ...] = ("rgb", "rgb_native", "depth", "ir", "valid")

# 用于共线性体检的数值列
NUMERIC_COLS: Tuple[str, ...] = ("distance_mm", "invalid_pct", "depth_median_mm")


# 工具

def sha256_of_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def git_commit(cwd: Path) -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(cwd), capture_output=True, text=True, timeout=10,
        )
        if out.returncode != 0:
            return "NOT_A_GIT_REPO"
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(cwd), capture_output=True, text=True, timeout=10,
        )
        suffix = "-dirty" if dirty.stdout.strip() else ""
        return out.stdout.strip() + suffix
    except (OSError, subprocess.SubprocessError):
        return "GIT_UNAVAILABLE"


def summarise(values: List[float]) -> Dict[str, float]:
    if not values:
        return {"n": 0, "mean": float("nan"), "min": float("nan"), "max": float("nan")}
    n = len(values)
    mean = sum(values) / n
    var = sum((v - mean) ** 2 for v in values) / n
    return {
        "n": n,
        "mean": mean,
        "std": var ** 0.5,
        "min": min(values),
        "max": max(values),
    }


def place_file(src: Path, dst: Path, mode: str) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if mode == "copy":
        shutil.copy2(src, dst)
        return "copy"
    try:
        os.link(src, dst)          # NTFS/ext4 硬链接，无需管理员权限
        return "link"
    except (OSError, NotImplementedError):
        shutil.copy2(src, dst)     # 跨盘 / FS 不支持 -> 回退
        return "copy"


# 主流程

def load_metadata(meta_path: Path) -> Tuple[List[str], List[Dict[str, str]]]:
    with meta_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise SystemExit(f"FATAL: {meta_path} 没有表头")
        fieldnames = list(reader.fieldnames)
        rows = [r for r in reader if any((v or "").strip() for v in r.values())]
    return fieldnames, rows


def audit_source(rows: List[Dict[str, str]]) -> None:
    print("=" * 72)
    print("源数据体检")
    print("=" * 72)

    fs_counts = Counter((r.get("fill_state") or "<EMPTY>").strip() for r in rows)
    print(f"\n总帧数: {len(rows)}")
    print("fill_state 分布:")
    for k, v in sorted(fs_counts.items()):
        mapped = FILL_STATE_TO_CATEGORY.get(k, "!! 未映射 !!")
        print(f"  {k:<12} {v:>5}  -> {mapped}")

    # --- session × fill_state 交叉表（检查采集时段与液体状态是否共线）---
    print("\nsession_id × fill_state 交叉表:")
    cross: Dict[str, Counter] = defaultdict(Counter)
    for r in rows:
        cross[(r.get("session_id") or "<EMPTY>").strip()][
            (r.get("fill_state") or "<EMPTY>").strip()
        ] += 1
    states = sorted(fs_counts)
    header = f"  {'session_id':<20}" + "".join(f"{s:>10}" for s in states)
    print(header)
    print("  " + "-" * (len(header) - 2))
    collinear = True
    for sid in sorted(cross):
        line = f"  {sid:<20}" + "".join(f"{cross[sid][s]:>10}" for s in states)
        print(line)
        if sum(1 for s in states if cross[sid][s] > 0) > 1:
            collinear = False
    if collinear and len(cross) > 1:
        print("\n  [!] 每个 session 只含单一 fill_state —— 液体状态与采集时段完全共线。")
        print("      热漂移/三脚架位移是 fill_state 差异的替代解释，需写进 limitation。")
    else:
        print("\n  [ok] 至少有 session 跨越多个 fill_state，共线性部分缓解。")

    # --- 逐 session 数值稳定性（三脚架有没有被碰 / 有没有漂移）---
    print("\n逐 session 数值稳定性:")
    per_sid: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        sid = (r.get("session_id") or "<EMPTY>").strip()
        for col in NUMERIC_COLS:
            raw = (r.get(col) or "").strip()
            if raw:
                try:
                    per_sid[sid][col].append(float(raw))
                except ValueError:
                    pass
    for sid in sorted(per_sid):
        parts = []
        for col in NUMERIC_COLS:
            s = summarise(per_sid[sid][col])
            if s["n"]:
                parts.append(f"{col}={s['mean']:.2f}±{s['std']:.2f}")
        print(f"  {sid:<20} n={len(per_sid[sid][NUMERIC_COLS[0]]):>4}  " + "  ".join(parts))
    print("\n  -> 若各 session 的 depth_median_mm 差异 > 2mm，说明装置在采集间发生位移，")
    print("     这会与 fill_state 混淆，必须记录。")


def detect_modalities(src_dir: Path, sample_rel: str) -> List[str]:
    rel = Path(sample_rel)
    split_label = rel.parent          # 例如 train/good
    fname = rel.name
    present = []
    for m in MODALITY_DIRS:
        if (src_dir / split_label / m / fname).is_file():
            present.append(m)
    return present


def main() -> None:
    ap = argparse.ArgumentParser(description="按 fill_state 拆分 bottle 数据集")
    ap.add_argument("--root", default="dataset", help="数据集根目录")
    ap.add_argument("--src", default="bottle", help="待拆分的源类别目录名")
    ap.add_argument("--mode", choices=["link", "copy"], default="link",
                    help="link=硬链接(默认,零开销); copy=物理复制")
    ap.add_argument("--dry-run", action="store_true", help="只体检和打印计划,不写任何文件")
    ap.add_argument("--force", action="store_true", help="允许覆盖已存在的目标类别目录")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    src_dir = root / args.src
    meta_path = src_dir / "metadata.csv"

    if not meta_path.is_file():
        raise SystemExit(f"FATAL: 找不到 {meta_path}")

    fieldnames, rows = load_metadata(meta_path)
    print(f"源: {src_dir}")
    print(f"metadata.csv sha256: {sha256_of_file(meta_path)}")
    print(f"列: {fieldnames}\n")

    if "fill_state" not in fieldnames:
        raise SystemExit("FATAL: metadata.csv 没有 fill_state 列,无法按液体状态拆分")
    if "filename" not in fieldnames:
        raise SystemExit("FATAL: metadata.csv 没有 filename 列")

    audit_source(rows)

    # --- 校验所有 fill_state 都有映射 ---
    unmapped = sorted({(r.get("fill_state") or "").strip() for r in rows}
                      - set(FILL_STATE_TO_CATEGORY))
    if unmapped:
        raise SystemExit(
            f"\nFATAL: 以下 fill_state 没有映射到类别: {unmapped}\n"
            f"请编辑脚本顶部的 FILL_STATE_TO_CATEGORY 后重跑。"
            f"(绝不静默丢弃任何一帧)"
        )

    # --- 探测模态 ---
    modalities = detect_modalities(src_dir, rows[0]["filename"])
    if not modalities:
        raise SystemExit(f"FATAL: 在 {src_dir} 下找不到任何模态子目录 {MODALITY_DIRS}")
    missing = [m for m in MODALITY_DIRS if m not in modalities]
    print("\n" + "=" * 72)
    print(f"检测到模态: {modalities}")
    if missing:
        print(f"未检测到(将跳过): {missing}")
    print("=" * 72)

    # --- 分组 ---
    by_cat: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for r in rows:
        by_cat[FILL_STATE_TO_CATEGORY[(r.get("fill_state") or "").strip()]].append(r)

    print("\n拆分计划:")
    for cat in sorted(by_cat):
        print(f"  {cat:<16} {len(by_cat[cat]):>5} 帧 × {len(modalities)} 模态 "
              f"= {len(by_cat[cat]) * len(modalities):>6} 个文件")

    if args.dry_run:
        print("\n[--dry-run] 未写入任何文件。确认无误后去掉 --dry-run 重跑。")
        return

    # --- 目标目录存在性检查 ---
    for cat in by_cat:
        dst = root / cat
        if dst.exists() and not args.force:
            raise SystemExit(
                f"\nFATAL: {dst} 已存在。加 --force 覆盖,或先手动删除。\n"
                f"(拒绝静默覆盖:目标目录可能已经包含你手工加过的标注)"
            )

    # --- 执行 ---
    print("\n" + "=" * 72)
    print("执行拆分")
    print("=" * 72)
    method_counter: Counter = Counter()
    written: Dict[str, List[Dict[str, str]]] = defaultdict(list)

    for cat, cat_rows in sorted(by_cat.items()):
        dst_dir = root / cat
        if dst_dir.exists() and args.force:
            shutil.rmtree(dst_dir)
        for r in cat_rows:
            rel = Path(r["filename"])              # 例如 train/good/0000.png
            split_label, fname = rel.parent, rel.name
            for m in modalities:
                src_f = src_dir / split_label / m / fname
                if not src_f.is_file():
                    raise SystemExit(f"FATAL: 缺文件 {src_f} (metadata 与磁盘不一致)")
                dst_f = dst_dir / split_label / m / fname
                method_counter[place_file(src_f, dst_f, args.mode)] += 1

            new_row = dict(r)
            new_row["source_category"] = args.src
            new_row["source_filename"] = r["filename"]
            written[cat].append(new_row)

        # --- 每类别写自己的 metadata.csv ---
        out_fields = fieldnames + ["source_category", "source_filename"]
        out_meta = dst_dir / "metadata.csv"
        with out_meta.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=out_fields)
            w.writeheader()
            w.writerows(written[cat])

        # --- session JSON 一并复制过去 ---
        sids = {(r.get("session_id") or "").strip() for r in cat_rows}
        for j in src_dir.glob("session_*.json"):
            if any(s and s in j.name for s in sids):
                shutil.copy2(j, dst_dir / j.name)

        print(f"  {cat:<16} 写出 {len(cat_rows)} 帧, metadata.csv {len(written[cat])} 行")

    print(f"\n文件放置方式统计: {dict(method_counter)}")

    # -----------------------------------------------------------------------
    # 验证（拆完必须自证）
    # -----------------------------------------------------------------------
    print("\n" + "=" * 72)
    print("验证")
    print("=" * 72)
    ok = True

    # V1 帧数守恒
    total_out = sum(len(v) for v in written.values())
    print(f"V1 帧数守恒: 源 {len(rows)} == 输出 {total_out} ... "
          f"{'OK' if total_out == len(rows) else 'FAIL'}")
    ok &= (total_out == len(rows))

    # V2 无重叠
    seen: Dict[str, str] = {}
    dup = []
    for cat, rs in written.items():
        for r in rs:
            key = r["source_filename"]
            if key in seen:
                dup.append((key, seen[key], cat))
            seen[key] = cat
    print(f"V2 类别间无重复帧: {len(dup)} 个重复 ... {'OK' if not dup else 'FAIL'}")
    if dup:
        for d in dup[:5]:
            print(f"    {d}")
    ok &= not dup

    # V3 每帧每模态文件都在，且大小一致
    bad = []
    for cat, rs in written.items():
        for r in rs:
            rel = Path(r["source_filename"])
            for m in modalities:
                s = src_dir / rel.parent / m / rel.name
                d = root / cat / rel.parent / m / rel.name
                if not d.is_file():
                    bad.append(("missing", str(d)))
                elif d.stat().st_size != s.stat().st_size:
                    bad.append(("size-mismatch", str(d)))
    print(f"V3 文件完整性(存在+大小): {len(bad)} 个问题 ... {'OK' if not bad else 'FAIL'}")
    for b in bad[:5]:
        print(f"    {b}")
    ok &= not bad

    # V4 内容抽检 sha256（每类别每模态抽 3 帧）
    checked = mismatched = 0
    for cat, rs in written.items():
        for r in rs[:: max(1, len(rs) // 3)][:3]:
            rel = Path(r["source_filename"])
            for m in modalities:
                s = src_dir / rel.parent / m / rel.name
                d = root / cat / rel.parent / m / rel.name
                checked += 1
                if sha256_of_file(s) != sha256_of_file(d):
                    mismatched += 1
    print(f"V4 内容 sha256 抽检: {checked} 个文件, {mismatched} 个不一致 ... "
          f"{'OK' if not mismatched else 'FAIL'}")
    ok &= not mismatched

    # V5 每类别只含单一 fill_state
    for cat, rs in written.items():
        states = {(r.get("fill_state") or "").strip() for r in rs}
        good = len(states) == 1
        print(f"V5 {cat} fill_state 唯一性: {sorted(states)} ... "
              f"{'OK' if good else 'FAIL'}")
        ok &= good

    # V6 源目录未被修改
    print(f"V6 源 metadata.csv sha256 (拆分后复检): {sha256_of_file(meta_path)}")
    print("    -> 应与本文开头打印的一致；不一致说明脚本动了源目录，是严重 bug")

    # -----------------------------------------------------------------------
    # manifest
    # -----------------------------------------------------------------------
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "script": Path(__file__).name,
        "argv": sys.argv,
        "git_commit": git_commit(root.parent),
        "source_category": args.src,
        "source_metadata_sha256": sha256_of_file(meta_path),
        "fill_state_to_category": FILL_STATE_TO_CATEGORY,
        "modalities": modalities,
        "mode": args.mode,
        "placement_methods": dict(method_counter),
        "counts": {c: len(v) for c, v in written.items()},
        "verification_passed": bool(ok),
    }
    for cat in written:
        mf = root / cat / "split_manifest.json"
        with mf.open("w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"\nmanifest 已写入各类别目录: split_manifest.json")
    print(f"git commit: {manifest['git_commit']}")

    print("\n" + "=" * 72)
    print(f"结果: {'PASS — 拆分完成且全部校验通过' if ok else 'FAIL — 有校验未通过,不要使用产物'}")
    print("=" * 72)
    if not ok:
        sys.exit(1)

    print("\n下一步:")
    print("  1. python pick_boxes.py dataset/bottle_water/train/good   # 只框标签以上的透明直筒段")
    print("  2. python pick_boxes.py dataset/bottle_empty/train/good")
    print("  3. python check_capture.py dataset/bottle_water/train/good  --bbox <...>")
    print("  4. python check_capture.py dataset/bottle_empty/train/good  --bbox <...>")
    print("  5. dataset/bottle/ 保持原样不要删 —— 它是唯一的原始记录")


if __name__ == "__main__":
    main()
