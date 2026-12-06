"""
GUE 启动子识别 / 剪接位点预测 —— 数据准备脚本

功能：
  1. 读取 data/raw/<task>/ 下的原始文件（.parquet 优先，回退 .csv）
  2. 统一输出 data/processed/<task>/{train,dev,test}.csv，仅含 sequence,label 两列
  3. 数据体检：每类样本数、序列长度分布、空序列、重复序列、训练/测试序列重叠（泄漏检查）
  4. 全部结果打印到 stdout，并写出 data/processed/_report.json 供 EDA 使用

用法：
  python data/prepare_data.py                # 全量处理
  python data/prepare_data.py --sample-frac 0.1   # 按分层抽样取 10%（调试用）
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
SPLITS = ("train", "dev", "test")
TASKS = ("promoter", "splice_site")
REQUIRED_COLS = ["sequence", "label"]

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"


# --------------------------------------------------------------------------- #
# 读取
# --------------------------------------------------------------------------- #
def load_split(task: str, split: str) -> pd.DataFrame:
    """读取单个 split，优先 parquet，回退 csv。"""
    base = RAW_DIR / task / split
    for suffix, reader in ((".parquet", pd.read_parquet), (".csv", pd.read_csv)):
        path = base.with_suffix(suffix)
        if path.exists():
            df = reader(path)
            break
    else:
        raise FileNotFoundError(f"找不到 {base}.parquet 或 .csv，请先下载原始数据")

    # 列名规范化：官方格式为 "sequence, label"（表头可能带空格）
    df.columns = [str(c).strip().lower() for c in df.columns]
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name} 缺少列 {missing}，实际列：{list(df.columns)}")

    df = df[REQUIRED_COLS].copy()
    df["sequence"] = df["sequence"].astype(str).str.strip().str.upper()
    df["label"] = df["label"].astype(int)
    return df


# --------------------------------------------------------------------------- #
# 体检
# --------------------------------------------------------------------------- #
def describe_lengths(lengths: pd.Series) -> dict:
    q = lengths.quantile([0.25, 0.5, 0.75]).to_dict()
    return {
        "min": int(lengths.min()),
        "p25": float(q[0.25]),
        "median": float(q[0.5]),
        "p75": float(q[0.75]),
        "max": int(lengths.max()),
        "mean": round(float(lengths.mean()), 2),
        "std": round(float(lengths.std()), 2),
        "unique_lengths": int(lengths.nunique()),
    }


def clean_splits(splits: dict[str, pd.DataFrame], drop_invalid: bool,
                 dedup: bool) -> tuple[dict[str, pd.DataFrame], dict]:
    """清洗：丢弃空序列、（可选）丢弃含非 ACGT 字符的序列、（可选）split 内去重。"""
    log: dict = {}
    cleaned: dict[str, pd.DataFrame] = {}
    for split, df in splits.items():
        before = len(df)
        df = df[df["sequence"].str.len() > 0]
        n_empty = before - len(df)
        n_invalid = 0
        if drop_invalid:
            mask_bad = df["sequence"].str.contains(r"[^ACGT]", regex=True)
            n_invalid = int(mask_bad.sum())
            df = df[~mask_bad]
        n_dup = 0
        if dedup:
            n_dup = int(df["sequence"].duplicated().sum())
            df = df.drop_duplicates(subset="sequence", keep="first")
        cleaned[split] = df.reset_index(drop=True)
        log[split] = {"before": before, "removed_empty": int(n_empty),
                      "removed_invalid": int(n_invalid), "removed_dup": int(n_dup),
                      "after": len(df)}
    return cleaned, log


def check_task(task: str, splits: dict[str, pd.DataFrame], sample_frac: float) -> dict:
    print("=" * 78)
    print(f"任务：{task}")
    print("=" * 78)

    report: dict = {"task": task, "sample_frac": sample_frac, "splits": {}}

    for split, df in splits.items():
        n = len(df)
        lengths = df["sequence"].str.len()
        empty = int((lengths == 0).sum())
        invalid = int(df["sequence"].str.contains(r"[^ACGT]", regex=True).sum())
        dup_in_split = int(df["sequence"].duplicated().sum())
        label_counts = df["label"].value_counts().sort_index().to_dict()

        print(f"\n[{split}] 样本数 = {n}")
        print(f"  各类样本数：{ {int(k): int(v) for k, v in label_counts.items()} }")
        if n:
            ratios = {int(k): round(v / n * 100, 2) for k, v in label_counts.items()}
            print(f"  类别占比(%)：{ratios}")
        print(f"  序列长度分布：{describe_lengths(lengths)}")
        print(f"  空序列：{empty} 条 | 含非 ACGT 字符的序列：{invalid} 条 | 本 split 内重复序列：{dup_in_split} 条")

        report["splits"][split] = {
            "n": n,
            "label_counts": {int(k): int(v) for k, v in label_counts.items()},
            "length": describe_lengths(lengths) if n else {},
            "empty": empty,
            "invalid_chars": invalid,
            "dup_within": dup_in_split,
        }

    # ---------------- 数据泄漏检查（训练/测试序列重叠） ---------------- #
    print("\n[数据泄漏检查] 按完整序列字符串比对（区分大小写已统一为大写）")
    leak: dict = {}
    train_seq = set(splits["train"]["sequence"])
    for other in ("dev", "test"):
        other_seq = set(splits[other]["sequence"])
        overlap = train_seq & other_seq
        denom = max(len(other_seq), 1)
        rate = len(overlap) / denom * 100
        print(f"  train ∩ {other} = {len(overlap)} 条  (占 {other} 独立序列的 {rate:.3f}%)")
        leak[other] = {"overlap_rows": len(overlap), "rate_pct": round(rate, 4)}

    # 同一序列出现在 train 中且标签不一致 —— 属于矛盾标注
    all_seqs = pd.concat(splits.values(), ignore_index=True)
    conflict = all_seqs.groupby("sequence")["label"].nunique()
    n_conflict = int((conflict > 1).sum())
    print(f"  跨 split 标签冲突的序列（同序列多种标签）：{n_conflict} 条")
    leak["label_conflict_sequences"] = n_conflict

    # 跨 split 完全重复样本（序列+标签均相同）
    merged = all_seqs.drop_duplicates()
    dup_all = len(all_seqs) - len(merged)
    print(f"  全体数据中重复行（序列+标签完全相同）：{dup_all} 条")
    leak["dup_all_splits"] = int(dup_all)
    report["leakage"] = leak
    return report


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def main() -> int:
    parser = argparse.ArgumentParser(description="GUE 数据统一与体检")
    parser.add_argument("--sample-frac", type=float, default=1.0,
                        help="分层抽样比例（默认 1.0 即全量），用固定种子保证可复现")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--keep-invalid", action="store_true",
                        help="保留含非 ACGT 字符（如 N）的序列，默认丢弃")
    parser.add_argument("--dedup", action="store_true",
                        help="对每个 split 按序列去重，默认保留原始重复")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    PROC_DIR.mkdir(parents=True, exist_ok=True)
    all_reports = []

    for task in TASKS:
        splits = {s: load_split(task, s) for s in SPLITS}

        # 清洗（空序列 / 非 ACGT / 可选去重）
        splits, clean_log = clean_splits(splits, drop_invalid=not args.keep_invalid,
                                         dedup=args.dedup)
        print("=" * 78)
        print(f"清洗记录：{task}")
        for s, info in clean_log.items():
            removed = info["before"] - info["after"]
            print(f"  {s:<5} {info['before']:>6} -> {info['after']:>6} 行 "
                  f"(空序列 -{info['removed_empty']}, 非 ACGT -{info['removed_invalid']}, "
                  f"重复 -{info['removed_dup']}；共移除 {removed})")

        # 可选分层抽样（保持类别比例），种子固定
        if args.sample_frac < 1.0:
            rng = np.random.default_rng(args.seed)
            for s, df in splits.items():
                idx = []
                for _, grp in df.groupby("label"):
                    k = max(1, int(round(len(grp) * args.sample_frac)))
                    idx.extend(rng.choice(grp.index.to_numpy(), size=k, replace=False).tolist())
                splits[s] = df.loc[sorted(idx)].reset_index(drop=True)

        report = check_task(task, splits, args.sample_frac)
        report["cleaning"] = clean_log

        out_dir = PROC_DIR / task
        out_dir.mkdir(parents=True, exist_ok=True)
        for s, df in splits.items():
            out = out_dir / f"{s}.csv"
            df.to_csv(out, index=False, encoding="utf-8")
            print(f"  -> 写出 {out.relative_to(ROOT)}  ({len(df)} 行)")
        report["files"] = {s: f"data/processed/{task}/{s}.csv" for s in SPLITS}
        all_reports.append(report)

    # 汇总
    print("\n" + "=" * 78)
    print("汇总")
    print("=" * 78)
    for r in all_reports:
        total = sum(v["n"] for v in r["splits"].values())
        print(f"  {r['task']:<12} 总计 {total:>7,} 条 | "
              f"train {r['splits']['train']['n']:,} / dev {r['splits']['dev']['n']:,} / "
              f"test {r['splits']['test']['n']:,}")

    report_path = PROC_DIR / "_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump({"seed": args.seed, "tasks": all_reports}, f, ensure_ascii=False, indent=2)
    print(f"\n体检报告已写出：{report_path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
