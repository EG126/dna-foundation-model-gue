"""
表征文件自检
=============
全量跑完后核对 embeddings/ 下每个 .npy 是否可用：
  - 形状 (N, hidden) 与模型规格一致；dtype 为 float32
  - 无 NaN / Inf；not all-zero（防止某一层加载错、输出全 0）
  - 行数与该 task/split 的 csv 行数一致（顺序按原行号还原，不能错位）
  - 标签文件与数据源 label 列逐一相同
  - 三种池化之间的相关性（mean 与 cls 相关性过高说明池化没起作用；过低说明可能有 bug）

用法：
  python src/verify_embeddings.py
退出码非 0 表示有问题，可直接接在 pipeline 后面。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EMB = ROOT / "embeddings"
DATA = ROOT / "data" / "processed"

SPEC = {"dnabert2": 768, "nt500m": 1024, "hyena": 128}
POOLINGS = ("mean", "max", "cls")
TASKS = ("promoter", "splice_site")
SPLITS = ("train", "dev", "test")


def main() -> int:
    ap = argparse.ArgumentParser(
        description="校验 embeddings/*.npy 的形状 / NaN / 标签对齐；需要 embeddings/ 与 data/processed/")
    ap.parse_args()

    problems: list[str] = []
    print(f"{'文件':<46}{'shape':>16}  {'均值':>8}{'标准差':>8}{'有限':>6}")
    print("-" * 88)
    for model, dim in SPEC.items():
        for task in TASKS:
            for split in SPLITS:
                n_expect = len(pd.read_csv(DATA / task / f"{split}.csv"))
                y_src = pd.read_csv(DATA / task / f"{split}.csv")["label"].to_numpy()
                buckets = {}
                for pool in POOLINGS:
                    f = EMB / f"{model}_{pool}_{task}_{split}.npy"
                    if not f.exists():
                        problems.append(f"缺失 {f.name}")
                        continue
                    a = np.load(f)
                    ok_shape = a.shape == (n_expect, dim)
                    ok_dtype = a.dtype == np.float32
                    ok_finite = bool(np.isfinite(a).all())
                    ok_var = float(a.std()) > 1e-6
                    if not ok_shape:
                        problems.append(f"{f.name} 形状 {a.shape} != {(n_expect, dim)}")
                    if not ok_dtype:
                        problems.append(f"{f.name} dtype={a.dtype}")
                    if not ok_finite:
                        problems.append(f"{f.name} 含 NaN/Inf")
                    if not ok_var:
                        problems.append(f"{f.name} 方差为 0")
                    print(f"{f.name:<46}{str(a.shape):>16}  {a.mean():8.3f}{a.std():8.3f}"
                          f"{'是' if ok_finite else '否':>6}")
                    buckets[pool] = a

                    lf = EMB / f"{model}_{pool}_{task}_{split}_labels.npy"
                    if not lf.exists():
                        problems.append(f"缺失 {lf.name}")
                    else:
                        y = np.load(lf)
                        if not np.array_equal(y, y_src):
                            problems.append(f"{lf.name} 标签与 {task}/{split}.csv 不一致")

                # 池化之间不该完全共线
                if len(buckets) == 3:
                    m, mx, c = buckets["mean"], buckets["max"], buckets["cls"]
                    r_mm = np.corrcoef(m[:, 0], mx[:, 0])[0, 1]
                    r_mc = np.corrcoef(m[:, 0], c[:, 0])[0, 1]
                    print(f"  └ 池化一致性（第 0 维皮尔逊）mean~max={r_mm:.3f} mean~cls={r_mc:.3f}")
                    if not np.isfinite(r_mm) or abs(r_mm) > 0.999:
                        problems.append(f"{model}/{task}/{split} mean 与 max 几乎相同，疑似都取了同一张量")
                    if not np.isfinite(r_mc) or abs(r_mc) > 0.999:
                        problems.append(f"{model}/{task}/{split} mean 与 cls 几乎相同，疑似错取列")
    print()
    if problems:
        print(f"发现 {len(problems)} 个问题：")
        for p in problems:
            print("  ✗", p)
        return 1
    print("全部通过：形状 / dtype / 有限性 / 标签对齐 / 池化区分度 均正常。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
