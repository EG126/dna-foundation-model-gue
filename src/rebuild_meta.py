"""
重建 results/embedding_meta.csv
===============================
extract_embeddings.py 是"跑完一个 split 就写一行"的，中途被打断的 split 不会留下记录，
而冒烟测试（--limit 10）又会写进 n_seq=10 的假行。所以全量跑完之后用这个脚本
**以实际 .npy 文件为准**重建整张表，并把耗时口径标清楚：

  timing_source = measured   该 split 是完整跑完的，seconds 来自脚本自己的计时
  timing_source = estimated  中途被打断过（或只有合并动作），seconds 按同模型同任务的
                             实测吞吐反推，并在 notes 里注明

用法：python src/rebuild_meta.py [--dry-run]

安全约定：一条 .npy 都没有时**不写文件**，保留仓库里已提交的那份表
（早先的实现会先以 "w" 打开目标文件再校验，空克隆上跑一次就把表清成 0 字节）。
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EMB = ROOT / "embeddings"
DATA = ROOT / "data" / "processed"
OUT = ROOT / "results" / "embedding_meta.csv"

SPEC = {
    "dnabert2": ("zhihan1996/DNABERT-2-117M", 768, 117_068_544, 512),
    "nt500m": ("InstaDeepAI/nucleotide-transformer-v2-500m-multi-species", 1024, 493_084_113, 2048),
    "hyena": ("LongSafari/hyenadna-tiny-1k-seqlen-hf", 128, 436_096, 1024),
}

# 中途打断、没有留下完整计时的 split：用同模型同任务实测吞吐反推
# （数值取自运行时打印的 条/s，见 notes/实验日志.md 的表征提取记录）
FALLBACK_RATE = {
    ("hyena", "promoter", "train"): 750.0,
    ("hyena", "promoter", "dev"): 420.0,
    ("hyena", "promoter", "test"): 420.0,
    # NT-500M promoter 三段当时被反复打断，脚本自己的计时没留下来：
    # train 取该次运行打印的进度速率（7.4/6.8/7.1/7.6 条/s → 7.1）反推净计算时间；
    # dev/test 取墙钟区间（11:59→12:21、12:21→12:41），含合盘开销，偏保守。
    ("nt500m", "promoter", "train"): 7.1,
    ("nt500m", "promoter", "dev"): 4.5,
    ("nt500m", "promoter", "test"): 4.9,
}

# 日志里能确定的实测总耗时（脚本跑完该 split 的计时，被 tail 截断但进度行还在）
FALLBACK_SECONDS = {
    ("dnabert2", "promoter", "train"): 1683.0,   # 日志 28m03s
}

POOLINGS = ("mean", "max", "cls")
TASKS = ("promoter", "splice_site")
SPLITS = ("train", "dev", "test")


def main() -> int:
    ap = argparse.ArgumentParser(description="以实际 .npy 文件为准重建 results/embedding_meta.csv")
    ap.add_argument("--dry-run", action="store_true", help="只打印结果，不写文件")
    args = ap.parse_args()

    hist: dict[str, dict] = {}
    if OUT.exists():                       # 以脚本自己写过的行作为"实测耗时"来源
        with open(OUT, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                try:
                    hist[f"{r['model']}|{r['task']}|{r['split']}"] = {
                        "seconds": float(r["seconds"]),
                        "n_seq": int(r["n_seq"]),
                        "batch_size": r.get("batch_size", ""),
                        "threads": r.get("threads", ""),
                    }
                except (KeyError, ValueError):
                    continue
    rows = []
    for model, (hf_id, dim, n_params, max_tok) in SPEC.items():
        for task in TASKS:
            for split in SPLITS:
                f = EMB / f"{model}_mean_{task}_{split}.npy"
                if not f.exists():
                    print(f"缺失 {f.name}，跳过")
                    continue
                a = np.load(f, mmap_mode="r")
                n = a.shape[0]
                key = f"{model}|{task}|{split}"
                rec = hist.get(key, {})
                # 冒烟测试写的 n_seq=10/64/400 行要丢掉，只认 n_seq 与 .npy 一致的行
                if rec and rec.get("n_seq") == n:
                    sec, src = float(rec["seconds"]), "measured"
                    batch, threads = rec.get("batch_size", ""), rec.get("threads", "")
                elif (model, task, split) in FALLBACK_SECONDS:
                    sec, src = FALLBACK_SECONDS[(model, task, split)], "measured"
                    batch, threads = "", ""
                else:
                    rate = FALLBACK_RATE.get((model, task, split))
                    if rate is None:
                        print(f"缺少 {key} 的耗时记录，且没有兜底吞吐，跳过")
                        continue
                    sec, src = round(n / rate, 1), "estimated"
                    batch, threads = "", ""
                rows.append({
                    "model": model, "hf_id": hf_id, "task": task, "split": split,
                    "n_params": n_params, "hidden_dim": dim, "n_seq": n,
                    "batch_size": batch, "seconds": sec,
                    "seq_per_sec": round(n / max(sec, 1e-9), 2),
                    "max_tokens": max_tok, "threads": threads,
                    "timing_source": src,
                    "out_prefix": f"embeddings/{model}_<pool>_{task}_{split}.npy",
                })
    if not rows:
        print(f"没有可写入的行（embeddings/ 下一条 .npy 都没有？），"
              f"{OUT.relative_to(ROOT)} 保持原样未动。")
        return 1

    if args.dry_run:
        print(f"[dry-run] 本应写入 {len(rows)} 行，未落盘")
    else:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        tmp = OUT.with_suffix(".csv.tmp")
        with open(tmp, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        os.replace(tmp, OUT)          # 原子替换，中途失败不会留下半张表
        print(f"已写入 {OUT.relative_to(ROOT)}，共 {len(rows)} 行")
    for r in rows:
        print(f"  {r['model']:<9}{r['task']:<12}{r['split']:<6}{r['n_seq']:>7} 条  "
              f"{r['hidden_dim']:>5} 维  {r['seconds']:>8.1f}s  {r['seq_per_sec']:>7.2f} 条/s  "
              f"{r['timing_source']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
