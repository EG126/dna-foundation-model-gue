"""
跨集重复序列的影响量化（泄漏消融）
==================================

背景
----
GUE 的官方 train/dev/test 划分中，`splice_reconstructed` 子集存在**完全相同的序列**
跨 split 出现：train ∩ test = 195 条，占 test 独立序列的 4.29%（promoter 为 19 条 / 0.32%）。
`data/prepare_data.py` 会报告这个重叠率，但不会删除——因为改动官方划分会让主表的数字无法与
公开基准直接对照。

本脚本回答一个具体问题：**主表的 test 指标里，有多少来自"训练时见过原样序列"？**

做法：保持探针与基线不变（它们仍是在完整 train 上训练的），只把 test 中那些
"原样出现在 train 里"的行剔除，再算一次指标。这衡量的是 test 侧的记忆红利，
不重置训练集。因此它是**部分校正**，会低估问题（真正的泄漏还会通过近邻序列传导）。

输出：`results/leakage_ablation.csv`
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
PROBES = ROOT / "models" / "probes"
EMB = ROOT / "embeddings"
OUT = ROOT / "results" / "leakage_ablation.csv"

TASKS = {
    "promoter": {"n_classes": 2, "positive_label": 1},
    "splice_site": {"n_classes": 3, "positive_label": None},
}


def compute_metrics(y_true: np.ndarray, proba: np.ndarray, classes: np.ndarray, task: str) -> dict:
    """与 `src/probe_eval.py::compute_metrics` 保持完全相同的口径。"""
    meta = TASKS[task]
    y_pred = classes[np.argmax(proba, axis=1)]
    if meta["n_classes"] == 2:
        pos_col = int(np.where(classes == meta["positive_label"])[0][0])
        auc = roc_auc_score(y_true, proba[:, pos_col])
        f1 = f1_score(y_true, y_pred, pos_label=meta["positive_label"])
    else:
        aucs = [roc_auc_score((y_true == c).astype(int), proba[:, i]) for i, c in enumerate(classes)]
        auc = float(np.mean(aucs))
        f1 = f1_score(y_true, y_pred, average="macro")
    return {
        "auc": float(auc),
        "f1": float(f1),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "acc": float(accuracy_score(y_true, y_pred)),
    }


def test_mask(task: str) -> np.ndarray:
    """True = 该 test 行的序列在原样未出现在 train 中（'干净'行）。"""
    train = pd.read_csv(PROC / task / "train.csv")
    test = pd.read_csv(PROC / task / "test.csv")
    train_seqs = set(train["sequence"])
    return ~test["sequence"].isin(train_seqs).to_numpy()


def predict(task: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """返回 {模型名: (proba, classes)}，行序严格对齐 test.csv。"""
    out = {}

    kmer = joblib.load(PROBES / f"kmer_{task}_k6.joblib")
    test = pd.read_csv(PROC / task / "test.csv")
    Xk = kmer["tfidf"].transform(kmer["vectorizer"].transform(test["sequence"].tolist()))
    out["kmer_k6"] = (kmer["clf"].predict_proba(Xk), np.asarray([int(c) for c in kmer["classes"]]))

    # 三个冻结表征模型（均取 mean 池化——主表 dev 选优的配置）
    for model in ("hyena", "dnabert2", "nt500m"):
        probe = joblib.load(PROBES / f"{task}_{model}_mean.joblib")
        Xe = np.load(EMB / f"{model}_mean_{task}_test.npy")
        out[f"{model}_mean"] = (
            probe["clf"].predict_proba(probe["scaler"].transform(Xe)),
            np.asarray([int(c) for c in probe["classes"]]),
        )
    return out


def main() -> int:
    ap = argparse.ArgumentParser(
        description="量化 train/test 重复序列对指标的影响（只删重复的 test 行，train 不动）；"
                    "需要 data/processed/")
    ap.parse_args()

    rows = []
    for task in TASKS:
        test = pd.read_csv(PROC / task / "test.csv")
        y = test["label"].to_numpy()
        clean = test_mask(task)
        n_dup = int((~clean).sum())
        print(f"\n[{task}] test n={len(test)}，其中原样出现在 train 的 {n_dup} 条"
              f"（{n_dup / len(test) * 100:.2f}%），干净子集 n={int(clean.sum())}")

        preds = predict(task)
        for model, (proba, classes) in preds.items():
            full = compute_metrics(y, proba, classes, task)
            clean_m = compute_metrics(y[clean], proba[clean], classes, task)
            rows.append({
                "task": task,
                "model": model,
                "n_test": len(y),
                "n_clean": int(clean.sum()),
                "n_dup_rows": n_dup,
                "dup_pct": round(n_dup / len(y) * 100, 4),
                **{f"full_{k}": round(v, 6) for k, v in full.items()},
                **{f"clean_{k}": round(v, 6) for k, v in clean_m.items()},
                "delta_auc_from_dup": round(full["auc"] - clean_m["auc"], 6),
                "delta_f1_from_dup": round(full["f1"] - clean_m["f1"], 6),
            })
            print(f"   {model:15s} AUC {full['auc']:.4f} → {clean_m['auc']:.4f} "
                  f"(重复贡献 {full['auc'] - clean_m['auc']:+.4f})   "
                  f"F1 {full['f1']:.4f} → {clean_m['f1']:.4f}")

    df = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"\n→ {OUT}")

    # 关键量：剔除重复后，最佳冻结表征相对 k-mer 的增益还剩多少
    print("\n[剔除重复后仍成立的结论]")
    for task in TASKS:
        sub = df[df.task == task].set_index("model")
        best = sub["clean_auc"].drop("kmer_k6").idxmax()
        d_full = sub.loc[best, "full_auc"] - sub.loc["kmer_k6", "full_auc"]
        d_clean = sub.loc[best, "clean_auc"] - sub.loc["kmer_k6", "clean_auc"]
        print(f"  {task:11s} 最佳={best:14s} ΔAUC: 全量 {d_full:+.4f} → 去重后 {d_clean:+.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
