"""
探针 + k-mer 基线的概率平均集成
==============================

动机
----
主表的 `pred_agreement_pct` 显示：剪接任务上 DNABERT-2 探针与 k-mer 基线的**预测只有 51.4% 一致**。
两个模型犯的错几乎不重叠 —— 这正是集成能起作用的信号（一个偏位置敏感的局部基序，
一个偏全局碱基组成）。

做法（避免又造一个泄漏）
------------------------
1. 权重 w 表示"冻结探针的权重"，w=0 即纯 k-mer，w=1 即纯探针；
2. **w 只在 dev 上选**，test 只用来报数——用 test 挑权重等于给自己造一个新泄漏；
3. 指标口径复用 `src/probe_eval.py::compute_metrics`，与主表逐位一致；
4. 三个冻结模型（HyenaDNA / DNABERT-2 / NT-500M，均 mean 池化）各做一次，
   回答"集成收益是否只对某个模型成立"。

输出
----
  results/ensemble_metrics.csv     每个 (task, model) 的 dev/test 指标与选中权重
  figures/ensemble_curve.png       dev/test AUC 随 w 的曲线（test 曲线仅作参考，不参与选择）
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.probe_eval import compute_metrics  # noqa: E402  口径与主表完全一致

DATA = ROOT / "data" / "processed"
PROBES = ROOT / "models" / "probes"
EMB = ROOT / "embeddings"
OUT_CSV = ROOT / "results" / "ensemble_metrics.csv"
OUT_FIG = ROOT / "figures" / "ensemble_curve.png"

TASKS = ["promoter", "splice_site"]
MODELS = ["hyena", "dnabert2", "nt500m"]
WEIGHTS = np.round(np.arange(0.0, 1.001, 0.05), 2)


def aligned_proba(proba: np.ndarray, classes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """按类别值升序重排概率列，保证两个模型的列语义一致。"""
    order = np.argsort(classes)
    return proba[:, order], classes[order]


def kmer_proba(task: str, split: str) -> tuple[np.ndarray, np.ndarray]:
    pack = joblib.load(PROBES / f"kmer_{task}_k6.joblib")
    df = pd.read_csv(DATA / task / f"{split}.csv")
    X = pack["tfidf"].transform(pack["vectorizer"].transform(df["sequence"].tolist()))
    return aligned_proba(pack["clf"].predict_proba(X), np.asarray(pack["classes"], dtype=int))


def frozen_proba(task: str, model: str, split: str) -> tuple[np.ndarray, np.ndarray]:
    pack = joblib.load(PROBES / f"{task}_{model}_mean.joblib")
    X = np.load(EMB / f"{model}_mean_{task}_{split}.npy")
    return aligned_proba(pack["clf"].predict_proba(pack["scaler"].transform(X)),
                         np.asarray(pack["classes"], dtype=int))


def labels(task: str, split: str) -> np.ndarray:
    return pd.read_csv(DATA / task / f"{split}.csv")["label"].to_numpy()


def main() -> int:
    ap = argparse.ArgumentParser(
        description="探针 + k-mer 概率平均集成（w 在 dev 上选，test 只报数）；"
                    "需要 embeddings/ 与 data/processed/")
    ap.parse_args()

    rows, curves = [], {}
    for task in TASKS:
        y_dev, y_test = labels(task, "dev"), labels(task, "test")
        pk_dev, classes = kmer_proba(task, "dev")
        pk_test, _ = kmer_proba(task, "test")
        print(f"\n[{task}] dev n={len(y_dev)}  test n={len(y_test)}  classes={classes.tolist()}")

        for model in MODELS:
            pf_dev, cls_f = frozen_proba(task, model, "dev")
            pf_test, _ = frozen_proba(task, model, "test")
            assert np.array_equal(cls_f, classes), f"{model} 类别顺序与 k-mer 不一致"

            dev_auc, test_auc = [], []
            for w in WEIGHTS:
                dev_auc.append(compute_metrics(y_dev, w * pf_dev + (1 - w) * pk_dev, classes, task)["auc"])
                test_auc.append(compute_metrics(y_test, w * pf_test + (1 - w) * pk_test, classes, task)["auc"])
            dev_auc, test_auc = np.asarray(dev_auc), np.asarray(test_auc)
            curves[(task, model)] = (dev_auc, test_auc)

            # ---- 只在 dev 上挑权重 ----
            best_i = int(np.argmax(dev_auc))
            w_best = float(WEIGHTS[best_i])

            m_kmer = compute_metrics(y_test, pk_test, classes, task)
            m_froz = compute_metrics(y_test, pf_test, classes, task)
            m_ens = compute_metrics(y_test, w_best * pf_test + (1 - w_best) * pk_test, classes, task)

            dev_kmer = compute_metrics(y_dev, pk_dev, classes, task)
            dev_froz = compute_metrics(y_dev, pf_dev, classes, task)
            dev_ens = compute_metrics(y_dev, w_best * pf_dev + (1 - w_best) * pk_dev, classes, task)

            rows.append({
                "task": task, "model": model, "weight_frozen": w_best,
                "dev_auc_kmer": round(dev_kmer["auc"], 6),
                "dev_auc_frozen": round(dev_froz["auc"], 6),
                "dev_auc_ensemble": round(dev_ens["auc"], 6),
                "test_auc_kmer": round(m_kmer["auc"], 6),
                "test_auc_frozen": round(m_froz["auc"], 6),
                "test_auc_ensemble": round(m_ens["auc"], 6),
                "test_f1_kmer": round(m_kmer["f1"], 6),
                "test_f1_frozen": round(m_froz["f1"], 6),
                "test_f1_ensemble": round(m_ens["f1"], 6),
                "test_mcc_ensemble": round(m_ens["mcc"], 6),
                "delta_auc_vs_kmer": round(m_ens["auc"] - m_kmer["auc"], 6),
                "delta_auc_vs_frozen": round(m_ens["auc"] - m_froz["auc"], 6),
                "delta_auc_vs_best_single": round(m_ens["auc"] - max(m_kmer["auc"], m_froz["auc"]), 6),
            })
            print(f"   {model:9s} w*={w_best:.2f}  dev AUC 单模型 "
                  f"{max(dev_kmer['auc'], dev_froz['auc']):.4f} → 集成 {dev_ens['auc']:.4f}  |  "
                  f"test AUC {max(m_kmer['auc'], m_froz['auc']):.4f} → {m_ens['auc']:.4f} "
                  f"({m_ens['auc'] - max(m_kmer['auc'], m_froz['auc']):+.4f})")

    df = pd.DataFrame(rows)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    print(f"\n→ {OUT_CSV}")

    plot(curves)
    print(f"→ {OUT_FIG}")
    return 0


def plot(curves: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    name = {"hyena": "HyenaDNA-tiny", "dnabert2": "DNABERT-2", "nt500m": "NT-500M"}
    for ax, task, title in zip(axes, TASKS, ["启动子识别", "剪接位点识别"]):
        for model in MODELS:
            dev_auc, test_auc = curves[(task, model)]
            ax.plot(WEIGHTS, dev_auc, lw=1.8, label=f"{name[model]} · dev")
            ax.plot(WEIGHTS, test_auc, lw=1.2, ls="--", alpha=0.75, label=f"{name[model]} · test")
        ax.set_title(f"{title}（test 曲线仅供参考，权重在 dev 上选）", fontsize=10.5)
        ax.set_xlabel("w = 冻结探针的权重（1−w 为 k-mer 基线）", fontsize=9.5)
        ax.set_ylabel("AUC", fontsize=9.5)
        ax.grid(ls=":", lw=0.5, alpha=0.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].legend(fontsize=7.2, ncol=2, frameon=False)
    fig.suptitle("概率平均集成：AUC 随权重变化", fontsize=12.5)
    fig.tight_layout()
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
