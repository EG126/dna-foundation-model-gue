"""
为 Gradio 演示界面预训练并固化 k-mer 基线（一次性运行，不参与 app 启动）
=====================================================================

为什么需要这个脚本
------------------
`app.py` 的"序列分类"标签页要同时给出 k-mer 基线与 DNABERT-2 探针的概率。
DNABERT-2 探针在 `src/probe_eval.py` 里已经存成 `models/probes/<task>_dnabert2_mean.joblib`，
但 k-mer 基线（CountVectorizer + TF-IDF + LogisticRegression）此前只把指标写进 CSV，
模型本身没有落盘。若在 app 启动时现训，违背"启动不重新训练"的要求，也拖慢冷启动。

本脚本按 `src/baseline_kmer.py` 完全相同的超参（k=6、C=1.0、class_weight='balanced'、
min_df=2、seed=42）训练一次，把 vectorizer / tfidf / clf 一起打包成 joblib，
之后 app 只做 transform + predict，不再 fit。

用法
----
  python src/build_app_artifacts.py
  python src/build_app_artifacts.py --tasks promoter      # 只重建一个任务
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed"
PROBE_DIR = ROOT / "models" / "probes"
METRICS_CSV = ROOT / "results" / "baseline_metrics.csv"

K = 6
C_REG = 1.0
SEED = 42
MAX_ITER = 2000

TASK_META = {
    "promoter": {"n_classes": 2, "positive_label": 1},
    "splice_site": {"n_classes": 3, "positive_label": None},
}


def read_split(task: str, split: str) -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / task / f"{split}.csv")
    df["sequence"] = df["sequence"].astype(str).str.strip().str.upper()
    df["label"] = df["label"].astype(int)
    return df


def auc_of(y_true, proba, classes, task: str) -> float:
    """与 baseline_kmer / probe_eval 相同的 AUC 口径。"""
    meta = TASK_META[task]
    if meta["n_classes"] == 2:
        col = int(np.where(classes == meta["positive_label"])[0][0])
        return float(roc_auc_score(y_true, proba[:, col]))
    return float(np.mean([roc_auc_score((y_true == c).astype(int), proba[:, i])
                          for i, c in enumerate(classes)]))


def build_one(task: str) -> dict:
    t0 = time.time()
    train = read_split(task, "train")
    test = read_split(task, "test")

    vec = CountVectorizer(analyzer="char", ngram_range=(K, K), lowercase=False,
                          dtype=np.int32, min_df=2)
    Xtr = vec.fit_transform(train["sequence"])
    Xte = vec.transform(test["sequence"])
    tfidf = TfidfTransformer(sublinear_tf=True).fit(Xtr)
    Xtr = tfidf.transform(Xtr)
    Xte = tfidf.transform(Xte)

    base = LogisticRegression(
        C=C_REG, class_weight="balanced", random_state=SEED, max_iter=MAX_ITER, tol=1e-4,
        solver="liblinear",
    )
    # 多类走 OvR，与探针一致（见 src/probe_eval.py::kmer_pipeline 的说明）
    clf = (base if TASK_META[task]["n_classes"] == 2
           else OneVsRestClassifier(base, n_jobs=1)).fit(Xtr, train["label"].to_numpy())

    proba = clf.predict_proba(Xte)
    auc = auc_of(test["label"].to_numpy(), proba, clf.classes_, task)
    ref = pd.read_csv(METRICS_CSV)
    ref_auc = float(ref[(ref.task == task) & (ref.k == K)]["auc"].iloc[0])
    assert abs(auc - ref_auc) < 2e-3, f"{task} 重训 AUC={auc:.4f} 与记录 {ref_auc:.4f} 不符"
    print(f"[{task}] k={K} 词表={Xtr.shape[1]}  test AUC={auc:.4f}（CSV 记录 {ref_auc:.4f}）")

    pack = {
        "vectorizer": vec,
        "tfidf": tfidf,
        "clf": clf,
        "classes": clf.classes_,
        "meta": {"task": task, "k": K, "C": C_REG, "seed": SEED,
                 "test_auc": round(auc, 6), "n_train": len(train),
                 "built_at": time.strftime("%Y-%m-%d %H:%M:%S")},
    }
    out = PROBE_DIR / f"kmer_{task}_k{K}.joblib"
    PROBE_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pack, out, compress=3)
    print(f"[{task}] 已写出 {out.relative_to(ROOT)}（{out.stat().st_size/1024:.0f} KB，{time.time()-t0:.0f}s）")
    return pack["meta"]


def main() -> int:
    ap = argparse.ArgumentParser(description="固化 k-mer 基线模型供演示界面加载")
    ap.add_argument("--tasks", nargs="+", default=list(TASK_META), choices=list(TASK_META))
    args = ap.parse_args()

    metas = []
    for task in args.tasks:
        metas.append(build_one(task))
    print(json.dumps(metas, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
