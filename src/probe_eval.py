"""
冻结表征线性探针 vs k-mer 基线
=====================================================

用途
----
对「三模型 × 三池化 × 两任务」共 18 种配置训练线性探针（logistic regression），
在 test 上算 AUC / F1 / MCC / 准确率；连同 k-mer 基线汇总为
`results/main_comparison.csv`，并对「最佳冻结配置 vs 最佳 k-mer 基线」做显著性检验
（5 种子重复 + 配对 t 检验、test 集配对 bootstrap），最后画 `figures/compare.png`。

关键设计（避免"看起来赢了"的假对比）
--------------------------------------
1. **指标口径与 k-mer 基线完全一致**（见 src/baseline_kmer.py）：
   - promoter（二分类，正类=1=启动子）：正类 AUC + 正类 F1；
   - splice_site（三分类 0=受体 / 1=供体 / 2=非剪接）：OvR 逐类 AUC 的宏平均 + macro-F1；
   - MCC 用 sklearn 的 matthews_corrcoef（多分类为其推广），ACC 只作参考。
2. **超参不优待冻结表征**：C=1.0 与 k-mer 基线相同，不做网格搜索；唯一的预处理是
   StandardScaler（各维标准化，拟合于 train），因为嵌入各维量纲差异极大（见 results/表征提取报告.md）。
3. **选优只看 dev**：每个任务的"最佳冻结配置"按 dev AUC 选，再报 test；
   同时记录"若按 test 选会选谁"，用于检查选择偏差是否影响结论。
4. **求解器**：newton-cholesky（精确牛顿法）。实测与 lbfgs（多分类 multinomial）在
   nt500m/splice_site 上 AUC 差 0.003（0.7575 vs 0.7548）、快 12 倍，因此用它跑 90 次重复拟合；
   多分类为 OvR（OneVsRestClassifier），与 macro-AUC 的 OvR 口径一致。
5. **显著性**：
   - 主检验：5 个随机种子 × 分层 90% 训练子集，探针与基线在**同一子集**上重训（配对），
     对 ΔAUC 做配对 t 检验（scipy.stats.ttest_rel），并给出 5 个种子的均值±标准差；
   - 复核：test 集上 2000 次分层 bootstrap，重算 ΔAUC 的经验分布 → 双侧 p 值与 95% 置信区间；
   - 补充：McNemar 精确检验（只看预测对错的差异，不看概率排序）。
   p 值全部由运行产生，没有任何硬编码。

用法
----
  python src/probe_eval.py                       # 全流程（约 20 分钟，CPU）
  python src/probe_eval.py --tasks promoter      # 只跑一个任务
  python src/probe_eval.py --no-repeat           # 跳过 5 种子重复（只出主表与图）
  python src/probe_eval.py --bootstrap 500       # 调小 bootstrap 次数（调试用）
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------- #
# 路径与常量
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parent.parent
EMB_DIR = ROOT / "embeddings"
DATA_DIR = ROOT / "data" / "processed"
RES_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
PROBE_DIR = ROOT / "models" / "probes"
CMP_CSV = RES_DIR / "main_comparison.csv"
SIG_JSON = RES_DIR / "significance.json"
FIG_PATH = FIG_DIR / "compare.png"

MODELS = ["hyena", "dnabert2", "nt500m"]
POOLS = ["mean", "max", "cls"]
TASKS = ["promoter", "splice_site"]
SPLITS = ["train", "dev", "test"]
SEEDS = [42, 7, 2024, 123, 888]

# 中文显示名（图表与报告用，CSV 里仍保留英文 key 以便脚本复现）
MODEL_CN = {"hyena": "HyenaDNA-tiny", "dnabert2": "DNABERT-2", "nt500m": "NT-500M"}
POOL_CN = {"mean": "均值池化", "max": "最大池化", "cls": "[CLS]"}
TASK_CN = {"promoter": "启动子识别", "splice_site": "剪接位点识别"}

# 与 k-mer 基线对齐的指标口径
TASK_META = {
    "promoter": {"n_classes": 2, "positive_label": 1},
    "splice_site": {"n_classes": 3, "positive_label": None},
}

SEED = 42          # 主实验固定种子（与基线一致）
C_REG = 1.0        # 与基线一致，不做超参搜索
MAX_ITER = 2000


# --------------------------------------------------------------------------- #
# 指标计算：口径必须与 baseline_kmer.compute_metrics 完全一致
# --------------------------------------------------------------------------- #
def compute_metrics(y_true: np.ndarray, proba: np.ndarray, classes: np.ndarray, task: str) -> dict:
    meta = TASK_META[task]
    y_pred = classes[np.argmax(proba, axis=1)]
    if meta["n_classes"] == 2:
        pos_col = int(np.where(classes == meta["positive_label"])[0][0])
        auc = roc_auc_score(y_true, proba[:, pos_col])
        f1 = f1_score(y_true, y_pred, pos_label=meta["positive_label"])
    else:
        # 多分类：OvR 逐类 AUC 再宏平均（与基线的 roc_auc_score 逐类实现一致）
        aucs = [roc_auc_score((y_true == c).astype(int), proba[:, i]) for i, c in enumerate(classes)]
        auc = float(np.mean(aucs))
        f1 = f1_score(y_true, y_pred, average="macro")
    return {
        "auc": float(auc),
        "f1": float(f1),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "acc": float(accuracy_score(y_true, y_pred)),
    }


# --------------------------------------------------------------------------- #
# 模型构造
# --------------------------------------------------------------------------- #
def make_probe(n_classes: int, seed: int, c: float = C_REG, max_iter: int = MAX_ITER):
    """线性探针：logistic regression（class_weight='balanced'）。

    二分类直接用 newton-cholesky；多分类用 OneVsRestClassifier 包一层（OvR）。
    newton-cholesky 是精确牛顿法，对稠密嵌入（n_samples >> n_features）最快且无随机性，
    random_state 仅用于满足接口一致性。
    """
    base = LogisticRegression(
        C=c, class_weight="balanced", random_state=seed,
        solver="newton-cholesky", max_iter=max_iter, tol=1e-4,
    )
    return base if n_classes == 2 else OneVsRestClassifier(base, n_jobs=1)


def fit_probe(X_tr, y_tr, X_te, n_classes: int, seed: int):
    """标准化 + 拟合 + 预测，返回 (proba, 模型包)。scaler 只在 train 上 fit。"""
    scaler = StandardScaler().fit(X_tr)
    clf = make_probe(n_classes, seed)
    clf.fit(scaler.transform(X_tr), y_tr)
    proba = clf.predict_proba(scaler.transform(X_te))
    return proba, {"scaler": scaler, "clf": clf, "classes": clf.classes_}


def fit_probe_full(X_tr, y_tr, X_dev, X_te, n_classes: int, seed: int):
    """一次拟合，同时给出 dev/test 概率（主实验用，避免重复 fit）。"""
    scaler = StandardScaler().fit(X_tr)
    clf = make_probe(n_classes, seed)
    clf.fit(scaler.transform(X_tr), y_tr)
    return (clf.predict_proba(scaler.transform(X_dev)),
            clf.predict_proba(scaler.transform(X_te)),
            {"scaler": scaler, "clf": clf, "classes": clf.classes_})


def load_emb(model: str, pool: str, task: str, split: str):
    X = np.load(EMB_DIR / f"{model}_{pool}_{task}_{split}.npy")
    y = np.load(EMB_DIR / f"{model}_{pool}_{task}_{split}_labels.npy")
    return np.asarray(X), np.asarray(y)


# --------------------------------------------------------------------------- #
# k-mer 基线：复用 baseline_kmer.py 的做法，用于同一子集上的配对重训
# --------------------------------------------------------------------------- #
def kmer_pipeline(seq_tr, y_tr, seq_te, k: int):
    vec = CountVectorizer(analyzer="char", ngram_range=(k, k), dtype=np.int32, min_df=2)
    Xtr = vec.fit_transform(seq_tr)
    Xte = vec.transform(seq_te)
    tfidf = TfidfTransformer(sublinear_tf=True).fit(Xtr)
    Xtr, Xte = tfidf.transform(Xtr), tfidf.transform(Xte)
    n_classes = len(np.unique(y_tr))
    # 多类必须与 make_probe 一样走 OvR：此前基线用 lbfgs（multinomial softmax）、探针用 OvR，
    # 两种归约不同，ΔAUC 里混着一个未披露变量。同归约后 splice 基线 AUC 0.724156 → 0.730833。
    base = LogisticRegression(
        C=C_REG, class_weight="balanced", random_state=SEED, max_iter=MAX_ITER,
        solver="liblinear",
    )
    clf = base if n_classes == 2 else OneVsRestClassifier(base, n_jobs=1)
    clf.fit(Xtr, y_tr)
    return clf.predict_proba(Xte), clf.classes_


# --------------------------------------------------------------------------- #
# 从 k-mer 报告里解析 dev 指标（CSV 只存了 test）
# --------------------------------------------------------------------------- #
def load_kmer_dev() -> pd.DataFrame:
    rows = []
    pat = re.compile(r"dev\s+指标：AUC=([\d.]+)\s+F1=([\d.]+)\s+MCC=([\d.]+)\s+ACC=([\d.]+)")
    for f in sorted((RES_DIR / "kmer_reports").glob("*_k*.txt")):
        task, k = f.stem.rsplit("_k", 1)
        txt = f.read_text(encoding="utf-8", errors="ignore")
        m = pat.search(txt)
        if not m:
            continue
        rows.append({"task": task, "k": int(k),
                     "dev_auc": float(m.group(1)), "dev_f1": float(m.group(2)),
                     "dev_mcc": float(m.group(3)), "dev_acc": float(m.group(4))})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# 显著性检验工具
# --------------------------------------------------------------------------- #
def stratified_bootstrap_idx(y: np.ndarray, rng, n_boot: int):
    """按类别分层的 bootstrap 索引序列，保证每次重采样三类都在。"""
    by_class = {c: np.where(y == c)[0] for c in np.unique(y)}
    n = len(y)
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(v, size=len(v), replace=True) for v in by_class.values()])
        rng.shuffle(idx)
        assert len(idx) == n
        yield idx


def auc_of(y, proba, classes, task):
    """只算 AUC（bootstrap 内循环要快，其余指标不必每次重算）。"""
    if TASK_META[task]["n_classes"] == 2:
        pos_col = int(np.where(classes == TASK_META[task]["positive_label"])[0][0])
        return roc_auc_score(y, proba[:, pos_col])
    return float(np.mean([roc_auc_score((y == c).astype(int), proba[:, i])
                          for i, c in enumerate(classes)]))


def paired_bootstrap(y, proba_a, proba_b, classes, task, n_boot, seed=SEED):
    """配对 bootstrap：同一批重采样索引上算 ΔAUC = A - B。

    p 值双侧，并用加一校正 (k+1)/(n+1)：2000 次重采样若没有一次跨越 0，
    直接报 p=0 是虚假的确定性，校正后报 2/2001≈1.0e-3，同时标记 p_floor_reached。
    """
    rng = np.random.default_rng(seed)
    deltas = []
    for idx in stratified_bootstrap_idx(y, rng, n_boot):
        try:
            d = auc_of(y[idx], proba_a[idx], classes, task) - auc_of(y[idx], proba_b[idx], classes, task)
        except ValueError:      # 极端重采样下某类缺失
            continue
        deltas.append(d)
    d = np.asarray(deltas)
    n = len(d)
    n_leq, n_geq = int(np.sum(d <= 0)), int(np.sum(d >= 0))
    p = 2 * min((n_leq + 1) / (n + 1), (n_geq + 1) / (n + 1))
    return {
        "n_boot_effective": n,
        "n_boot_delta_le_0": n_leq,
        "n_boot_delta_ge_0": n_geq,
        "p_floor_reached": bool(n_leq == 0 or n_geq == 0),
        "delta_auc_mean": float(d.mean()),
        "ci95_low": float(np.percentile(d, 2.5)),
        "ci95_high": float(np.percentile(d, 97.5)),
        "p_two_sided": float(min(1.0, p)),
    }


def mcnemar_exact(y, pred_a, pred_b):
    """McNemar 精确检验（只比较预测对错是否发生翻转），返回 (统计量, p)。"""
    a_ok, b_ok = pred_a == y, pred_b == y
    n01 = int(np.sum(a_ok & ~b_ok))    # A 对 B 错
    n10 = int(np.sum(~a_ok & b_ok))    # A 错 B 对
    n = n01 + n10
    if n == 0:
        return 0, 1.0
    p = stats.binomtest(n01, n, 0.5).pvalue
    return int(n01 - n10) ** 2 / n if n else 0.0, float(p)


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description="冻结表征线性探针 vs k-mer 基线")
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--pools", nargs="+", default=POOLS)
    ap.add_argument("--tasks", nargs="+", default=TASKS)
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    ap.add_argument("--subsample", type=float, default=0.9, help="重复实验每次抽的训练子集比例")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--no-repeat", action="store_true", help="跳过 5 种子重复")
    ap.add_argument("--plot-only", action="store_true", help="只按已有 CSV/JSON 重画图，不重训")
    args = ap.parse_args()

    if args.plot_only:
        df = pd.read_csv(CMP_CSV)
        df["selected"] = df["selected"].fillna("").astype(str)
        sig = json.loads(SIG_JSON.read_text(encoding="utf-8"))
        args.tasks = [t for t in TASKS if t in set(df.task)]
        args.models = [m for m in MODELS if m in set(df.model)]
        plot_compare(df, sig["best_selection"], sig, args)
        print(f"[out  ] 重画 {FIG_PATH.relative_to(ROOT)}", flush=True)
        return 0

    t_start = time.time()
    PROBE_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    baseline = pd.read_csv(RES_DIR / "baseline_metrics.csv")
    kmer_dev = load_kmer_dev()
    print(f"[load] 基线 {len(baseline)} 行；dev 指标 {len(kmer_dev)} 行", flush=True)

    rows, proba_store, seed_store = [], {}, {}

    # ---------------- 1. 主实验：全量 train 拟合，dev/test 评估 ----------------
    for task in args.tasks:
        n_classes = TASK_META[task]["n_classes"]
        for model in args.models:
            for pool in args.pools:
                t0 = time.time()
                X_tr, y_tr = load_emb(model, pool, task, "train")
                X_dev, y_dev = load_emb(model, pool, task, "dev")
                X_te, y_te = load_emb(model, pool, task, "test")
                assert len(y_tr) == len(X_tr) and len(y_te) == len(X_te)
                assert set(np.unique(y_tr)) == set(np.unique(y_te))

                scaler = StandardScaler().fit(X_tr)
                clf = make_probe(n_classes, SEED).fit(scaler.transform(X_tr), y_tr)
                Xdev_s, Xte_s = scaler.transform(X_dev), scaler.transform(X_te)
                proba_dev, proba_te = clf.predict_proba(Xdev_s), clf.predict_proba(Xte_s)
                pack = {"scaler": scaler, "clf": clf, "classes": clf.classes_}
                m_te = compute_metrics(y_te, proba_te, clf.classes_, task)
                m_dev = compute_metrics(y_dev, proba_dev, clf.classes_, task)

                tag = f"{task}|{model}|{pool}"
                proba_store[tag] = {"proba": proba_te, "y": y_te, "classes": clf.classes_}
                probe_path = PROBE_DIR / f"{task}_{model}_{pool}.joblib"
                joblib.dump(pack, probe_path)

                rows.append({
                    "task": task, "family": "frozen_probe", "model": model,
                    "pooling": pool, "k": "", "dim": X_tr.shape[1],
                    "n_classes": n_classes, "n_train": len(y_tr), "n_test": len(y_te),
                    "dev_auc": m_dev["auc"], "dev_f1": m_dev["f1"],
                    "dev_mcc": m_dev["mcc"], "dev_acc": m_dev["acc"],
                    "auc": m_te["auc"], "f1": m_te["f1"], "mcc": m_te["mcc"], "acc": m_te["acc"],
                    "elapsed_sec": round(time.time() - t0, 2),
                    "probe_path": probe_path.relative_to(ROOT).as_posix(),
                })
                print(f"[probe] {task:12s} {model:9s} {pool:5s} dim={X_tr.shape[1]:4d} "
                      f"dev_auc={m_dev['auc']:.4f} test_auc={m_te['auc']:.4f} "
                      f"f1={m_te['f1']:.4f} mcc={m_te['mcc']:.4f} ({time.time()-t0:.1f}s)", flush=True)
                del X_tr, X_dev, X_te, y_tr

    # ---------------- 2. k-mer 基线：k=6 全量重训，取 test 概率供 bootstrap 用 ----------------
    for task in args.tasks:
        df_tr = pd.read_csv(DATA_DIR / task / "train.csv")
        df_te = pd.read_csv(DATA_DIR / task / "test.csv")
        proba, classes = kmer_pipeline(df_tr["sequence"], df_tr["label"].to_numpy(),
                                       df_te["sequence"], 6)
        y_te = df_te["label"].to_numpy()
        m = compute_metrics(y_te, proba, classes, task)
        ref = baseline[(baseline.task == task) & (baseline.k == 6)].iloc[0]
        print(f"[kmer ] {task:12s} k=6 重算 auc={m['auc']:.4f}（CSV 记录 {ref['auc']:.4f}）", flush=True)
        assert abs(m["auc"] - ref["auc"]) < 2e-3, "k-mer 重算与 results/baseline_metrics.csv 不一致，检查随机性"
        proba_store[f"{task}|kmer|6"] = {"proba": proba, "y": y_te, "classes": classes}

        # 基线行：直接引用 baseline_metrics.csv（k=3..6），dev 指标从报告解析
        for _, r in baseline[baseline.task == task].iterrows():
            dv = kmer_dev[(kmer_dev.task == task) & (kmer_dev.k == r["k"])]
            rows.append({
                "task": task, "family": "kmer_baseline", "model": "kmer_tfidf+logreg",
                "pooling": "", "k": int(r["k"]), "dim": int(4 ** int(r["k"])),
                "n_classes": TASK_META[task]["n_classes"],
                "n_train": len(df_tr), "n_test": len(df_te),
                "dev_auc": float(dv["dev_auc"].iloc[0]) if len(dv) else np.nan,
                "dev_f1": float(dv["dev_f1"].iloc[0]) if len(dv) else np.nan,
                "dev_mcc": float(dv["dev_mcc"].iloc[0]) if len(dv) else np.nan,
                "dev_acc": float(dv["dev_acc"].iloc[0]) if len(dv) else np.nan,
                "auc": r["auc"], "f1": r["f1"], "mcc": r["mcc"], "acc": r["acc"],
                "elapsed_sec": "", "probe_path": "",
            })

    df = pd.DataFrame(rows)

    # ---------------- 3. 选优（只看 dev） ----------------
    best = {}
    for task in args.tasks:
        sub = df[(df.task == task) & (df.family == "frozen_probe")]
        b_dev = sub.loc[sub.dev_auc.idxmax()]
        b_te = sub.loc[sub.auc.idxmax()]
        kb = df[(df.task == task) & (df.family == "kmer_baseline")]
        bk_dev = kb.loc[kb.dev_auc.idxmax()]
        best[task] = {
            "frozen_by_dev": f"{b_dev.model}/{b_dev.pooling}",
            "frozen_by_test": f"{b_te.model}/{b_te.pooling}",
            "kmer_by_dev": f"k={int(bk_dev.k)}",
            "same_choice": f"{b_dev.model}/{b_dev.pooling}" == f"{b_te.model}/{b_te.pooling}",
        }
        print(f"[select] {task}: dev 选中 {best[task]['frozen_by_dev']}，"
              f"test 最优 {best[task]['frozen_by_test']}，基线 {best[task]['kmer_by_dev']}", flush=True)

    # ---------------- 4. 5 种子重复（分层子集，探针与基线同子集配对） ----------------
    rep_cols = ["rep_auc_mean", "rep_auc_std", "rep_f1_mean", "rep_f1_std",
                "rep_mcc_mean", "rep_mcc_std", "rep_acc_mean", "rep_acc_std"]
    for c in rep_cols:
        df[c] = np.nan
    seed_deltas = {}

    if not args.no_repeat:
        for task in args.tasks:
            n_classes = TASK_META[task]["n_classes"]
            df_tr = pd.read_csv(DATA_DIR / task / "train.csv")
            y_all_tr = df_tr["label"].to_numpy()
            y_te_cache = None

            # 4a. 探针：每种配置 × 每个种子
            for model in args.models:
                for pool in args.pools:
                    X_tr_full, y_tr_full = load_emb(model, pool, task, "train")
                    X_te, y_te = load_emb(model, pool, task, "test")
                    y_te_cache = y_te
                    # 行序必须与 CSV 一致，否则与基线的"同一子集配对"不成立
                    assert np.array_equal(y_tr_full, y_all_tr), "嵌入标签行序与 CSV 不一致"
                    aucs, f1s, mccs, accs = [], [], [], []
                    for s in args.seeds:
                        idx, _ = train_test_split(
                            np.arange(len(y_tr_full)), test_size=1 - args.subsample,
                            stratify=y_tr_full, random_state=s)
                        proba, pack = fit_probe(X_tr_full[idx], y_tr_full[idx], X_te, n_classes, s)
                        m = compute_metrics(y_te, proba, pack["classes"], task)
                        aucs.append(m["auc"]); f1s.append(m["f1"])
                        mccs.append(m["mcc"]); accs.append(m["acc"])
                    mask = (df.task == task) & (df.model == model) & (df.pooling == pool)
                    df.loc[mask, "rep_auc_mean"] = float(np.mean(aucs))
                    df.loc[mask, "rep_auc_std"] = float(np.std(aucs, ddof=1))
                    df.loc[mask, "rep_f1_mean"] = float(np.mean(f1s))
                    df.loc[mask, "rep_f1_std"] = float(np.std(f1s, ddof=1))
                    df.loc[mask, "rep_mcc_mean"] = float(np.mean(mccs))
                    df.loc[mask, "rep_mcc_std"] = float(np.std(mccs, ddof=1))
                    df.loc[mask, "rep_acc_mean"] = float(np.mean(accs))
                    df.loc[mask, "rep_acc_std"] = float(np.std(accs, ddof=1))
                    seed_store[f"{task}|{model}|{pool}"] = aucs
                    print(f"[rep  ] {task:12s} {model:9s} {pool:5s} "
                          f"auc={np.mean(aucs):.4f}±{np.std(aucs, ddof=1):.4f}", flush=True)

            # 4b. k-mer 基线：同一批子集重训（配对的前提）
            df_kb = df[(df.task == task) & (df.family == "kmer_baseline") & (df.k == 6)]
            k_aucs, k_f1s, k_mccs, k_accs = [], [], [], []
            seq_te = pd.read_csv(DATA_DIR / task / "test.csv")["sequence"]
            for s in args.seeds:
                idx, _ = train_test_split(
                    np.arange(len(y_all_tr)), test_size=1 - args.subsample,
                    stratify=y_all_tr, random_state=s)
                proba, classes = kmer_pipeline(df_tr["sequence"].iloc[idx],
                                               y_all_tr[idx], seq_te, 6)
                m = compute_metrics(y_te_cache, proba, classes, task)
                k_aucs.append(m["auc"]); k_f1s.append(m["f1"])
                k_mccs.append(m["mcc"]); k_accs.append(m["acc"])
            df.loc[df_kb.index, "rep_auc_mean"] = float(np.mean(k_aucs))
            df.loc[df_kb.index, "rep_auc_std"] = float(np.std(k_aucs, ddof=1))
            df.loc[df_kb.index, "rep_f1_mean"] = float(np.mean(k_f1s))
            df.loc[df_kb.index, "rep_f1_std"] = float(np.std(k_f1s, ddof=1))
            df.loc[df_kb.index, "rep_mcc_mean"] = float(np.mean(k_mccs))
            df.loc[df_kb.index, "rep_mcc_std"] = float(np.std(k_mccs, ddof=1))
            df.loc[df_kb.index, "rep_acc_mean"] = float(np.mean(k_accs))
            df.loc[df_kb.index, "rep_acc_std"] = float(np.std(k_accs, ddof=1))
            seed_store[f"{task}|kmer|6"] = k_aucs
            print(f"[rep  ] {task:12s} kmer k=6 auc={np.mean(k_aucs):.4f}±{np.std(k_aucs, ddof=1):.4f}", flush=True)

    # 只有真正做过重复配置的行才标种子数（k=3/4/5 的基线行没跑重复，留 0 以免误读）
    df["n_seeds"] = np.where(df["rep_auc_mean"].notna(),
                             len(args.seeds) if not args.no_repeat else 0, 0)

    # ---------------- 5. 显著性检验 ----------------
    sig = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "comparisons": {}}
    for task in args.tasks:
        bf = best[task]["frozen_by_dev"].split("/")
        tag_a, tag_b = f"{task}|{bf[0]}|{bf[1]}", f"{task}|kmer|6"
        A, B = proba_store[tag_a], proba_store[tag_b]
        pa, pb = A["proba"], B["proba"]
        y, classes = A["y"], A["classes"]

        boot = paired_bootstrap(y, pa, pb, classes, task, args.bootstrap)
        pred_a, pred_b = classes[np.argmax(pa, 1)], B["classes"][np.argmax(pb, 1)]
        chi2, p_mc = mcnemar_exact(y, pred_a, pred_b)

        entry = {
            "task": task,
            "frozen": best[task]["frozen_by_dev"],
            "baseline": "kmer_tfidf+logreg k=6",
            "auc_frozen": float(auc_of(y, pa, classes, task)),
            "auc_baseline": float(auc_of(y, pb, B["classes"], task)),
            "delta_auc": float(auc_of(y, pa, classes, task) - auc_of(y, pb, B["classes"], task)),
            "pred_agreement_pct": float(100 * np.mean(pred_a == pred_b)),
            "mcnemar_chi2": float(chi2), "mcnemar_p": float(p_mc),
            "bootstrap": boot,
        }
        if not args.no_repeat:
            sa, sb = np.asarray(seed_store[tag_a]), np.asarray(seed_store[tag_b])
            t, p_t = stats.ttest_rel(sa, sb)
            entry["seed_repeat"] = {
                "seeds": args.seeds,
                "frozen_auc": [round(float(v), 6) for v in sa],
                "baseline_auc": [round(float(v), 6) for v in sb],
                "delta_auc": [round(float(v), 6) for v in (sa - sb)],
                "delta_mean": float(np.mean(sa - sb)),
                "delta_std": float(np.std(sa - sb, ddof=1)),
                "t_stat": float(t), "p_two_sided": float(p_t), "df": int(len(sa) - 1),
                "cohens_dz": float(np.mean(sa - sb) / np.std(sa - sb, ddof=1)),
            }
        sig["comparisons"][task] = entry
        print(f"[sig  ] {task}: ΔAUC={entry['delta_auc']:+.4f}  "
              f"bootstrap p={boot['p_two_sided']:.2e}（Δ≤0 出现 {boot['n_boot_delta_le_0']}/{boot['n_boot_effective']} 次）"
              f" CI=[{boot['ci95_low']:+.4f},{boot['ci95_high']:+.4f}]  "
              f"McNemar p={p_mc:.2e}", flush=True)
        if "seed_repeat" in entry:
            print(f"[sig  ] {task}: 配对 t 检验 t={entry['seed_repeat']['t_stat']:.2f} "
                  f"p={entry['seed_repeat']['p_two_sided']:.2e} "
                  f"dz={entry['seed_repeat']['cohens_dz']:.2f}", flush=True)

    # ---------------- 6. 汇总 CSV ----------------
    df["selected"] = ""
    for task in args.tasks:
        b = best[task]["frozen_by_dev"].split("/")
        df.loc[(df.task == task) & (df.model == b[0]) & (df.pooling == b[1]), "selected"] = "best_frozen(dev)"
        df.loc[(df.task == task) & (df.family == "kmer_baseline") &
               (df.k == int(best[task]["kmer_by_dev"].split("=")[1])), "selected"] = "best_baseline(dev)"

    cols = ["task", "family", "model", "pooling", "k", "dim", "n_classes", "n_train", "n_test",
            "dev_auc", "dev_f1", "dev_mcc", "dev_acc", "auc", "f1", "mcc", "acc",
            "rep_auc_mean", "rep_auc_std", "rep_f1_mean", "rep_f1_std",
            "rep_mcc_mean", "rep_mcc_std", "rep_acc_mean", "rep_acc_std",
            "n_seeds", "selected", "elapsed_sec", "probe_path"]
    df = df[cols]
    num_cols = [c for c in cols if c.endswith(("auc", "f1", "mcc", "acc", "mean", "std"))]
    df[num_cols] = df[num_cols].astype(float).round(6)
    df.to_csv(CMP_CSV, index=False, encoding="utf-8")
    print(f"[out  ] 写入 {CMP_CSV.relative_to(ROOT)}（{len(df)} 行）", flush=True)

    sig["best_selection"] = best
    sig["params"] = {"C": C_REG, "solver": "newton-cholesky(+OvR)", "subsample": args.subsample,
                     "seeds": args.seeds, "bootstrap": args.bootstrap, "max_iter": MAX_ITER}
    SIG_JSON.write_text(json.dumps(sig, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[out  ] 写入 {SIG_JSON.relative_to(ROOT)}", flush=True)

    # ---------------- 7. 画图 ----------------
    plot_compare(df, best, sig, args)
    print(f"[out  ] 写入 {FIG_PATH.relative_to(ROOT)}", flush=True)
    print(f"[done ] 总耗时 {time.time() - t_start:.1f}s", flush=True)
    return 0


# --------------------------------------------------------------------------- #
# 分组柱状图
# --------------------------------------------------------------------------- #
def plot_compare(df: pd.DataFrame, best: dict, sig: dict, args) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["font.size"] = 10.5

    tasks = [t for t in args.tasks]
    fig, axes = plt.subplots(1, len(tasks), figsize=(6.4 * len(tasks), 5.4), squeeze=False)
    colors = {"mean": "#4C78A8", "max": "#F58518", "cls": "#54A24B"}
    bar_w = 0.26

    for ax, task in zip(axes[0], tasks):
        groups = args.models + ["kmer"]
        x = np.arange(len(groups))
        ymax = 0
        for gi, g in enumerate(groups):
            if g == "kmer":
                r = df[(df.task == task) & (df.family == "kmer_baseline") & (df.k == 6)].iloc[0]
                h = r["rep_auc_mean"] if not np.isnan(r.get("rep_auc_mean", np.nan)) else r["auc"]
                e = r["rep_auc_std"] if not np.isnan(r.get("rep_auc_std", np.nan)) else 0.0
                ax.bar(x[gi], r["auc"], width=bar_w, color="#9E9E9E",
                       edgecolor="black", linewidth=0.6, yerr=e if e else None,
                       capsize=3, error_kw={"elinewidth": 0.9, "ecolor": "#333333"}, zorder=3)
                ax.annotate(f"{r['auc']:.3f}", (x[gi], r["auc"] + (e if e else 0)),
                            xytext=(0, 3), textcoords="offset points",
                            ha="center", va="bottom", fontsize=8.5, color="#333333")
                ymax = max(ymax, r["auc"] + (e if e else 0))
                continue
            for pi, pool in enumerate(args.pools):
                r = df[(df.task == task) & (df.model == g) & (df.pooling == pool)]
                if r.empty:
                    continue
                r = r.iloc[0]
                e = r["rep_auc_std"] if not np.isnan(r.get("rep_auc_std", np.nan)) else 0.0
                xx = x[gi] + (pi - (len(args.pools) - 1) / 2) * bar_w
                ax.bar(xx, r["auc"], width=bar_w, color=colors[pool], edgecolor="black",
                       linewidth=0.6, yerr=e if e else None, capsize=2.5,
                       error_kw={"elinewidth": 0.9, "ecolor": "#333333"}, zorder=3,
                       hatch="//" if str(r["selected"]).startswith("best_frozen") else None)
                ax.annotate(f"{r['auc']:.3f}", (xx, r["auc"] + (e if e else 0)),
                            xytext=(0, 3), textcoords="offset points",
                            ha="center", va="bottom", fontsize=7.5, color="#222222")
                ymax = max(ymax, r["auc"] + (e if e else 0))

        # 基线水平参考线（k=6）
        kb = df[(df.task == task) & (df.family == "kmer_baseline") & (df.k == 6)].iloc[0]
        ax.axhline(kb["auc"], color="#9E9E9E", linestyle="--", linewidth=1.0, zorder=2)

        lo = df[(df.task == task)].auc.min()
        span = max(ymax - lo, 0.05)
        # 上方留白按注释框（2 行小字）的高度给足，避免压住柱子与数值标签
        ax.set_ylim(max(0.0, lo - 0.05 * span), ymax + max(0.32 * span, 0.085))
        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_CN.get(g, "k-mer 基线\n(k=6)") for g in groups], fontsize=10)
        ax.set_ylabel("test 集 AUC")
        ax.set_title(f"{TASK_CN[task]}（n_test={int(df[df.task==task].n_test.iloc[0])}）", fontsize=11.5)
        ax.grid(axis="y", linestyle=":", linewidth=0.6, alpha=0.6, zorder=0)
        ax.set_axisbelow(True)
        ax.margins(x=0.03)

        e = sig["comparisons"].get(task)
        if e:
            txt = (f"最佳 {MODEL_CN.get(e['frozen'].split('/')[0], e['frozen'])} + "
                   f"{POOL_CN.get(e['frozen'].split('/')[1], '')}：AUC {e['auc_frozen']:.3f}，"
                   f"ΔAUC {e['delta_auc']:+.3f}")
            txt += f"\nbootstrap p = {e['bootstrap']['p_two_sided']:.1e}"
            if e.get("seed_repeat"):
                txt += f"（配对 t 检验 p = {e['seed_repeat']['p_two_sided']:.1e}）"
            ax.text(0.012, 0.985, txt, transform=ax.transAxes, va="top", ha="left", fontsize=7.2,
                    linespacing=1.4,
                    bbox=dict(boxstyle="round,pad=0.28", facecolor="white",
                              edgecolor="#BBBBBB", alpha=0.95))

    handles = [Patch(facecolor=colors[p], edgecolor="black", label=f"{POOL_CN[p]}") for p in args.pools]
    handles.append(Patch(facecolor="#9E9E9E", edgecolor="black", label="k-mer 基线 (k=6)"))
    handles.append(Patch(facecolor="white", edgecolor="black", hatch="//", label="dev 选中配置"))
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=9.5,
               bbox_to_anchor=(0.5, 0.035))

    fig.suptitle("三模型 × 三池化 冻结表征线性探针 vs k-mer 基线：test AUC 对比\n"
                 "（误差棒为 5 个随机种子重复实验的标准差；柱高为全量训练集结果）",
                 fontsize=12.5)
    fig.text(0.5, 0.012,
             "注：y 轴起点未从 0 开始，仅用于放大组间差异；ΔAUC 与 p 值来自同一 test 集的配对检验。",
             ha="center", va="bottom", fontsize=8, color="#555555")
    fig.tight_layout(rect=(0, 0.10, 1, 0.93))
    fig.savefig(FIG_PATH, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
