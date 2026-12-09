"""
k-mer 词频 + TF-IDF + LogisticRegression 简单基线
=================================================================

用途
----
在 GUE 的 promoter（二分类）与 splice_site（三分类）任务上，建立"简单方法能做到多好"
的下界参照，用于回答"冻结表征比 k-mer 好多少"。

流程（每个 task × k）
---------------------
  1. 读取 data/processed/<task>/{train,dev,test}.csv（字段：sequence,label）
  2. CountVectorizer(analyzer='char', ngram_range=(k,k)) 统计 k-mer 出现次数（严格按整条窗口计数）
  3. TfidfTransformer(sublinear_tf=True) 做 TF-IDF 加权 + L2 归一化
  4. LogisticRegression(class_weight='balanced', random_state=42) 训练
  5. 在 test 上算 AUC / F1 / MCC / 准确率，并输出分类报告与 Top-20 高权重 k-mer
  6. 结果追加到 results/baseline_metrics.csv（task,k,model,auc,f1,mcc,acc）

指标口径（务必与第 4 阶段的 probe_eval.py 保持一致，否则对比不公平）
-------------------------------------------------------------------
  - promoter（二分类）：AUC 取正类（label=1，启动子）的概率；F1 取正类的 F1。
  - splice_site（三分类）：标签 0=受体(acceptor)、1=供体(donor)、2=非剪接；
    AUC 取 one-vs-rest 后各类 AUC 的宏平均，F1 取 macro-F1（不用 accuracy，
    因为负类占 56%，全猜负类就能拿 56% 的准确率）。
  - MCC 两个任务都用 sklearn 的 matthews_corrcoef（多分类为其推广形式）。

内存控制
--------
  仅使用 scipy 稀疏矩阵：promoter 训练集 4.7 万 × 4^6=4096 维，k=6 时稠密矩阵约 1.5 GB，
  稀疏存储只有约 1400 万非零元（<120 MB），全程不会触发内存爆掉。
  CountVectorizer 的 dtype 设为 int32，避免默认 int64 浪费一倍空间。

用法示例
--------
  python src/baseline_kmer.py                          # 两个任务 × k=3,4,5,6 全跑
  python src/baseline_kmer.py --ks 4 5                  # 只跑 k=4,5
  python src/baseline_kmer.py --tasks promoter          # 只跑启动子任务
  python src/baseline_kmer.py --drop-train-overlap      # 消融：剔除与 test 完全重复的训练序列
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)

# --------------------------------------------------------------------------- #
# 常量：路径、任务元信息、指标列名
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parent.parent
METRIC_COLS = ["task", "k", "model", "auc", "f1", "mcc", "acc"]
MODEL_NAME = "kmer_tfidf+logreg"

# 标签语义经过 notes/数据来源.md 里的基序实测确认，不能想当然按 0/1/2 顺序解读
TASK_META = {
    "promoter": {
        "n_classes": 2,
        "label_names": ["非启动子", "启动子"],
        "positive_label": 1,  # 二分类 AUC / F1 的正类
    },
    "splice_site": {
        "n_classes": 3,
        # 0=受体(acceptor)、1=供体(donor)、2=非剪接（负样本，占 56%）
        "label_names": ["受体位点", "供体位点", "非剪接位点"],
        "positive_label": None,  # 多分类走 macro 口径
    },
}


# --------------------------------------------------------------------------- #
# 数据读取
# --------------------------------------------------------------------------- #
def rel(path: Path) -> str:
    """相对项目根目录打印路径；不在根目录下时退回绝对路径，避免 relative_to 抛异常。"""
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def load_split(data_dir: Path, task: str, split: str) -> pd.DataFrame:
    """读取单个 split 的 csv，只保留 sequence/label 两列并统一大写。"""
    path = data_dir / task / f"{split}.csv"
    if not path.exists():
        raise FileNotFoundError(f"缺少数据文件：{path}，请先运行 data/prepare_data.py")
    df = pd.read_csv(path)
    df.columns = [str(c).strip().lower() for c in df.columns]
    for col in ("sequence", "label"):
        if col not in df.columns:
            raise ValueError(f"{path} 缺少列 {col}，实际列：{list(df.columns)}")
    df = df[["sequence", "label"]].copy()
    df["sequence"] = df["sequence"].astype(str).str.strip().str.upper()
    df["label"] = df["label"].astype(int)
    return df


def drop_train_overlap(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """消融实验用：剔除与 test 序列完全相同的训练样本，量化数据泄漏对指标的抬高幅度。"""
    test_seqs = set(test["sequence"])
    mask = ~train["sequence"].isin(test_seqs)
    removed = int((~mask).sum())
    return train.loc[mask].reset_index(drop=True), removed


# --------------------------------------------------------------------------- #
# 特征与模型
# --------------------------------------------------------------------------- #
def build_features(
    train_seq, dev_seq, test_seq, k: int, min_df: int = 2,
    max_features: int | None = None, binary: bool = False,
):
    """
    构造 k-mer → TF-IDF 稀疏特征。

    注意 fit 只在 train 上做：词表和 IDF 都不能碰 dev/test，否则就是特征层面的泄漏。
    """
    vectorizer = CountVectorizer(
        analyzer="char",          # 按字符切，DNA 序列没有空格，不能用默认的 word 分析器
        ngram_range=(k, k),       # 只取长度为 k 的 n-gram
        lowercase=False,          # 序列已在读取时统一大写，避免重复转换
        dtype=np.int32,           # 稀疏矩阵元素用 int32，省一半内存
        min_df=min_df,            # 丢弃出现次数 <2 的极罕见 k-mer，降低维度噪声
        max_features=max_features,
        binary=binary,             # 诊断模式：只记 0/1 是否出现，突出"位点基序是否存在于窗口"
    )
    t0 = time.time()
    X_train = vectorizer.fit_transform(train_seq)
    X_dev = vectorizer.transform(dev_seq)
    X_test = vectorizer.transform(test_seq)

    tfidf = TfidfTransformer(sublinear_tf=True)  # 次线性 TF，抑制超高频 k-mer 的主导作用
    X_train = tfidf.fit_transform(X_train)
    X_dev = tfidf.transform(X_dev)
    X_test = tfidf.transform(X_test)

    n_feat = X_train.shape[1]
    nnz = X_train.nnz
    dense_gb = X_train.shape[0] * n_feat * 8 / 1024**3
    sparse_mb = (nnz * 12) / 1024**2  # int32 索引 + float64 数据，粗估
    print(
        f"    特征：{n_feat} 个 {k}-mer，train 稀疏矩阵 {X_train.shape[0]}×{n_feat}，"
        f"非零 {nnz:,}（稀疏≈{sparse_mb:.0f} MB，若稠密需≈{dense_gb:.1f} GB）"
        f"，耗时 {time.time() - t0:.1f}s"
    )
    return X_train, X_dev, X_test, vectorizer, tfidf


def fit_model(X_train, y_train, C: float, max_iter: int, seed: int, n_classes: int):
    """逻辑回归：class_weight='balanced' 抵消类别不平衡（splice 负类占 56%）。

    多类统一走 OneVsRest，与探针 `probe_eval.make_probe` 的归约方式一致。此前多类用
    lbfgs（multinomial softmax），探针却是 OvR——两种归约不同，ΔAUC 里就混进了一个未
    披露的变量。splice_site 换成 OvR 后基线 test AUC 0.724156 → 0.730833，Δ 随之变小。
    """
    base = LogisticRegression(
        C=C,
        class_weight="balanced",
        random_state=seed,
        solver="liblinear",
        max_iter=max_iter,
        tol=1e-4,
    )
    clf = base if n_classes == 2 else OneVsRestClassifier(base, n_jobs=1)
    t0 = time.time()
    clf.fit(X_train, y_train)
    # OvR 包装器本身没有 n_iter_，要看每个子估计器（每个子估计器各一个迭代数）
    n_iter = (np.asarray(clf.n_iter_) if hasattr(clf, "n_iter_")
              else np.concatenate([np.asarray(e.n_iter_).ravel() for e in clf.estimators_]))
    converged = int(np.max(np.abs(n_iter))) < max_iter
    print(
        f"    训练完成：{int(np.max(n_iter))} 次迭代（取各子分类器最大）"
        f"（{'已收敛' if converged else '未完全收敛，可调大 --max-iter'}），"
        f"耗时 {time.time() - t0:.1f}s"
    )
    return clf


# --------------------------------------------------------------------------- #
# 评估
# --------------------------------------------------------------------------- #
def compute_metrics(y_true, proba: np.ndarray, classes: np.ndarray, task: str) -> dict:
    """按任务类型选择口径计算 AUC / F1 / MCC / ACC。"""
    meta = TASK_META[task]
    if len(classes) == 2:
        pos_col = int(np.where(classes == meta["positive_label"])[0][0])
        auc = roc_auc_score(y_true, proba[:, pos_col])
        y_pred = classes[np.argmax(proba, axis=1)]
        f1 = f1_score(y_true, y_pred, pos_label=meta["positive_label"])
    else:
        # 多分类：one-vs-rest 逐类算 AUC 再取宏平均，避免 roc_auc_score 的 multi_class 参数弃用警告
        aucs = [roc_auc_score((y_true == c).astype(int), proba[:, i]) for i, c in enumerate(classes)]
        auc = float(np.mean(aucs))
        y_pred = classes[np.argmax(proba, axis=1)]
        f1 = f1_score(y_true, y_pred, average="macro")
    return {
        "auc": float(auc),
        "f1": float(f1),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "acc": float(accuracy_score(y_true, y_pred)),
        "_per_class_auc": (
            [float(a) for a in aucs] if len(classes) > 2 else None
        ),
    }


def top_kmers(clf, feature_names: np.ndarray, n: int = 20) -> str:
    """输出高权重 k-mer：二分类给正/负两个方向，多分类按类别分别给正向 Top-n。"""
    lines: list[str] = []
    # OvR 包装器自身没有 coef_，每个子分类器各有一行（一类一行的 OvR 权重）
    coef = (clf.coef_ if hasattr(clf, "coef_")
            else np.vstack([e.coef_ for e in clf.estimators_]))
    if coef.shape[0] == 1:  # 二分类只有一行系数
        w = coef[0]
        order_pos = np.argsort(w)[::-1][:n]
        order_neg = np.argsort(w)[:n]
        lines.append(f"  【正类权重 Top-{n}（越靠前越像正类）】")
        lines.append("    " + ", ".join(f"{feature_names[i]}({w[i]:+.3f})" for i in order_pos))
        lines.append(f"  【负类权重 Top-{n}（越靠前越像负类）】")
        lines.append("    " + ", ".join(f"{feature_names[i]}({w[i]:+.3f})" for i in order_neg))
    else:
        for ci, row in enumerate(coef):
            order = np.argsort(row)[::-1][:n]
            lines.append(f"  【类别 {ci} 正向权重 Top-{n}】")
            lines.append("    " + ", ".join(f"{feature_names[i]}({row[i]:+.3f})" for i in order))
    return "\n".join(lines)


def append_metrics(out_path: Path, rows: list[dict]) -> pd.DataFrame:
    """
    追加写入指标表。若已有同 (task, k, model) 的行则先删掉，保证重复运行不会产生重复记录。
    """
    new_df = pd.DataFrame(rows, columns=METRIC_COLS)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        old = pd.read_csv(out_path)
        old = old[list(METRIC_COLS)]
        keys = set(zip(new_df["task"], new_df["k"], new_df["model"]))
        keep = [
            (t, k, m) not in keys
            for t, k, m in zip(old["task"], old["k"], old["model"])
        ]
        combined = pd.concat([old.loc[keep], new_df], ignore_index=True)
    else:
        combined = new_df
    # 固定排序：先任务名，再 k，结果表读起来稳定
    combined = combined.sort_values(["task", "k"], kind="stable").reset_index(drop=True)
    combined.to_csv(out_path, index=False, float_format="%.6f")
    return combined


# --------------------------------------------------------------------------- #
# 单个 (task, k) 的完整流程
# --------------------------------------------------------------------------- #
def run_one(data_dir: Path, out_report_dir: Path, task: str, k: int, args) -> dict:
    print(f"\n[{task}] k={k} …")
    train = load_split(data_dir, task, "train")
    dev = load_split(data_dir, task, "dev")
    test = load_split(data_dir, task, "test")
    print(f"    样本：train={len(train)} dev={len(dev)} test={len(test)}")

    removed = 0
    if args.drop_train_overlap:
        train, removed = drop_train_overlap(train, test)
        print(f"    消融：剔除与 test 重复的训练序列 {removed} 条 → train={len(train)}")

    X_train, X_dev, X_test, vectorizer, _ = build_features(
        train["sequence"], dev["sequence"], test["sequence"],
        k=k, min_df=args.min_df, max_features=args.max_features, binary=args.binary,
    )
    y_train, y_dev, y_test = train["label"].to_numpy(), dev["label"].to_numpy(), test["label"].to_numpy()

    clf = fit_model(
        X_train, y_train, C=args.C, max_iter=args.max_iter,
        seed=args.seed, n_classes=TASK_META[task]["n_classes"],
    )

    classes = clf.classes_
    proba_test = clf.predict_proba(X_test)
    proba_dev = clf.predict_proba(X_dev)
    m_test = compute_metrics(y_test, proba_test, classes, task)
    m_dev = compute_metrics(y_dev, proba_dev, classes, task)

    print(
        f"    test：AUC={m_test['auc']:.4f}  F1={m_test['f1']:.4f}  "
        f"MCC={m_test['mcc']:.4f}  ACC={m_test['acc']:.4f}"
    )
    print(f"    dev ：AUC={m_dev['auc']:.4f}  F1={m_dev['f1']:.4f}  ACC={m_dev['acc']:.4f}")

    # 分类报告 + Top-20 k-mer，落盘成文本，便于第 8 阶段写论文时直接引用
    target_names = [TASK_META[task]["label_names"][int(c)] for c in classes]
    report = classification_report(
        y_test, classes[np.argmax(proba_test, axis=1)],
        labels=classes, target_names=target_names, digits=4, zero_division=0,
    )
    feat_names = vectorizer.get_feature_names_out()
    kmers_txt = top_kmers(clf, feat_names, n=args.top_n)

    out_report_dir.mkdir(parents=True, exist_ok=True)
    suffix = ("_binary" if args.binary else "") + ("_dedup" if args.drop_train_overlap else "")
    txt_path = out_report_dir / f"{task}_k{k}{suffix}.txt"
    auc_desc = (
        f"正类(label={TASK_META[task]['positive_label']}) 概率 AUC"
        if TASK_META[task]["n_classes"] == 2
        else f"OvR 宏平均 AUC，逐类 {m_test['_per_class_auc']}"
    )
    with txt_path.open("w", encoding="utf-8") as f:
        f.write(f"任务：{task}  |  k={k}  |  模型：{MODEL_NAME}\n")
        f.write(f"样本：train={len(train)} dev={len(dev)} test={len(test)}"
                + (f"（已剔除与 test 重复的 {removed} 条训练序列）" if args.drop_train_overlap else "") + "\n")
        f.write(f"超参：C={args.C}  max_iter={args.max_iter}  min_df={args.min_df}  "
                f"class_weight=balanced  seed={args.seed}\n")
        f.write(f"词表大小：{X_train.shape[1]}（仅用 train 拟合，dev/test 只 transform）\n\n")
        f.write(f"test 指标：AUC={m_test['auc']:.6f}  F1={m_test['f1']:.6f}  "
                f"MCC={m_test['mcc']:.6f}  ACC={m_test['acc']:.6f}\n")
        f.write(f"dev  指标：AUC={m_dev['auc']:.6f}  F1={m_dev['f1']:.6f}  "
                f"MCC={m_dev['mcc']:.6f}  ACC={m_dev['acc']:.6f}\n")
        f.write(f"AUC 口径：{auc_desc}\n")
        f.write(f"F1 口径：{'正类 F1' if TASK_META[task]['n_classes'] == 2 else 'macro-F1'}\n\n")
        f.write("分类报告（test）：\n")
        f.write(report + "\n")
        f.write(f"Top-{args.top_n} 高权重 k-mer：\n")
        f.write(kmers_txt + "\n")
    print(f"    报告已写入 {rel(txt_path)}")

    return {
        "task": task, "k": k, "model": MODEL_NAME,
        "auc": round(m_test["auc"], 6), "f1": round(m_test["f1"], 6),
        "mcc": round(m_test["mcc"], 6), "acc": round(m_test["acc"], 6),
    }


# --------------------------------------------------------------------------- #
# 命令行入口
# --------------------------------------------------------------------------- #
def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="k-mer + TF-IDF + 逻辑回归基线（GUE promoter / splice_site）"
    )
    p.add_argument("--data-dir", type=Path, default=ROOT / "data" / "processed",
                   help="处理后数据目录，内含 <task>/{train,dev,test}.csv")
    p.add_argument("--tasks", nargs="+", default=["promoter", "splice_site"],
                   choices=list(TASK_META), help="要跑的任务")
    p.add_argument("--ks", nargs="+", type=int, default=[3, 4, 5, 6], help="k-mer 长度列表")
    p.add_argument("--out", type=Path, default=ROOT / "results" / "baseline_metrics.csv",
                   help="指标汇总 csv（追加写入）")
    p.add_argument("--report-dir", type=Path, default=ROOT / "results" / "kmer_reports",
                   help="分类报告与 Top-k-mer 文本目录")
    p.add_argument("--C", type=float, default=1.0, help="逻辑回归正则强度倒数")
    p.add_argument("--max-iter", type=int, default=2000, help="逻辑回归最大迭代次数")
    p.add_argument("--min-df", type=int, default=2, help="k-mer 最小文档频率")
    p.add_argument("--max-features", type=int, default=None, help="词表上限（默认不限制）")
    p.add_argument("--top-n", type=int, default=20, help="输出的高权重 k-mer 数量")
    p.add_argument("--seed", type=int, default=42, help="随机种子")
    p.add_argument("--binary", action="store_true",
                   help="诊断：k-mer 计数改为 0/1 出现标记（不改变主结果，用于解释 TF-IDF 计数被稀释的问题）")
    p.add_argument("--drop-train-overlap", action="store_true",
                   help="消融：剔除与 test 完全重复的训练序列，检查泄漏影响")
    args = p.parse_args(argv)
    # 统一转成绝对路径，避免相对路径拼到项目根之外导致后续路径处理出错
    for name in ("data_dir", "out", "report_dir"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    print("=" * 78)
    print("k-mer 基线：词频 + TF-IDF + 逻辑回归")
    print(f"任务={args.tasks}  k={args.ks}  模型={MODEL_NAME}  seed={args.seed}")
    print(f"数据目录={args.data_dir}")
    print("=" * 78)

    rows: list[dict] = []
    t_all = time.time()
    for task in args.tasks:
        # 每个任务只读一次数据，避免 4 个 k 重复 IO
        for k in args.ks:
            try:
                rows.append(run_one(args.data_dir, args.report_dir, task, k, args))
            except Exception as exc:  # 单个 (task,k) 失败不应中断整轮实验
                print(f"    [失败] {task} k={k}: {type(exc).__name__}: {exc}", file=sys.stderr)

    if rows:
        combined = append_metrics(args.out, rows)
        print("\n" + "=" * 78)
        print(f"已写入 {rel(args.out)}（共 {len(combined)} 行）")
        print(combined.to_string(index=False))
    else:
        print("\n没有任何成功的结果，未写入指标表", file=sys.stderr)

    # 顺手记一份元信息，第 4 阶段汇总时需要知道基线是怎么跑的
    meta_path = ROOT / "results" / "baseline_kmer_meta.json"
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps({
        "model": MODEL_NAME,
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "n_rows": len(rows),
        "elapsed_sec": round(time.time() - t_all, 1),
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"总耗时 {time.time() - t_all:.1f}s")
    return 0 if rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
