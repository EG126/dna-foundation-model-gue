"""
上下文长度消融：窗口多长才够
================================

动机
----
主实验固定在 300 bp（启动子）/ 400 bp（剪接位点），这是数据集给定长度，
不是"够用"的长度。DNA 基础模型最大的卖点是长上下文（NT-500M 支持 2048 token），
但"长上下文有多有用"必须用曲线说话，不能靠模型卡宣称。

本脚本对 **DNABERT-2** 做窗口扫描：把序列中心裁剪到 L bp，重新提表征、重训探针，
同时用**完全相同的窗口与训练子集**重训 k-mer 基线作对照。要回答的是：
性能随窗口长度怎么变？基础模型和词频基线谁更吃上下文？

设计
----
1. **唯一变量是窗口长度**。training 行号在扫窗前一次性抽样固定（分层 12,000 条，
   seed=42），后续每个窗口复用同一批行号；dev/test 用全量。因此不同窗口之间
   的差异不可能来自样本变化。
2. **中心裁剪**。`start = (L_orig - L) // 2`，保留序列中心。对启动子这类
   "元件可能在任意位置"的任务这是中性选择；对剪接位点，donor/acceptor 通常在
   序列中部，中心裁剪能保留信号。
3. **k-mer 同窗口对照**。否则无法区分"信息变少了"和"模型不吃上下文"。
   k-mer 固定 k=6（与主表最佳 k 一致），min_df=2，不做逐窗口调参。
4. **口径一致**。探针复用 probe_eval 的 fit_probe_full / compute_metrics。
5. **训练子集规模的诚实披露**：为了让 5 个窗口 × 2 任务的扫描在 CPU 上可完成，
   训练集固定为 1.2 万条（主表用全量）。因此**全长窗口的数字不等于主表数字**，
   曲线内部自洽，跨表不可直接比。CSV 里记了 n_train。

产出
----
  embeddings/length/dnabert2_w{L}_{task}_{split}.npy
  results/length_sweep.csv
  figures/length_sweep.png

用法
----
  python src/length_sweep.py --extract     # 只提表征（约 80 分钟，CPU）
  python src/length_sweep.py --eval-only   # 只训练与出图（约 10 分钟）
  python src/length_sweep.py               # 两步都做
  python src/length_sweep.py --limit 300   # 冒烟测试
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.extract_embeddings import MODELS, fmt, forward_hidden, load_model, pool_all  # noqa: E402
from src.probe_eval import (                                                        # noqa: E402
    C_REG, MAX_ITER, SEED, TASKS, compute_metrics, fit_probe_full,
)
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer        # noqa: E402
from sklearn.linear_model import LogisticRegression                                  # noqa: E402
from sklearn.multiclass import OneVsRestClassifier                                   # noqa: E402
from sklearn.model_selection import train_test_split                                 # noqa: E402

DATA_DIR = ROOT / "data" / "processed"
OUT_DIR = ROOT / "embeddings" / "length"
RES_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
CSV_PATH = RES_DIR / "length_sweep.csv"
FIG_PATH = FIG_DIR / "length_sweep.png"
SAMPLE_IDX = OUT_DIR / "train_sample_idx.json"
TOKEN_MED = OUT_DIR / "token_med.json"

# 窗口长度（bp）。promoter 原生 300，splice 原生 400；裁定长度只放到原生长度。
WINDOWS = {"promoter": [50, 100, 200, 300],
           "splice_site": [50, 100, 200, 400]}
NATIVE = {"promoter": 300, "splice_site": 400}
N_TRAIN = 12000
CHUNK = 2000
BATCH = 16
TASK_CN = {"promoter": "启动子识别", "splice_site": "剪接位点识别"}


# --------------------------------------------------------------------------- #
def center_crop(seq: str, window: int) -> str:
    """中心裁剪。window >= len(seq) 时原样返回（不 pad）。"""
    L = len(seq)
    if window >= L:
        return seq
    start = (L - window) // 2
    return seq[start:start + window]


def load_split(task: str, split: str) -> tuple[list[str], np.ndarray]:
    df = pd.read_csv(DATA_DIR / task / f"{split}.csv")
    return df["sequence"].astype(str).tolist(), df["label"].to_numpy().astype(np.int64)


def get_train_index(task: str, n: int) -> np.ndarray:
    """一次性分层抽样训练行号，落盘复用，保证各窗口用的是同一批样本。"""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    store = {}
    if SAMPLE_IDX.exists():
        store = json.loads(SAMPLE_IDX.read_text(encoding="utf-8"))
    if task in store:
        idx = np.asarray(store[task], dtype=np.int64)
        if len(idx) == min(n, N_TRAIN):
            return idx

    seqs, y = load_split(task, "train")
    if n <= N_TRAIN:
        idx = np.arange(n)
    else:
        pos = np.arange(n)
        idx, _ = train_test_split(pos, train_size=N_TRAIN, stratify=y, random_state=SEED)
        idx = np.sort(idx)
    store[task] = idx.tolist()
    SAMPLE_IDX.write_text(json.dumps(store), encoding="utf-8")
    return idx


# --------------------------------------------------------------------------- #
def extract_window(tok, model, task: str, window: int, split: str,
                   force: bool = False, limit: int = 0) -> None:
    seqs, labels = load_split(task, split)
    if limit:
        seqs, labels = seqs[:limit], labels[:limit]
    seqs = [center_crop(s, window) for s in seqs]
    n = len(seqs)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # train 只提探针真正会读的那一子集（默认 12,000 条）：eval 用绝对行号 idx_tr 取行，
    # 所以文件仍按全尺寸分配、语义不变，未写入的行恒为 0 且永不读取。
    # 不这么做就要多算 3~4 倍的行（promoter 47,356 vs 12,000），纯浪费。
    if split == "train" and not limit:
        rows_sel = get_train_index(task, n)
    else:
        rows_sel = np.arange(n)
    m = len(rows_sel)

    path = OUT_DIR / f"dnabert2_w{window}_{task}_{split}.npy"
    lab_path = OUT_DIR / f"dnabert2_w{window}_{task}_{split}_labels.npy"
    prog_path = OUT_DIR / f".progress_w{window}_{task}_{split}.json"

    # 完成判定只信进度文件：memmap 预分配的形状恒等于目标形状，不能当完成依据
    prog: dict = {}
    if prog_path.exists():
        try:
            prog = json.loads(prog_path.read_text(encoding="utf-8"))
        except Exception:
            prog = {}
    done_prev = int(prog.get("done", 0))

    if not force and done_prev >= m and path.exists():
        print(f"[{task}/w{window}/{split}] 已完成 {m}/{m}，跳过", flush=True)
        return

    if not force and 0 < done_prev < m and path.exists():
        done = (done_prev // CHUNK) * CHUNK
        out = np.lib.format.open_memmap(path, mode="r+")
        print(f"[{task}/w{window}/{split}] 续跑：从 {done}/{m}", flush=True)
    else:
        done = 0
        out = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(n, 768))
        np.save(lab_path, labels)

    lens = np.array([len(s) for s in seqs])[rows_sel]
    order = rows_sel[np.argsort(lens, kind="stable")]      # 只在选中的行内按长度排序
    t0 = time.time()
    tok_lens = []
    for ci in range(done, m, CHUNK):
        end_c = min(ci + CHUNK, m)
        for bi in range(ci, end_c, BATCH):
            idx = order[bi:bi + BATCH]
            sub = [seqs[i] for i in idx]
            enc = tok(sub, return_tensors="pt", padding=True, truncation=True, max_length=512)
            enc = {k: v for k, v in enc.items() if k in ("input_ids", "attention_mask")}
            with torch.no_grad():
                h = forward_hidden(model, enc, MODELS["dnabert2"])
                pooled = pool_all(h, enc["attention_mask"])
            tok_lens.extend(enc["attention_mask"].sum(dim=1).tolist())
            out[np.asarray(idx)] = pooled["mean"].astype(np.float32)
            del h, pooled, enc
        out.flush()
        prog_path.write_text(json.dumps({"done": end_c, "n": m}), encoding="utf-8")

        if end_c % 2000 == 0 or end_c == m:
            el = time.time() - t0
            print(f"  [{task}/w{window}/{split}] {end_c}/{m} ({100*end_c/m:5.1f}%)"
                  f" | {(end_c-done)/max(el,1e-9):6.1f} 条/s", flush=True)

    out.flush()
    el = time.time() - t0
    med = int(np.median(tok_lens)) if tok_lens else 0
    _note_token_med(task, window, split, med)
    print(f"[{task}/w{window}/{split}] {m} 条完成 | {m/max(el,1e-9):5.1f} 条/s | "
          f"{fmt(el)} | token 中位 {med}", flush=True)
    gc.collect()


def _note_token_med(task: str, window: int, split: str, med: int) -> None:
    """记录每个 (task, window, split) 的 BPE token 中位数。

    bp 与 token 不是线性关系（DNABERT-2 用 3~6-mer 动态 BPE），
    所以"上下文长度"必须同时报两个单位，否则读者会以为 300 bp 就是 300 个输入位。
    """
    d = {}
    if TOKEN_MED.exists():
        try:
            d = json.loads(TOKEN_MED.read_text(encoding="utf-8"))
        except Exception:
            d = {}
    d[f"{task}|{window}|{split}"] = med
    TOKEN_MED.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")


def load_token_med(task: str, window: int) -> int:
    try:
        d = json.loads(TOKEN_MED.read_text(encoding="utf-8"))
        return int(d.get(f"{task}|{window}|test", -1))
    except Exception:
        return -1


# --------------------------------------------------------------------------- #
def eval_all(limit: int = 0) -> pd.DataFrame:
    rows = []
    for task in TASKS:
        seqs_tr_all, y_tr_all = load_split(task, "train")
        seqs_dev_all, y_dev_all = load_split(task, "dev")
        seqs_te_all, y_te_all = load_split(task, "test")
        if limit:
            seqs_tr_all, y_tr_all = seqs_tr_all[:limit], y_tr_all[:limit]
            seqs_dev_all, y_dev_all = seqs_dev_all[:limit], y_dev_all[:limit]
            seqs_te_all, y_te_all = seqs_te_all[:limit], y_te_all[:limit]

        n_all = len(seqs_tr_all)
        idx_tr = get_train_index(task, n_all)
        n_classes = len(np.unique(y_tr_all[idx_tr]))
        print(f"\n=== {task} （训练子集 {len(idx_tr)}/{n_all}，dev={len(y_dev_all)}，test={len(y_te_all)}）===",
              flush=True)

        for window in WINDOWS[task]:
            t0 = time.time()
            tag = "（全长）" if window == NATIVE[task] else ""
            # ---- DNABERT-2 冻结表征 ----
            X_tr = np.load(OUT_DIR / f"dnabert2_w{window}_{task}_train.npy", mmap_mode="r")
            X_dev = np.load(OUT_DIR / f"dnabert2_w{window}_{task}_dev.npy", mmap_mode="r")
            X_te = np.load(OUT_DIR / f"dnabert2_w{window}_{task}_test.npy", mmap_mode="r")
            y_tr = np.load(OUT_DIR / f"dnabert2_w{window}_{task}_train_labels.npy")
            if limit:
                X_tr, X_dev, X_te = X_tr[:limit], X_dev[:limit], X_te[:limit]
                y_tr = y_tr[:limit]
            else:
                X_tr = np.ascontiguousarray(X_tr[idx_tr])   # 只取固定的训练子集行
            y_tr_use = y_tr_all[idx_tr] if not limit else y_tr

            proba_dev, proba_te, _ = fit_probe_full(
                np.asarray(X_tr, dtype=np.float32), y_tr_use,
                np.asarray(X_dev, dtype=np.float32), np.asarray(X_te, dtype=np.float32),
                n_classes, seed=SEED)
            classes = np.unique(y_tr_use)
            p_dev = compute_metrics(y_dev_all, proba_dev, classes, task)
            p_te = compute_metrics(y_te_all, proba_te, classes, task)

            # ---- k-mer 基线：同一窗口、同一训练子集 ----
            crop = lambda arr: [center_crop(s, window) for s in arr]
            kma_dev, kma_te, kmc = _fit_kmer_full(
                [seqs_tr_all[i] for i in idx_tr], y_tr_all[idx_tr],
                crop(seqs_dev_all), crop(seqs_te_all), k=6)
            k_dev = compute_metrics(y_dev_all, kma_dev, kmc, task)
            k_te = compute_metrics(y_te_all, kma_te, kmc, task)

            rows.append({
                "task": task, "window": window, "native": window == NATIVE[task],
                "n_train": int(len(idx_tr)),
                "probe_dev_auc": p_dev["auc"], "probe_test_auc": p_te["auc"],
                "probe_test_f1": p_te["f1"], "probe_test_mcc": p_te["mcc"],
                "kmer_dev_auc": k_dev["auc"], "kmer_test_auc": k_te["auc"],
                "kmer_test_f1": k_te["f1"], "kmer_test_mcc": k_te["mcc"],
                "delta_auc": p_te["auc"] - k_te["auc"],
                "seconds": round(time.time() - t0, 1),
            })
            print(f"  w={window:3d} bp {tag:6s} probe AUC={p_te['auc']:.4f} (dev {p_dev['auc']:.4f})"
                  f" | k-mer {k_te['auc']:.4f} | Δ={p_te['auc']-k_te['auc']:+.4f}"
                  f" | {time.time()-t0:.0f}s", flush=True)
            del X_tr, X_dev, X_te
            gc.collect()
    return pd.DataFrame(rows)


def _fit_kmer_full(seq_tr, y_tr, seq_dev, seq_te, k: int):
    """一次拟合，同时给出 dev/test 概率（与 probe_eval.kmer_pipeline 同参数）。"""
    vec = CountVectorizer(analyzer="char", ngram_range=(k, k), dtype=np.int32, min_df=2)
    Xtr = vec.fit_transform(seq_tr)
    Xdev, Xte = vec.transform(seq_dev), vec.transform(seq_te)
    tfidf = TfidfTransformer(sublinear_tf=True).fit(Xtr)
    Xtr, Xdev, Xte = tfidf.transform(Xtr), tfidf.transform(Xdev), tfidf.transform(Xte)
    n_classes = len(np.unique(y_tr))
    base = LogisticRegression(C=C_REG, class_weight="balanced", random_state=SEED,
                              max_iter=MAX_ITER, solver="liblinear")
    # 多类走 OvR，与探针一致（见 src/probe_eval.py::kmer_pipeline 的说明）
    clf = base if n_classes == 2 else OneVsRestClassifier(base, n_jobs=1)
    clf.fit(Xtr, y_tr)
    return clf.predict_proba(Xdev), clf.predict_proba(Xte), clf.classes_


# --------------------------------------------------------------------------- #
def plot_sweep(df: pd.DataFrame, token_med: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["font.size"] = 10.5

    tasks = [t for t in TASKS if t in set(df.task)]
    fig, axes = plt.subplots(1, len(tasks), figsize=(6.6 * len(tasks), 5.0), squeeze=False)

    for ax, task in zip(axes[0], tasks):
        d = df[df.task == task].sort_values("window")
        x = d.window.to_numpy()

        ax.plot(x, d.probe_test_auc, "-o", color="#4C78A8", lw=2.0, ms=6,
                label="DNABERT-2 冻结表征 + 线性探针", zorder=3)
        ax.plot(x, d.kmer_test_auc, "-s", color="#9E9E9E", lw=1.6, ms=5,
                label="k-mer (k=6) + TF-IDF + 逻辑回归", zorder=2)
        ax.fill_between(x, d.kmer_test_auc, d.probe_test_auc, color="#4C78A8",
                        alpha=0.10, zorder=1)

        nat = NATIVE[task]
        ax.axvline(nat, color="#B0B0B0", ls=":", lw=1.1, zorder=0)
        ax.annotate("全长（主表口径）", (nat, d.probe_test_auc.min()),
                    xytext=(-5, 4), textcoords="offset points",
                    ha="right", fontsize=8.5, color="#666666")

        for _, r in d.iterrows():
            ax.annotate(f"{r.probe_test_auc:.3f}", (r.window, r.probe_test_auc),
                        xytext=(0, 7), textcoords="offset points",
                        ha="center", fontsize=7.8, color="#4C78A8")
            ax.annotate(f"{r.kmer_test_auc:.3f}", (r.window, r.kmer_test_auc),
                        xytext=(0, -13), textcoords="offset points",
                        ha="center", fontsize=7.8, color="#757575")

        # 次坐标轴标注 token 数（BPE 动态分词，bp 与 token 不是线性关系）
        ax2 = ax.twiny()
        ax2.set_xlim(ax.get_xlim())
        ax2.set_xticks(x)
        ax2.set_xticklabels([("?" if token_med.get((task, int(w)), -1) in (-1, None)
                             else str(int(token_med[(task, int(w))]))) for w in x],
                            fontsize=8.5)
        ax2.set_xlabel("BPE token 中位数", fontsize=9)

        gain = d.probe_test_auc.iloc[-1] - d.probe_test_auc.iloc[0]
        ax.set_title(f"{TASK_CN.get(task, task)}：{x[0]}→{x[-1]} bp，AUC {gain:+.4f}",
                     fontsize=11.5)
        ax.set_xlabel("中心窗口长度 (bp)")
        ax.set_ylabel("test AUC")
        lo = min(d.probe_test_auc.min(), d.kmer_test_auc.min())
        hi = max(d.probe_test_auc.max(), d.kmer_test_auc.max())
        ax.set_ylim(lo - 0.03, hi + 0.03)
        ax.grid(alpha=0.25, ls="--", lw=0.6)
        ax.legend(loc="lower right", fontsize=8.8, framealpha=0.92)

    fig.suptitle("上下文长度消融：DNABERT-2 vs k-mer 基线（同一训练子集、同一窗口）",
                 fontsize=12.5)
    fig.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PATH, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(f"\n图已保存 {FIG_PATH.relative_to(ROOT)}")


# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description="上下文长度消融（DNABERT-2 vs k-mer）")
    ap.add_argument("--extract", action="store_true", help="只提表征")
    ap.add_argument("--eval-only", action="store_true", help="只训练与出图")
    ap.add_argument("--limit", type=int, default=0, help="每 split 只取前 N 条（冒烟测试）")
    ap.add_argument("--threads", type=int, default=0, help="0=自动")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    n_cpu = os.cpu_count() or 4
    args.threads = args.threads or max(2, min(12, n_cpu // 2))
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(max(1, min(4, args.threads // 2)))
    print(f"线程={args.threads}  torch={torch.__version__}  设备=cpu", flush=True)

    if not args.eval_only:
        tok, model, _ = load_model(MODELS["dnabert2"], "cpu")
        for task in TASKS:
            for window in WINDOWS[task]:
                for split in ("train", "dev", "test"):
                    extract_window(tok, model, task, window, split,
                                   force=args.force, limit=args.limit)
                gc.collect()

    if args.extract:
        return 0

    df = eval_all(limit=args.limit)
    if args.limit:
        print("\n（--limit 模式，不写 CSV/图）")
        return 0
    df.to_csv(CSV_PATH, index=False, encoding="utf-8")
    print(f"\n结果已写入 {CSV_PATH.relative_to(ROOT)}（{len(df)} 行）")
    tmed = {(task, w): load_token_med(task, w) for task in TASKS for w in WINDOWS[task]}
    plot_sweep(df, token_med=tmed)
    print("\n[窗口增益]")
    for task in TASKS:
        d = df[df.task == task].sort_values("window")
        if d.empty:
            continue
        small, large = d.iloc[0], d.iloc[-1]
        print(f"  {task:11s} {int(small.window)}→{int(large.window)} bp："
              f"探针 {small.probe_test_auc:.4f}→{large.probe_test_auc:.4f} "
              f"({large.probe_test_auc-small.probe_test_auc:+.4f}) | "
              f"k-mer {small.kmer_test_auc:.4f}→{large.kmer_test_auc:.4f} "
              f"({large.kmer_test_auc-small.kmer_test_auc:+.4f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
