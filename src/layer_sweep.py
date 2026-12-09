"""
DNABERT-2 层深消融：线性探针该读第几层
==========================================

动机
----
主实验只取了末层隐状态，这是"默认做法"而不是"被验证过的选择"。NLP 的探针研究
（Tenney et al., 2019, BERT Rediscovers the Classical NLP Pipeline）反复观察到
中间层往往比末层携带更多可直接线性解码的信息：末层为了做 MLM 预训练任务，
会把表征进一步朝"词表分布"推，反而压缩了下游任务需要的特征。

DNA 基础模型社区沿用了"末层 + 池化"的惯例，但很少有工作把这条曲线画出来。
本脚本对 DNABERT-2 的 13 个位置（输入嵌入 + 12 个 Transformer 层）分别做
均值池化 + 线性探针，回答一个具体问题：**末层是不是最优层？差多少？**

实现要点
--------
1. **一趟前向拿全部层**：在 `model.encoder.layer` 上挂 forward hook，一次前向
   同时收集 12 层输出，不重复计算。相对逐层重跑，成本是 1/13。
2. **还原 unpad**：DNABERT-2 的 MosaicBERT 实现在 encoder 内部做了 unpad
   （把 pad token 移除以省算力），所以 hook 拿到的是 (有效 token 总数, 768) 的
   扁平张量，必须按每行的有效长度切回去，才能做正确的 mean pooling。
3. **正确性锚点**：第 12 层的均值池化必须复现主表
   `results/main_comparison.csv` 里 dnabert2/mean 的 test AUC（容差 2e-3）。
   对不上就说明 hook 或还原链路有问题，脚本直接报错而不是继续产数。
4. **口径一致**：复用 probe_eval 的 fit_probe_full / compute_metrics，
   标准化只在 train 上 fit，C=1.0 不做网格搜索，与主表逐位同构。

产出
----
  embeddings/layers/dnabert2_layers_{task}_{split}.npy   (n, 13, 768) float32
  results/layer_sweep.csv                                每层 × 每任务的 dev/test 指标
  figures/layer_sweep.png                                层深-性能曲线

用法
----
  python src/layer_sweep.py --extract        # 只提表征（约 80–100 分钟，CPU）
  python src/layer_sweep.py --eval-only      # 只训练探针并出图（约 15 分钟）
  python src/layer_sweep.py                  # 两步都做
  python src/layer_sweep.py --limit 500      # 冒烟测试（每 split 取前 500 条）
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

from src.extract_embeddings import MODELS, fmt, load_model          # noqa: E402
from src.probe_eval import (                                        # noqa: E402
    TASKS, compute_metrics, fit_probe_full,
)

DATA_DIR = ROOT / "data" / "processed"
OUT_DIR = ROOT / "embeddings" / "layers"
RES_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
CMP_CSV = RES_DIR / "main_comparison.csv"
LAYERS_CSV = RES_DIR / "layer_sweep.csv"
FIG_PATH = FIG_DIR / "layer_sweep.png"

N_LAYERS = 13          # 0 = 输入嵌入，1..12 = 12 个 Transformer 层的输出
HIDDEN = 768
CHUNK = 2000           # 每批落盘的行数（也是续跑粒度）
TASK_CN = {"promoter": "启动子识别", "splice_site": "剪接位点识别"}

# 主表锚点：末层均值池化 + 线性探针的 test AUC。第 12 层必须复现这两个数。
ANCHOR = {"promoter": 0.953714, "splice_site": 0.728182}
ANCHOR_TOL = 1e-6       # 实测差 4.6e-08（promoter）；2e-3 是它的 4 万倍、也等于主效应 0.0087 的 23%，
                        # 池化/unpad 真漂 0.002 时仍会显示 ✅。对账对象是 6 位小数 CSV，1e-6 够用。


# --------------------------------------------------------------------------- #
# 池化与 unpad 还原
# --------------------------------------------------------------------------- #
def masked_mean(h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """按 attention_mask 对 token 维求均值，pad 位置不参与（与主表 pool_all 同式）。"""
    m = mask.unsqueeze(-1).to(h.dtype)
    return (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)


def restore_unpad(unpad: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """把 unpad 后的 (有效 token 总数, H) 还原成 (B, L, H)。

    MosaicBERT 的 unpad_input 用 `torch.nonzero(mask.flatten())` 取索引，
    顺序是行优先的，所以第 i 行在扁平张量里占一段连续区间。
    """
    B, L = mask.shape
    H = unpad.shape[-1]
    out = unpad.new_zeros((B, L, H))
    off = 0
    for i, ln in enumerate(mask.sum(dim=1).tolist()):
        ln = int(ln)
        out[i, :ln] = unpad[off:off + ln]
        off += ln
    return out


# --------------------------------------------------------------------------- #
# 提表征：一趟前向 + forward hook 收集 12 层
# --------------------------------------------------------------------------- #
def extract_split(tok, model, task: str, split: str, batch_size: int = 16,
                  force: bool = False, limit: int = 0) -> None:
    df = pd.read_csv(DATA_DIR / task / f"{split}.csv")
    if limit:
        df = df.head(limit).reset_index(drop=True)
    seqs = df["sequence"].astype(str).tolist()
    labels = df["label"].to_numpy().astype(np.int64)
    n = len(seqs)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"dnabert2_layers_{task}_{split}.npy"
    lab_path = OUT_DIR / f"dnabert2_layers_{task}_{split}_labels.npy"
    prog_path = OUT_DIR / f".progress_{task}_{split}.json"

    # ---- 完成判定：只信进度文件 ----
    # 注意：memmap 是**按全尺寸预分配**的，文件形状永远等于目标形状，
    # 因此"形状对得上"绝不能当作"数据已填满"（踩过：中断后 2000/36496 被当成已完成）。
    prog: dict = {}
    if prog_path.exists():
        try:
            prog = json.loads(prog_path.read_text(encoding="utf-8"))
        except Exception:
            prog = {}
    done_prev = int(prog.get("done", 0))

    if not force and done_prev >= n and out_path.exists():
        print(f"[{task}/{split}] 已完成 {n}/{n}，跳过", flush=True)
        return

    if not force and 0 < done_prev < n and out_path.exists():
        done = (done_prev // CHUNK) * CHUNK      # 只信任完整块
        arr = np.lib.format.open_memmap(out_path, mode="r+")
        print(f"[{task}/{split}] 续跑：从 {done}/{n} 继续", flush=True)
    else:
        done = 0
        arr = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float32,
                                        shape=(n, N_LAYERS, HIDDEN))
        np.save(lab_path, labels)
        prog = {}

    # ---- forward hook：注册一次，全程复用 ----
    store: dict[int, torch.Tensor] = {}

    def _hook(k: int):
        def fn(_mod, _inp, out):
            store[k] = out[0] if isinstance(out, (tuple, list)) else out
        return fn

    handles = [layer.register_forward_hook(_hook(i))
               for i, layer in enumerate(model.encoder.layer)]
    assert len(handles) == 12, f"期望 12 层，实际 {len(handles)}"

    lens = np.array([len(s) for s in seqs])
    order = np.argsort(lens, kind="stable")     # 长度排序，减少 padding 浪费
    print(f"[{task}/{split}] {n} 条，batch={batch_size}，起点 {done}", flush=True)

    t0 = time.time()
    orig = order.copy()
    try:
        for ci in range(done, n, CHUNK):
            end = min(ci + CHUNK, n)
            idx_all = orig[ci:end]
            tok_lens: list[int] = []
            for bi in range(0, len(idx_all), batch_size):
                idx = idx_all[bi:bi + batch_size]
                sub = [seqs[i] for i in idx]
                enc = tok(sub, return_tensors="pt", padding=True, truncation=True,
                          max_length=512)
                ids = enc["input_ids"]
                mask = enc["attention_mask"]
                tok_lens.extend(mask.sum(dim=1).tolist())

                store.clear()
                with torch.no_grad():
                    model(ids, attention_mask=mask)
                    emb = model.embeddings(ids, torch.zeros_like(ids))

                pooled = [masked_mean(emb.float(), mask)]
                for k in range(12):
                    h = restore_unpad(store[k].float(), mask)
                    pooled.append(masked_mean(h, mask))

                block = np.stack([p.cpu().numpy() for p in pooled], axis=1)  # (B, 13, 768)
                rows = np.asarray(idx)
                arr[rows] = block.astype(np.float32)
                del emb, pooled, block
                store.clear()        # 只清内容，保留 dict 对象（hook 仍指向它）

            arr.flush()
            prog_path.write_text(json.dumps({"done": end, "n": n}), encoding="utf-8")
            gc.collect()

            el = time.time() - t0
            span = end - done
            rate = span / max(el, 1e-6)
            eta = (n - end) / max(rate, 1e-9)
            print(f"  {end}/{n} ({100*end/n:5.1f}%) | {rate:6.1f} 条/s | "
                  f"已用 {fmt(el)} | 预计剩余 {fmt(eta)} | "
                  f"token 中位 {int(np.median(tok_lens)) if tok_lens else 0}", flush=True)
    finally:
        # 无论成功还是中断都要摘钩子，否则残留在模型上的 hook 会污染后续 split
        for h in handles:
            h.remove()
        print(f"[{task}/{split}] 结束，用时 {fmt(time.time() - t0)}", flush=True)


def verify_all(tasks: list[str]) -> bool:
    """内容级校验：memmap 未写入的行恒为 0，真实隐状态不可能恰好全零。

    只查进度文件是不够的——中断时进度和文件可能不同步。这里直接读数据判断。
    """
    ok = True
    print("\n[完整性校验] 检查是否有未写入的行")
    for task in tasks:
        for split in ("train", "dev", "test"):
            p = OUT_DIR / f"dnabert2_layers_{task}_{split}.npy"
            if not p.exists():
                print(f"  ❌ 缺文件 {p.name}")
                ok = False
                continue
            X = np.load(p, mmap_mode="r")
            # 只取末层第 0 维判断该行是否被写过，避免把整个 4 GB 读一遍
            col = np.asarray(X[:, 12, 0])
            zero_rows = int((col == 0).sum())
            flag = "✅" if zero_rows == 0 else "❌"
            print(f"  {flag} {p.name:44s} {X.shape}  未写入行={zero_rows}")
            ok &= zero_rows == 0
    return ok


# --------------------------------------------------------------------------- #
# 逐层训练探针
# --------------------------------------------------------------------------- #
def load_layer(task: str, split: str, layer: int) -> np.ndarray:
    arr = np.load(OUT_DIR / f"dnabert2_layers_{task}_{split}.npy", mmap_mode="r")
    # mmap 切片需要连续内存才能喂给 sklearn，这里显式复制一列
    return np.ascontiguousarray(arr[:, layer, :], dtype=np.float32)


def load_labels(task: str, split: str) -> np.ndarray:
    return np.load(OUT_DIR / f"dnabert2_layers_{task}_{split}_labels.npy")


def eval_all(tasks: list[str], limit: int = 0) -> pd.DataFrame:
    rows = []
    for task in tasks:
        y_tr = load_labels(task, "train")
        y_dev = load_labels(task, "dev")
        y_te = load_labels(task, "test")
        if limit:
            y_tr, y_dev, y_te = y_tr[:limit], y_dev[:limit], y_te[:limit]
        n_classes = len(np.unique(y_tr))
        print(f"\n=== {task} （train={len(y_tr)} dev={len(y_dev)} test={len(y_te)}）===", flush=True)

        for layer in range(N_LAYERS):
            t0 = time.time()
            X_tr = load_layer(task, "train", layer)
            X_dev = load_layer(task, "dev", layer)
            X_te = load_layer(task, "test", layer)
            if limit:
                X_tr, X_dev, X_te = X_tr[:limit], X_dev[:limit], X_te[:limit]

            proba_dev, proba_te, _ = fit_probe_full(X_tr, y_tr, X_dev, X_te,
                                                   n_classes, seed=42)
            dev_m = compute_metrics(y_dev, proba_dev, np.unique(y_tr), task)
            te_m = compute_metrics(y_te, proba_te, np.unique(y_tr), task)
            rows.append({
                "task": task, "layer": layer,
                "layer_label": "input" if layer == 0 else f"L{layer}",
                "n_train": int(len(y_tr)),
                "dev_auc": dev_m["auc"], "test_auc": te_m["auc"],
                "test_f1": te_m["f1"], "test_mcc": te_m["mcc"], "test_acc": te_m["acc"],
                "fit_seconds": round(time.time() - t0, 1),
            })
            print(f"  {('input' if layer==0 else f'L{layer}'):>5s}  "
                  f"dev_AUC={dev_m['auc']:.4f}  test_AUC={te_m['auc']:.4f}  "
                  f"test_F1={te_m['f1']:.4f}  ({time.time()-t0:.0f}s)", flush=True)
            del X_tr, X_dev, X_te
            gc.collect()

    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# 绘图
# --------------------------------------------------------------------------- #
def plot_sweep(df: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["font.size"] = 10.5

    tasks = [t for t in TASKS if t in set(df.task)]
    fig, axes = plt.subplots(1, len(tasks), figsize=(6.6 * len(tasks), 5.0), squeeze=False)

    for ax, task in zip(axes[0], tasks):
        d = df[df.task == task].sort_values("layer")
        x = d.layer.to_numpy()
        ax.plot(x, d.test_auc, "-o", color="#4C78A8", lw=1.8, ms=5,
                label="test AUC", zorder=3)
        ax.plot(x, d.dev_auc, "--s", color="#9E9E9E", lw=1.2, ms=4,
                label="dev AUC", zorder=2, alpha=0.85)

        best_i = int(d.test_auc.idxmax())
        best_row = d.loc[best_i]
        ax.scatter([best_row.layer], [best_row.test_auc], s=170, facecolors="none",
                   edgecolors="#E45756", linewidths=2.0, zorder=5)
        ax.annotate(f"最佳 L{int(best_row.layer)}\n{best_row.test_auc:.4f}",
                    (best_row.layer, best_row.test_auc),
                    xytext=(10, -26), textcoords="offset points",
                    fontsize=9, color="#E45756")

        last = d[d.layer == 12].iloc[0]
        ax.axvline(12, color="#B0B0B0", ls=":", lw=1.1, zorder=1)
        ax.annotate("末层（主表用的）", (12, d.test_auc.min()),
                    xytext=(-6, 6), textcoords="offset points",
                    ha="right", fontsize=8.5, color="#666666")

        gap = best_row.test_auc - last.test_auc
        ax.set_title(f"{TASK_CN.get(task, task)}：最佳层比末层 {'+' if gap>=0 else ''}{gap:.4f} AUC",
                     fontsize=11.5)
        ax.set_xlabel("表征位置（0 = 输入嵌入，k = 第 k 层输出）")
        ax.set_ylabel("test AUC")
        ax.set_xticks(range(N_LAYERS))
        lo = min(d.test_auc.min(), d.dev_auc.min())
        hi = max(d.test_auc.max(), d.dev_auc.max())
        ax.set_ylim(lo - 0.02, hi + 0.02)
        ax.grid(alpha=0.25, ls="--", lw=0.6)
        ax.legend(loc="lower right", fontsize=9, framealpha=0.9)

    fig.suptitle("DNABERT-2 层深消融（均值池化 + 线性探针，冻结）", fontsize=12.5)
    fig.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PATH, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(f"\n图已保存 {FIG_PATH.relative_to(ROOT)}")


# --------------------------------------------------------------------------- #
# 与主表锚点对账
# --------------------------------------------------------------------------- #
def check_anchor(df: pd.DataFrame) -> bool:
    """第 12 层必须复现主表 dnabert2/mean 的 test AUC，否则链路有问题。"""
    if not CMP_CSV.exists():
        print("（主表不存在，跳过锚点校验）")
        return True
    ref = pd.read_csv(CMP_CSV)
    ok = True
    print("\n[锚点校验] 第 12 层 vs 主表 dnabert2/mean")
    for task, want in ANCHOR.items():
        row = df[(df.task == task) & (df.layer == 12)]
        if row.empty:
            continue
        got = float(row.iloc[0].test_auc)
        if CMP_CSV.exists():
            ref_rows = ref[(ref.task == task) & (ref.model == "dnabert2") & (ref.pooling == "mean")]
            if not ref_rows.empty:
                want = float(ref_rows.iloc[0].auc)
        diff = abs(got - want)
        flag = "✅" if diff <= ANCHOR_TOL else "❌"
        print(f"  {flag} {task:11s} 复现 {got:.6f}  主表 {want:.6f}  差 {diff:.2e}")
        ok &= diff <= ANCHOR_TOL
    return ok


# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description="DNABERT-2 层深消融：线性探针该读第几层")
    ap.add_argument("--tasks", nargs="+", default=list(TASKS), choices=list(TASKS))
    ap.add_argument("--extract", action="store_true", help="只提表征")
    ap.add_argument("--eval-only", action="store_true", help="只训练探针并出图")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="每 split 只取前 N 条（冒烟测试）")
    ap.add_argument("--threads", type=int, default=0, help="0=自动（核数一半，上限 12）")
    ap.add_argument("--force", action="store_true", help="忽略已完成块，强制重算")
    args = ap.parse_args()

    n_cpu = os.cpu_count() or 4
    args.threads = args.threads or max(2, min(12, n_cpu // 2))
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(max(1, min(4, args.threads // 2)))
    print(f"线程={args.threads}  torch={torch.__version__}  设备=cpu", flush=True)

    if not args.eval_only:
        spec = MODELS["dnabert2"]
        tok, model, _ = load_model(spec, "cpu")
        for task in args.tasks:
            for split in ("train", "dev", "test"):
                extract_split(tok, model, task, split, args.batch_size,
                              force=args.force, limit=args.limit)
            gc.collect()

    if args.extract:
        return 0

    if not args.limit and not verify_all(args.tasks):
        print("\n❌ 表征文件不完整（存在未写入行），先修复再评估")
        return 1

    df = eval_all(args.tasks, limit=args.limit)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    if args.limit:
        print("\n（--limit 模式，不写 CSV/图）")
        return 0
    df.to_csv(LAYERS_CSV, index=False, encoding="utf-8")
    print(f"\n结果已写入 {LAYERS_CSV.relative_to(ROOT)}（{len(df)} 行）")
    plot_sweep(df)

    ok = check_anchor(df)
    print("\n[最佳层汇总]")
    for task in args.tasks:
        d = df[df.task == task]
        if d.empty:
            continue
        b = d.loc[d.test_auc.idxmax()]
        last = d[d.layer == 12].iloc[0]
        print(f"  {task:11s} 最佳 L{int(b.layer):2d}  test_AUC={b.test_auc:.4f}  "
              f"末层={last.test_auc:.4f}  差={b.test_auc-last.test_auc:+.4f}  "
              f"macro-F1 {last.test_f1:.4f} -> {b.test_f1:.4f}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
