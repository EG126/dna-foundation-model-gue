"""
饱和突变扫描（In Silico Mutagenesis, ISM）
=================================================================

用途
----
把训练好的**线性探针**当作"打分器"，对一条真实序列做逐位点饱和突变：
每个位置依次替换成另外 3 种碱基 → 重新提 DNABERT-2 的冻结 embedding → 过探针得概率 →
Δscore = 突变后分数 − 原始分数。得到 L×4 的 Δscore 矩阵，用热图看模型到底盯着哪些碱基。

做法要点
--------
1. **模型冻结**：与 `extract_embeddings.py` 完全同一条前向路径（末层隐状态 + 池化），
   保证 ISM 用的表征与训练探针时的表征同分布——否则 Δscore 量纲会对不上。
2. **分数口径**：默认 `pred` —— 取"原序列被预测为哪一类，就用那一类的概率"。
   这样 donor 序列打的就是 P(donor)，启动子序列打的就是 P(promoter)，Δ 的方向可解释：
   负值 = 这个碱基换成别的碱基后模型更不认为它是 donor/启动子，即"该位点支持原判断"。
3. **区段扫描**：`--start/--end`（0-based 半开区间）只扫一段，省时且方便聚焦核心区。
   区间外位置在矩阵里记 NaN，热图上留白，不会伪造 0。
4. **原始碱基格**：自身替换（A→A）无意义，矩阵里记 0.0，热图上用细黑框圈出，
   避免被误读成"突变无影响"。

已知局限（写进解读时必须承认）
------------------------------
DNABERT-2 用 BPE 对 3~6-mer 做**动态分词**，单个碱基的替换可能改变相邻 token 的切分边界，
因此突变效应不严格等于"只改了这一个碱基"，邻近位置会有连带噪声。
这是 BPE 类 DNA 模型的通病，不能靠调参消除。

用法
----
  # 主实验：测试集里的一条真实供体序列（--task/--index 自动取序列并记录来源）
  # 3934 就是 results/ism_delta_matrix.npz 里 meta.index 记的那一条（0-based）
  python src/ism_scan.py --task splice_site --split test --index 3934 --topk 10

  # 直接给序列
  python src/ism_scan.py --sequence ACGT... --task promoter --topk 10

  # 区段扫描（只扫 180~220，约 1/10 时间）
  python src/ism_scan.py --task splice_site --index 3934 --start 180 --end 220

  # 换池化 / 换模型
  python src/ism_scan.py --sequence ... --model dnabert2 --pool cls
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("HF_HUB_OFFLINE", "1")      # 权重已在本地，禁止联网校验
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import joblib  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
from matplotlib import colors as mcolors  # noqa: E402
from matplotlib import ticker as mticker  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from transformers import AutoModel, AutoModelForMaskedLM, AutoTokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
EMB_DIR = ROOT / "embeddings"
PROBE_DIR = ROOT / "models" / "probes"
RES_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"

BASES = "ACGT"
BASE_IDX = {b: i for i, b in enumerate(BASES)}

TASK_CN = {"promoter": "启动子识别", "splice_site": "剪接位点识别"}
CLASS_CN = {
    "promoter": {0: "非启动子", 1: "启动子"},
    "splice_site": {0: "受体位点", 1: "供体位点", 2: "非剪接位点"},
}


@dataclass
class ModelSpec:
    key: str
    hf_id: str
    loader: str
    hidden: int
    max_tokens: int
    batch: int
    note: str


MODELS: dict[str, ModelSpec] = {
    "dnabert2": ModelSpec("dnabert2", "zhihan1996/DNABERT-2-117M", "auto", 768, 512, 16,
                          "BPE 3~6-mer 动态分词 + ALiBi，117M 参数"),
    "nt500m": ModelSpec("nt500m", "InstaDeepAI/nucleotide-transformer-v2-500m-multi-species",
                        "maskedlm", 1024, 2048, 8, "非重叠 6-mer 分词 + RoPE，500M 参数"),
    "hyena": ModelSpec("hyena", "LongSafari/hyenadna-tiny-1k-seqlen-hf", "auto", 128, 1024, 32,
                       "单碱基字符分词 + Hyena 长卷积，约 0.44M 参数"),
}


# --------------------------------------------------------------------------- #
# 模型与探针
# --------------------------------------------------------------------------- #
def resolve_path(spec: ModelSpec) -> str:
    local = ROOT / "models" / spec.key
    return str(local) if (local / "config.json").exists() else spec.hf_id


def load_backbone(spec: ModelSpec, device: str = "cpu"):
    src = resolve_path(spec)
    tok = AutoTokenizer.from_pretrained(src, trust_remote_code=True)
    if spec.loader == "maskedlm":
        model = AutoModelForMaskedLM.from_pretrained(src, trust_remote_code=True)
        model = model.esm if hasattr(model, "esm") else model
    else:
        model = AutoModel.from_pretrained(src, trust_remote_code=True)
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    assert not any(p.requires_grad for p in model.parameters()), "模型未完全冻结"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token if tok.eos_token is not None else tok.cls_token
    tok.padding_side = "right"
    real_hidden = getattr(model.config, "hidden_size", None) or getattr(model.config, "d_model", None)
    assert real_hidden in (None, spec.hidden), f"hidden 维度不符: {real_hidden} != {spec.hidden}"
    print(f"  backbone: {src}  hidden={spec.hidden}  "
          f"参数量={sum(p.numel() for p in model.parameters())/1e6:.1f}M  (冻结)")
    return tok, model


def load_probe(task: str, model: str, pool: str) -> dict:
    path = PROBE_DIR / f"{task}_{model}_{pool}.joblib"
    if not path.exists():
        raise FileNotFoundError(f"找不到探针 {path}；先跑 src/probe_eval.py")
    pack = joblib.load(path)
    need = {"scaler", "clf", "classes"}
    assert need <= set(pack), f"探针包字段异常: {set(pack)}"
    print(f"  probe  : {path.name}  classes={list(pack['classes'])}")
    return pack


def forward_hidden(model, batch, spec: ModelSpec) -> torch.Tensor:
    input_ids, attn = batch["input_ids"], batch["attention_mask"]
    if spec.key == "nt500m":
        out = model(input_ids, attention_mask=attn, encoder_attention_mask=attn,
                    output_hidden_states=True)
        h = out.hidden_states[-1]
    elif spec.key == "dnabert2":
        out = model(input_ids, attention_mask=attn)
        h = out[0] if isinstance(out, (tuple, list)) else out.last_hidden_state
    else:
        out = model(input_ids)
        if hasattr(out, "last_hidden_state"):
            h = out.last_hidden_state
        elif isinstance(out, dict):
            h = out["last_hidden_state"]
        else:
            h = out[0]
    return h


def pool(h: torch.Tensor, mask: torch.Tensor, kind: str) -> np.ndarray:
    """与 extract_embeddings.pool_all 逐行一致（mean 的 pad 不计入分母、max 的 pad 置 -inf）。"""
    h = h.float()
    m = mask.unsqueeze(-1).to(h.dtype)
    if kind == "mean":
        out = (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
    elif kind == "max":
        out = h.masked_fill(m == 0, torch.finfo(h.dtype).min).max(dim=1).values
    elif kind == "cls":
        out = h[:, 0, :]
    else:
        raise ValueError(f"未知池化: {kind}")
    return out.numpy()


def embed_sequences(seqs: list[str], tok, model, spec: ModelSpec, pool_kind: str,
                    max_length: int, batch_size: int, device: str = "cpu") -> np.ndarray:
    """批量提 embedding。同长序列（ISM 天然同长）不会产生 padding。"""
    out = []
    with torch.no_grad():
        for i in range(0, len(seqs), batch_size):
            sub = seqs[i:i + batch_size]
            enc = tok(sub, return_tensors="pt", padding=True, truncation=True,
                      max_length=max_length)
            enc = {k: v.to(device) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
            if "attention_mask" not in enc:
                enc["attention_mask"] = torch.ones_like(enc["input_ids"])
            out.append(pool(forward_hidden(model, enc, spec), enc["attention_mask"], pool_kind))
    return np.concatenate(out, axis=0)


def probe_proba(X: np.ndarray, pack: dict) -> np.ndarray:
    return pack["clf"].predict_proba(pack["scaler"].transform(X))


def to_score_space(p: np.ndarray, space: str) -> np.ndarray:
    """把目标类概率映射成打分空间。

    prob  : 直接用概率（默认，任务口径）
    logit : 二分类用 logit(p)；多分类用 log(p)（概率饱和时仍有分辨率，避免天花板效应）
    """
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1 - 1e-6)
    if space == "prob":
        return p
    if space == "logit":
        return np.log(p) - np.log1p(-p)
    raise ValueError(f"未知打分空间: {space}")


# --------------------------------------------------------------------------- #
# 序列选取
# --------------------------------------------------------------------------- #
def pick_sequence(args) -> tuple[str, dict]:
    """返回 (序列, 来源信息)。--sequence 优先；否则从 processed csv 按 index 取。"""
    if args.sequence:
        seq = "".join(c for c in args.sequence.upper() if c in BASES)
        if len(seq) < 20:
            raise ValueError(f"--sequence 太短或含非法字符（清洗后 {len(seq)} bp）")
        return seq, {"source": "cli --sequence", "task": args.task,
                     "split": None, "index": None, "label": None}
    csv_path = DATA_DIR / args.task / f"{args.split}.csv"
    df = pd.read_csv(csv_path)
    if not 0 <= args.index < len(df):
        raise IndexError(f"--index {args.index} 越界（{csv_path.name} 共 {len(df)} 行）")
    seq = str(df["sequence"].iloc[args.index]).upper()
    label = int(df["label"].iloc[args.index])
    return seq, {"source": str(csv_path.relative_to(ROOT)), "task": args.task,
                 "split": args.split, "index": args.index, "label": label}


# --------------------------------------------------------------------------- #
# ISM 主循环
# --------------------------------------------------------------------------- #
def scan(seq: str, tok, model, spec: ModelSpec, pool_kind: str, pack: dict,
         start: int, end: int, score_class: int | None, max_length: int,
         batch_size: int, device: str = "cpu", score_space: str = "prob") -> dict:
    L = len(seq)
    class_idx = {int(c): i for i, c in enumerate(pack["classes"])}

    x_wt = embed_sequences([seq], tok, model, spec, pool_kind, max_length, 1, device)
    p_wt = probe_proba(x_wt, pack)[0]
    pred_wt = int(pack["classes"][int(np.argmax(p_wt))])
    if score_class is None:
        score_class = pred_wt
    assert score_class in class_idx, f"类别 {score_class} 不在探针 classes {list(pack['classes'])}"
    col = class_idx[score_class]
    s_wt = float(to_score_space(p_wt[col], score_space))

    print(f"  打分空间={score_space}")
    print(f"  原序列 {L} bp  预测={pred_wt} ({CLASS_CN.get(pack['_task_key'], {}).get(pred_wt, pred_wt)})  "
          f"P({score_class})={s_wt:.4f}  proba={dict(zip(map(int, pack['classes']), np.round(p_wt, 4)))}")

    jobs: list[tuple[int, str]] = []            # (position, mutant_base)
    mut_seqs: list[str] = []
    for pos in range(start, end):
        wt_b = seq[pos]
        for b in BASES:
            if b == wt_b:
                continue
            jobs.append((pos, b))
            mut_seqs.append(seq[:pos] + b + seq[pos + 1:])

    print(f"  突变体 {len(mut_seqs)} 条（位置 {start}~{end - 1} × 3 种替换）")
    t0 = time.time()
    delta = np.full((L, 4), np.nan, dtype=np.float32)
    if mut_seqs:
        Xm = embed_sequences(mut_seqs, tok, model, spec, pool_kind, max_length, batch_size, device)
        s_m = to_score_space(probe_proba(Xm, pack)[:, col], score_space)
        for (pos, b), s in zip(jobs, s_m):
            delta[pos, BASE_IDX[b]] = float(s) - s_wt
        el = time.time() - t0
        print(f"  完成 {len(mut_seqs)} 条前向，用时 {el:.1f}s（{len(mut_seqs)/max(el,1e-9):.1f} 条/s）")

    # 自身替换无意义：扫描区内原始碱基格写 0.0（绘图时加框标注）
    for pos in range(start, end):
        delta[pos, BASE_IDX[seq[pos]]] = 0.0

    return {
        "delta": delta, "seq": seq, "score_wt": s_wt, "p_wt": p_wt, "space": score_space,
        "pred_wt": pred_wt, "score_class": score_class, "start": start, "end": end,
        "proba": {int(c): float(v) for c, v in zip(pack["classes"], p_wt)},
    }


def top_sites(res: dict, topk: int) -> pd.DataFrame:
    """|Δscore| 最大的 topk 个（位置, 突变碱基）组合。原始碱基格是 0.0，天然排不到前面。"""
    delta, seq = res["delta"], res["seq"]
    rows = []
    for pos in range(res["start"], res["end"]):
        wt = seq[pos]
        for b in BASES:
            if b == wt:
                continue
            v = delta[pos, BASE_IDX[b]]
            if np.isfinite(v):
                rows.append((pos, wt, b, v))
    df = pd.DataFrame(rows, columns=["position", "original_base", "mutant_base", "delta_score"])
    df["abs_delta"] = df["delta_score"].abs()
    df = df.sort_values(["abs_delta", "position"], ascending=[False, True]).head(topk)
    return df.drop(columns="abs_delta").reset_index(drop=True)


# --------------------------------------------------------------------------- #
# 绘图
# --------------------------------------------------------------------------- #
def setup_font() -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["font.size"] = 10.5


def _draw_cells(ax, seq: str, top: pd.DataFrame, start: int, end: int, dot_ms: float) -> None:
    """在热图上标出"原始碱基"（小圆点，= 未突变而非无影响）与前 5 关键格（绿框）。"""
    if dot_ms <= 0:
        pass
    for x in (range(start, end) if dot_ms > 0 else []):   # 自身替换格
        ax.plot([x], [BASE_IDX[seq[x]]], marker="o", ms=dot_ms, mfc="#f2f2f2",
                mec="#333333", mew=0.8, zorder=4)
    for _, row in top.head(5).iterrows():
        x, r = int(row["position"]), BASE_IDX[row["mutant_base"]]
        ax.add_patch(Rectangle((x - 0.5, r - 0.5), 1, 1, fill=False,
                               edgecolor="#0b6b3a", linewidth=1.4, zorder=5))


def plot_heatmap(res: dict, top: pd.DataFrame, meta: dict, out_path: Path) -> None:
    setup_font()
    delta, seq = res["delta"], res["seq"]
    L = len(seq)
    start, end = res["start"], res["end"]
    span = end - start
    mat = delta.T                                    # (4, L) 行 = A/C/G/T
    finite = np.abs(mat[np.isfinite(mat)])
    vmax = float(finite.max()) if finite.size else 1.0     # 以真实极值为色标上限，不截断最强信号
    vmax = max(vmax, 1e-6)

    show = mat[:, start:end]
    xs = np.arange(start, end)
    with np.errstate(invalid="ignore"):
        peak = np.nanmax(np.abs(show), axis=0)

    # 扫描跨度大时，另加一个核心区放大面板（全长图里单格只剩几个像素，看不清）
    zoom = span > 90
    if zoom:
        pk_pos = int(start + int(np.nanargmax(peak)))
        z0, z1 = max(start, pk_pos - 20), min(end, pk_pos + 21)
        ratios = [2.6, 1.05, 2.4]
        figsize = (11.4, 8.4)
    else:
        z0, z1 = start, end
        ratios = [3.6, 1.35]
        figsize = (11.4, 3.9)

    fig = plt.figure(figsize=figsize, facecolor="white")
    gs = fig.add_gridspec(len(ratios), 1, height_ratios=ratios, hspace=0.30)
    ax = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1], sharex=ax)
    axz = fig.add_subplot(gs[2]) if zoom else None

    def style_heat(hax, a, b, dot_ms):
        hax.imshow(mat[:, a:b], aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                   interpolation="nearest", origin="upper",
                   extent=(a - 0.5, b - 0.5, 3.5, -0.5))
        hax.set_yticks(range(4))
        hax.set_yticklabels(list(BASES), fontsize=11.5)
        hax.set_ylim(3.5, -0.5)
        hax.set_xlim(a - 0.5, b - 0.5)
        _draw_cells(hax, seq, top, a, b, dot_ms)

    # 全长面板单格只有几像素，圆点会连成虚线状噪声，只在放大面板里画
    style_heat(ax, start, end, dot_ms=0.0 if span > 120 else 2.2)
    ax.set_ylabel("替换为", fontsize=10)
    ax.tick_params(labelbottom=False, length=2)

    # 全长面板下方：逐位置 max|Δ|
    ax2.fill_between(xs, 0, peak, color="#4a6fa5", alpha=0.32, linewidth=0)
    ax2.plot(xs, peak, color="#1f3f66", lw=0.8)
    ax2.scatter(top["position"][:5], [peak[int(p) - start] for p in top["position"][:5]],
                s=16, color="#0b6b3a", zorder=5, linewidths=0)
    ax2.set_ylabel("max|Δscore|", fontsize=9)
    ax2.set_ylim(0, max(peak.max() * 1.18, 1e-4))
    ax2.grid(axis="y", ls=":", lw=0.5, alpha=0.45)
    for s in ("top", "right"):
        ax2.spines[s].set_visible(False)
        ax.spines[s].set_visible(False)
    ax2.xaxis.set_major_locator(mticker.MaxNLocator(nbins=10, integer=True))
    if zoom:                                          # 标出放大窗口
        ax2.axvspan(z0 - 0.5, z1 - 0.5, color="#ffb300", alpha=0.16, lw=0)
        ax2.tick_params(labelbottom=False)
    else:
        ax2.set_xlabel("序列位置（0-based）", fontsize=10)

    if zoom:
        style_heat(axz, z0, z1, dot_ms=3.6)
        for x in range(z0, z1):
            axz.axvline(x - 0.5, color="#ffffff", lw=0.5, alpha=0.55)
        axz.set_xticks(xs[(xs >= z0) & (xs < z1)][::2])
        axz.tick_params(axis="x", labelsize=8, rotation=90, length=2)
        axz.set_xlabel(f"序列位置（0-based，{z0}–{z1 - 1} 放大）", fontsize=9.5)
        axz.set_ylabel("替换为", fontsize=10)
        ann = "".join(f"{i+1}:{int(r.position)}{r.original_base}>{r.mutant_base}  "
                      for i, r in top.head(5).iterrows())
        axz.set_title("关键位点（绿框）  " + ann, fontsize=8.5, color="#0b6b3a",
                      loc="left", pad=4)

    cbar = fig.colorbar(plt.cm.ScalarMappable(
        norm=mcolors.Normalize(vmin=-vmax, vmax=vmax), cmap="RdBu_r"),
        ax=[a for a in (ax, ax2, axz) if a is not None], pad=0.012, fraction=0.025)
    cbar.set_label("Δscore（突变 − 原序列）", fontsize=9)
    cbar.ax.tick_params(labelsize=8)

    cls_name = CLASS_CN.get(meta["task"], {}).get(res["pred_wt"], str(res["pred_wt"]))
    p_wt = res["p_wt"][list(meta["classes"]).index(res["pred_wt"])]
    title = (f"DNABERT-2 线性探针的饱和突变扫描 · {TASK_CN.get(meta['task'], meta['task'])}"
             f"（{meta['pool']} 池化，{spec_label(meta['model'])}）")
    unit = "概率" if meta.get("space", "prob") == "prob" else "logit(p)"
    sub = (f"序列：{meta['source']}，{L} bp；原序列预测 = {cls_name}（P={p_wt:.3f}）；"
           f"扫描 {span} 个位置 × 3 种替换 = {span * 3} 个突变体；Δscore 单位：{unit}")
    fam = plt.rcParams["font.sans-serif"][0]
    fig.text(0.5, 0.985, title, ha="center", va="top", fontsize=13, fontfamily=fam)
    fig.text(0.5, 0.940, sub, ha="center", va="top", fontsize=9, color="#444444", fontfamily=fam)
    note = ("蓝 = 突变后目标类概率下降（该碱基支持原判断），红 = 上升；"
            "浅色圆点 = 原始碱基格（未突变，记 0）；绿框 = |Δscore| 前 5。"
            "DNABERT-2 用 BPE 动态分词，单碱基替换可能牵动相邻 token 边界。")
    fig.text(0.5, 0.008, note, ha="center", va="bottom", fontsize=7.6, color="#555555",
             fontfamily=fam)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  ✓ 热图 {rel(out_path)}")


def rel(p: Path) -> str:
    """相对项目根打印；--out-csv 给相对/临时路径时退回原样，避免 relative_to 抛错。"""
    try:
        return str(Path(p).resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def spec_label(model_key: str) -> str:
    return {"dnabert2": "DNABERT-2-117M", "nt500m": "NT-v2-500M",
            "hyena": "HyenaDNA-tiny"}.get(model_key, model_key)


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description="DNA 基础模型 + 线性探针的饱和突变扫描（ISM）")
    ap.add_argument("--sequence", default="", help="直接给序列（与 --task/--index 二选一）")
    ap.add_argument("--task", default="splice_site", choices=list(TASK_CN), help="任务（决定探针与类别语义）")
    ap.add_argument("--split", default="test", choices=["train", "dev", "test"])
    ap.add_argument("--index", type=int, default=-1, help="从 processed csv 取第几行（0-based）")
    ap.add_argument("--model", default="dnabert2", choices=list(MODELS))
    ap.add_argument("--pool", default="mean", choices=["mean", "max", "cls"])
    ap.add_argument("--topk", type=int, default=10, help="输出 |Δscore| 最大的前 k 个位点")
    ap.add_argument("--start", type=int, default=0, help="扫描起始位置（0-based，含）")
    ap.add_argument("--end", type=int, default=-1, help="扫描结束位置（0-based，不含）；-1 = 序列末尾")
    ap.add_argument("--score-class", type=int, default=None,
                    help="对哪一类的概率做差；默认取原序列预测类")
    ap.add_argument("--score-space", default="prob", choices=["prob", "logit"],
                    help="Δscore 的打分空间：prob=概率（任务口径），logit=logit(p)，概率饱和时可换用")
    ap.add_argument("--batch-size", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--max-length", type=int, default=0, help="token 截断上限，0 = 模型上限")
    ap.add_argument("--out-csv", default="", help="默认 results/ism_top_sites.csv")
    ap.add_argument("--out-fig", default="", help="默认 figures/ism_heatmap.png")
    ap.add_argument("--tag", default="", help="输出文件后缀，避免多次运行互相覆盖")
    args = ap.parse_args()

    if not args.sequence and args.index < 0:
        ap.error("必须给 --sequence 或 --index 之一")

    n_cpu = os.cpu_count() or 4
    args.threads = args.threads or max(2, min(12, n_cpu // 2))
    torch.set_num_threads(args.threads)
    try:
        torch.set_num_interop_threads(max(1, min(4, args.threads // 2)))
    except RuntimeError:
        pass

    print("=" * 78)
    print("ISM 饱和突变扫描")
    print("=" * 78)
    spec = MODELS[args.model]
    print(f"模型 {spec.key}: {spec.note}")

    seq, meta = pick_sequence(args)
    start = max(0, args.start)
    end = len(seq) if args.end in (-1, 0) or args.end > len(seq) else args.end
    if not 0 <= start < end <= len(seq):
        raise ValueError(f"扫描区间非法: start={start} end={end} len={len(seq)}")
    meta.update({"model": spec.key, "pool": args.pool, "space": args.score_space})

    tok, model = load_backbone(spec)
    pack = load_probe(args.task, spec.key, args.pool)
    pack["_task_key"] = args.task
    meta["classes"] = [int(c) for c in pack["classes"]]

    batch_size = args.batch_size or spec.batch
    max_length = min(spec.max_tokens, args.max_length or spec.max_tokens)

    res = scan(seq, tok, model, spec, args.pool, pack, start, end, args.score_class,
               max_length, batch_size, score_space=args.score_space)

    top = top_sites(res, args.topk)
    tag = f"_{args.tag}" if args.tag else ""
    csv_path = Path(args.out_csv).resolve() if args.out_csv else RES_DIR / f"ism_top_sites{tag}.csv"
    fig_path = Path(args.out_fig).resolve() if args.out_fig else FIG_DIR / f"ism_heatmap{tag}.png"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    top.to_csv(csv_path, index=False, encoding="utf-8")
    print(f"  ✓ 关键位点 {rel(csv_path)}（{len(top)} 行）")

    plot_heatmap(res, top, meta, fig_path)

    # 矩阵与运行参数留档（复现用，不进主表）
    # 若给了自定义 --out-csv，npz 跟着放进同一目录，避免覆盖 results/ 下的主矩阵
    npz_path = (csv_path.parent / f"ism_delta_matrix{tag}.npz") if args.out_csv \
        else RES_DIR / f"ism_delta_matrix{tag}.npz"
    np.savez_compressed(npz_path, delta=res["delta"], seq=np.array(list(seq)),
                        start=start, end=end, score_wt=res["score_wt"],
                        score_class=res["score_class"], classes=np.array(meta["classes"]),
                        meta=json.dumps(meta, ensure_ascii=False))
    print(f"  ✓ Δscore 矩阵 {rel(npz_path)}  shape={res['delta'].shape}")

    print("\nTop 位点")
    print(top.to_string(index=False))
    print("\n扫描区 max|Δ| = %.4f，均值 %.4f；全序列 P(目标类)=%.4f"
          % (np.nanmax(np.abs(res["delta"])), float(np.nanmean(np.abs(res["delta"]))),
             res["score_wt"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
