"""
DNA 基础模型冻结表征 · 交互式演示界面（Gradio）
==================================================

三个标签页
----------
1. 序列分类：输入 DNA 序列 + 选择任务 → 同时给出 k-mer 基线与 DNABERT-2 线性探针的
   各类别概率，并对比两者预测是否一致。
2. 突变扫描：输入序列 → 对每个位置做饱和突变（3 种替换）→ 画出 Δscore 热图与 Top 位点。
3. 关于：项目背景、结果摘要、相关链接与已知限制。

设计约束
--------
- **启动不训练**：k-mer 基线来自 `models/probes/kmer_<task>_k6.joblib`
  （由 `src/build_app_artifacts.py` 预训练），DNABERT-2 探针来自
  `models/probes/<task>_dnabert2_mean.joblib`（由 `src/probe_eval.py` 产出）。
- **模型懒加载**：DNABERT-2（117M）在第一次点击预测时才载入，冷启动只需几秒。
- **本地优先**：`models/dnabert2/` 存在则离线加载；不存在则回退到 HuggingFace id（需联网）。
- **CPU 可跑**：默认限制线程数，避免笔记本降频；单条 400 bp 序列约 0.1 s。

运行
----
  python app.py                     # http://127.0.0.1:7860
  python app.py --port 7861 --share # 自定义端口 / 公网分享
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import gradio as gr
import joblib
import numpy as np

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
PROBE_DIR = MODEL_DIR / "probes"
CACHE_DIR = ROOT / ".app_cache"
FIG_DIR = ROOT / "figures"

BASES = "ACGT"
BASE_IDX = {b: i for i, b in enumerate(BASES)}

MODEL_CN = {"hyena": "HyenaDNA-tiny", "dnabert2": "DNABERT-2", "nt500m": "NT-500M"}
TASK_META = {
    "promoter": {
        "cn": "启动子识别",
        "n_classes": 2,
        "labels": ["非启动子", "启动子"],
        "typical_len": 300,
        "probe": PROBE_DIR / "promoter_dnabert2_mean.joblib",
        "kmer": PROBE_DIR / "kmer_promoter_k6.joblib",
    },
    "splice_site": {
        "cn": "剪接位点识别",
        "n_classes": 3,
        "labels": ["受体位点 (acceptor)", "供体位点 (donor)", "非剪接位点"],
        "typical_len": 400,
        "probe": PROBE_DIR / "splice_site_dnabert2_mean.joblib",
        "kmer": PROBE_DIR / "kmer_splice_site_k6.joblib",
    },
}

# DNABERT-2 权重若已存在，全程离线；否则回退到 hub id（首次会下载 ~440 MB）
DNABERT2_LOCAL = MODEL_DIR / "dnabert2"
if (DNABERT2_LOCAL / "config.json").exists():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("MPLBACKEND", "Agg")

_CACHE: dict = {}


# --------------------------------------------------------------------------- #
# 基础工具
# --------------------------------------------------------------------------- #
def clean_sequence(text: str) -> str:
    """去掉空白/换行并转大写；含非 ACGT 字符时抛 ValueError（不做静默替换）。"""
    if text is None:
        raise ValueError("请输入 DNA 序列。")
    seq = "".join(str(text).split()).upper()
    if not seq:
        raise ValueError("序列为空。")
    bad = sorted(set(seq) - set(BASES))
    if bad:
        raise ValueError(f"序列含非 ACGT 字符：{''.join(bad)}。请只保留 A/C/G/T。")
    if len(seq) < 20:
        raise ValueError(f"序列太短（{len(seq)} bp），至少 20 bp。")
    if len(seq) > 2000:
        raise ValueError(f"序列过长（{len(seq)} bp），演示界面限制 2000 bp。")
    return seq


def torch_threads() -> int:
    return max(2, min(8, (os.cpu_count() or 4) // 2))


# --------------------------------------------------------------------------- #
# 模型与探针加载（懒加载 + 进程内缓存）
# --------------------------------------------------------------------------- #
def load_kmer(task: str) -> dict:
    key = f"kmer:{task}"
    if key not in _CACHE:
        path = TASK_META[task]["kmer"]
        if not path.exists():
            raise FileNotFoundError(
                f"缺少 k-mer 基线模型 {path}；请先运行 `python src/build_app_artifacts.py`。"
            )
        _CACHE[key] = joblib.load(path)
    return _CACHE[key]


def load_backbone():
    """载入冻结的 DNABERT-2（只做前向，不训练）。"""
    if "backbone" not in _CACHE:
        import torch
        from transformers import AutoModel, AutoTokenizer

        torch.set_num_threads(torch_threads())
        src = str(DNABERT2_LOCAL) if (DNABERT2_LOCAL / "config.json").exists() else "zhihan1996/DNABERT-2-117M"
        tok = AutoTokenizer.from_pretrained(src, trust_remote_code=True)
        model = AutoModel.from_pretrained(src, trust_remote_code=True)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token if tok.eos_token is not None else tok.cls_token
        tok.padding_side = "right"
        _CACHE["backbone"] = (tok, model, torch)
    return _CACHE["backbone"]


def load_probe(task: str) -> dict:
    key = f"probe:{task}"
    if key not in _CACHE:
        path = TASK_META[task]["probe"]
        if not path.exists():
            raise FileNotFoundError(
                f"缺少线性探针 {path}；请先运行 `python src/probe_eval.py`。"
            )
        _CACHE[key] = joblib.load(path)
    return _CACHE[key]


# --------------------------------------------------------------------------- #
# 推理
# --------------------------------------------------------------------------- #
def embed_mean(seqs: list[str]) -> np.ndarray:
    """DNABERT-2 末层隐状态 + 非 pad 位置均值池化（与训练探针时完全一致）。"""
    tok, model, torch = load_backbone()
    out = []
    with torch.no_grad():
        for i in range(0, len(seqs), 16):
            sub = seqs[i:i + 16]
            enc = tok(sub, return_tensors="pt", padding=True, truncation=True, max_length=512)
            enc = {k: v for k, v in enc.items() if k in ("input_ids", "attention_mask")}
            h = model(**enc)[0]
            m = enc["attention_mask"].unsqueeze(-1).float()
            out.append(((h.float() * m).sum(1) / m.sum(1).clamp(min=1.0)).numpy())
    return np.concatenate(out, axis=0)


def dnabert_proba(seqs: list[str], task: str) -> np.ndarray:
    pack = load_probe(task)
    X = embed_mean(seqs)
    return pack["clf"].predict_proba(pack["scaler"].transform(X))


def kmer_proba(seq: str, task: str) -> np.ndarray:
    pack = load_kmer(task)
    X = pack["tfidf"].transform(pack["vectorizer"].transform([seq]))
    return pack["clf"].predict_proba(X)


def classify(seq_text: str, task: str):
    """返回 (markdown 摘要, 对比表)。"""
    try:
        seq = clean_sequence(seq_text)
    except ValueError as exc:
        return f"**输入有误：** {exc}", []

    meta = TASK_META[task]
    labels = meta["labels"]

    t0 = time.time()
    p_kmer = kmer_proba(seq, task)[0]
    p_dna = dnabert_proba([seq], task)[0]
    kmer_pack, probe_pack = load_kmer(task), load_probe(task)
    kmer_classes = [int(c) for c in kmer_pack["classes"]]
    dna_classes = [int(c) for c in probe_pack["classes"]]
    el = time.time() - t0

    kmer_pred = kmer_classes[int(np.argmax(p_kmer))]
    dna_pred = dna_classes[int(np.argmax(p_dna))]

    rows = []
    for c in dna_classes:
        ik = kmer_classes.index(c) if c in kmer_classes else None
        rows.append([
            labels[c],
            f"{p_kmer[ik]:.4f}" if ik is not None else "—",
            f"{p_dna[c]:.4f}",
            f"{(p_dna[c] - p_kmer[ik]):+.4f}" if ik is not None else "—",
        ])

    tip = ""
    if len(seq) != meta["typical_len"]:
        tip = (f"\n> 提示：{meta['cn']}的训练序列长度为 {meta['typical_len']} bp，"
               f"当前 {len(seq)} bp，长度差异可能影响判断。")

    md = f"""### 预测结果（{meta['cn']}）

| 项目 | 结果 |
|---|---|
| 序列长度 | {len(seq)} bp |
| k-mer 基线（k=6 + TF-IDF + 逻辑回归） | **{labels[kmer_pred]}**（P={p_kmer[kmer_classes.index(kmer_pred)]:.4f}） |
| DNABERT-2 线性探针（mean 池化） | **{labels[dna_pred]}**（P={p_dna[dna_classes.index(dna_pred)]:.4f}） |
| 两者是否一致 | {"一致" if kmer_pred == dna_pred else "**不一致**"} |
| 本机推理耗时 | {el:.2f} s（CPU） |

> 说明：k-mer 基线是高维词频特征上的线性模型，DNABERT-2 探针是 768 维冻结表征上的线性模型；
> 概率数值不可直接跨模型比较，只用于观察两者判断是否同向。{tip}
"""
    return md, rows


def ism_scan(seq_text: str, task: str, start: int, end: int, progress=gr.Progress()):
    """饱和突变扫描：每个位置替换成其余 3 种碱基，算目标类概率的 Δ。"""
    try:
        seq = clean_sequence(seq_text)
    except ValueError as exc:
        return f"**输入有误：** {exc}", None, []

    L = len(seq)
    start = max(0, int(start))
    end = L if not end or int(end) <= 0 or int(end) > L else int(end)
    if start >= end:
        return f"**区间有误：** 起始 {start} ≥ 结束 {end}。", None, []
    region = "全长" if (start == 0 and end == L) else "指定区间"
    if end - start > 500:
        end = start + 500
        note = f"，区间超过 500 位已截断到 {start}–{end - 1}"
    else:
        note = ""

    probe_pack = load_probe(task)
    p_wt = dnabert_proba([seq], task)[0]
    classes = [int(c) for c in probe_pack["classes"]]
    pred_wt = classes[int(np.argmax(p_wt))]
    score_class = pred_wt
    col = classes.index(score_class)
    s_wt = float(p_wt[col])

    jobs, muts = [], []
    for pos in range(start, end):
        wt = seq[pos]
        for b in BASES:
            if b != wt:
                jobs.append((pos, b))
                muts.append(seq[:pos] + b + seq[pos + 1:])

    progress(0.05, desc=f"提取 {len(muts)} 个突变体的表征…")
    s_m = []
    batch = 16
    for i in range(0, len(muts), batch):
        s_m.extend(dnabert_proba(muts[i:i + batch], task)[:, col].tolist())
        progress(0.05 + 0.9 * (i + len(muts[i:i + batch])) / max(len(muts), 1),
                 desc=f"突变体 {min(i + batch, len(muts))}/{len(muts)}")

    delta = np.full((L, 4), np.nan, dtype=np.float32)
    for (pos, b), s in zip(jobs, s_m):
        delta[pos, BASE_IDX[b]] = s - s_wt
    for pos in range(start, end):          # 原始碱基格记 0，绘图时用圆点标出
        delta[pos, BASE_IDX[seq[pos]]] = 0.0

    rows = []
    for pos in range(start, end):
        wt = seq[pos]
        for b in BASES:
            if b == wt:
                continue
            v = delta[pos, BASE_IDX[b]]
            if np.isfinite(v):
                rows.append([pos, wt, b, round(float(v), 5)])
    rows.sort(key=lambda r: (-abs(r[3]), r[0]))
    top = rows[:10]

    fig_path = draw_heatmap(seq, delta, start, end, pred_wt, s_wt, p_wt, classes, task)

    name = TASK_META[task]["labels"][pred_wt]
    md = f"""### 饱和突变扫描结果（{TASK_META[task]['cn']}）

| 项目 | 结果 |
|---|---|
| 序列长度 | {L} bp |
| 扫描区间 | {start}–{end - 1}（{end - start} 个位置，{region}{note}） |
| 突变体数量 | {len(muts)} |
| 原序列预测 | **{name}**，P = {s_wt:.4f} |
| 最强扰动 | 位置 {top[0][0]}：{top[0][1]}→{top[0][2]}，Δ = {top[0][3]:+.4f} |
| 全区间 max\\|Δ\\| | {np.nanmax(np.abs(delta)):.4f} |

> 读图：**蓝** = 该位点换成别的碱基后目标类概率下降（该碱基支持原判断）；**红** = 上升；
> 圆点 = 原始碱基（未突变，记 0）；绿框 = \\|Δ\\| 前 5。
> DNABERT-2 使用 BPE 对 3~6-mer 动态分词，单碱基替换可能牵动相邻 token 边界，
> 因此邻近位置会出现连带噪声，不能把每个格子当成独立效应。
"""
    return md, fig_path, top


def draw_heatmap(seq, delta, start, end, pred_wt, s_wt, p_wt, classes, task) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False

    L = len(seq)
    mat = delta.T                       # (4, L)，行 = A/C/G/T
    finite = np.abs(mat[np.isfinite(mat)])
    vmax = max(float(finite.max()) if finite.size else 1.0, 1e-6)
    show = mat[:, start:end]

    # 按跨度决定画布：短区间单格看得清，长区间加高
    height = 4.6 if (end - start) <= 120 else 6.2
    fig = plt.figure(figsize=(11.2, height), facecolor="white")
    gs = fig.add_gridspec(2, 1, height_ratios=[2.7, 1.0], hspace=0.16)
    ax, ax2 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1], sharex=None)

    im = ax.imshow(show, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                   interpolation="nearest", origin="upper",
                   extent=(start - 0.5, end - 0.5, 3.5, -0.5))
    ax.set_yticks(range(4))
    ax.set_yticklabels(list(BASES), fontsize=11)
    ax.set_ylim(3.5, -0.5)
    ax.set_xlim(start - 0.5, end - 0.5)
    ax.tick_params(labelbottom=False, length=2)

    # 原始碱基格：白点表示"未突变"，不是"无影响"
    if end - start <= 120:
        for x in range(start, end):
            ax.plot([x], [BASE_IDX[seq[x]]], marker="o", ms=2.0, mfc="#f5f5f5",
                    mec="#444444", mew=0.6, zorder=4)

    # \\|Δ\\| 前 5 用绿框标出
    flat = [(pos, b, delta[pos, BASE_IDX[b]]) for pos in range(start, end) for b in BASES
            if b != seq[pos] and np.isfinite(delta[pos, BASE_IDX[b]])]
    flat.sort(key=lambda t: -abs(t[2]))
    from matplotlib.patches import Rectangle
    for pos, b, _ in flat[:5]:
        ax.add_patch(Rectangle((pos - 0.5, BASE_IDX[b] - 0.5), 1, 1, fill=False,
                               edgecolor="#0b6b3a", linewidth=1.3, zorder=5))

    xs = np.arange(start, end)
    peak = np.nanmax(np.abs(show), axis=0)
    ax2.fill_between(xs, 0, peak, color="#4a6fa5", alpha=0.35, linewidth=0)
    ax2.plot(xs, peak, color="#1f3f66", lw=0.8)
    ax2.scatter([p for p, _, _ in flat[:5]], [peak[p - start] for p, _, _ in flat[:5]],
                s=14, color="#0b6b3a", zorder=5, linewidths=0)
    ax2.set_ylabel("max|Δscore|", fontsize=9)
    ax2.set_ylim(0, max(peak.max() * 1.18, 1e-4))
    ax2.set_xlabel("序列位置（0-based）", fontsize=9.5)
    ax2.grid(axis="y", ls=":", lw=0.5, alpha=0.5)
    for s in ("top", "right"):
        ax2.spines[s].set_visible(False)
        ax.spines[s].set_visible(False)

    fig.colorbar(im, ax=[ax, ax2], pad=0.012, fraction=0.025,
                 label="Δscore（突变后目标类概率 − 原序列）")
    name = TASK_META[task]["labels"][pred_wt]
    fig.suptitle(f"DNABERT-2 线性探针的饱和突变扫描 · {TASK_META[task]['cn']}",
                 fontsize=12.5, y=0.985)
    fig.text(0.5, 0.925,
             f"原序列预测 = {name}（P={s_wt:.3f}）；扫描 {end - start} 位 × 3 种替换；"
             f"颜色越蓝表示该碱基越支持原判断",
             ha="center", va="top", fontsize=9, color="#444444")

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out = CACHE_DIR / f"ism_{task}_{int(time.time())}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return str(out)


# --------------------------------------------------------------------------- #
# 示例序列
# --------------------------------------------------------------------------- #
def load_examples() -> list[dict]:
    import json
    path = ROOT / "data" / "sample" / "examples.json"
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


EXAMPLES = load_examples()


def example_choices() -> list[tuple[str, str]]:
    return [(e["name"], e["name"]) for e in EXAMPLES]


def fill_example(name: str):
    for e in EXAMPLES:
        if e["name"] == name:
            task = e["task"]
            tip = (f"> 已载入示例：**{e['name']}**，{len(e['sequence'])} bp，标签 = "
                   f"{TASK_META[task]['labels'][e['label']]}。{e['note']}")
            return e["sequence"], task, tip
    return "", "promoter", ""


# --------------------------------------------------------------------------- #
# 界面
# --------------------------------------------------------------------------- #
ABOUT_MD = """
## 关于本项目

**用冻结的 DNA 基础模型表征做基因组序列分类：以 GUE 启动子 / 剪接位点为基准**

本项目在 GUE（Genome Understanding Evaluation）的两个子集上，比较三类 DNA 基础模型
（HyenaDNA-tiny、DNABERT-2-117M、NT-v2-500M）的**冻结表征 + 线性探针**与
**k-mer 词频基线**，并用饱和突变扫描（ISM）解释探针的关注位点。

### 主要结论（test 集）

| 任务 | 最佳冻结配置（dev 选优） | AUC | macro/正类 F1 | MCC | k-mer k=6 AUC | ΔAUC |
|---|---|---|---|---|---|---|
| 启动子识别 | NT-500M + 均值池化 | 0.9536 | 0.8873 | 0.7740 | 0.9449 | +0.0087 |
| 剪接位点识别 | NT-500M + 均值池化 | 0.7579 | 0.5500 | 0.3440 | 0.7242 | +0.0338 |

- **增益统计上稳定、实用上有限**：500M 参数的 NT-500M 只比 4096 维 k-mer 逻辑回归高 0.87 个千分点 AUC
  （启动子）与 3.4 个千分点（剪接），且剪接任务 macro-F1 仅 0.55 —— 应读作"边际而一致的排序改善"，
  不是"冻结表征赢了"。
- 区间结论以 test 集 2000 次配对 bootstrap 为准（p ≈ 1e-3 为加一校正后的下限）；
  5 种子配对 t 检验的 5 次重复共用同一个 test 集，属伪重复，其 p 值只反映训练子集敏感性，不可外推。
- 池化方式的影响远大于模型规模：三类模型的 **max/[CLS] 池化明显弱于均值池化**。
- 剔除官方划分中 train/test 重复序列后重算，ΔAUC 由 +0.0338 变为 +0.0363，结论不变。
- ISM 显示 DNABERT-2 探针在强共有序列上把权重压在剪接接头（GT…AG）上，
  但该结论不能外推到所有序列。

### 链接

- 论文（DNABERT-2，ICLR 2024）：https://arxiv.org/abs/2306.15006
- 代码与 GUE 基准：https://github.com/MAGICS-LAB/DNABERT_2
- 数据集（ModelScope 镜像）：https://www.modelscope.cn/datasets/User040218/GUE
- 本仓库（源码 / 文档 / 结果表）：https://github.com/EG126/dna-foundation-model-gue
- 数据许可与引用方式见 `data/README.md`

### 已知限制

1. **官方划分内有跨集重复序列**：splice_site 的 test 有 4.34%（198 条）原样出现在 train，
   剔除后重算 ΔAUC 反升至 +0.0363；promoter 侧仅 0.32%，影响 < 0.0005。这是部分校正，
   探针仍在含重复的 train 上训练，见 `results/leakage_ablation.csv`。
2. **CPU only**：NT-500M 提取 104,815 条序列约 4 小时 24 分，DNABERT-2 约 63 分钟。
3. **不做微调**：所有模型参数冻结，只训练线性探针；结论仅适用于"冻结表征 + 线性读出"。
4. **单机单次划分 + 伪重复**：主表基于官方 train/dev/test，重复实验只做 5 个种子的 90% 子集，
   且 5 次共用同一 test 集，因此 t 检验 p 值不可外推，区间以 bootstrap CI 为准。
5. **ISM 的分辨率依赖概率未饱和**：概率接近 1 时 Δ 会被压缩，可改用 logit 打分。
6. **剪接任务本身较难**：三分类 macro-F1 仅 0.55，负类占 56%，指标不宜与二分类直接比较。

> 演示界面只加载已训练好的探针与 k-mer 模型，不会重新训练；首次预测会载入 DNABERT-2（约 440 MB）。
"""

CSS = """
.gradio-container {max-width: 1180px !important;}
footer {visibility: hidden;}
"""


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="DNA 基础模型冻结表征演示", theme=gr.themes.Soft(), css=CSS) as demo:
        gr.Markdown(
            "# DNA 基础模型冻结表征 · 序列分类与突变扫描\n"
            "在 GUE 启动子 / 剪接位点任务上，对比 **k-mer 基线** 与 **DNABERT-2 线性探针**，"
            "并用饱和突变扫描观察模型关注的碱基。全程 CPU、模型冻结、启动不训练。"
        )

        with gr.Tab("序列分类"):
            with gr.Row():
                with gr.Column(scale=3):
                    seq_in = gr.Textbox(
                        label="DNA 序列（仅 A/C/G/T）",
                        lines=7,
                        placeholder="粘贴一条 300 bp（启动子）或 400 bp（剪接位点）的序列…",
                    )
                    with gr.Row():
                        task_in = gr.Radio(
                            choices=[("启动子识别（promoter）", "promoter"),
                                     ("剪接位点识别（splice_site）", "splice_site")],
                            value="promoter", label="任务", scale=2,
                        )
                        btn_cls = gr.Button("开始预测", variant="primary", scale=1)
                    gr.Markdown("**示例序列**（点击直接填入）")
                    with gr.Row():
                        ex_buttons = [gr.Button(e["name"].split("（")[0], size="sm")
                                      for e in EXAMPLES]
                with gr.Column(scale=4):
                    out_md = gr.Markdown("预测结果会显示在这里。")
                    out_tbl = gr.Dataframe(
                        headers=["类别", "k-mer 基线概率", "DNABERT-2 探针概率", "差值（探针−基线）"],
                        datatype=["str", "str", "str", "str"],
                        interactive=False, wrap=True, label="逐类别概率",
                    )

            for b, e in zip(ex_buttons, EXAMPLES):
                b.click(lambda n=e["name"]: fill_example(n), outputs=[seq_in, task_in, out_md])

            btn_cls.click(classify, inputs=[seq_in, task_in], outputs=[out_md, out_tbl])

        with gr.Tab("突变扫描"):
            gr.Markdown(
                "对输入序列做**逐位饱和突变**（每个位置替换成其余 3 种碱基），"
                "重新提取 DNABERT-2 表征并过线性探针，画 Δscore 热图。\n\n"
                "> 耗时与长度成正比：400 bp 全序列约 40–60 s（CPU）；可只扫一段（如 180–220）。"
            )
            with gr.Row():
                with gr.Column(scale=3):
                    seq_ism = gr.Textbox(label="DNA 序列（仅 A/C/G/T）", lines=6,
                                         placeholder="建议 100–400 bp；也可点击下方示例…")
                    with gr.Row():
                        task_ism = gr.Radio(
                            choices=[("启动子识别", "promoter"), ("剪接位点识别", "splice_site")],
                            value="splice_site", label="任务", scale=2,
                        )
                        with gr.Column(scale=2):
                            start_in = gr.Number(value=180, label="起始位置（0-based）", precision=0)
                            end_in = gr.Number(value=220, label="结束位置（不含）", precision=0)
                    btn_ism = gr.Button("运行突变扫描", variant="primary")
                    gr.Markdown("**示例序列**")
                    with gr.Row():
                        ex_ism_buttons = [gr.Button(e["name"].split("（")[0], size="sm")
                                          for e in EXAMPLES if e["task"] == "splice_site"]
                with gr.Column(scale=4):
                    out_ism_md = gr.Markdown("结果会显示在这里。")
                    out_img = gr.Image(label="Δscore 热图", type="filepath", height=430)
                    out_top = gr.Dataframe(
                        headers=["位置", "原始碱基", "替换为", "Δscore"],
                        datatype=["number", "str", "str", "number"],
                        interactive=False, label="|Δscore| 前 10 位点",
                    )

            ism_examples = [e for e in EXAMPLES if e["task"] == "splice_site"]
            for b, e in zip(ex_ism_buttons, ism_examples):
                b.click(lambda n=e["name"]: fill_example(n), outputs=[seq_ism, task_ism, out_ism_md])

            btn_ism.click(ism_scan, inputs=[seq_ism, task_ism, start_in, end_in],
                          outputs=[out_ism_md, out_img, out_top])

        with gr.Tab("关于"):
            gr.Markdown(ABOUT_MD)

    return demo


def parse_args():
    ap = argparse.ArgumentParser(description="DNA 基础模型冻结表征演示界面")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 7860)))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--share", action="store_true", help="生成公网分享链接（需联网）")
    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    demo = build_demo()
    demo.queue().launch(server_name=args.host, server_port=args.port, share=args.share,
                        show_error=True)
