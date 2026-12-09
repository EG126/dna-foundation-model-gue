"""
DNA 基础模型冻结表征 · 交互式演示界面（Gradio）
==================================================

三个标签页
----------
1. 序列判读：输入 DNA 序列 + 选择任务 → 序列按碱基着色排版，下面并排给出 k-mer 基线与
   DNABERT-2 线性探针的读数条，并标出两者判断是否一致。
2. 突变扫描：输入序列 → 对每个位置做饱和突变（3 种替换）→ 画出 Δscore 热图与 Top 位点。
3. 关于：项目背景、结果摘要、相关链接与已知限制。

设计约束
--------
- **启动不训练**：k-mer 基线来自 `models/probes/kmer_<task>_k6.joblib`
  （由 `src/build_app_artifacts.py` 预训练），DNABERT-2 探针来自
  `models/probes/<task>_dnabert2_mean.joblib`（由 `src/probe_eval.py` 产出）。
- **模型懒加载**：DNABERT-2（117M）在第一次点击预测时才载入，冷启动只需几秒。
- **本地优先**：`models/dnabert2/` 存在则离线加载；不存在则回退到 HuggingFace，
  且默认经 `HF_ENDPOINT` 镜像下载（可用环境变量覆盖）。
- **CPU 可跑**：默认限制线程数，避免笔记本降频；单条 400 bp 序列约 0.1 s。
- **可直接托管**：入口在仓库根目录，`ms_deploy.json` 声明魔搭创空间（ModelScope Studio）运行配置。

运行
----
  python app.py                          # http://127.0.0.1:7860（监听 0.0.0.0）
  python app.py --host 127.0.0.1         # 只监听本机回环
  python app.py --port 7861 --share      # 自定义端口 / 公网分享
"""

from __future__ import annotations

import argparse
import os
import time
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
PROBE_DIR = MODEL_DIR / "probes"
CACHE_DIR = ROOT / ".app_cache"
FIG_DIR = ROOT / "figures"
DNABERT2_LOCAL = MODEL_DIR / "dnabert2"
DNABERT2_HF_ID = "zhihan1996/DNABERT-2-117M"

# 这几个环境变量必须在 import gradio / transformers **之前**设好：
# huggingface_hub 在 import 时就把 HF_ENDPOINT、HF_HUB_OFFLINE 读进模块常量，之后再改不生效。
if (DNABERT2_LOCAL / "config.json").exists():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")  # 本地已有权重：全程离线
elif not os.environ.get("HF_ENDPOINT"):
    # 本地没有权重：默认走国内镜像。魔搭创空间与国内主机直连 huggingface.co 会超时。
    # 想走官方源，启动前 export HF_ENDPOINT=https://huggingface.co 即可。
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("MPLBACKEND", "Agg")

import gradio as gr  # noqa: E402  （必须在上面那组环境变量之后导入）
import joblib  # noqa: E402
import numpy as np  # noqa: E402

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


def resolve_backbone_src() -> str:
    """权重来源，按优先级：本地目录 > 魔搭模型 id > HuggingFace（默认镜像）。

    魔搭创空间的基础镜像自带 modelscope SDK，所以第二条不发额外依赖：
    设 `DNABERT2_MODELSCOPE_ID=<owner>/<model>` 即可改从魔搭拉取，
    适用于 hf-mirror 不通或想固定自己那份权重的情况。
    """
    if (DNABERT2_LOCAL / "config.json").exists():
        return str(DNABERT2_LOCAL)
    ms_id = os.environ.get("DNABERT2_MODELSCOPE_ID", "").strip()
    if ms_id:
        try:
            from modelscope import snapshot_download
        except ImportError as exc:
            raise RuntimeError(
                "设置了 DNABERT2_MODELSCOPE_ID，但环境里没有 modelscope SDK；"
                "先 `pip install modelscope`（魔搭创空间基础镜像已自带）。"
            ) from exc

        return snapshot_download(ms_id, cache_dir=str(CACHE_DIR / "modelscope"))
    return DNABERT2_HF_ID


def load_backbone():
    """载入冻结的 DNABERT-2（只做前向，不训练）。"""
    if "backbone" not in _CACHE:
        import torch
        from transformers import AutoModel, AutoTokenizer

        torch.set_num_threads(torch_threads())
        src = resolve_backbone_src()
        try:
            tok = AutoTokenizer.from_pretrained(src, trust_remote_code=True)
            model = AutoModel.from_pretrained(src, trust_remote_code=True)
        except Exception as exc:
            msg = str(exc)
            if "requires the following packages" in msg or "No module named" in msg:
                # 远端建模文件的顶层 import 没被满足：静态检查先于运行，网络修不了它
                hint = (
                    "这是依赖缺失，不是网络问题：transformers 在加载前静态检查远端建模文件，"
                    "发现有顶层 import 未安装。按上面报的包名补进 requirements.txt 后重新构建。"
                )
            else:
                hint = (
                    f"当前 HF_ENDPOINT={os.environ.get('HF_ENDPOINT', '(默认)')}。"
                    "若该地址不可达，可改走魔搭：设置环境变量 "
                    "DNABERT2_MODELSCOPE_ID=<owner>/<model> 后重启，"
                    "或把权重放到 models/dnabert2/ 下改用离线加载。"
                )
            raise RuntimeError(f"加载 DNABERT-2 失败（来源 {src}）：{msg}\n{hint}") from exc
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        # 兜底：环境里若真有 triton（GPU 版 torch 常自带），远端代码会切到 Triton kernel。
        # 本项目只在 CPU 上推理，而 eval 模式下 dropout 是恒等变换，把 p_dropout 抬成非零
        # 只是把开关拨回 PyTorch attention，数值不变（与拟合探针时的前向路径一致）。
        if not torch.cuda.is_available():
            for m in model.modules():
                if hasattr(m, "p_dropout"):
                    m.p_dropout = 1.0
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


# --------------------------------------------------------------------------- #
# 渲染层：把结果画成 HTML，而不是表格
# --------------------------------------------------------------------------- #
def esc(text) -> str:
    return escape(str(text))


def gc_of(seq: str) -> float:
    if not seq:
        return 0.0
    return 100.0 * (seq.count("G") + seq.count("C")) / len(seq)


def render_track(seq: str, highlight: tuple[int, int] | None = None,
                 per_line: int = 120, group: int = 10, limit: int = 1200) -> str:
    """带行号、按 10 bp 分组的碱基轨道；高亮沿用测序习惯画成一整条连续带。"""
    shown = seq[:limit]
    lines = []
    for i in range(0, len(shown), per_line):
        chunk = shown[i:i + per_line]
        parts, opened = [], False
        for j, ch in enumerate(chunk):
            pos = i + j
            inside = bool(highlight) and highlight[0] <= pos < highlight[1]
            if inside and not opened:
                parts.append('<span class="hlwrap">')
                opened = True
            elif opened and not inside:
                parts.append('</span>')
                opened = False
            cls = "nt b-" + ch.lower() + (" g" if (j and j % group == 0) else "")
            parts.append(f'<span class="{cls}">{ch}</span>')
        if opened:
            parts.append('</span>')
        lines.append(f'<div class="tr"><span class="tp">{i}</span>{"".join(parts)}</div>')
    if len(seq) > limit:
        lines.append(f'<div class="tr more">仅显示前 {limit} bp，共 {len(seq)} bp</div>')
    return '<div class="track">' + "".join(lines) + '</div>'


def render_alert(title: str, detail: str) -> str:
    return (f'<div class="bench"><section class="readout">'
            f'<div class="rh"><span class="t">READOUT ／ <b>输入无效</b></span>'
            f'<span class="s idle">○ REJECTED</span></div>'
            f'<div class="alert">'
            f'<p class="alert-t">{esc(title)}</p>'
            f'<p class="alert-b">{esc(detail)}</p>'
            f'<p class="alert-h">可用字符 A / C / G / T，长度 20–2000 bp；也可以直接点上面的 SAMPLES。</p>'
            f'</div></section></div>')


LABEL_EN = {
    "非启动子": "NON-PROMOTER",
    "启动子": "PROMOTER",
    "受体位点": "ACCEPTOR",
    "供体位点": "DONOR",
    "非剪接位点": "NON-SPLICE",
}


def label_en(text: str) -> str:
    head = str(text).split(" (")[0]
    return LABEL_EN.get(head, head.upper())


def render_classify(seq: str, task: str, p_kmer, p_dna,
                    kmer_classes: list[int], dna_classes: list[int],
                    elapsed: float) -> str:
    meta = TASK_META[task]
    labels = meta["labels"]
    kp = kmer_classes[int(np.argmax(p_kmer))]
    dp = dna_classes[int(np.argmax(p_dna))]
    pk = float(p_kmer[kmer_classes.index(kp)])
    pd = float(p_dna[dna_classes.index(dp)])
    agree = kp == dp

    ranked = sorted(((float(p_dna[dna_classes.index(c)]), c) for c in dna_classes),
                    key=lambda t: -t[0])
    second_p, second_c = ranked[1] if len(ranked) > 1 else (0.0, dp)

    rows = []
    for c in dna_classes:
        dv = float(p_dna[dna_classes.index(c)])
        if c in kmer_classes:
            kv = float(p_kmer[kmer_classes.index(c)])
            k_bar = f'<i class="pbar"><i style="width:{kv * 100:.2f}%"></i></i>'
            k_num = f"<b>{kv:.4f}</b>" if c == kp else f"{kv:.4f}"
        else:
            k_bar = '<i class="pbar"></i>'
            k_num = "—"
        d_num = f"<b>{dv:.4f}</b>" if c == dp else f"{dv:.4f}"
        rows.append(
            f'<div class="mrow"><span class="name">{esc(labels[c])}</span>'
            f'<span class="cell{" on" if c == kp else ""}">{k_bar}{k_num}</span>'
            f'<span class="cell{" on" if c == dp else ""}">'
            f'<i class="pbar"><i style="width:{dv * 100:.2f}%"></i></i>{d_num}</span></div>')

    if agree:
        flag = '<span class="chip ok">MATCH</span>'
        base_line = f'基线同判 <b>{esc(labels[kp])} {pk:.4f}</b>，与探针同向。'
    else:
        flag = '<span class="chip">MISMATCH</span>'
        base_line = f'基线判为 <b>{esc(labels[kp])} {pk:.4f}</b>，与探针不同向。'

    note = ""
    if len(seq) != meta["typical_len"]:
        note = (f'<p class="note">训练序列长度为 {meta["typical_len"]} bp，当前 {len(seq)} bp，'
                f'长度差异会影响判断。</p>')

    return f"""<div class="bench"><section class="readout">
  <div class="rh"><span class="t">READOUT ／ <b>{len(seq)} BP</b> ／ {meta["n_classes"]}-CLASS</span>
    <span class="s">● COMPLETED {elapsed:.2f} s{" · 含首次载入权重" if elapsed > 5 else ""}</span></div>
  <div class="rgrid">
    <div>
      <p class="rk">PREDICTION</p>
      <p class="rbig">{esc(labels[dp].split(" (")[0])}<em>{label_en(labels[dp])} · ARGMAX</em></p>
      <p class="small">次高 <b>{esc(labels[second_c].split(" (")[0])} {second_p:.4f}</b>，
      margin {pd - second_p:.4f}。</p>
    </div>
    <div>
      <p class="rk">PROBABILITY ／ DNABERT-2</p>
      <p class="rnum">{pd:.4f}</p>
      <div class="meter"><i style="width:{pd * 100:.2f}%"></i></div>
      <div class="meterscale"><span>0.00</span><span>0.25</span><span>0.50</span>
        <span>0.75</span><span>1.00</span></div>
      <p class="small">softmax 输出，未做温度校准；刻度条填充 {pd * 100:.2f}%。</p>
    </div>
    <div>
      <p class="rk">BASELINE ／ K-MER K=6</p>
      {flag}
      <p class="small">{base_line}</p>
      <p class="small">两者概率定义不同（4096 维词频 / 768 维表征），只比较方向。</p>
    </div>
  </div>
  <div class="matrix">
    <div class="mh"><span>CLASS</span><span>K-MER K=6</span><span>DNABERT-2</span></div>
    {"".join(rows)}
  </div>
  {note}
</section>
<section class="trackpanel">
  <div class="ph"><span><b>03</b> ／ SEQUENCE 0–{len(seq)} NT</span><span>10 NT GROUPS</span></div>
  {render_track(seq)}
</section></div>"""


def render_ism(seq: str, task: str, start: int, end: int, note: str,
               region: str, n_mut: int, score_name: str, s_wt: float,
               top: list, max_abs: float, peak=None) -> str:
    def num(v: float, fmt: str = "+.4f") -> str:
        return f"{v:{fmt}}".replace("-", "\u2212")

    rows = "".join(
        f'<div class="r"><span>{p}</span><span class="b-{wt.lower()}">{wt}</span>'
        f'<span class="b-{b.lower()}">{b}</span><span class="d">{num(d)}</span></div>'
        for p, wt, b, d in top[:6])

    bars = ""
    if peak is not None and len(peak):
        vals = np.asarray(peak, dtype=float)
        vmax = float(np.nanmax(vals)) if np.isfinite(vals).any() else 0.0
        vmax = max(vmax, 1e-9)
        for v in vals:
            if not np.isfinite(v):
                bars += '<i style="height:0"></i>'
                continue
            h = max(1.5, 100.0 * float(v) / vmax)
            cls = ' class="top"' if v >= 0.85 * vmax else ""
            bars += f'<i{cls} style="height:{h:.1f}%"></i>'

    n = max(end - start, 1)
    step = 10 if (end - 1 - start) >= 25 else 5
    ticks = list(range(start, end, step))
    if ticks[-1] != end - 1:
        ticks.append(end - 1)
    parts = []
    for k, t in enumerate(ticks):
        x = 100.0 * ((t - start) + 0.5) / n
        cls = ' class="e"' if k == 0 else (' class="s"' if k == len(ticks) - 1 else "")
        parts.append(f'<i{cls} style="left:{x:.2f}%">{t}</i>')
    axline = "".join(parts)

    head = (f"扫描区间 {start}–{end - 1}（{esc(region)}）{esc(note)}。"
            f"DNABERT-2 用 BPE 对 3–6-mer 动态分词，单碱基替换会牵动相邻 token 边界，"
            f"邻近位置出现连带噪声，单格 Δ 不作独立效应读。")

    return f"""<div class="bench"><section class="scan">
  <div class="ph"><span><b>04</b> ／ SATURATION SCAN</span>
    <span>{n_mut} MUTANTS · {end - start} POSITIONS</span></div>
  <div class="gridp">
    <div><dt>WINDOW</dt><dd>{start}–{end - 1}</dd></div>
    <div><dt>WILD TYPE</dt><dd>{s_wt:.4f}</dd></div>
    <div><dt>MAX |Δ|</dt><dd>{max_abs:.4f}</dd></div>
    <div><dt>STRONGEST</dt><dd>{top[0][0]} {top[0][1]}→{top[0][2]}</dd></div>
  </div>
  <div class="scanbody">
    <div>
      <p class="rk">PER-POSITION PEAK ／ MAX |Δ|</p>
      <div class="bars">{bars}</div>
      <div class="axline">{axline}</div>
    </div>
    <div>
      <p class="rk">TOP SITES ／ |Δ| DESC</p>
      <div class="tops">
        <div class="th"><span>POS</span><span>WT</span><span>ALT</span><span class="d">ΔSCORE</span></div>
        {rows}
      </div>
    </div>
  </div>
  <p class="note">{head}</p>
</section>
<section class="trackpanel">
  <div class="ph"><span><b>05</b> ／ SEQUENCE 0–{len(seq)} NT</span>
    <span>SHADED = {start}–{end - 1} · 10 NT GROUPS</span></div>
  {render_track(seq, highlight=(start, end))}
</section></div>"""


def classify(seq_text: str, task: str):
    """返回渲染好的 HTML 判读卡片。"""
    try:
        seq = clean_sequence(seq_text)
    except ValueError as exc:
        return render_alert("输入有误", str(exc))

    t0 = time.time()
    p_kmer = kmer_proba(seq, task)[0]
    p_dna = dnabert_proba([seq], task)[0]
    kmer_pack, probe_pack = load_kmer(task), load_probe(task)
    kmer_classes = [int(c) for c in kmer_pack["classes"]]
    dna_classes = [int(c) for c in probe_pack["classes"]]
    el = time.time() - t0

    return render_classify(seq, task, p_kmer, p_dna,
                           kmer_classes, dna_classes, el)


def ism_scan(seq_text: str, task: str, start: int, end: int, progress=gr.Progress()):
    """饱和突变扫描：每个位置替换成其余 3 种碱基，算目标类概率的 Δ。"""
    try:
        seq = clean_sequence(seq_text)
    except ValueError as exc:
        return render_alert("输入有误", str(exc)), None

    L = len(seq)
    start = max(0, int(start))
    end = L if not end or int(end) <= 0 or int(end) > L else int(end)
    if start >= end:
        return render_alert("区间有误", f"起始 {start} ≥ 结束 {end}。"), None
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
    html = render_ism(seq, task, start, end, note, region, len(muts),
                      name, s_wt, top, float(np.nanmax(np.abs(delta))),
                      np.nanmax(np.abs(delta[start:end]), axis=1))
    return html, fig_path


def draw_heatmap(seq, delta, start, end, pred_wt, s_wt, p_wt, classes, task) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "font.size": 9,
        "axes.edgecolor": "#C9CCC5",
        "axes.labelcolor": "#5F6B73",
        "xtick.color": "#5F6B73",
        "ytick.color": "#3A4147",
        "text.color": "#15181C",
    })
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list(
        "workbench", ["#123F63", "#3D6E96", "#F4F5F2", "#C2857C", "#8E2F2F"])

    L = len(seq)
    mat = delta.T                       # (4, L)，行 = A/C/G/T
    finite = np.abs(mat[np.isfinite(mat)])
    vmax = max(float(finite.max()) if finite.size else 1.0, 1e-6)
    show = mat[:, start:end]

    # 按跨度决定画布：短区间单格看得清，长区间加高
    height = 4.2 if (end - start) <= 120 else 5.4
    fig = plt.figure(figsize=(10.4, height), facecolor="white")
    gs = fig.add_gridspec(2, 1, height_ratios=[2.9, 1.0], hspace=0.14,
                          left=0.055, right=0.9, top=0.9, bottom=0.12)
    ax, ax2 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1], sharex=None)

    im = ax.imshow(show, aspect="auto", cmap=cmap, vmin=-vmax, vmax=vmax,
                   interpolation="nearest", origin="upper",
                   extent=(start - 0.5, end - 0.5, 3.5, -0.5))
    ax.set_yticks(range(4))
    ax.set_yticklabels(list(BASES), fontsize=10, fontfamily="monospace")
    ax.set_ylim(3.5, -0.5)
    ax.set_xlim(start - 0.5, end - 0.5)
    ax.tick_params(labelbottom=False, length=2, colors="#5F6B73")

    # 原始碱基格：白点表示"未突变"，不是"无影响"
    if end - start <= 120:
        for x in range(start, end):
            ax.plot([x], [BASE_IDX[seq[x]]], marker="o", ms=1.9, mfc="#FFFFFF",
                    mec="#7C837C", mew=0.5, zorder=4)

    # |Δ| 前 5 用方框标出
    flat = [(pos, b, delta[pos, BASE_IDX[b]]) for pos in range(start, end) for b in BASES
            if b != seq[pos] and np.isfinite(delta[pos, BASE_IDX[b]])]
    flat.sort(key=lambda t: -abs(t[2]))
    from matplotlib.patches import Rectangle
    for pos, b, _ in flat[:5]:
        ax.add_patch(Rectangle((pos - 0.5, BASE_IDX[b] - 0.5), 1, 1, fill=False,
                               edgecolor="#0E6B52", linewidth=1.1, zorder=5))

    xs = np.arange(start, end)
    peak = np.nanmax(np.abs(show), axis=0)
    ax2.fill_between(xs, 0, peak, color="#0E6B52", alpha=0.16, linewidth=0)
    ax2.plot(xs, peak, color="#0E6B52", lw=0.9)
    ax2.scatter([p for p, _, _ in flat[:5]], [peak[p - start] for p, _, _ in flat[:5]],
                s=13, color="#0E6B52", zorder=5, linewidths=0)
    ax2.set_ylabel("max |Δ|", fontsize=8.5)
    ax2.set_ylim(0, max(peak.max() * 1.18, 1e-4))
    ax2.set_xlabel("序列位置（0-based）", fontsize=9)
    ax2.grid(axis="y", ls=":", lw=0.5, alpha=0.55, color="#C9CCC5")
    for sp in ("top", "right"):
        ax2.spines[sp].set_visible(False)
        ax.spines[sp].set_visible(False)

    cbar = fig.colorbar(im, ax=[ax, ax2], pad=0.014, fraction=0.024)
    cbar.set_label("Δscore", fontsize=8.5, color="#5F6B73")
    cbar.outline.set_edgecolor("#C9CCC5")
    cbar.ax.tick_params(labelsize=7.5, colors="#5F6B73", length=2)

    name = TASK_META[task]["labels"][pred_wt]
    fig.text(0.055, 0.955,
             f"原序列判为 {name}（P={s_wt:.3f}） · 扫描 {end - start} 位 × 3 种替换 · "
             f"蓝 = 该碱基支持原判断，红 = 削弱",
             fontsize=8.5, color="#5F6B73", va="center")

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
/* 用 html:root 而不是 :root 提高特异性：Gradio 5 的前端模板自己也定义了
   :root{--bg: white; --col: ...}（templates/frontend/index.html），同特异性下
   谁后出现谁赢，变量名撞车会让底色变回白色。加一层 html 后必定覆盖它。 */
html:root, html.dark {
  --ink: #14181A;
  --ink2: #39413C;
  --mut: #6E766C;
  --faint: #98A094;
  --line: #D6D9D0;
  --line2: #E8EAE2;
  --panel: #FFFFFF;
  --bg: #F4F4EE;
  --green: #1B6B4A;
  --amber: #A8620E;
  --blue: #1F4E79;
  --red: #8E2F2F;
  --mono: "Cascadia Mono", "Cascadia Code", "JetBrains Mono", Consolas, "SFMono-Regular", monospace;
  --ui: "Segoe UI Variable Text", "Segoe UI", "Microsoft YaHei UI", "Microsoft YaHei", system-ui, sans-serif;
}
* { box-sizing: border-box; }
/* 底色与网格都铺到 html 画布上：html 的背景覆盖整个视口，且滚动时固定在底层。
   body / gradio-app / .gradio-container 一律透明，让下面的画布透上来。
   原来网格只画在 .gradio-container 上，而它被 max-width:1280px 居中，
   两侧就没有网格、只剩一层纯色，看起来像"背景没铺满"。 */
html {
  background-color: var(--bg) !important;
  background-image:
    linear-gradient(rgba(20, 24, 26, .035) 1px, transparent 1px),
    linear-gradient(90deg, rgba(20, 24, 26, .035) 1px, transparent 1px);
  background-size: 24px 24px;
}
body, gradio-app { background: transparent !important; overflow-x: hidden; }
html body .gradio-container {
  background: transparent !important;
  color: var(--ink) !important;
  font-family: var(--ui) !important;
  font-size: 13px;
  width: 100% !important;
  max-width: 1280px !important;
  margin: 0 auto !important;
  padding: 0 36px 56px !important;
  overflow: visible !important;
  -webkit-font-smoothing: antialiased;
}
main.fillable, main { padding: 0 !important; max-width: 1280px !important; background: transparent !important; }
footer, .built-with, .show-api, .api-logs { display: none !important; }

/* ---------- 清掉 Gradio 默认卡片 ---------- */
.block, .form {
  background: transparent !important; border: 0 !important;
  box-shadow: none !important; border-radius: 0 !important;
}
.html-container { padding: 0 !important; }
.html-container .prose { padding: 0 !important; }

/* ---------- 常驻状态条 ---------- */
.sysbar { margin: 0 !important; overflow: visible !important; }
.bench .topbar { position: sticky; top: 0; z-index: 60; background: var(--ink); color: #E8EAE2; }
.bench .tb-in {
  display: flex; align-items: center; gap: 20px; overflow: hidden;
  height: 42px; margin: 0; padding: 0 22px;
  font-family: var(--mono); font-size: 10.5px; letter-spacing: .12em;
}
.bench .tb-in > * { flex: 0 0 auto; white-space: nowrap; }
.bench .tb-in, .bench .tb-in * { color: #E8EAE2 !important; }
.bench .tb-in em { color: #9AA396 !important; padding-right: 7px; }
.bench .tb-in .brand { font-family: var(--ui); font-weight: 600; font-size: 11.5px; letter-spacing: .2em; }
.bench .tb-in .sep { width: 1px; height: 14px; background: #3A403B; }
.bench .tb-in .grow { flex: 1; }
.bench .tb-in em { font-style: normal; color: #9AA396; padding-right: 7px; letter-spacing: .12em; }
.bench .tb-in .dot {
  width: 6px; height: 6px; border-radius: 50%; background: #5FD08A;
  display: inline-block; margin-right: 8px !important; box-shadow: 0 0 0 3px rgba(95, 208, 138, .15);
}

/* ---------- 报头 ---------- */
.bench .mast {
  display: grid; grid-template-columns: 1fr auto; gap: 40px; align-items: end;
  padding: 24px 22px 16px; border-bottom: 2px solid var(--ink);
}
.bench .mast .kick {
  font-family: var(--mono); font-size: 10px; letter-spacing: .22em;
  color: var(--mut); margin: 0 0 8px !important;
}
.bench .mast h1 { font-size: 26px !important; font-weight: 700 !important; letter-spacing: -.01em; }
.bench .mast .sub {
  font-size: 11.5px !important; color: var(--ink2) !important;
  margin: 9px 0 0 !important; line-height: 1.7 !important; max-width: none;
}
.bench .mast .sub b { font-weight: 600 !important; color: var(--ink) !important; }
.bench .stats { display: flex; border-left: 1px solid var(--line); }
.bench .stats > div { padding: 0 20px; border-right: 1px solid var(--line); }
.bench .stats dt {
  font-family: var(--mono); font-size: 9px; letter-spacing: .14em;
  color: var(--mut); margin-bottom: 5px;
}
.bench .stats dd {
  font-family: var(--mono); font-size: 13px; color: var(--ink);
  font-variant-numeric: tabular-nums;
}

/* ---------- 标签栏 ---------- */
.gradio-container .tabs { background: transparent !important; border: 0 !important; margin: 0 !important; }
.gradio-container .tabs .tab-wrapper { border: 0 !important; gap: 0 !important; }
.gradio-container .tabs .tab-container[role="tablist"] {
  display: flex !important; gap: 0 !important;
  border-bottom: 1px solid var(--line) !important;
  background: transparent !important; padding: 0 !important; margin: 22px 0 0 !important;
}
.gradio-container .tabs .tab-container[role="tablist"] > button[role="tab"] {
  display: inline-flex !important; align-items: baseline !important; gap: 9px !important;
  background: transparent !important; border: 1px solid transparent !important;
  border-bottom: 0 !important; border-radius: 0 !important; box-shadow: none !important;
  padding: 11px 22px 10px !important; height: auto !important; margin: 0 !important;
  font-size: 12.5px !important; font-weight: 400 !important;
  color: var(--mut) !important; line-height: 1.2 !important;
}
.gradio-container .tabs .tab-container[role="tablist"] > button[role="tab"]::before {
  font-family: var(--mono) !important; font-size: 9px !important;
  color: var(--faint) !important; letter-spacing: .06em;
}
.gradio-container .tabs .tab-container[role="tablist"] > button[role="tab"]:nth-child(1)::before { content: "01" !important; }
.gradio-container .tabs .tab-container[role="tablist"] > button[role="tab"]:nth-child(2)::before { content: "02" !important; }
.gradio-container .tabs .tab-container[role="tablist"] > button[role="tab"]:nth-child(3)::before { content: "03" !important; }
.gradio-container .tabs .tab-container[role="tablist"] > button[role="tab"]:hover { color: var(--ink) !important; }
.gradio-container .tabs .tab-container[role="tablist"] > button[role="tab"].selected {
  background: var(--panel) !important; border-color: var(--line) !important;
  border-bottom: 0 !important; color: var(--ink) !important; font-weight: 600 !important;
  margin-bottom: -1px !important;
}
.gradio-container .tabs .tab-container[role="tablist"] > button[role="tab"].selected::before { color: var(--green) !important; }
.gradio-container .tabitem { background: transparent !important; border: 0 !important; padding: 0 !important; }

/* ---------- 面板 ---------- */
.bpanel.bpanel-pad { padding: 26px 30px 30px !important; }
.bpanel {
  background: var(--panel) !important; border: 1px solid var(--line) !important;
  border-radius: 0 !important; box-shadow: none !important;
  gap: 0 !important; padding: 0 !important; overflow: hidden !important;
}
.bench .ph {
  display: flex; align-items: center; justify-content: space-between;
  padding: 10px 22px; border-bottom: 1px solid var(--line2);
  background: var(--panel);
  font-family: var(--mono); font-size: 9px; letter-spacing: .16em; color: var(--mut);
}
.bench .ph b { font-weight: 400; color: var(--ink); letter-spacing: .1em; }
.bio { gap: 0 !important; align-items: stretch !important; }
.bio > .column { gap: 0 !important; padding: 0 !important; min-width: 0 !important; }
.bio > .column:first-child { flex: 1 1 auto !important; }
.bio > .column:last-child {
  flex: 0 0 372px !important; max-width: 372px !important;
  border-left: 1px solid var(--line);
}

/* ---------- 序列输入 ---------- */
.gradio-container .seqbox {
  border: 0 !important; background: transparent !important;
  padding: 0 !important; min-width: 0 !important;
}
.gradio-container .seqbox > label {
  display: block !important; padding: 12px 22px 11px !important;
  border: 0 !important; background: transparent !important;
}
.gradio-container .seqbox [data-testid="block-info"] {
  display: block !important; margin: 0 0 7px !important;
  font-family: var(--mono) !important; font-size: 9px !important;
  letter-spacing: .16em !important; color: var(--mut) !important; font-weight: 400 !important;
}
.gradio-container .seqbox textarea {
  background: transparent !important; border: 0 !important; border-radius: 0 !important;
  padding: 0 !important; box-shadow: none !important;
  width: 100% !important; height: 138px !important; resize: none !important;
  font-family: var(--mono) !important; font-size: 11.5px !important;
  line-height: 1.95 !important; letter-spacing: .03em !important; color: var(--ink2) !important;
}
.gradio-container .seqbox textarea:focus { outline: none !important; border: 0 !important; }
.bench .pmeta {
  display: flex; justify-content: space-between; gap: 12px;
  margin: 0 22px 14px !important; padding-top: 8px;
  border-top: 1px dashed var(--line);
  font-family: var(--mono); font-size: 9.5px; letter-spacing: .06em; color: var(--mut);
}
.pmeta b { color: var(--ink); font-weight: 400; }

/* ---------- 参数区 ---------- */
.bio > .column.bpane-r { display: flex; flex-direction: column; padding: 14px 22px 16px !important; }
.pl {
  font-family: var(--mono); font-size: 9px; letter-spacing: .14em;
  color: var(--mut); margin: 0 0 7px !important;
}
.gradio-container .taskradio {
  border: 1px solid var(--line) !important; border-radius: 0 !important;
  background: var(--panel) !important; padding: 0 !important; margin: 0 0 12px !important;
  min-width: 0 !important; overflow: hidden !important;
}
.gradio-container .taskradio > [data-testid="block-info"] {
  display: block !important; padding: 7px 9px 0 !important; margin: 0 !important;
  font-family: var(--mono) !important; font-size: 9px !important;
  letter-spacing: .14em !important; color: var(--mut) !important; font-weight: 400 !important;
}
.gradio-container .taskradio div.wrap:not(.default) {
  display: flex !important; gap: 0 !important; flex-wrap: nowrap !important;
  border-top: 1px solid var(--line); margin-top: 7px !important; overflow: hidden !important;
}
.gradio-container .taskradio div.wrap:not(.default) > label {
  flex: 1 1 0 !important; display: flex !important;
  align-items: center !important; justify-content: center !important;
  height: 34px !important; padding: 0 !important; margin: 0 !important;
  border: 0 !important; border-right: 1px solid var(--line) !important;
  border-radius: 0 !important; background: var(--panel) !important;
  font-size: 11.5px !important; color: var(--ink2) !important;
  box-shadow: none !important; cursor: pointer;
}
.gradio-container .taskradio div.wrap:not(.default) > label:last-child { border-right: 0 !important; }
.gradio-container .taskradio div.wrap:not(.default) > label.selected {
  background: var(--ink) !important; color: #FFFFFF !important; font-weight: 600 !important;
}
.gradio-container .taskradio input[type="radio"] { display: none !important; }
.bpane-r .brng { gap: 10px !important; margin: 0 0 12px !important; }
.bpane-r .brng > * { flex: 1 1 0 !important; min-width: 0 !important; }
.bpane-r .brng .block { padding: 0 !important; }
.bpane-r .brng [data-testid="block-info"] {
  display: block !important; margin: 0 0 6px !important;
  font-family: var(--mono) !important; font-size: 9px !important;
  letter-spacing: .14em !important; color: var(--mut) !important; font-weight: 400 !important;
}
.bpane-r .brng input[type="number"] {
  background: #FCFCF9 !important; border: 1px solid var(--line) !important;
  border-radius: 0 !important; height: 34px !important;
  padding: 0 9px !important; font-family: var(--mono) !important;
  font-size: 12px !important; color: var(--ink) !important;
}

/* ---------- 按钮 ---------- */
.gradio-container button.primary {
  width: 100% !important; height: 40px !important; min-height: 40px !important;
  background: var(--ink) !important; border: 1px solid var(--ink) !important;
  border-radius: 0 !important; color: #FFFFFF !important;
  font-size: 12px !important; font-weight: 600 !important; letter-spacing: .02em !important;
  box-shadow: none !important; margin: 0 0 12px !important;
}
.gradio-container button.primary::before {
  content: "▶"; font-size: 8px; margin-right: 8px; opacity: .85; vertical-align: 1px;
}
.gradio-container button.primary:hover {
  background: #000000 !important; border-color: #000000 !important;
}
.gradio-container button.primary:disabled { opacity: .5 !important; }

/* ---------- 示例 ---------- */
.gradio-container .bsamples {
  display: flex !important; flex-wrap: wrap !important; gap: 0 !important;
  margin: auto 0 0 !important; padding: 0 !important;
}
.gradio-container .bsamples::before {
  content: "SAMPLES"; align-self: center; margin-right: 10px;
  font-family: var(--mono); font-size: 9px; letter-spacing: .14em; color: var(--mut);
}
.gradio-container .bsamples > * {
  flex: 0 0 auto !important; min-width: 0 !important; margin: 0 !important;
}
.gradio-container .bsamples button {
  height: 24px !important; min-height: 24px !important; padding: 0 8px !important;
  background: #FCFCF9 !important; border: 1px solid var(--line) !important;
  border-right: 0 !important; border-radius: 0 !important; box-shadow: none !important;
  font-family: var(--mono) !important; font-size: 10.5px !important;
  color: var(--ink2) !important; line-height: 1 !important;
}
.gradio-container .bsamples > *:last-child button { border-right: 1px solid var(--line) !important; }
.gradio-container .bsamples button:hover {
  background: #F0F1EA !important; border-color: var(--ink) !important; color: var(--ink) !important;
}

/* ---------- 读数区 ---------- */
.bench p, .bench dl, .bench dt, .bench dd, .bench span,
.bench section, .bench header, .bench div, .bench em, .bench i {
  margin: 0 !important;
}
.bench em, .bench i { font-style: normal; }
.bench b { font-weight: 600; }
.bench .readout { background: var(--panel); border: 1px solid var(--line); margin-top: 18px; }
.bench .rh {
  display: flex; align-items: center; justify-content: space-between;
  padding: 10px 22px !important; border-bottom: 1px solid var(--line); background: #FAFAF5;
  font-family: var(--mono); font-size: 9px; letter-spacing: .16em; color: var(--mut);
}
.bench .rh .t b { color: var(--ink); font-weight: 400; }
.bench .rh .s { color: var(--green); letter-spacing: .1em; }
.bench .rh .s.idle { color: var(--faint); }
.bench .rgrid { display: grid; grid-template-columns: 1.05fr 1.35fr .92fr; }
.bench .rgrid > div { padding: 19px 22px 21px !important; }
.bench .rgrid > div + div { border-left: 1px solid var(--line2); }
.bench .rk {
  font-family: var(--mono); font-size: 9px; letter-spacing: .16em;
  color: var(--mut); margin-bottom: 10px !important;
}
.bench .rbig { font-size: 25px !important; font-weight: 700 !important; letter-spacing: -.015em; line-height: 1.2; color: var(--ink); }
.bench .rbig em {
  display: block; font-family: var(--mono); font-size: 10.5px; color: var(--mut);
  letter-spacing: .08em; margin-top: 5px !important; font-weight: 400;
}
.bench .rnum {
  font-family: var(--mono); font-size: 42px; line-height: 1; letter-spacing: -.02em;
  font-variant-numeric: tabular-nums; color: var(--ink);
}
.bench .meter {
  position: relative; height: 9px; margin: 12px 0 5px !important;
  border: 1px solid var(--line2);
  background: repeating-linear-gradient(90deg, #E2E5DC 0 1px, #F7F8F3 1px 13px);
}
.bench .meter i { position: absolute; left: 0; top: 0; bottom: 0; display: block; background: var(--green); opacity: .9; }
.bench .meterscale {
  display: flex; justify-content: space-between;
  font-family: var(--mono); font-size: 9px; color: var(--faint);
}
.bench .chip {
  display: inline-block; font-family: var(--mono); font-size: 10px; letter-spacing: .08em;
  padding: 3px 8px !important; border: 1px solid var(--amber);
  color: var(--amber); background: #FCF6EC;
}
.bench .chip.ok { border-color: var(--green); color: var(--green); background: #F3FAF5; }
.bench .small { font-size: 11px; line-height: 1.7; color: var(--mut); margin-top: 9px !important; }
.bench .small + .small { margin-top: 6px !important; }
.bench .small b { font-family: var(--mono); color: var(--ink); font-weight: 600; }

/* ---------- 概率矩阵 ---------- */
.bench .matrix { border-top: 1px solid var(--line); }
.bench .mh {
  display: grid; grid-template-columns: 208px 1fr 1fr; padding: 9px 22px !important;
  border-bottom: 1px solid var(--line2);
  font-family: var(--mono); font-size: 9px; letter-spacing: .14em; color: var(--mut);
}
.bench .mh span:nth-child(n + 2) { text-align: right; }
.bench .mrow {
  display: grid; grid-template-columns: 208px 1fr 1fr; align-items: center;
  padding: 11px 22px !important; border-bottom: 1px solid var(--line2); font-size: 12px;
}
.bench .mrow:last-child { border-bottom: 0; }
.bench .mrow .name { color: var(--ink); }
.bench .cell {
  display: grid; grid-template-columns: 1fr 62px; gap: 12px; align-items: center;
  font-family: var(--mono); font-size: 12px; color: var(--ink2);
  font-variant-numeric: tabular-nums; text-align: right;
}
.bench .cell .pbar { display: block; height: 5px; background: #DEE3D8; }
.bench .cell .pbar i { display: block; height: 100%; background: #B9C2B6; }
.bench .cell.on .pbar i { background: var(--green); }
.bench .cell b { font-weight: 700; color: var(--ink); }

/* ---------- 序列轨道 ---------- */
.bench .trackpanel { background: var(--panel); border: 1px solid var(--line); margin-top: 18px; }
.bench .track {
  font-family: var(--mono); font-size: 11.5px; line-height: 2;
  color: var(--ink2); white-space: nowrap; overflow-x: auto;
  padding: 13px 22px 15px !important;
}
.bench .tr { white-space: nowrap; }
.bench .tp {
  display: inline-block; width: 4em; padding-right: .9em; text-align: right;
  font-size: 9.5px; color: var(--faint); font-variant-numeric: tabular-nums;
}
.bench .nt { display: inline-block; width: 1.04ch; text-align: center; }
.bench .g { margin-left: 1ch !important; }
.bench .b-a { color: #1D6B45; }
.bench .b-c { color: #1B5A96; }
.bench .b-g { color: #94631A; }
.bench .b-t { color: #96322E; }
.bench .hlwrap {
  display: inline-block; background: #E3EAD9;
  box-shadow: inset 0 -1.5px 0 #A9B79E;
}
.bench .tr.more { font-size: 10px; color: var(--mut); padding-top: 6px !important; }

/* ---------- 扫描区 ---------- */
.bench .scan { background: var(--panel); border: 1px solid var(--line); margin-top: 18px; }
.bench .gridp { display: grid; grid-template-columns: repeat(4, 1fr); border-bottom: 1px solid var(--line2); }
.bench .gridp > div { padding: 13px 22px 14px !important; }
.bench .gridp > div + div { border-left: 1px solid var(--line2); }
.bench .gridp dt {
  font-family: var(--mono); font-size: 9px; letter-spacing: .12em;
  color: var(--mut); margin-bottom: 6px !important;
}
.bench .gridp dd {
  font-family: var(--mono); font-size: 12.5px; color: var(--ink);
  font-variant-numeric: tabular-nums; white-space: nowrap;
}
.bench .scanbody { display: grid; grid-template-columns: 1fr 400px; }
.bench .scanbody > div { padding: 15px 22px 17px !important; }
.bench .scanbody > div + div { border-left: 1px solid var(--line2); }
.bench .bars { display: flex; align-items: flex-end; gap: 2px; height: 104px; border-bottom: 1px solid var(--line); }
.bench .bars i { flex: 1 1 0; min-width: 2px; display: block; background: #C6CDC4; }
.bench .bars i.top { background: var(--green); }
.bench .axline { position: relative; height: 15px; margin-top: 5px !important; }
.bench .axline i {
  position: absolute; top: 0; transform: translateX(-50%);
  font-family: var(--mono); font-size: 9px; color: var(--faint); white-space: nowrap;
}
.bench .axline i.e { transform: none; }
.bench .axline i.s { transform: translateX(-100%); }
.bench .tops { font-family: var(--mono); font-size: 11px; font-variant-numeric: tabular-nums; }
.bench .tops .th, .bench .tops .r {
  display: grid; grid-template-columns: 46px 34px 34px 1fr;
  padding: 5.5px 0 !important; border-bottom: 1px solid var(--line2);
}
.bench .tops .th {
  font-size: 9px; letter-spacing: .12em; color: var(--mut);
  border-bottom: 1px solid var(--line);
}
.bench .tops .r:last-child { border-bottom: 0; }
.bench .tops .d { text-align: right; color: var(--blue); }
.bench .note {
  padding: 12px 22px 14px !important; border-top: 1px solid var(--line2);
  font-size: 10.5px; line-height: 1.8; color: var(--mut);
}
.bench .hint { padding: 13px 22px !important; font-size: 11px; color: var(--mut); border-top: 1px solid var(--line2); }
.bench .pagefoot {
  display: flex; justify-content: space-between; gap: 24px; padding: 0 22px;
  margin-top: 16px !important; font-family: var(--mono);
  font-size: 9.5px; letter-spacing: .04em; color: var(--faint);
}
.bench .hint b { color: var(--ink); }

/* ---------- 键值 / 空状态 ---------- */
.bench .kv { border-top: 1px solid var(--line); }
.bench .kv > div {
  display: grid; grid-template-columns: 104px 1fr;
  padding: 10px 22px !important; border-bottom: 1px solid var(--line2); font-size: 12px;
}
.bench .kv dt { font-family: var(--mono); font-size: 9.5px; letter-spacing: .1em; color: var(--mut); }
.bench .kv dd { color: var(--ink); }
.bench .kv dd.txt { font-family: var(--ui); color: var(--ink2); font-size: 11.5px; }
.bench .legend {
  display: grid; grid-template-columns: repeat(3, 1fr);
  padding: 16px 0 18px !important;
}
.bench .legend > div { padding: 0 22px !important; }
.bench .legend > div + div { border-left: 1px solid var(--line2); }
.bench .legend dt { font-size: 11.5px; font-weight: 600; color: var(--ink); margin-bottom: 5px !important; }
.bench .legend dd { font-size: 11px; line-height: 1.7; color: var(--mut); }
.bench .alert { margin: 0 !important; padding: 19px 22px !important; border-left: 3px solid var(--red); }
.bench .alert-t { font-size: 13px; font-weight: 600; color: var(--red); margin-bottom: 6px !important; }
.bench .alert-b {
  font-family: var(--mono); font-size: 11.5px; color: var(--ink2);
  line-height: 1.7; word-break: break-all;
}
.bench .alert-h { font-size: 11px; color: var(--mut); margin-top: 10px !important; }

/* ---------- 图片 ---------- */
.gradio-container .image-container {
  border: 1px solid var(--line) !important; border-radius: 0 !important;
  background: var(--panel) !important; box-shadow: none !important;
  width: 100% !important; margin-top: 18px !important;
}
.gradio-container .image-container img { width: 100% !important; height: auto !important; display: block; }
.gradio-container .image-container .icon-button,
.gradio-container .image-container .icon-buttons,
.gradio-container .image-container .download-button,
.gradio-container .image-container .empty { display: none !important; }

/* ---------- 关于页 ---------- */
.prose h2 {
  font-size: 15px; font-weight: 600; letter-spacing: -.01em;
  margin: 34px 0 12px; padding-top: 13px; border-top: 1px solid var(--line);
}
.prose h3 { font-size: 13px; font-weight: 600; margin: 22px 0 8px; }
.prose p, .prose li { font-size: 12.5px; line-height: 1.86; color: var(--ink2); max-width: none; }
.prose ul, .prose ol { padding-left: 1.3em !important; margin: 12px 0 !important; }
.prose ul { list-style: disc outside !important; }
.prose ol { list-style: decimal outside !important; }
.prose li { margin: 6px 0 !important; }
.prose li::marker { color: var(--faint); }
.prose strong { color: var(--ink); font-weight: 600; }
.prose code {
  font-family: var(--mono) !important; font-size: 11.5px !important;
  background: #EFEFE6 !important; padding: 1px 5px !important; border-radius: 0;
}
.prose a { color: var(--ink); text-decoration: none; border-bottom: 1px solid #B9BDB4; padding-bottom: .5px; }
.prose a:hover { border-bottom-color: var(--ink); }
.prose tr { border: 0 !important; }
.prose table {
  font-family: var(--mono) !important; font-size: 11px !important;
  border-collapse: collapse !important; width: 100% !important;
  margin: 16px 0 !important; border: 0 !important;
}
.prose table td:nth-child(n + 3), .prose table th:nth-child(n + 3) { text-align: right !important; }
.prose th, .prose td {
  padding: 8px 12px !important; border: 0 !important;
  border-bottom: 1px solid var(--line2) !important;
  text-align: left; white-space: nowrap; vertical-align: top;
}
.prose th {
  font-family: var(--ui) !important; font-size: 10.5px !important;
  font-weight: 500 !important; color: var(--mut) !important;
  border-bottom: 1px solid var(--line) !important;
}
.prose blockquote {
  border-left: 2px solid var(--line); padding-left: 14px;
  margin: 16px 0; color: var(--mut); font-size: 12px;
}

/* ---------- 窄屏 ---------- */
@media (max-width: 1100px) {
  html body .gradio-container { padding: 0 22px 44px !important; }
  .tb-in { padding: 0 22px; gap: 16px; }
  .tb-in .opt { display: none; }
  .bench .rgrid { grid-template-columns: 1fr 1fr; }
  .bench .rgrid > div:nth-child(3) { grid-column: 1 / -1; border-left: 0; border-top: 1px solid var(--line2); }
  .bench .scanbody { grid-template-columns: 1fr; }
  .bench .scanbody > div + div { border-left: 0; border-top: 1px solid var(--line2); }
  .bench .mh, .bench .mrow { grid-template-columns: 150px 1fr 1fr; }
  .bio > .column:last-child { flex: 0 0 300px !important; max-width: 300px !important; }
}
@media (max-width: 980px) {
  .bio { flex-direction: column !important; align-items: stretch !important; }
  .bio > .column:last-child {
    flex: 1 1 auto !important; max-width: none !important;
    border-left: 0 !important; border-top: 1px solid var(--line);
  }
}
@media (max-width: 820px) {
  .bench .mast { grid-template-columns: 1fr; gap: 16px; }
  .bench .tb-in .opt-m { display: none; }
  .bench .rgrid { grid-template-columns: 1fr; }
  .bench .rgrid > div + div { border-left: 0; border-top: 1px solid var(--line2); }
  .bench .gridp { grid-template-columns: 1fr 1fr; }
  .bench .mh, .bench .mrow { grid-template-columns: 1fr; gap: 6px; }
  .bench .mh span:nth-child(n + 2) { display: none; }
  .bench .cell { grid-template-columns: 1fr 56px; }
}
"""

TOPBAR = f"""<div class="bench"><div class="topbar"><div class="tb-in">
  <span class="brand">SEQUENCE TRIAGE</span>
  <span class="sep"></span>
  <span><span class="dot"></span>READY</span>
  <span class="opt-m"><em>MODEL</em>DNABERT-2 · 117M</span>
  <span class="grow"></span>
  <span class="opt"><em>CPU</em>{torch_threads()} THREADS</span>
  <span class="opt"><em>PROBES</em>4</span>
</div></div></div>"""

MAST = f"""
<div class="bench"><header class="mast">
  <div>
    <p class="kick">GUE BENCH ／ PROMOTER · SPLICE_SITE</p>
    <h1>序列判读台</h1>
    <p class="sub">同一段序列，<b>k-mer 词频基线</b>与 <b>DNABERT-2 冻结表征</b>各判一次；
    再逐位突变，看探针盯着哪几个碱基。参数冻结，不重新训练。</p>
  </div>
  <dl class="stats">
    <div><dt>MODEL</dt><dd>117M</dd></div>
    <div><dt>PROBES</dt><dd>4</dd></div>
    <div><dt>CLASSES</dt><dd>2 / 3</dd></div>
    <div><dt>THREADS</dt><dd>{torch_threads()}</dd></div>
  </dl>
</header></div>"""

SEC_CLS_IN = """<div class="bench"><div class="ph">
  <span><b>01</b> ／ SEQUENCE IN</span><span>ACGT · 20–2000 BP</span>
</div></div>"""

SEC_ISM_IN = """<div class="bench"><div class="ph">
  <span><b>01</b> ／ SEQUENCE IN</span><span>ACGT · 20–2000 BP · 建议 100–400 BP</span>
</div></div>"""

META_IN = """<div class="bench"><div class="pmeta">
  <span>ALPHABET <b>ACGT</b> · LENGTH <b>20–2000</b> bp</span>
</div></div>"""

META_ISM = """<div class="bench"><div class="pmeta">
  <span>ALPHABET <b>ACGT</b> · 400 bp 约 120 条突变体</span>
</div></div>"""

FOOTER = """<div class="bench"><div class="pagefoot">
  <span>NO RE-TRAINING · PROBES FROM models/probes ｜ 首次运行载入 DNABERT-2（约 440 MB）</span>
  <span>GUE promoter / splice_site · 结果表见 results/</span>
</div></div>"""

EMPTY_CLS = """<div class="bench"><section class="readout">
  <div class="rh"><span class="t">READOUT ／ 尚未运行</span><span class="s idle">○ IDLE</span></div>
  <div class="legend">
    <div><dt>预测</dt><dd>取 DNABERT-2 的最高分作判读，次高一并列出，margin 即两者之差。</dd></div>
    <div><dt>概率刻度</dt><dd>0–1 线性刻度，填充长度等于该类别概率；softmax 未做温度校准。</dd></div>
    <div><dt>基线对照</dt><dd>k-mer 同判记 MATCH，异判记 MISMATCH。两个概率不可相减。</dd></div>
  </div>
</section></div>"""

EMPTY_ISM = """<div class="bench"><section class="readout">
  <div class="rh"><span class="t">SCAN ／ 尚未运行</span><span class="s idle">○ IDLE</span></div>
  <div class="legend">
    <div><dt>窗口</dt><dd>只对设定区间逐位替换，默认 180–220；超过 500 位会截断。</dd></div>
    <div><dt>逐位峰值</dt><dd>每位取三种替换里 |Δ| 最大者，柱高按区间最大值归一。</dd></div>
    <div><dt>Top 位点</dt><dd>按 |Δscore| 降序；单格不构成独立效应，见热图与附注。</dd></div>
  </div>
</section></div>"""


# 同一份示例预览被两个 Tab 共用，所以「抬头叫什么、点哪个按钮」都得由调用方指定：
# 判读 Tab 抬头 READOUT、按钮「运行判读」；扫描 Tab 抬头 SCAN、按钮「运行扫描」。
# 这两处都曾经写死成判读版，于是扫描页顶着 READOUT 抬头、还指导用户去点那一页不存在的按钮。
PAGE_UI = {
    "cls": {
        "head": "READOUT",
        "hint": "点 <b>运行判读</b> 看 k-mer 与 DNABERT-2 各自给出什么；判读结果会替换这一栏。",
    },
    "ism": {
        "head": "SCAN",
        "hint": "点 <b>运行扫描</b> 逐位替换设定区间内的碱基，看判读分怎么变；扫描结果会替换这一栏。",
    },
}


def render_hint(name: str, seq: str, task: str, note: str, label: int, mode: str = "cls") -> str:
    """点示例后立即显示的序列预览：先看序列，再看它是哪一类。

    `mode` 决定抬头词与提示里的按钮名（cls→READOUT/运行判读，ism→SCAN/运行扫描）。
    两个 Tab 这两处都不同，写死一个就会有一页对不上。「真值类别」两页都保留：
    扫描页知道示例本身属于哪一类是有用的参照。
    """
    meta = TASK_META[task]
    return f"""<div class="bench"><section class="readout">
  <div class="rh"><span class="t">{PAGE_UI[mode]["head"]} ／ <b>{len(seq)} BP</b> ／ {meta["n_classes"]}-CLASS</span>
    <span class="s idle">○ 尚未运行</span></div>
  <div class="kv">
    <div><dt>真值类别</dt><dd>{esc(meta["labels"][label])}</dd></div>
    <div><dt>序列来源</dt><dd class="txt">{esc(note)}</dd></div>
  </div>
  <p class="hint">{PAGE_UI[mode]["hint"]}</p>
</section>
<section class="trackpanel">
  <div class="ph"><span><b>03</b> ／ SEQUENCE 0–{len(seq)} NT</span><span>10 NT GROUPS</span></div>
  {render_track(seq)}
</section></div>"""


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="DNA 序列判读台", theme=gr.themes.Base(), css=CSS) as demo:
        gr.HTML(TOPBAR, elem_classes=["sysbar"])
        gr.HTML(MAST)

        with gr.Tabs():
            with gr.Tab("序列判读"):
                with gr.Column(elem_classes=["bpanel"]):
                    gr.HTML(SEC_CLS_IN)
                    with gr.Row(elem_classes=["bio"]):
                        with gr.Column(elem_classes=["bpane"]):
                            seq_in = gr.Textbox(
                                label="SEQUENCE",
                                lines=6,
                                placeholder="300 bp（启动子）或 400 bp（剪接位点），仅 A/C/G/T",
                                elem_classes=["seqbox"],
                            )
                            gr.HTML(META_IN)
                        with gr.Column(elem_classes=["bpane-r"]):
                            task_in = gr.Radio(
                                choices=[("启动子", "promoter"), ("剪接位点", "splice_site")],
                                value="promoter", label="TASK", elem_classes=["taskradio"],
                            )
                            btn_cls = gr.Button("运行判读", variant="primary")
                            with gr.Row(elem_classes=["bsamples"]):
                                ex_buttons = [gr.Button(e["name"].split("（")[0], size="sm")
                                              for e in EXAMPLES]

                out_html = gr.HTML(EMPTY_CLS)

                for b, e in zip(ex_buttons, EXAMPLES):
                    b.click(lambda s=e["sequence"], t=e["task"], n=e["note"], lb=e["label"]:
                            (s, t, render_hint(e["name"], s, t, n, lb)),
                            outputs=[seq_in, task_in, out_html])

                btn_cls.click(classify, inputs=[seq_in, task_in], outputs=[out_html])

            with gr.Tab("突变扫描"):
                with gr.Column(elem_classes=["bpanel"]):
                    gr.HTML(SEC_ISM_IN)
                    with gr.Row(elem_classes=["bio"]):
                        with gr.Column(elem_classes=["bpane"]):
                            seq_ism = gr.Textbox(
                                label="SEQUENCE", lines=6,
                                placeholder="建议 100–400 bp，仅 A/C/G/T",
                                elem_classes=["seqbox"],
                            )
                            gr.HTML(META_ISM)
                        with gr.Column(elem_classes=["bpane-r"]):
                            task_ism = gr.Radio(
                                choices=[("启动子", "promoter"), ("剪接位点", "splice_site")],
                                value="splice_site", label="TASK", elem_classes=["taskradio"],
                            )
                            with gr.Row(elem_classes=["brng"]):
                                start_in = gr.Number(value=180, label="起始", precision=0)
                                end_in = gr.Number(value=220, label="结束 END", precision=0)
                            btn_ism = gr.Button("运行扫描", variant="primary")
                            with gr.Row(elem_classes=["bsamples"]):
                                ex_ism_buttons = [gr.Button(e["name"].split("（")[0], size="sm")
                                                  for e in EXAMPLES if e["task"] == "splice_site"]

                out_ism_html = gr.HTML(EMPTY_ISM)

                out_img = gr.Image(label="Δscore 热图", type="filepath",
                                   show_label=False, elem_classes=["fig"], visible=False)

                ism_examples = [e for e in EXAMPLES if e["task"] == "splice_site"]
                for b, e in zip(ex_ism_buttons, ism_examples):
                    b.click(lambda s=e["sequence"], t=e["task"], n=e["note"], lb=e["label"]:
                            (s, t, render_hint(e["name"], s, t, n, lb, mode="ism")),
                            outputs=[seq_ism, task_ism, out_ism_html])

                btn_ism.click(ism_scan, inputs=[seq_ism, task_ism, start_in, end_in],
                              outputs=[out_ism_html, out_img])

            with gr.Tab("关于"):
                with gr.Column(elem_classes=["bpanel", "bpanel-pad"]):
                    gr.Markdown(ABOUT_MD, elem_classes=["prose"])

        gr.HTML(FOOTER)

    return demo


def parse_args():
    ap = argparse.ArgumentParser(description="DNA 基础模型冻结表征演示界面")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 7860)))
    # 托管平台（魔搭创空间 / HF Spaces）要求监听 0.0.0.0:7860，且不保证注入 GRADIO_SERVER_NAME，
    # 所以默认就对外监听；本地只想自己看时用 --host 127.0.0.1。
    ap.add_argument("--host", default=os.environ.get("GRADIO_SERVER_NAME") or "0.0.0.0")
    ap.add_argument("--share", action="store_true", help="生成公网分享链接（需联网）")
    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    demo = build_demo()
    demo.queue().launch(server_name=args.host, server_port=args.port, share=args.share,
                        show_error=True)
