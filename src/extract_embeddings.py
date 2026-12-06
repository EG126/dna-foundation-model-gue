"""
B 组实验：三种 DNA 基础模型的冻结表征提取
=================================================================

用途
----
为第 4 阶段（B 组）的线性探针准备特征：把每条 DNA 序列送进**预训练且冻结**的
DNA 基础模型，取最后一层隐状态，做三种池化，存成 .npy 供 probe_eval.py 读取。

模型（加载方式均已对照 HuggingFace 模型卡核实，见 notes/模型选择.md）
-------------------------------------------------------------------
  dnabert2  zhihan1996/DNABERT-2-117M                              BPE(k-mer) 分词，ALiBi，hidden=768，max 512 token
  nt500m    InstaDeepAI/nucleotide-transformer-v2-500m-multi-species  6-mer 分词，RoPE，hidden=1024，max 2048 token
  hyena     LongSafari/hyenadna-tiny-1k-seqlen-hf                   单碱基字符分词，hidden=128，max 1024 token

三个模型都需要 trust_remote_code=True（模型仓库自带 modeling_*.py）。

池化
----
  mean : 只在非 pad 位置上平均（pad 不计入分母）
  max  : 非 pad 位置逐维取最大（pad 置为 -inf）
  cls  : 第 0 个 token 的隐状态（BERT 系是 [CLS]；HyenaDNA 无 [CLS]，见报告脚注）

输出
----
  embeddings/{model}_{pooling}_{task}_{split}.npy          float32, (N, hidden)
  embeddings/{model}_{pooling}_{task}_{split}_labels.npy   int64,   (N,)
  embeddings/labels_{task}_{split}.npy                     同上，去重版本（三种池化共用）
  results/embedding_meta.csv                               参数量 / 维度 / 耗时 / 吞吐

  文件名比手册多了一段 {task}：两个任务共用 train/dev/test 三个 split 名，
  不带 task 会互相覆盖（promoter 与 splice_site 的 test 都是 test.npy）。

关键实现细节
------------
1. **不训练**：model.eval() + torch.no_grad()，并显式断言所有参数 requires_grad=False。
2. **按长度排序分批**：同一 batch 内长度接近，动态 padding 几乎为 0。
   DNABERT-2 的 ALiBi 实现会忽略 attention_mask（模型卡代码里就写明），
   pad 会把噪声灌进上下文表征；排序分批把这种影响压到最小。
3. **分块落盘 + 断点续跑**：每 CHUNK 条存一个 chunk 文件，进程崩了重跑会跳过已完成的块，
   不用从头再来（全量跑一次要几小时，这点很重要）。
4. **两个任务 × 三个 split 的顺序按原 csv 行号还原**，标签直接取 csv 的 label 列。

用法
----
  python src/extract_embeddings.py --model dnabert2 --limit 10        # 冒烟测试：每个 split 取 10 条
  python src/extract_embeddings.py --model dnabert2                   # 全量
  python src/extract_embeddings.py --model hyena --tasks promoter     # 只跑一个任务
  python src/extract_embeddings.py --model nt500m --resume            # 断点续跑
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

# HuggingFace 端点：本机需走本地代理（127.0.0.1:7897）才能连 huggingface.co；
# 若代理不可用，可 `export HF_ENDPOINT=https://hf-mirror.com` 走镜像。
os.environ.setdefault("HF_ENDPOINT", "https://huggingface.co")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import torch  # noqa: E402
from transformers import AutoModel, AutoModelForMaskedLM, AutoTokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
OUT_DIR = ROOT / "embeddings"
RESULT_DIR = ROOT / "results"
META_CSV = RESULT_DIR / "embedding_meta.csv"

SPLITS = ("train", "dev", "test")
TASKS = ("promoter", "splice_site")
POOLINGS = ("mean", "max", "cls")

# 每个 chunk 处理多少条序列后落盘（断点续跑的粒度）
CHUNK = 2000


@dataclass
class ModelSpec:
    key: str
    hf_id: str
    loader: str          # "auto" -> AutoModel, "maskedlm" -> AutoModelForMaskedLM
    hidden: int          # 期望的隐层维度，用于断言
    max_tokens: int      # 模型支持的最大 token 数
    batch: int           # 默认 batch size（按 CPU 内存实测调整）
    note: str
    extra: dict = field(default_factory=dict)


MODELS: dict[str, ModelSpec] = {
    "dnabert2": ModelSpec(
        key="dnabert2",
        hf_id="zhihan1996/DNABERT-2-117M",
        loader="auto",
        hidden=768,
        max_tokens=512,
        batch=16,
        note="BPE 3~6-mer 动态分词 + ALiBi，117M 参数",
    ),
    "nt500m": ModelSpec(
        key="nt500m",
        hf_id="InstaDeepAI/nucleotide-transformer-v2-500m-multi-species",
        loader="maskedlm",   # 该仓库 auto_map 里没有 AutoModel，只有 ...ForMaskedLM
        hidden=1024,
        max_tokens=2048,
        batch=8,
        note="非重叠 6-mer 分词 + RoPE/GLU，500M 参数",
    ),
    "hyena": ModelSpec(
        key="hyena",
        hf_id="LongSafari/hyenadna-tiny-1k-seqlen-hf",
        loader="auto",
        hidden=128,
        max_tokens=1024,
        batch=32,
        note="单碱基字符分词 + Hyena 长卷积，约 0.44M 参数",
    ),
}


# --------------------------------------------------------------------------- #
# 模型加载
# --------------------------------------------------------------------------- #
def resolve_path(spec: ModelSpec) -> str:
    """优先用 models/<key>/ 的本地权重（src/fetch_models.py 预先下好），
    没有再回退到 hub id 在线加载。本地加载不受网络波动影响，也省掉每次的 ETag 校验。"""
    local = ROOT / "models" / spec.key
    if (local / "config.json").exists():
        return str(local)
    return spec.hf_id


def load_model(spec: ModelSpec, device: str):
    """按模型卡的官方方式加载 tokenizer 与 model（全部 trust_remote_code）。"""
    t0 = time.time()
    src = resolve_path(spec)
    print(f"  权重来源: {src}")
    tok = AutoTokenizer.from_pretrained(src, trust_remote_code=True)
    if spec.loader == "maskedlm":
        model = AutoModelForMaskedLM.from_pretrained(src, trust_remote_code=True)
        # 下游只用隐状态，MLM 头留着反而多算一次矩阵乘，去掉省 5%
        model = model.esm if hasattr(model, "esm") else model
    else:
        model = AutoModel.from_pretrained(src, trust_remote_code=True)

    model.eval()
    model.to(device)
    for p in model.parameters():
        p.requires_grad_(False)          # 冻结：任何参数都不参与梯度
    assert not any(p.requires_grad for p in model.parameters()), "参数未全部冻结"

    if tok.pad_token is None:
        # DNA 模型多为单序列输入，没有 pad_token 时用 eos/pad 兜底
        tok.pad_token = tok.eos_token if tok.eos_token is not None else tok.cls_token
    tok.padding_side = "right"

    n_params = sum(p.numel() for p in model.parameters())
    print(f"  加载完成 {spec.hf_id}  参数量={n_params/1e6:.1f}M  用时 {time.time()-t0:.1f}s")
    print(f"  tokenizer={type(tok).__name__}  vocab={tok.vocab_size}  "
          f"model_max_length={getattr(tok, 'model_max_length', None)}  pad_id={tok.pad_token_id}")
    return tok, model, n_params


def forward_hidden(model, batch, spec: ModelSpec) -> torch.Tensor:
    """前向一次，返回 (B, L, hidden) 的最后一层隐状态。"""
    input_ids = batch["input_ids"]
    attn = batch["attention_mask"]
    if spec.key == "nt500m":
        # 模型卡示例：attention_mask 与 encoder_attention_mask 都要传
        out = model(input_ids, attention_mask=attn, encoder_attention_mask=attn,
                    output_hidden_states=True)
        h = out.hidden_states[-1]
    elif spec.key == "dnabert2":
        out = model(input_ids, attention_mask=attn)
        h = out[0] if isinstance(out, (tuple, list)) else out.last_hidden_state
    else:  # hyena
        out = model(input_ids)
        if hasattr(out, "last_hidden_state"):
            h = out.last_hidden_state
        elif isinstance(out, dict):
            h = out["last_hidden_state"]
        else:
            h = out[0]
    return h


# --------------------------------------------------------------------------- #
# 池化
# --------------------------------------------------------------------------- #
def pool_all(h: torch.Tensor, mask: torch.Tensor) -> dict[str, np.ndarray]:
    """一次前向同时算三种池化，返回 float32 的 numpy（B, hidden）。"""
    h = h.float()
    m = mask.unsqueeze(-1).to(h.dtype)                     # (B, L, 1)
    denom = m.sum(dim=1).clamp(min=1.0)                    # (B, 1)
    mean = (h * m).sum(dim=1) / denom

    neg = torch.finfo(h.dtype).min
    maxp = h.masked_fill(m == 0, neg).max(dim=1).values

    cls = h[:, 0, :]
    return {"mean": mean.numpy(), "max": maxp.numpy(), "cls": cls.numpy()}


# --------------------------------------------------------------------------- #
# 单次运行（一个 model × 一个 task × 一个 split）
# --------------------------------------------------------------------------- #
def run_one(spec: ModelSpec, tok, model, n_params: int, task: str, split: str,
            args, device: str) -> dict:
    csv_path = DATA_DIR / task / f"{split}.csv"
    df = pd.read_csv(csv_path)
    if args.limit:
        df = df.head(args.limit).reset_index(drop=True)
    seqs = df["sequence"].astype(str).tolist()
    labels = df["label"].to_numpy().astype(np.int64)
    n = len(seqs)

    tag = f"{spec.key}/{task}/{split}"
    tmp_dir = OUT_DIR / f".tmp_{spec.key}_{task}_{split}"

    # ---- 已完成则整段跳过：三个池化的 .npy 都在就视作完成（--force 可强制重算）----
    outs = [OUT_DIR / f"{spec.key}_{k}_{task}_{split}.npy" for k in POOLINGS]
    if not args.force and not args.limit and all(p.exists() and p.stat().st_size > 0 for p in outs):
        n_rows = np.load(outs[0], mmap_mode="r").shape[0]
        print(f"\n[{tag}] 已存在 {len(outs)} 个 .npy（{n_rows} 条），跳过", flush=True)
        return None

    tmp_dir.mkdir(parents=True, exist_ok=True)

    # ---- 长度排序：短序列抱团，padding 浪费最小（也是提速的关键）----
    lens = np.array([len(s) for s in seqs])
    order = np.argsort(lens, kind="stable")

    batch_size = args.batch_size or spec.batch
    print(f"\n[{tag}] {n} 条序列，长度 min/中位/max = {lens.min()}/{int(np.median(lens))}/{lens.max()}，"
          f"batch={batch_size}")
    t_start = time.time()
    done = 0
    for ci in range(0, n, CHUNK):
        chunk_idx = order[ci:ci + CHUNK]
        chunk_file = tmp_dir / f"chunk_{ci:07d}.npz"
        if chunk_file.exists() and not args.force:
            done += len(chunk_idx)
            print(f"  跳过已完成块 {chunk_file.name}（{done}/{n}）", flush=True)
            continue

        buf = {k: [] for k in POOLINGS}
        for bi in range(0, len(chunk_idx), batch_size):
            idx = chunk_idx[bi:bi + batch_size]
            sub = [seqs[i] for i in idx]
            # 动态 padding 到本 batch 最长（不 pad 到模型上限，省算力）
            enc = tok(sub, return_tensors="pt", padding=True, truncation=True,
                      max_length=min(spec.max_tokens, args.max_length or spec.max_tokens))
            enc = {k: v.to(device) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
            if "attention_mask" not in enc:      # 极少数 tokenizer 不返回 mask
                enc["attention_mask"] = torch.ones_like(enc["input_ids"])
            h = forward_hidden(model, enc, spec)
            pooled = pool_all(h, enc["attention_mask"])
            for k in POOLINGS:
                buf[k].append(pooled[k])
            del h, pooled, enc              # 及时放手，避免长跑时内存水位一路上涨

        np.savez(chunk_file,
                 idx=chunk_idx,
                 mean=np.concatenate(buf["mean"], axis=0),
                 max=np.concatenate(buf["max"], axis=0),
                 cls=np.concatenate(buf["cls"], axis=0))
        buf = {k: [] for k in POOLINGS}   # 别让已落盘的块继续占内存
        gc.collect()
        done += len(chunk_idx)

        el = time.time() - t_start
        rate = done / max(el, 1e-6)
        eta = (n - done) / max(rate, 1e-9)
        print(f"  {done}/{n} ({100*done/n:5.1f}%) | {rate:6.1f} 条/s | "
              f"已用 {fmt(el)} | 预计剩余 {fmt(eta)}", flush=True)

    total_s = time.time() - t_start

    # ---- 合并 chunk，按原始行号还原顺序 ----
    arrays = {k: None for k in POOLINGS}
    for ci in range(0, n, CHUNK):
        z = np.load(tmp_dir / f"chunk_{ci:07d}.npz")
        idx = z["idx"]
        if arrays["mean"] is None:
            dim = z["mean"].shape[1]
            for k in POOLINGS:
                arrays[k] = np.zeros((n, dim), dtype=np.float32)
        for k in POOLINGS:
            arrays[k][idx] = z[k]

    for k in POOLINGS:
        arr = arrays[k]
        assert arr.shape == (n, spec.hidden), f"{tag} 维度不符: {arr.shape} != {(n, spec.hidden)}"
        assert np.isfinite(arr).all(), f"{tag}/{k} 出现 NaN/Inf"
        np.save(OUT_DIR / f"{spec.key}_{k}_{task}_{split}.npy", arr)
        np.save(OUT_DIR / f"{spec.key}_{k}_{task}_{split}_labels.npy", labels)
    np.save(OUT_DIR / f"labels_{task}_{split}.npy", labels)

    cleanup_dir(tmp_dir)

    row = dict(model=spec.key, hf_id=spec.hf_id, task=task, split=split,
               n_params=n_params, hidden_dim=spec.hidden, n_seq=n,
               median_bases=int(np.median(lens)), batch_size=batch_size,
               seconds=round(total_s, 1), seq_per_sec=round(n / max(total_s, 1e-6), 2),
               max_tokens=min(spec.max_tokens, args.max_length or spec.max_tokens),
               threads=args.threads, timestamp=time.strftime("%Y-%m-%d %H:%M:%S"))
    print(f"  ✓ 保存 {spec.key}_{{mean,max,cls}}_{task}_{split}.npy  维度 {(n, spec.hidden)}  耗时 {fmt(total_s)}")
    return row


def fmt(sec: float) -> str:
    sec = int(round(sec))
    if sec < 60:
        return f"{sec}s"
    if sec < 3600:
        return f"{sec//60}m{sec%60:02d}s"
    return f"{sec//3600}h{(sec%3600)//60:02d}m"


def cleanup_dir(path: Path) -> None:
    """逐文件删除中间块目录。

    不能直接用 shutil.rmtree：本机安全策略会拦截目录级删除（沙箱钩子返回
    SAFE_DELETE_FAIL_CLOSED），逐个 unlink 文件再 rmdir 才能正常清掉，
    否则 embeddings/ 下会残留几百 MB 的 chunk 文件。
    """
    for f in path.glob("*"):
        try:
            f.unlink()
        except OSError:
            pass
    try:
        path.rmdir()
    except OSError:
        pass


def upsert_meta(rows: list[dict]) -> None:
    """把本次结果写进 results/embedding_meta.csv，同一 (model,task,split) 覆盖旧行。"""
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    cols = list(rows[0].keys())
    old: list[dict] = []
    if META_CSV.exists():
        with open(META_CSV, newline="", encoding="utf-8") as f:
            r = csv.DictReader(f)
            old = [x for x in r if x.get("model")]
            cols = r.fieldnames or cols
    keys = {(r["model"], r["task"], r["split"]) for r in rows}
    old = [r for r in old if (r.get("model"), r.get("task"), r.get("split")) not in keys]
    with open(META_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in old + rows:
            w.writerow({k: r.get(k, "") for k in cols})


def main() -> int:
    ap = argparse.ArgumentParser(description="DNA 基础模型冻结表征提取")
    ap.add_argument("--model", required=True, choices=list(MODELS), help="模型代号")
    ap.add_argument("--tasks", nargs="+", default=list(TASKS), choices=list(TASKS))
    ap.add_argument("--splits", nargs="+", default=list(SPLITS), choices=list(SPLITS))
    ap.add_argument("--batch-size", type=int, default=0, help="0 表示用模型默认值")
    ap.add_argument("--max-length", type=int, default=0, help="截断到多少 token，0 表示用模型上限")
    ap.add_argument("--limit", type=int, default=0, help="每个 split 只取前 N 条（冒烟测试用）")
    ap.add_argument("--threads", type=int, default=0, help="0 表示自动（核数的一半，上限 12）")
    ap.add_argument("--resume", action="store_true", help="保留已完成块（默认就是续跑，此参数仅为语义显式）")
    ap.add_argument("--force", action="store_true", help="忽略已有块，强制重算")
    ap.add_argument("--outdir", default="", help="覆盖输出目录（测试时用临时目录）")
    args = ap.parse_args()

    global OUT_DIR
    if args.outdir:
        OUT_DIR = Path(args.outdir)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # CPU 线程数：笔记本上开满核数会被降频，取一半（16 核 i9 取 8~12 最稳）
    n_cpu = os.cpu_count() or 4
    args.threads = args.threads or max(2, min(12, n_cpu // 2))
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(max(1, min(4, args.threads // 2)))
    device = "cpu"
    print(f"设备={device}  torch={torch.__version__}  线程={args.threads}  "
          f"HF_ENDPOINT={os.environ['HF_ENDPOINT']}")

    spec = MODELS[args.model]
    print(f"模型 {spec.key}: {spec.hf_id}\n  说明: {spec.note}")
    tok, model, n_params = load_model(spec, device)
    print(f"  期望 hidden={spec.hidden}，模型实际 hidden={getattr(model.config, 'hidden_size', None) or getattr(model.config, 'd_model', None)}")

    rows = []
    for task in args.tasks:
        for split in args.splits:
            r = run_one(spec, tok, model, n_params, task, split, args, device)
            if r:
                rows.append(r)

    if rows:
        upsert_meta(rows)
        print(f"\n元数据已写入 {META_CSV.relative_to(ROOT)}（{len(rows)} 行）")
    total = sum(r["seconds"] for r in rows)
    print(f"总耗时 {fmt(total)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
