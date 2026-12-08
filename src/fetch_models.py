"""
并行分块下载 HuggingFace 仓库文件（curl 版）
===============================================
为什么不用 huggingface_hub：
  本机 HF 直连要走本地代理，hf_transfer / hf_xet 在这个代理下会卡死在
  「传输后端握手」阶段（文件下到 67MB 就再也不动），snapshot_download 单线程
  又只有约 1 MB/s，2GB 的 NT-v2-500m 要半小时以上。
  所以直接用 curl 开 N 个 range 请求并行拉同一个文件，再拼接，速度可到 3~5 MB/s。

特性：
  - 每个 part 单独落盘，断了重跑自动跳过已下完的 part（curl -C - 续传）
  - 下完做 size 校验，拼接后删除 part
  - 需要哪些文件直接写死清单，不拉整个仓库（省掉 .gitattributes / 图片等）

用法：
  python src/fetch_wheels.py                 # 下 DNABERT-2 与 NT-v2 microsoft
  python src/fetch_wheels.py --only dnabert2
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import threading
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
# 代理是可选件，默认直连。
# 需要代理时：DL_PROXY=http://127.0.0.1:7897 python src/fetch_models.py ...
# （这里曾把某台机器上的本地代理写成默认值，换机器或进 CI 时第一步就 curl: (7) 连不上。）
PROXY = os.environ.get("DL_PROXY", "").strip()
PROXY_ARGS = ["-x", PROXY] if PROXY else []
PARTS = 8

# 每个模型必需的文件（权重 + 配置 + 分词器 + trust_remote_code 的 py）
FILES = {
    "dnabert2": ("zhihan1996/DNABERT-2-117M", [
        "config.json", "pytorch_model.bin", "tokenizer.json", "tokenizer_config.json",
        "special_tokens_map.json", "vocab.txt", "configuration_bert.py",
        "bert_layers.py", "bert_padding.py", "flash_attn_triton.py",
    ]),
    "nt500m": ("InstaDeepAI/nucleotide-transformer-v2-500m-multi-species", [
        "config.json", "model.safetensors", "tokenizer_config.json", "special_tokens_map.json",
        "vocab.txt", "tokenizer.json", "esm_config.py", "modeling_esm.py", "esm.py",
    ]),
    "nt50m": ("InstaDeepAI/nucleotide-transformer-v2-50m-multi-species", [
        "config.json", "model.safetensors", "tokenizer_config.json", "special_tokens_map.json",
        "vocab.txt", "tokenizer.json", "esm_config.py", "modeling_esm.py", "esm.py",
    ]),
    "hyena": ("LongSafari/hyenadna-tiny-1k-seqlen-hf", [
        "config.json", "model.safetensors", "tokenizer_config.json", "special_tokens_map.json",
        "tokenizer.json", "configuration_hyena.py", "modeling_hyena.py",
    ]),
}


def size_of(url: str) -> int:
    out = subprocess.run(
        ["curl", "-sIL", *PROXY_ARGS, "--max-time", "40", url],
        capture_output=True, text=True, check=True).stdout
    n = 0
    for line in out.splitlines():
        if line.lower().startswith("content-length:"):
            n = max(n, int(line.split(":")[1].strip()))   # 重定向后最后一个才是真实大小
    return n


def fetch_part(url: str, part: Path, start: int, end: int, rounds: int = 6) -> None:
    """下载 [start, end] 区间，已下多少就从哪里接着下。

    不能依赖 `curl -C -` 配 `-r`：代理断连时 curl 会从 range 起点重写整个 part，
    已经下的几 MB 全丢（实测 6 个 part 集体回退到 15MB）。
    所以自己算偏移，用 >> 追加，断多少次都不会丢进度。
    """
    want = end - start + 1
    for _ in range(rounds):
        have = part.stat().st_size if part.exists() else 0
        if have >= want:
            return
        s = start + have
        with open(part, "ab") as f:
            subprocess.run(
                ["curl", "-sL", *PROXY_ARGS, "--max-time", "120",
                 "--speed-limit", "20000", "--speed-time", "20",
                 "-r", f"{s}-{end}", url],
                stdout=f, stderr=subprocess.DEVNULL, check=False)
        if part.exists() and part.stat().st_size > have:
            continue                     # 有进展就再来一轮，直到下满
    have = part.stat().st_size if part.exists() else 0
    if have < want:
        raise RuntimeError(f"分块下载失败 {part.name}: {have}/{want}")
    if have > want:                      # 理论上不会发生，防御性截断
        with open(part, "r+b") as f:
            f.truncate(want)


def download(repo: str, fname: str, dst_dir: Path, parts: int = PARTS) -> Path:
    url = f"https://huggingface.co/{repo}/resolve/main/{fname}"
    dst = dst_dir / fname
    total = size_of(url)

    if dst.exists() and total and dst.stat().st_size == total:
        print(f"  跳过 {fname}（已有 {total/1e6:.2f} MB）", flush=True)
        return dst

    # 小文件（json/txt/py）：直接整取覆盖。分块对它们没收益，反而会因为
    # CDN 不认 range 把 "Range not satisfiable" 文本写进文件里，导致 json 解析失败。
    if not total or total < 8_000_000:
        subprocess.run(["curl", "-sL", *PROXY_ARGS, "--max-time", "600",
                        "--retry", "3", "-o", str(dst), url], check=True)
        body = dst.read_bytes()
        # HF 对不存在的文件返回 "Entry not found"（15 字节），必须删掉，
        # 否则 transformers 会把它当配置文件读，报 JSON 解析错。
        if body.strip() in (b"Entry not found", b"Not Found") or len(body) < 20:
            dst.unlink()
            print(f"  · {fname} 仓库里不存在，跳过", flush=True)
            return dst
        if fname.endswith(".json"):
            json.loads(body.decode("utf-8"))      # 解析失败就让异常冒出来，别把坏文件留下
        print(f"  ✓ {fname} {len(body)/1e3:.1f} KB", flush=True)
        return dst
    step = total // parts
    segs = [(i * step, (total - 1 if i == parts - 1 else (i + 1) * step - 1)) for i in range(parts)]
    part_files = [dst_dir / f"{fname}.part{i}" for i in range(parts)]

    t0 = time.time()
    threads = []
    for (s, e), pf in zip(segs, part_files):
        th = threading.Thread(target=fetch_part, args=(url, pf, s, e))
        th.start()
        threads.append(th)
    for th in threads:
        th.join()

    with open(dst, "wb") as out:
        for pf in part_files:
            with open(pf, "rb") as f:
                while chunk := f.read(8 << 20):
                    out.write(chunk)
            pf.unlink()
    got = dst.stat().st_size
    if got != total:
        raise RuntimeError(f"{fname} 大小不符 {got} != {total}")
    print(f"  ✓ {fname} {got/1e6:.1f} MB，{time.time()-t0:.0f}s "
          f"({got/1e6/max(time.time()-t0,1e-6):.1f} MB/s)", flush=True)
    return dst


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", default=["dnabert2", "nt500m"], choices=list(FILES))
    args = ap.parse_args()
    for key in args.only:
        repo, names = FILES[key]
        dst_dir = MODELS_DIR / key
        dst_dir.mkdir(parents=True, exist_ok=True)
        print(f"[{key}] {repo}", flush=True)
        for n in names:
            download(repo, n, dst_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
