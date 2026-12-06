"""
模型权重预下载（带断点续传与重试）
=====================================
HuggingFace 直连在本机要走本地代理（127.0.0.1:7897），单线程只有约 1 MB/s，
NT-v2-500m 的 safetensors 有 2 GB，所以开 hf_transfer 多连接分块下载。

用法：
  python src/download_models.py            # 下三个模型
  python src/download_models.py --only nt500m
下载到本地目录 models/<short_name>/，extract_embeddings.py 可直接用本地路径加载，
避免每次运行都去 hub 校验。失败会自动重试 3 次，中断后重跑会跳过已完成的文件。
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://huggingface.co")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")   # 多连接分块
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from huggingface_hub import snapshot_download  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"

REPOS = {
    "dnabert2": "zhihan1996/DNABERT-2-117M",
    "nt500m": "InstaDeepAI/nucleotide-transformer-v2-500m-multi-species",
    "hyena": "LongSafari/hyenadna-tiny-1k-seqlen-hf",
}

# 只下推理必需的：权重 + 配置 + 分词器 + 远程代码
ALLOW = ["*.json", "*.bin", "*.safetensors", "*.txt", "*.py", "tokenizer*", "*.model"]


def fetch(name: str, repo: str, retries: int = 3) -> Path:
    dst = MODELS_DIR / name
    for attempt in range(1, retries + 1):
        try:
            t0 = time.time()
            path = snapshot_download(
                repo_id=repo,
                local_dir=str(dst),
                allow_patterns=ALLOW,
                max_workers=8,
            )
            size = sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file())
            print(f"[{name}] 完成 {size/1e6:.0f} MB，用时 {time.time()-t0:.0f}s -> {path}", flush=True)
            return Path(path)
        except Exception as e:                      # noqa: BLE001
            print(f"[{name}] 第 {attempt} 次失败: {type(e).__name__}: {e}", flush=True)
            if attempt == retries:
                raise
            time.sleep(3)
    raise RuntimeError("unreachable")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", default=list(REPOS), choices=list(REPOS))
    args = ap.parse_args()
    for name in args.only:
        fetch(name, REPOS[name])
    return 0


if __name__ == "__main__":
    sys.exit(main())
