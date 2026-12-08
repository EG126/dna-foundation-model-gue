"""把仓库根目录里**运行时真正需要**的文件抽成一个可上传的目录。

为什么需要这个脚本：魔搭创空间（ModelScope Studio）的「上传文件夹」创建方式会把整个目录
传上去，而仓库根目录里躺着 `.git/`、`embeddings/`（数 GB）、`data/processed/`——它们都被
`.gitignore` 排除，线上本来也读不到，传上去纯粹是浪费配额和上传时间。

`models/dnabert2/`（447 MB）是唯一的例外：默认不打包，加 `--with-weights` 才带上。
不带时线上首次点击要从 hf-mirror 下 468 MB，且每次容器重启重下；带上则走 app.py 的离线分支，
首次点击秒出结果。部署到创空间建议带上。

抽出来的包默认只包含 app.py 运行时会打开的东西：

    app.py  requirements.txt  ms_deploy.json  README.md  LICENSE
    data/sample/examples.json
    models/probes/<TASK_META 里引用的那 4 个>.joblib
    models/dnabert2/**                     ← 仅 --with-weights

清单不是手写的：joblib 名字从 app.py 的 `PROBE_DIR / "..."` 里扫出来，
将来 TASK_META 加了任务，这个脚本自动跟上，不会漏。

用法：
    python scripts/make_studio_package.py                     # 输出到 dist/studio/（无权重）
    python scripts/make_studio_package.py --with-weights      # 带 DNABERT-2 权重（部署用这个）
    python scripts/make_studio_package.py --out tmp/x         # 自定义输出目录
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / "dist" / "studio"

# 固定文件：入口、依赖、运行配置、说明与许可
STATIC_FILES = [
    "app.py",
    "requirements.txt",
    "ms_deploy.json",
    "README.md",
    "LICENSE",
    "data/sample/examples.json",
]

# DNABERT-2 权重目录。--with-weights 时整份拷进包：app.py 见到 models/dnabert2/config.json
# 就设 HF_HUB_OFFLINE=1 并直接读本地路径，首次点击不再下载 468 MB，
# 也不再依赖 hf-mirror 在创空间容器内是否可达。
WEIGHT_DIR = "models/dnabert2"
WEIGHT_ESSENTIALS = ("config.json", "bert_layers.py", "bert_padding.py",
                     "configuration_bert.py", "tokenizer_config.json", "tokenizer.json")
WEIGHT_STATE = ("pytorch_model.bin", "model.safetensors")


def probe_files() -> list[str]:
    """从 app.py 里扫出 TASK_META 引用到的探针，保持顺序稳定。"""
    src = (ROOT / "app.py").read_text(encoding="utf-8")
    names = re.findall(r'PROBE_DIR\s*/\s*"([^"]+\.joblib)"', src)
    seen: list[str] = []
    for n in names:
        if n not in seen:
            seen.append(n)
    return [f"models/probes/{n}" for n in seen]


def weight_files() -> tuple[list[str], list[str]]:
    """收集 DNABERT-2 权重目录。返回 (文件列表, 缺失的必需文件)。

    必需项分两类：远端代码本体（config / bert_layers / tokenizer）+ 权重本体
    （pytorch_model.bin 或 model.safetensors，二者有一个就够）。
    跳过 __pycache__：跑过一次 app.py 再打包会把 .pyc 一起带上去。
    """
    d = ROOT / WEIGHT_DIR
    if not d.is_dir():
        return [], [f"{WEIGHT_DIR}/（整个目录不存在）"]
    files = [
        str(p.relative_to(ROOT)).replace("\\", "/")
        for p in sorted(d.rglob("*"))
        if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"
    ]
    have = {Path(f).name for f in files}
    missing = [f"{WEIGHT_DIR}/{n}" for n in WEIGHT_ESSENTIALS if n not in have]
    if not any(n in have for n in WEIGHT_STATE):
        missing.append(f"{WEIGHT_DIR}/pytorch_model.bin 或 model.safetensors")
    return files, missing


def build(out: Path, with_weights: bool = False) -> int:
    # 只允许往仓库内的 dist/ 写，避免手滑 ——out 指到别处时清空的是别人的目录
    if ROOT / "dist" not in out.parents and out != ROOT / "dist":
        print(f"拒绝写入 {out}：输出目录必须在 {ROOT / 'dist'} 之下", file=sys.stderr)
        return 2

    files = STATIC_FILES + probe_files()
    missing = [f for f in files if not (ROOT / f).is_file()]
    if with_weights:
        wfiles, wmissing = weight_files()
        files += wfiles
        missing += wmissing
    if missing:
        print("缺少运行时必需文件，先补齐再打包：", file=sys.stderr)
        for m in missing:
            print(f"  {m}", file=sys.stderr)
        return 1

    if out.exists():
        shutil.rmtree(out)
    for rel in files:
        dst = out / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, dst)

    total = sum((out / f).stat().st_size for f in files)
    size = f"{total / 1048576:.0f} MB" if total > 1048576 else f"{total / 1024:.0f} KB"
    print(f"已生成 {out.relative_to(ROOT)}：{len(files)} 个文件，{size}")
    for f in files:
        sz = (out / f).stat().st_size
        print(f"  {f:52s} {(f'{sz / 1048576:7.1f} MB' if sz > 1048576 else f'{sz / 1024:7.1f} KB')}")
    print()
    if with_weights:
        print("包内含 DNABERT-2 权重：线上走离线分支（HF_HUB_OFFLINE=1），首次点击不再下载。")
    else:
        print("包内**不含**权重：线上首次点击会从 hf-mirror 下载约 468 MB，容器重启会重下。")
    print("上传：把这个文件夹整个拖进魔搭「创建创空间 → 空间文件」的虚线框。")
    print("部署设置照 ms_deploy.json 填：sdk_type=gradio、sdk_version=5.49.1、")
    print("base_image=ubuntu22.04-py311-torch2.9.1-modelscope1.35.0、platform/2v-cpu-16g-mem。")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="生成可上传到魔搭创空间的最小目录")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="输出目录（必须在仓库 dist/ 之下）")
    ap.add_argument("--with-weights", action="store_true",
                    help="把 models/dnabert2/ 一起打包（约 447 MB）：线上走离线分支，首次点击不再下载")
    args = ap.parse_args()
    return build(args.out.resolve(), with_weights=args.with_weights)


if __name__ == "__main__":
    raise SystemExit(main())
