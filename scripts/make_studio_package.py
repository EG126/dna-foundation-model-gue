"""把仓库根目录里**运行时真正需要**的文件抽成一个可上传的目录。

为什么需要这个脚本：魔搭创空间（ModelScope Studio）的「上传文件夹」创建方式会把整个目录
传上去，而仓库根目录里躺着 `.git/`、`models/dnabert2/`（447 MB）、`embeddings/`（数 GB）、
`data/processed/`——它们都被 `.gitignore` 排除，线上本来也读不到，传上去纯粹是浪费配额和上传时间。

抽出来的包只包含 app.py 运行时会打开的东西：

    app.py  requirements.txt  ms_deploy.json  README.md  LICENSE
    data/sample/examples.json
    models/probes/<TASK_META 里引用的那 4 个>.joblib

清单不是手写的：joblib 名字从 app.py 的 `PROBE_DIR / "..."` 里扫出来，
将来 TASK_META 加了任务，这个脚本自动跟上，不会漏。

用法：
    python scripts/make_studio_package.py              # 输出到 dist/studio/
    python scripts/make_studio_package.py --out tmp/x  # 自定义输出目录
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


def probe_files() -> list[str]:
    """从 app.py 里扫出 TASK_META 引用到的探针，保持顺序稳定。"""
    src = (ROOT / "app.py").read_text(encoding="utf-8")
    names = re.findall(r'PROBE_DIR\s*/\s*"([^"]+\.joblib)"', src)
    seen: list[str] = []
    for n in names:
        if n not in seen:
            seen.append(n)
    return [f"models/probes/{n}" for n in seen]


def build(out: Path) -> int:
    # 只允许往仓库内的 dist/ 写，避免手滑 ——out 指到别处时清空的是别人的目录
    if ROOT / "dist" not in out.parents and out != ROOT / "dist":
        print(f"拒绝写入 {out}：输出目录必须在 {ROOT / 'dist'} 之下", file=sys.stderr)
        return 2

    files = STATIC_FILES + probe_files()
    missing = [f for f in files if not (ROOT / f).is_file()]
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
    print(f"已生成 {out.relative_to(ROOT)}：{len(files)} 个文件，{total / 1024:.0f} KB")
    for f in files:
        print(f"  {f:52s} {(out / f).stat().st_size / 1024:7.1f} KB")
    print()
    print("上传：把这个文件夹整个拖进魔搭「创建创空间 → 空间文件」的虚线框。")
    print("部署设置照 ms_deploy.json 填：sdk_type=gradio、sdk_version=5.49.1、")
    print("base_image=ubuntu22.04-py311-torch2.9.1-modelscope1.35.0、platform/2v-cpu-16g-mem。")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="生成可上传到魔搭创空间的最小目录")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="输出目录（必须在仓库 dist/ 之下）")
    return build(ap.parse_args().out.resolve())


if __name__ == "__main__":
    raise SystemExit(main())
