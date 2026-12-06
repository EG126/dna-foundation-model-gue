"""pytest 配置：让 tests/ 能 import 仓库根下的 src/*.py 与 app.py。"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
