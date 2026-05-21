"""入口：将项目根目录加入 Python 路径后启动 GUI。"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.main_gui import run_app

if __name__ == "__main__":
    run_app(ROOT)
