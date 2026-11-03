"""``python -m representationfactory`` 入口。

与仓库根目录的 ``main.py`` 等价，但要求包已安装（``pip install -e .``）
或 ``src/`` 在 ``PYTHONPATH`` 上 —— 它不需要手工改 ``sys.path``。

``main()`` 返回退出码，这里用 ``SystemExit`` 把它交给解释器。
"""

from __future__ import annotations

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
