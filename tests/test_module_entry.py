"""模块入口：``python -m representationfactory`` 必须与 ``main.py`` 行为一致。

⚠️ 自包含：用子进程跑，不依赖 conftest 夹具。
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"


def run_module(*args: str) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    # 子进程不继承 pytest 的 pythonpath 选项，显式把 src/ 放进 PYTHONPATH。
    old = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(SRC) + (os.pathsep + old if old else "")
    env["PYTHONIOENCODING"] = "utf-8"
    return subprocess.run(
        [sys.executable, "-m", "representationfactory", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )


def test_module_help_exits_zero() -> None:
    r = run_module("--help")
    assert r.returncode == 0, r.stderr
    assert "run" in r.stdout


def test_module_without_command_exits_one() -> None:
    """没有子命令时打印帮助并返回 1 —— 与 ``main.py`` 的契约相同。"""
    r = run_module()
    assert r.returncode == 1
    assert "usage" in r.stdout.lower()
