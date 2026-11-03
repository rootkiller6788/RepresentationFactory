"""``--version``：顶层标志，不读配置、不碰产物、rc=0。

它与 ``version`` 子命令不同：后者从产物里读内容寻址版本，
前者只回答「装的是哪个包版本」，因此必须在 ``out/`` 缺失时也能用。
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from representationfactory import __version__

ROOT = Path(__file__).resolve().parent.parent
MAIN = ROOT / "main.py"


def run_cli(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(MAIN), *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def test_version_flag_prints_package_version() -> None:
    r = run_cli("--version")
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == f"representationfactory {__version__}"


def test_version_flag_listed_in_help() -> None:
    r = run_cli("--help")
    assert r.returncode == 0, r.stderr
    assert "--version" in r.stdout
