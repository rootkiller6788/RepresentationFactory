"""版本号三处口径必须一致：包、CODE_VERSION、pyproject。

任何一处漂移都会让产物 digest 与「这是哪个版本跑出来的」脱节。
"""
from __future__ import annotations

import re
from pathlib import Path

import representationfactory as pkg
from representationfactory import CODE_VERSION

ROOT = Path(__file__).resolve().parent.parent


def test_version_is_semver() -> None:
    assert re.fullmatch(r"\d+\.\d+\.\d+", pkg.__version__), pkg.__version__


def test_code_version_matches_package_version() -> None:
    assert CODE_VERSION == f"representationfactory/{pkg.__version__}"


def test_pyproject_version_matches_package_version() -> None:
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    m = re.search(r'^version\s*=\s*"([^"]+)"', text, re.MULTILINE)
    assert m is not None, "pyproject.toml 里找不到 version"
    assert m.group(1) == pkg.__version__


def test_package_exports() -> None:
    assert set(pkg.__all__) == {"CODE_VERSION", "__version__"}
