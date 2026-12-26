"""配置层的三个小工具：``deep_merge`` / ``load_jsonl`` / ``resolve_path``。

它们被流水线各处复用，边界行为（空文件、缺失文件、绝对路径）值得单独钉。
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from representationfactory.config import (
    DEFAULTS,
    deep_merge,
    load_config,
    load_jsonl,
    resolve_path,
)


def test_load_jsonl_missing_file_returns_empty(tmp_path: Path) -> None:
    assert load_jsonl(tmp_path / "nope.jsonl") == []


def test_load_jsonl_ignores_blank_lines(tmp_path: Path) -> None:
    p = tmp_path / "rows.jsonl"
    p.write_text('\n{"a": 1}\n\n   \n{"b": 2}\n', encoding="utf-8")
    assert load_jsonl(p) == [{"a": 1}, {"b": 2}]


def test_load_jsonl_raises_on_malformed_line(tmp_path: Path) -> None:
    p = tmp_path / "bad.jsonl"
    p.write_text('{"a": 1}\nnot json\n', encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        load_jsonl(p)


def test_deep_merge_overrides_nested_keys_only() -> None:
    base = {"a": {"b": 1, "c": 2}, "d": 3}
    merged = deep_merge(base, {"a": {"b": 9}})
    assert merged == {"a": {"b": 9, "c": 2}, "d": 3}


def test_deep_merge_does_not_mutate_base_for_overridden_branch() -> None:
    base = {"a": {"b": 1}, "keep": {"x": 0}}
    merged = deep_merge(base, {"a": {"b": 2}})
    merged["a"]["b"] = 99
    assert base["a"]["b"] == 1, "override 的分支必须是新字典"
    assert base["keep"] == {"x": 0}


def test_deep_merge_with_none_is_equal_to_base() -> None:
    base = {"a": {"b": 1}}
    assert deep_merge(base, None) == base


def test_deep_merge_replaces_list_wholesale() -> None:
    base = {"layers": [0, 1, 2]}
    assert deep_merge(base, {"layers": [0, 4]}) == {"layers": [0, 4]}


def test_deep_merge_copies_untouched_branches() -> None:
    base = {"keep": {"x": 0}, "layers": [0, 1]}
    override = {"layers": [2]}
    merged = deep_merge(base, override)
    merged["keep"]["x"] = 9
    merged["layers"].append(3)
    assert base == {"keep": {"x": 0}, "layers": [0, 1]}
    assert override["layers"] == [2]


def test_load_config_does_not_alias_defaults() -> None:
    root = Path(__file__).resolve().parent.parent
    before = copy.deepcopy(DEFAULTS)
    cfg = load_config(root / "configs" / "default.json")
    cfg["model"]["subspaces"]["lexical"] += 1
    cfg["observation"]["layers"].append(99)
    assert DEFAULTS == before


def test_resolve_path_joins_relative() -> None:
    root = Path("/tmp/project")
    assert resolve_path(root, "data/x.jsonl") == root / "data/x.jsonl"


def test_resolve_path_keeps_absolute(tmp_path: Path) -> None:
    absolute = (tmp_path / "x.jsonl").resolve()
    assert absolute.is_absolute()
    assert resolve_path(tmp_path / "elsewhere", absolute) == absolute
