"""报告渲染的小契约。"""
from __future__ import annotations

from representationfactory.report import _section_products


def test_products_section_lists_report_md(result) -> None:
    text = _section_products(result)
    assert "`report.md`" in text
    assert "`curves.json`" in text
