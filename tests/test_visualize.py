"""可视化的小不变量：主题配色与注意力热图标签。"""
from __future__ import annotations

from representationfactory import visualize


def test_topic_palette_is_deterministic() -> None:
    assert visualize._topic_palette(["beta", "alpha"]) == {
        "alpha": visualize._TOPIC_COLORS[0],
        "beta": visualize._TOPIC_COLORS[1],
    }
    assert visualize._topic_palette(["beta"]) == {
        "beta": visualize._TOPIC_COLORS[0],
    }


def test_scatter_colors_do_not_leak_between_renders() -> None:
    """第一次渲染缓存过的主题，在只有单个主题的第二次渲染里不能串色。"""
    two = {"layer": 1, "n_points": 2, "points": [
        {"x": 0.0, "y": 0.0, "topic": "alpha"},
        {"x": 1.0, "y": 1.0, "topic": "beta"},
    ]}
    single = {"layer": 1, "n_points": 1, "points": [
        {"x": 0.0, "y": 0.0, "topic": "beta"},
    ]}
    svg_two = visualize._svg_scatter(two)
    assert visualize._TOPIC_COLORS[0] in svg_two
    assert visualize._TOPIC_COLORS[1] in svg_two
    svg_single = visualize._svg_scatter(single)
    assert f'fill="{visualize._TOPIC_COLORS[0]}"' in svg_single
    assert visualize._TOPIC_COLORS[1] not in svg_single


def test_attention_heatmap_uses_one_based_block_layers() -> None:
    attn = {
        "samples": [
            {
                "sentence_id": "s0",
                "topic": "t",
                "text": "a",
                "n": 1,
                "marker_index": 0,
                "attention": [[[[1.0]]]],  # 第 1 个 block 的 (head0) 1×1 矩阵
            }
        ]
    }
    html = visualize._html_attention(attn)
    assert "层 L1 / 头 0" in html
    assert "层 L0" not in html


def test_html_attention_escapes_dynamic_text() -> None:
    attn = {
        "samples": [
            {
                "sentence_id": "s<1>",
                "topic": "a&b",
                "text": "<script>alert(1)</script>",
                "n": 1,
                "marker_index": 0,
                "attention": [[[[1.0]]]],
            }
        ]
    }
    html = visualize._html_attention(attn)
    assert "<script>" not in html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html
    assert "a&amp;b" in html
    assert "s&lt;1&gt;" in html
