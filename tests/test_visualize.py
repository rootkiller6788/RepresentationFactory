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
