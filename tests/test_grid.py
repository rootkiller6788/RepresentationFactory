"""观测网格的基数与顺序。

48 = 2 模型 × 2 池化 × 3 相似度 × 2 划分 × 2 降维。
报告列序、消融分组序、DAG 节点序都直接来自 ``expand_specs`` 的顺序，
所以这里同时钉「有几个」和「按什么顺序」。
"""
from __future__ import annotations

from representationfactory.config import expand_specs
from representationfactory.schema import OBSERVATION_AXES

_AXIS_KEY = {
    "pooling": "poolings",
    "similarity": "similarities",
    "split": "splits",
    "project": "projects",
}


def _values(cfg, axis: str) -> list[str]:
    if axis == "model":
        return list(cfg["model"]["models"])
    return list(cfg["observation"][_AXIS_KEY[axis]])


def test_grid_size_is_product_of_axes(cfg) -> None:
    specs = expand_specs(cfg)
    expected = 1
    for axis in OBSERVATION_AXES:
        expected *= len(_values(cfg, axis))
    assert expected == 48
    assert len(specs) == expected


def test_spec_ids_are_unique(cfg) -> None:
    specs = expand_specs(cfg)
    assert len({s.spec_id for s in specs}) == len(specs)


def test_first_spec_follows_axis_order(cfg) -> None:
    spec = expand_specs(cfg)[0]
    assert spec.model == _values(cfg, "model")[0]
    assert spec.pooling == _values(cfg, "pooling")[0]
    assert spec.similarity == _values(cfg, "similarity")[0]
    assert spec.split == _values(cfg, "split")[0]
    assert spec.project == _values(cfg, "project")[0]


def test_grid_is_grouped_by_leading_axes(cfg) -> None:
    """``itertools.product`` 的顺序：先变末轴，再逐级向前。"""
    specs = expand_specs(cfg)
    models = _values(cfg, "model")
    per_model = len(specs) // len(models)
    for i, model in enumerate(models):
        chunk = specs[i * per_model : (i + 1) * per_model]
        assert {s.model for s in chunk} == {model}

    poolings = _values(cfg, "pooling")
    per_pooling = per_model // len(poolings)
    first_model_chunk = specs[:per_model]
    for i, pooling in enumerate(poolings):
        chunk = first_model_chunk[i * per_pooling : (i + 1) * per_pooling]
        assert {s.pooling for s in chunk} == {pooling}


def test_every_axis_value_appears(cfg) -> None:
    specs = expand_specs(cfg)
    for axis in OBSERVATION_AXES:
        got = {s.axis(axis) for s in specs}
        assert got == set(_values(cfg, axis)), axis
