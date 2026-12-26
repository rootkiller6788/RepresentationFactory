"""血缘 DAG 的查询与导出不变量。"""
from __future__ import annotations

from representationfactory.lineage import LineageDAG, LineageNode


def _dag() -> LineageDAG:
    dag = LineageDAG()
    dag.add_node(LineageNode(node_id="root", kind="corpus", label="root"))
    dag.add_node(LineageNode(node_id="a", kind="model", label="a", inputs=["root"]))
    dag.add_node(LineageNode(node_id="b", kind="model", label="b", inputs=["root"]))
    dag.add_node(LineageNode(node_id="m", kind="graph", label="m", inputs=["a", "b"]))
    return dag


def test_merge_points_are_multi_input_nodes_sorted() -> None:
    assert _dag().merge_points() == ["m"]


def test_summary_counts() -> None:
    s = _dag().summary()
    assert s["nodes"] == 4
    assert s["edges"] == 4
    assert s["merge_points"] == 1
    assert s["by_kind"] == {"corpus": 1, "model": 2, "graph": 1}


def test_topological_and_roundtrip() -> None:
    dag = _dag()
    order = dag.topological()
    assert order.index("root") < order.index("a") < order.index("m")
    again = LineageDAG.from_dict(dag.to_dict())
    assert again.to_dict() == dag.to_dict()
    assert again.parents("m") == ["a", "b"]
    assert again.ancestors("m") == ["a", "b", "root"]
