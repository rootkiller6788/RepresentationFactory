"""三种相似度度量的**区别**是本模块存在的理由，所以这里钉两种东西：

1. 每种度量的自洽性（自己和自己比 = 1，对称）；
2. 它们确实不相等 —— 如果哪天三者给出同样的数，报告里的对照就失效了。
"""
from __future__ import annotations

import pytest

from representationfactory.similarity import (
    DISPATCHABLE_METRICS,
    SIMILARITY_METRICS,
    centered_cosine,
    cosine,
    layer_similarity_matrix,
    linear_cka,
    mean_cosine,
    rsa,
    similarity_of,
)

#: 一个带公共均值方向的 4×2 数据块 —— 正是「不做中心化就全是 0.99」的场景。
X = [[1.0, 2.0], [0.0, 1.0], [2.0, -1.0], [1.0, 1.0]]
#: 把 X 每行旋转 90°：正交变换，CKA 应当不变。
Y = [[-2.0, 1.0], [-1.0, 0.0], [1.0, 2.0], [-1.0, 1.0]]


def test_metric_registry() -> None:
    assert SIMILARITY_METRICS == ("cosine", "centered_cosine", "cka")
    assert set(DISPATCHABLE_METRICS) == set(SIMILARITY_METRICS) | {"rsa"}
    assert "rsa" not in SIMILARITY_METRICS, "rsa 是 O(n²)，不应进 48 格观测网格"


def test_cosine_basics() -> None:
    assert cosine([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
    assert cosine([1.0, 0.0], [-1.0, 0.0]) == pytest.approx(-1.0)
    assert cosine([0.0, 0.0], [1.0, 0.0]) == 0.0


def test_mean_cosine_of_self_is_one() -> None:
    assert mean_cosine(X, X) == pytest.approx(1.0)


def test_mean_cosine_rejects_row_mismatch() -> None:
    with pytest.raises(ValueError, match="行数"):
        mean_cosine(X, X[:2])


def test_centered_cosine_of_self_is_one() -> None:
    assert centered_cosine(X, X) == pytest.approx(1.0)


def test_cka_of_self_is_one() -> None:
    assert linear_cka(X, X) == pytest.approx(1.0)


def test_cka_is_symmetric() -> None:
    assert linear_cka(X, Y) == pytest.approx(linear_cka(Y, X))


def test_cka_is_invariant_to_orthogonal_transform() -> None:
    """Y 是 X 的旋转：CKA 应当 ≈ 1，而 cosine 不一定。"""
    assert linear_cka(X, Y) == pytest.approx(1.0, abs=1e-9)


def test_cka_is_not_equal_to_raw_cosine_on_this_data() -> None:
    """公共均值方向会抬高 raw cosine；这正是必须 center 的原因。"""
    assert mean_cosine(X, Y) != pytest.approx(linear_cka(X, Y), abs=1e-3)


def test_cka_rejects_row_mismatch() -> None:
    with pytest.raises(ValueError, match="行数"):
        linear_cka(X, X[:2])


def test_cka_empty_input_is_zero() -> None:
    assert linear_cka([], []) == 0.0


def test_cka_constant_input_is_zero() -> None:
    """全部行相同 ⇒ 中心化后全零 ⇒ 分母为 0，必须返回 0 而不是除零。"""
    const = [[1.0, 2.0], [1.0, 2.0], [1.0, 2.0], [1.0, 2.0]]
    assert linear_cka(const, X) == 0.0


def test_rsa_of_self_is_one() -> None:
    assert rsa(X, X) == pytest.approx(1.0)


def test_rsa_of_constant_distances_is_zero() -> None:
    """距离矩阵没有方差时 Pearson 无定义，约定返回 0。"""
    flat = [[0.0], [0.0], [0.0]]
    assert rsa(flat, flat) == 0.0


def test_dispatch_matches_named_functions() -> None:
    for metric in SIMILARITY_METRICS:
        assert similarity_of(X, Y, metric) == pytest.approx(
            {"cosine": mean_cosine, "centered_cosine": centered_cosine,
             "cka": linear_cka}[metric](X, Y)
        )
    assert similarity_of(X, Y, "rsa") == pytest.approx(rsa(X, Y))


def test_dispatch_rejects_unknown_metric() -> None:
    with pytest.raises(ValueError, match="rsa"):
        similarity_of(X, Y, "cosine2")


def test_layer_matrix_diagonal_and_symmetry() -> None:
    states = {0: X, 1: Y, 2: [[2.0, 1.0], [1.0, 3.0], [0.0, -1.0], [4.0, 0.0]]}
    layers = [0, 1, 2]
    m = layer_similarity_matrix(states, layers, "cka")
    assert len(m) == 3 and all(len(row) == 3 for row in m)
    for i in range(3):
        assert m[i][i] == pytest.approx(1.0)
        for j in range(3):
            assert m[i][j] == pytest.approx(m[j][i])


@pytest.mark.parametrize("metric", SIMILARITY_METRICS)
def test_layer_matrix_precomputation_matches_pairwise(metric: str) -> None:
    """预计算中心化 / Gram 是纯优化：结果必须与逐对调用逐位相同。"""
    states = {0: X, 1: Y, 2: [[2.0, 1.0], [1.0, 3.0], [0.0, -1.0], [4.0, 0.0]]}
    layers = [0, 1, 2]
    m = layer_similarity_matrix(states, layers, metric)
    for i, li in enumerate(layers):
        for j, lj in enumerate(layers):
            assert m[i][j] == similarity_of(states[li], states[lj], metric)
