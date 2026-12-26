"""手写线性代数的最小不变量。

这些函数是探针 / CKA / PCA 的地基；不变量写在这里，是因为它们比
「某条曲线的数值」稳定得多 —— 曲线会随标本参数调整而变，恒等式不会。
"""
from __future__ import annotations

import math

import pytest

from representationfactory import linalg
from representationfactory.rng import make_rng


def _assert_matrix_close(a, b, tol=1e-9) -> None:
    assert len(a) == len(b)
    for ra, rb in zip(a, b):
        assert len(ra) == len(rb)
        for x, y in zip(ra, rb):
            assert x == pytest.approx(y, abs=tol)


def test_shapes_and_identity() -> None:
    assert linalg.zeros(2, 3) == [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    assert linalg.zeros(2) == [[0.0, 0.0], [0.0, 0.0]]
    a = [[1.0, 2.0], [3.0, 4.0]]
    _assert_matrix_close(linalg.matmul(a, linalg.eye(2)), a)
    _assert_matrix_close(linalg.matmul(linalg.eye(2), a), a)


def test_transpose_is_an_involution() -> None:
    a = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    assert linalg.transpose(linalg.transpose(a)) == a
    assert linalg.transpose(a) == [[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]]


def test_vector_ops() -> None:
    u, v = [1.0, 2.0], [3.0, 4.0]
    assert linalg.dot(u, v) == pytest.approx(11.0)
    assert linalg.norm([3.0, 4.0]) == pytest.approx(5.0)
    assert linalg.scale(u, 2.0) == [2.0, 4.0]
    assert linalg.axpy(2.0, u, v) == [5.0, 8.0]


def test_matvec_matches_dot_products() -> None:
    a = [[1.0, 2.0], [3.0, 4.0]]
    v = [5.0, 6.0]
    assert linalg.matvec(a, v) == [17.0, 39.0]


def test_matmul_is_associative() -> None:
    a = [[1.0, 2.0], [0.0, 1.0]]
    b = [[2.0, 0.0], [1.0, 3.0]]
    c = [[1.0, 1.0], [2.0, 0.0]]
    left = linalg.matmul(linalg.matmul(a, b), c)
    right = linalg.matmul(a, linalg.matmul(b, c))
    _assert_matrix_close(left, right)


def test_gram_symmetric_and_frobenius() -> None:
    x = [[1.0, 2.0], [3.0, 4.0]]
    g = linalg.gram(x)
    assert g == [[10.0, 14.0], [14.0, 20.0]]
    assert g[0][1] == g[1][0]
    assert linalg.frobenius2(linalg.eye(3)) == pytest.approx(3.0)


def test_gram_columns_matches_gram() -> None:
    x = [[1.0, 2.0, -1.0], [3.0, 4.0, 2.0], [0.5, -2.0, 1.5]]
    cols = linalg.transpose(x)
    assert linalg.gram_columns(cols) == linalg.gram(x)


def test_solve_multi_inverts() -> None:
    a = [[2.0, 1.0], [1.0, 3.0]]
    x = linalg.solve_multi(a, linalg.eye(2))
    _assert_matrix_close(linalg.matmul(a, x), linalg.eye(2))


def test_solve_returns_vector() -> None:
    a = [[2.0, 1.0], [1.0, 3.0]]
    v = [1.0, 2.0]
    x = linalg.solve(a, v)
    assert linalg.matvec(a, x) == pytest.approx([1.0, 2.0])


def test_singular_matrix_raises() -> None:
    with pytest.raises(ValueError, match="奇异"):
        linalg.solve([[1.0, 2.0], [2.0, 4.0]], [1.0, 1.0])


def test_invert_and_add_ridge() -> None:
    a = [[2.0, 0.0], [0.0, 4.0]]
    _assert_matrix_close(linalg.matmul(a, linalg.invert(a)), linalg.eye(2))

    ridge = linalg.add_ridge(a, 0.5)
    assert ridge == [[2.5, 0.0], [0.0, 4.5]]
    assert a == [[2.0, 0.0], [0.0, 4.0]], "add_ridge 不应修改入参"


def test_center_and_standardize_columns() -> None:
    x = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
    xc, means = linalg.center_columns(x)
    assert means == [3.0, 4.0]
    for i in range(2):
        assert sum(row[i] for row in xc) / len(xc) == pytest.approx(0.0)

    xs, means2, stds = linalg.standardize_columns(x)
    assert means2 == means
    for i in range(2):
        col = [row[i] for row in xs]
        assert sum(col) / len(col) == pytest.approx(0.0)
        assert math.sqrt(sum(v * v for v in col) / len(col)) == pytest.approx(1.0)
        assert stds[i] > 0.0


def test_standardize_constant_column_stays_finite() -> None:
    xs, _, stds = linalg.standardize_columns([[1.0], [1.0]])
    assert stds == [1.0]
    assert all(row[0] == 0.0 for row in xs)


def test_canonical_sign_uses_largest_component() -> None:
    assert linalg.canonical_sign([-5.0, 1.0]) == [5.0, -1.0]
    assert linalg.canonical_sign([5.0, -1.0]) == [5.0, -1.0]
    assert linalg.canonical_sign([]) == []


def test_power_iteration_on_diagonal() -> None:
    cov = [[3.0, 0.0], [0.0, 1.0]]
    vecs, vals = linalg.power_iteration(cov, 2)
    assert len(vecs) == 2
    assert vals[0] == pytest.approx(3.0)
    assert vals[1] == pytest.approx(1.0)
    assert vecs[0] == pytest.approx([1.0, 0.0], abs=1e-9)
    assert vecs[1] == pytest.approx([0.0, 1.0], abs=1e-9)


def test_power_iteration_respects_component_limit() -> None:
    vecs, vals = linalg.power_iteration([[2.0, 0.0], [0.0, 1.0]], 0)
    assert vecs == [] and vals == []
    vecs, vals = linalg.power_iteration([[2.0, 0.0], [0.0, 1.0]], 5)
    assert len(vecs) == 2 and len(vals) == 2


def test_project_shape_and_values() -> None:
    x = [[1.0, 2.0], [3.0, 4.0]]
    assert linalg.project(x, [[1.0, 0.0]]) == [[1.0], [3.0]]
    assert linalg.project(x, []) == [[], []]


def test_random_projection_is_orthonormal() -> None:
    basis = linalg.random_projection(4, 3, make_rng("test"))
    assert len(basis) == 3
    for b in basis:
        assert linalg.norm(b) == pytest.approx(1.0, abs=1e-9)
    for i in range(len(basis)):
        for j in range(i + 1, len(basis)):
            assert linalg.dot(basis[i], basis[j]) == pytest.approx(0.0, abs=1e-9)
