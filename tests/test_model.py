"""模型层的小工具契约。"""
from __future__ import annotations

from representationfactory.model import _SPARSE_DOT_LIMIT, _sparse_terms


def test_sparse_terms_compresses_sparse_vectors() -> None:
    assert _sparse_terms([0.0, 2.0, 0.0, -1.0]) == [(1, 2.0), (3, -1.0)]
    assert _sparse_terms([0.0, 0.0]) == []


def test_sparse_terms_returns_none_for_dense_vectors() -> None:
    dense = [1.0] * (_SPARSE_DOT_LIMIT + 1)
    assert _sparse_terms(dense) is None
    edge = [1.0] * _SPARSE_DOT_LIMIT
    assert _sparse_terms(edge) is not None
