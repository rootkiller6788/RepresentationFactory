"""降维层不变量：协方差口径与 PCA 的确定性。"""
from __future__ import annotations

import pytest

from representationfactory.project import _covariance, reduce_states


def test_covariance_matches_column_variance() -> None:
    xs = [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]]
    cov = _covariance(xs)
    assert cov[0][0] == pytest.approx(0.5)
    assert cov[1][1] == pytest.approx(0.5)
    assert cov[0][1] == pytest.approx(0.0)
    assert cov[0][1] == cov[1][0]


def test_reduce_states_pca_is_deterministic(cfg) -> None:
    states = [
        [1.0, 0.0, 2.0],
        [0.0, 1.0, 1.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, -1.0],
    ]
    a = reduce_states(states, "pca", cfg, seed_parts=("test", 1))
    b = reduce_states(states, "pca", cfg, seed_parts=("test", 1))
    assert a.coords == b.coords
    assert a.eigenvalues == b.eigenvalues
    assert a.explained_variance == b.explained_variance


def test_reduce_states_rejects_unknown_method(cfg) -> None:
    with pytest.raises(ValueError, match="未知的降维方法"):
        reduce_states([[1.0, 2.0]], "umap", cfg)
