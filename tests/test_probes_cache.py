"""``states_for`` 的池化缓存：同一层同一池化只算 / 拷贝一次。"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from representationfactory.linalg import gram
from representationfactory.probes import (
    _projected_states,
    _sentence_test_set,
    clear_probe_cache,
    fit_ridge,
    states_for,
    train_test_split,
)
from representationfactory.schema import StateSpec

H = [
    [1.0, 2.0],
    [3.0, 4.0],
    [5.0, 6.0],
    [7.0, 8.0],
]


def _capture() -> SimpleNamespace:
    cap = SimpleNamespace(
        data=SimpleNamespace(sequences=[[0, 1], [2, 3]]),
        _states_cache={},
    )
    cap.hidden_at = lambda layer: H
    return cap


def test_token_pooling_is_cached_per_layer_and_pooling() -> None:
    cap = _capture()
    first = states_for(cap, 0, "token")
    second = states_for(cap, 0, "token")
    assert first == H and first is second
    assert first is not H, "缓存仍应是拷贝，避免调用方误改 trace"


def test_sentence_pooling_averages_each_sentence() -> None:
    cap = _capture()
    pooled = states_for(cap, 0, "sentence")
    assert pooled == [[2.0, 3.0], [6.0, 7.0]]
    assert pooled is states_for(cap, 0, "sentence")

    def _hidden(layer: int) -> list[list[float]]:
        return H

    cap.hidden_at = _hidden  # 换掉源函数也不影响已缓存的键
    assert states_for(cap, 0, "sentence") is pooled


def test_unknown_pooling_rejected() -> None:
    with pytest.raises(ValueError, match="未知的池化方式"):
        states_for(_capture(), 0, "mean")


def test_projected_states_cache_reuses_projection() -> None:
    clear_probe_cache()
    cap = SimpleNamespace(
        model=SimpleNamespace(name="m"),
        meta={"attention_samples": 4},
        data=SimpleNamespace(n_tokens=4, n_sentences=1, sequences=[[0, 1, 2, 3]]),
        _states_cache={},
    )
    cap.hidden_at = lambda layer: H
    spec = StateSpec("constructive", "token", "cka", "by_sentence", "pca")
    cfg = {"seed": 1, "observation": {"pca_components": 2, "power_iters": 5}}
    coords_a, proj_a = _projected_states(cap, 0, spec, cfg)
    coords_b, proj_b = _projected_states(cap, 0, spec, cfg)
    assert coords_a is coords_b
    assert proj_a is proj_b


def test_fit_ridge_accepts_precomputed_gram() -> None:
    x = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, -1.0]]
    labels = ["a", "b", "a", "b"]
    classes_a, w_a = fit_ridge(x, labels, 1.0)
    classes_b, w_b = fit_ridge(x, labels, 1.0, gram(x))
    assert classes_a == classes_b
    assert w_a == w_b


def test_train_test_split_reuses_precomputed_test_sentences() -> None:
    cap = SimpleNamespace(
        data=SimpleNamespace(
            sequences=[[0, 1], [2, 3], [4, 5], [6, 7]],
            sentence_of=[0, 0, 1, 1, 2, 2, 3, 3],
        )
    )
    spec = StateSpec("constructive", "token", "cka", "by_sentence", "none")
    cfg = {"seed": 7, "observation": {"test_fraction": 0.25}}
    rows = [0, 1, 2, 3, 4, 5, 6, 7]
    default = train_test_split(cap, spec, cfg, rows)
    explicit = train_test_split(
        cap, spec, cfg, rows, _sentence_test_set(cap, spec, cfg)
    )
    assert default == explicit


def test_capture_key_distinguishes_same_shape_specimens() -> None:
    from representationfactory.capture import _capture_fingerprint
    from representationfactory.probes import _capture_key

    def _model(seed: int):
        return SimpleNamespace(
            name="constructive",
            cfg={"seed": seed, "model": {"d_model": 4}},
            lexicon=SimpleNamespace(digest=lambda: "lex"),
        )

    def _data(forms: list[str]):
        return SimpleNamespace(sequences=[[0, 1]], forms=forms)

    a = _capture_fingerprint(_model(1), _data(["a", "b"]), {"seed": 1, "model": {"d_model": 4}})
    b = _capture_fingerprint(_model(2), _data(["a", "b"]), {"seed": 2, "model": {"d_model": 4}})
    c = _capture_fingerprint(_model(1), _data(["x", "b"]), {"seed": 1, "model": {"d_model": 4}})
    assert len({a, b, c}) == 3

    def _cap(fp: str):
        return SimpleNamespace(
            model=SimpleNamespace(name="constructive"),
            meta={"fingerprint": fp, "attention_samples": 4},
            data=SimpleNamespace(n_tokens=2, n_sentences=1),
        )

    assert _capture_key(_cap(a)) != _capture_key(_cap(b))


def test_fit_ridge_rejects_length_mismatch() -> None:
    with pytest.raises(ValueError, match="不一致"):
        fit_ridge([[1.0, 0.0]], ["a", "b"], 1.0)
