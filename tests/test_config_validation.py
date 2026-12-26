"""配置校验的**拒绝路径**。

项目纪律是「任何一条不过就抛 —— 不静默降级」，所以这里逐条钉住
那些「本来会被静默忽略、然后让结论变假」的配置错误。
"""
from __future__ import annotations

import copy

import pytest

from representationfactory.config import validate


@pytest.fixture
def c(cfg):
    return copy.deepcopy(cfg)


def test_default_config_is_valid(c) -> None:
    validate(c)  # 不抛即通过


def test_missing_root_rejected(c) -> None:
    c.pop("_root")
    with pytest.raises(ValueError, match="_root"):
        validate(c)


def test_seed_zero_accepted(c) -> None:
    """0 是合法种子；判「缺失」必须用 is None 而不是真值。"""
    c["seed"] = 0
    validate(c)


def test_seed_none_rejected(c) -> None:
    c["seed"] = None
    with pytest.raises(ValueError, match="seed"):
        validate(c)


def test_missing_corpus_field_rejected(c) -> None:
    c["corpus"].pop("name")
    with pytest.raises(ValueError, match="name"):
        validate(c)


def test_missing_lexicon_file_rejected(c) -> None:
    c["corpus"]["lexicon"] = "data/lexicon/does-not-exist.jsonl"
    with pytest.raises(FileNotFoundError, match="lexicon"):
        validate(c)


def test_subspace_sum_must_equal_d_model(c) -> None:
    c["model"]["subspaces"]["lexical"] += 1
    with pytest.raises(ValueError, match="subspaces"):
        validate(c)


def test_missing_subspace_rejected(c) -> None:
    marker_width = c["model"]["subspaces"].pop("marker")
    c["model"]["subspaces"]["lexical"] += marker_width  # 保持总和相等，单独触发缺段
    with pytest.raises(ValueError, match="marker"):
        validate(c)


def test_code_dim_larger_than_lexical_rejected(c) -> None:
    c["model"]["code_dim"] = c["model"]["subspaces"]["lexical"] + 1
    with pytest.raises(ValueError, match="code_dim"):
        validate(c)


def test_sparsity_larger_than_code_dim_rejected(c) -> None:
    c["model"]["code_sparsity"] = c["model"]["code_dim"] + 1
    with pytest.raises(ValueError, match="code_sparsity"):
        validate(c)


def test_d_model_must_be_divisible_by_heads(c) -> None:
    c["model"]["n_heads"] = 7
    with pytest.raises(ValueError, match="n_heads"):
        validate(c)


@pytest.mark.parametrize("key", ["alibi_slopes", "sink_gains"])
def test_layer_list_length_must_match_n_layers(c, key) -> None:
    c["model"][key] = [0.0]
    with pytest.raises(ValueError, match=key):
        validate(c)


def test_empty_models_rejected(c) -> None:
    c["model"]["models"] = []
    with pytest.raises(ValueError, match="models"):
        validate(c)


def test_unknown_model_rejected(c) -> None:
    c["model"]["models"] = ["constructive", "mystery"]
    with pytest.raises(ValueError, match="mystery"):
        validate(c)


@pytest.mark.parametrize(
    "key, value, match",
    [
        ("similarities", [], "不能为空"),
        ("similarities", ["cosine", "cosine2"], "合法取值"),
        ("poolings", [], "不能为空"),
        ("splits", ["by_sentence", "nope"], "合法取值"),
        ("projects", [], "不能为空"),
    ],
)
def test_observation_axis_values(c, key, value, match) -> None:
    c["observation"][key] = value
    with pytest.raises(ValueError, match=match):
        validate(c)


def test_empty_layers_rejected(c) -> None:
    c["observation"]["layers"] = []
    with pytest.raises(ValueError, match="layers"):
        validate(c)


def test_layers_must_start_at_zero(c) -> None:
    c["observation"]["layers"] = [1, 2, 3]
    with pytest.raises(ValueError, match="0"):
        validate(c)


def test_layers_must_be_strictly_increasing(c) -> None:
    c["observation"]["layers"] = [0, 2, 2, 3]
    with pytest.raises(ValueError, match="递增"):
        validate(c)


def test_layers_must_not_exceed_n_layers(c) -> None:
    n = int(c["model"]["n_layers"])
    c["observation"]["layers"] = [0, n + 1]
    with pytest.raises(ValueError, match="n_layers"):
        validate(c)


def test_test_fraction_out_of_range_rejected(c) -> None:
    c["observation"]["test_fraction"] = 0.0
    with pytest.raises(ValueError, match="test_fraction"):
        validate(c)


def test_pca_components_at_least_one(c) -> None:
    c["observation"]["pca_components"] = 0
    with pytest.raises(ValueError, match="pca_components"):
        validate(c)


def test_empty_role_subsets_rejected(c) -> None:
    c["observation"]["role_subsets"] = []
    with pytest.raises(ValueError, match="role_subsets"):
        validate(c)


def test_unknown_role_subset_rejected(c) -> None:
    c["observation"]["role_subsets"] = ["all", "sometimes"]
    with pytest.raises(ValueError, match="sometimes"):
        validate(c)


def test_ridge_lambda_must_be_positive(c) -> None:
    c["probe"]["ridge_lambda"] = 0
    with pytest.raises(ValueError, match="ridge_lambda"):
        validate(c)


def test_min_class_count_must_be_positive(c) -> None:
    c["probe"]["min_class_count"] = 0
    with pytest.raises(ValueError, match="min_class_count"):
        validate(c)


def test_ablation_reference_must_be_in_grid(c) -> None:
    c["ablation"]["reference"] = "no-such-spec"
    with pytest.raises(ValueError, match="ablation.reference"):
        validate(c)


def test_similarity_axis_matches_similarity_registry(cfg) -> None:
    """配置校验的合法相似度集合必须与 similarity.SIMILARITY_METRICS 同源。"""
    from representationfactory.similarity import SIMILARITY_METRICS

    assert tuple(cfg["observation"]["similarities"]) == SIMILARITY_METRICS
