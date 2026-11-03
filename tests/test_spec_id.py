"""``spec_id`` 是 DAG 节点 id 与矩阵行名的唯一键，必须**严格可逆**：

- 48 个观测配置全部能 ``from_spec_id(to_spec_id(x))`` 回到原值；
- 认不出来的输入一律抛错，不静默留下一个看似合法的 ``StateSpec``。
"""
from __future__ import annotations

import pytest

from representationfactory.config import expand_specs
from representationfactory.schema import PROPERTIES, StateSpec


def test_every_grid_spec_roundtrips(cfg) -> None:
    specs = expand_specs(cfg)
    assert len(specs) == 48
    for spec in specs:
        assert StateSpec.from_spec_id(spec.spec_id) == spec


def test_reference_spec_id_decodes_to_expected_axes() -> None:
    spec = StateSpec.from_spec_id("constructive-tok-cos-bs-raw")
    assert spec.model == "constructive"
    assert spec.pooling == "token"
    assert spec.similarity == "cosine"
    assert spec.split == "by_sentence"
    assert spec.project == "none"


def test_spec_id_abbreviations_are_short() -> None:
    spec = StateSpec(
        model="random",
        pooling="sentence",
        similarity="centered_cosine",
        split="by_token",
        project="pca",
    )
    assert spec.spec_id == "random-sent-ccos-bt-pca"


def test_wrong_segment_count_rejected() -> None:
    with pytest.raises(ValueError, match="段"):
        StateSpec.from_spec_id("constructive-tok-cos")


def test_unknown_model_rejected() -> None:
    with pytest.raises(ValueError, match="模型"):
        StateSpec.from_spec_id("mystery-tok-cos-bs-raw")


def test_unknown_abbreviation_rejected() -> None:
    with pytest.raises(ValueError, match="similarity"):
        StateSpec.from_spec_id("constructive-tok-cosine-bs-raw")


def test_control_flag_comes_from_split() -> None:
    assert StateSpec.from_spec_id("constructive-tok-cos-bt-raw").is_control
    assert not StateSpec.from_spec_id("constructive-tok-cos-bs-raw").is_control


def test_applicable_properties_depend_on_pooling() -> None:
    token = StateSpec.from_spec_id("constructive-tok-cos-bs-raw")
    sentence = StateSpec.from_spec_id("constructive-sent-cos-bs-raw")
    assert token.applicable_properties == PROPERTIES
    assert sentence.applicable_properties == ("topic",)


def test_digest_is_stable_and_sensitive() -> None:
    a = StateSpec.from_spec_id("constructive-tok-cos-bs-raw")
    b = StateSpec.from_spec_id("constructive-tok-cos-bs-pca")
    assert a.digest == StateSpec.from_spec_id(a.spec_id).digest
    assert a.digest != b.digest
