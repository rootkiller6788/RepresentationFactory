"""语料是真值的来源，它必须**确定性、可序列化、自洽**。

这里只钉结构不变量（条数、下标、角色/主题合法、往返一致），
不断言具体词形 —— 词表可以调整，不变量不能。
"""
from __future__ import annotations

from representationfactory.corpus import (
    Corpus,
    build_sentences,
    corpus_from_rows,
    corpus_to_rows,
    load_corpus,
    load_lexicon,
)


def test_corpus_shape_matches_config(cfg) -> None:
    corpus = load_corpus(cfg)
    stats = corpus.stats("test")
    assert stats.n_sentences == cfg["corpus"]["n_sentences"] == 280
    assert stats.n_tokens == 280 * 8 == 2240
    assert stats.mean_sentence_len == 8.0
    assert stats.n_topics == 4
    assert set(stats.topic_sizes) == set(corpus.lexicon.topics)


def test_token_indices_are_contiguous_and_aligned(cfg) -> None:
    corpus = load_corpus(cfg)
    for sentence in corpus.sentences:
        assert [t.index for t in sentence.tokens] == list(range(sentence.n_tokens))
        for token in sentence.tokens:
            assert token.sentence_id == sentence.sentence_id
            assert token.topic == sentence.topic
            assert token.role in corpus.lexicon.roles
            assert token.position_id == f"{sentence.sentence_id}#{token.index}"


def test_lexicon_is_structurally_complete(cfg) -> None:
    lexicon = load_lexicon(cfg)
    assert lexicon.topics and lexicon.roles
    assert len(lexicon.markers) == len(lexicon.topics), "每个主题恰有一个标记词"
    assert set(lexicon.markers.values()) == set(lexicon.topics)
    # form_ids 是排序后的词表序，且与 forms 属性互逆。
    ids = [lexicon.form_ids[f] for f in lexicon.forms]
    assert ids == list(range(lexicon.n_forms))
    assert len(lexicon.forms) == len(set(lexicon.forms)) == lexicon.n_forms


def test_marker_positions_are_flagged(cfg) -> None:
    corpus = load_corpus(cfg)
    for sentence in corpus.sentences:
        flagged = [t.is_marker for t in sentence.tokens]
        if sentence.marker_index >= 0:
            assert flagged.count(True) == 1
            assert flagged[sentence.marker_index] is True
        else:
            assert not any(flagged)


def test_corpus_generation_is_deterministic(cfg) -> None:
    a = load_corpus(cfg)
    b = load_corpus(cfg)
    assert [s.to_dict() for s in a.sentences] == [s.to_dict() for s in b.sentences]
    assert a.lexicon.digest() == b.lexicon.digest()


def test_build_sentences_matches_materialized_corpus(cfg) -> None:
    """预计算候选词池是纯优化：重新生成的句子必须与落盘语料逐句一致。"""
    corpus = load_corpus(cfg)
    rebuilt = build_sentences(corpus.lexicon, cfg)
    assert [s.to_dict() for s in rebuilt] == [s.to_dict() for s in corpus.sentences]


def test_corpus_rows_roundtrip(cfg) -> None:
    corpus = load_corpus(cfg)
    rows = corpus_to_rows(corpus)
    assert rows[0]["kind"] == "meta"
    assert rows[0]["lexicon_digest"] == corpus.lexicon.digest()
    back = corpus_from_rows(rows, corpus.lexicon)
    assert isinstance(back, Corpus)
    assert [s.to_dict() for s in back.sentences] == [s.to_dict() for s in corpus.sentences]
    assert back.rebuilt is False
