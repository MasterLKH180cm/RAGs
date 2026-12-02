"""Bounded source-window work with exact compatibility of retained evidence."""
from copy import copy
from dataclasses import asdict
from itertools import islice
from types import MethodType

import pytest

from rags.chunking import ChunkConfig, chunk_document
import rags.tokenization as tokenization


pytestmark = pytest.mark.unit


@pytest.fixture(scope="module", params=["unicode", "utf8_bytes", "tiktoken"])
def tokenizer(request):
    config = {"backend": request.param}
    if request.param == "tiktoken":
        config["encoding"] = "cl100k_base"
    return tokenization.resolve_tokenizer(config)


def previous_windows(tokenizer):
    # The generic fallback was the actual pre-optimization path for these three
    # backends. Retain it for custom counters whose source bound is unknown.
    previous = copy(tokenizer)
    previous._truncate_from = MethodType(tokenization._SpanTokenizer._truncate_from, previous)
    return previous


def test_span_validation_work_is_bounded_after_first_source_pass(tokenizer, monkeypatch):
    source = "a界🙂" * 20000
    budget = 16
    observed = []
    original = tokenization._text

    def measure(value):
        observed.append(len(value))
        return original(value)

    monkeypatch.setattr(tokenization, "_text", measure)
    spans = list(islice(tokenizer.iter_spans(source, budget, 3), 40))
    assert len(spans) == 40
    assert observed[0] == len(source)
    # ASCII/UTF-8 need at most budget source characters. An exact BPE bound
    # comes from the actual vocabulary's longest token, never an average.
    bound = budget * getattr(tokenizer, "_max_bytes", 1)
    assert max(observed[1:]) <= bound
    assert sum(observed[1:]) <= len(spans) * 8 * bound


def test_invalid_unicode_tail_is_rejected_before_emitting_first_window(tokenizer):
    windows = tokenizer.iter_spans("valid source " * 10000 + "\ud800", 16, 3)
    with pytest.raises(ValueError, match="surrogate"):
        next(windows)


@pytest.mark.parametrize("source,budget,overlap", [
    (" dé🚀繁體中文\t e\u0301 " * 12, 9, 8),
    ("<|endoftext|> abcdef <|fim_prefix|> " * 12, 16, 0),
    ("字" * 79 + "👩🏽‍💻" * 8 + "A" * 63, 16, 3),
    (" \n\t" * 90 + "END", 16, 15),
])
def test_span_boundaries_and_counts_match_previous_windows(tokenizer, source, budget, overlap):
    expected = previous_windows(tokenizer).spans(source, budget, overlap)
    actual = tokenizer.spans(source, budget, overlap)
    assert actual == expected
    assert actual[-1].end_char == len(source)


@pytest.mark.parametrize("strategy", ["fixed", "recursive", "structure", "parent_child"])
def test_complete_chunk_plan_and_profile_match_previous_windows(tokenizer, strategy):
    source = ("# 保留來源\n\nPolicy keeps e\u0301 and 👩🏽‍💻 unchanged.\n\n"
              + "無空格資料" * 48 + "\n\n## Literal tokens\n<|endoftext|> source.\n")
    config = ChunkConfig(strategy=strategy, max_tokens=32, overlap_tokens=7, parent_max_tokens=96)
    expected = chunk_document(source, title="Synthetic source", config=config,
                              tokenizer=previous_windows(tokenizer))
    actual = chunk_document(source, title="Synthetic source", config=config, tokenizer=tokenizer)
    assert asdict(actual) == asdict(expected)
    assert actual.fingerprint == expected.fingerprint


def test_early_record_limit_does_not_rescan_remaining_source(tokenizer, monkeypatch):
    source = "a界🙂" * 60000
    observed = []
    original = tokenization._text

    def measure(value):
        observed.append(len(value))
        return original(value)

    monkeypatch.setattr(tokenization, "_text", measure)
    with pytest.raises(ValueError, match="more than 3 index records"):
        chunk_document(source, config=ChunkConfig(strategy="fixed", max_tokens=16, overlap_tokens=3),
                       tokenizer=tokenizer, max_records=3)
    # chunk_document and iter_spans each validate their complete public input.
    # Rejecting the fourth window must not repeatedly process the 180k suffix.
    assert observed.count(len(source)) == 2
    bound = 16 * getattr(tokenizer, "_max_bytes", 1)
    assert max(value for value in observed if value != len(source)) <= bound
