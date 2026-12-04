"""Offline regression controls for the pinned XLM-R feasibility scorer."""
import math
from itertools import pairwise

import pytest

from scripts.xlm_span_reader import MAX_WINDOWS, SpanScore, XlmSpanReader, _passage_windows, _span_margin

pytestmark = pytest.mark.unit


def test_windows_preserve_full_128_token_overlap_and_truncation_boundary():
    tokens = list(range(2048))
    capacity = 200
    exact = capacity + (MAX_WINDOWS - 1) * (capacity - 128)
    for length, clipped in ((exact, False), (exact + 1, True), (len(tokens), True)):
        windows, truncated = _passage_windows(tokens[:length], capacity)
        assert len(windows) == MAX_WINDOWS
        assert truncated is clipped
        assert windows[0] == tokens[:capacity] and windows[-1][-1] == exact - 1
        assert all(left[-128:] == right[:128] for left, right in pairwise(windows))
    assert _passage_windows(tokens[:201], capacity) == ([tokens[:200], tokens[72:201]], False)


def test_fixed_stride_cannot_loop_when_long_question_consumes_the_passage_budget():
    tokens = list(range(129))
    assert _passage_windows(tokens[:128], 128) == ([tokens[:128]], False)
    with pytest.raises(ValueError, match="insufficient passage space"):
        _passage_windows(tokens, 128)
    with pytest.raises(ValueError, match="insufficient passage space"):
        _passage_windows(tokens, 0)


def test_span_excludes_question_tokens_padding_crossed_ends_and_spans_over_30_tokens():
    start, end = [0.] * 36, [0.] * 36
    start[0], end[0] = 3., 4.
    start[1], end[35] = 500., 500.  # Question and padding cannot be evidence.
    start[3], end[33] = 13., 24.    # A joint score of 37 would require 31 tokens.
    end[2] = 34.                    # Cannot use an end earlier than the start.
    assert _span_margin(start, end, 2, 35) == 34. - 7.
    end[32] = 24.                   # A 30-token answer is eligible.
    assert _span_margin(start, end, 2, 35) == 37. - 7.
    start[9] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        _span_margin(start, end, 2, 35)


def test_missing_or_mismatched_snapshot_fails_before_any_model_load(tmp_path):
    with pytest.raises(FileNotFoundError):
        XlmSpanReader(tmp_path)
    (tmp_path / "config.json").write_text("{}")
    with pytest.raises(ValueError, match="hash mismatch for config.json"):
        XlmSpanReader(tmp_path)


def test_empty_and_over_limit_input_never_reaches_model_inference():
    reader = object.__new__(XlmSpanReader)
    assert reader.score("Any answer?", " \t ") == SpanScore(-math.inf, 0, False)
    with pytest.raises(ValueError, match="character limit"):
        reader.score("x" * 2001, "test")
    with pytest.raises(ValueError, match="character limit"):
        reader.score("question", "x" * 200001)
