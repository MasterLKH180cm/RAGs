import math
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts.corroboration_trial import PairedReader, calibrate, combine, reference_rows

pytestmark = pytest.mark.unit


def test_corroboration_support_is_monotone_and_bounded_even_at_endpoints():
    margins = [-1000.0, -20., 0., 20., 1000.]
    for q in (0., 0.25, 0.5, 0.99, 1.):
        scores = [combine(q, m) for m in margins]
        assert scores == sorted(scores)
        assert all(0 <= score <= q for score in scores)
    assert combine(0, None) == 0
    assert combine(0.5, 0) == pytest.approx(1 / 3)
    for invalid in (math.inf, math.nan, None):
        with pytest.raises(ValueError):
            combine(0.5, invalid)


def test_corroboration_combines_scores_only_from_the_same_passage_and_skips_abstention():
    reader = PairedReader.__new__(PairedReader)
    reader.qwen = Mock()
    reader.qwen.score.side_effect = [0., 0.95, 0.5]
    reader.xlm = Mock()
    reader.xlm.score.side_effect = [SimpleNamespace(margin=-10, windows=8, truncated=True),
                                    SimpleNamespace(margin=3, windows=1, truncated=False)]
    rows = reader.measure("which?", ["none", "weak", "strong"])
    assert [r["score"] for r in rows] == [0, combine(.95, -10), combine(.5, 3)]
    assert [r["windows"] for r in rows] == [0, 8, 1]
    assert reader.xlm.score.call_count == 2
    with pytest.raises(ValueError):
        reader.measure("which?", ["a" * 100_001, "b" * 100_000])
    with pytest.raises(ValueError):
        reader.measure("which?", ["p"] * 21)
    assert reader.qwen.score.call_count == 3


def test_signed_case_digest_and_source_level_replay_recover_the_frozen_partition():
    frozen = calibrate()
    assert frozen["threshold"] == 0.4743978838440918
    assert frozen["metrics"]["positive_retained"] == 38
    assert frozen["metrics"]["negative_refused"] == 36
    assert len(reference_rows("development")) == 24


def test_complete_native_trial_preserves_failed_resource_gate_and_verifies_numeric_parity():
    from scripts.corroboration_trial import CALIBRATION, DEVELOPMENT, load, summarize_native, verify_receipts

    cal, dev = load(CALIBRATION), load(DEVELOPMENT)
    assert summarize_native(cal, dev["native"]) == dev
    assert {key for key, ok in dev["eligibility"].items() if not ok} == {"maximum_source_seconds"}
    assert dev["metrics"]["positive_retained"] == 11 and dev["metrics"]["negative_refused"] == 10
    with pytest.raises(ValueError, match="eligibility failed"):
        verify_receipts(cal, dev)
    with pytest.raises(ValueError, match="timing record"):
        summarize_native(cal, dev["native"] | {"maximum_seconds_per_source": 149})



def test_resident_development_requires_registered_window_count_even_when_score_matches():
    from scripts.corroboration_trial import CALIBRATION, DEVELOPMENT, load, summarize_native

    calibration = load(CALIBRATION)
    native = load(DEVELOPMENT)["native"]
    native["storage"] = {"qwen_storage": "pread"}
    assert summarize_native(calibration, native)["eligibility"]["native_window_limit"]
    source = next(p for case in native["development"] for p in case["passages"] if p["qwen_score"] > 0)
    source["span_windows"] += 1
    checked = summarize_native(calibration, native)
    assert checked["eligibility"]["native_parity"] and not checked["eligibility"]["native_window_limit"]
