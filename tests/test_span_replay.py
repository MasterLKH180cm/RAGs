"""Qualification verifies all XLM-R source measurements without loading either model."""
import json

import pytest

from scripts.corroboration_trial import REPORTS
from scripts.verify_span_reference import verify_recorded_replay


@pytest.mark.unit
def test_frozen_span_replay_validates_abstained_sources_and_recorded_window_bounds():
    receipt = json.loads((REPORTS / "admission-corroboration-span-replay.json").read_text())
    assert verify_recorded_replay(receipt)
    source = next(row for row in receipt["splits"]["calibration"]["measurements"] if row["qwen_abstained"])
    original = dict(source)
    for change in ({"margin": original["margin"] + 0.1}, {"windows": 9}, {"windows": True}, {"truncated": True}):
        source.update(change)
        with pytest.raises(ValueError, match="disagrees with source"):
            verify_recorded_replay(receipt)
        source.update(original)
    receipt["splits"]["development"]["cases_digest"] = receipt["splits"]["calibration"]["cases_digest"]
    with pytest.raises(ValueError, match="development span replay summary"):
        verify_recorded_replay(receipt)
