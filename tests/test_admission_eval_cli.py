"""The optional holdout quality gate must keep its report on a failing exit."""
import json
from pathlib import Path
import sys

import pytest

from rags import admission_eval
from rags.admission import PassageScores, canonical_digest

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(("enforce", "refuse", "passes"), [(False, False, False), (True, False, False), (True, True, True)])
def test_frozen_holdout_cli_keeps_observations(tmp_path, monkeypatch, enforce, refuse, passes):
    cases = [{"id": str(i), "language": "en", "question": "What colour?", "answerable": i < 16,
              "category": "semantic_only" if i < 8 else "literal" if i < 16 else "missing_field",
              "passages": [{"text": "Blue" if i < 16 else "No colour recorded"}]} for i in range(32)]
    fixture = tmp_path / "cases.json"
    fixture.write_text(json.dumps({"schema_version": "admission-cases-v1", "split": "holdout", "cases": cases,
                                   "cases_digest": {"value": canonical_digest(cases)}}))
    profile = Path(__file__).resolve().parents[1] / "profiles" / "admission-bge-v03.json"
    threshold = json.loads(profile.read_text())["threshold"]

    class Scorer:
        def verify(self, loaded):
            assert loaded["threshold"] == threshold

        def score(self, question, passages):
            below = refuse and passages == ["No colour recorded"]
            return PassageScores((threshold - 1 if below else threshold,), (), (2,))

    monkeypatch.setattr(admission_eval, "CrossEncoderScorer", lambda *a, **kw: Scorer())
    output = tmp_path / "report.json"
    argv = ["admission_eval", "evaluate", "--dataset", str(fixture), "--profile", str(profile), "--report", str(output)]
    monkeypatch.setattr(sys, "argv", argv + (["--enforce-quality"] if enforce else []))
    if enforce and not passes:
        with pytest.raises(SystemExit) as stop:
            admission_eval.main()
        assert stop.value.code == 2
    else:
        admission_eval.main()
    report = json.loads(output.read_text())
    assert report["quality_gate"]["passed"] is passes and len(report["measurements"]) == 32


@pytest.mark.unit
def test_development_measurements_cannot_select_or_qualify_a_profile(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    data = root / "examples/admission_development_grounded_v2.json"
    profile = root / "profiles/admission-bge-v03.json"
    output = tmp_path / "dev.json"
    common = ["--dataset", str(data), "--profile", str(profile), "--report", str(output)]
    for action, flags in (("calibrate", []), ("evaluate", ["--enforce-quality"])):
        monkeypatch.setattr(sys, "argv", ["admission_eval", action, *common, *flags])
        with pytest.raises(SystemExit):
            admission_eval.main()
    assert not output.exists()

    class Scorer:
        def verify(self, loaded):
            assert loaded["profile_id"]

        def score(self, question, passages):
            return PassageScores(tuple(1.0 for _ in passages), (), tuple(2 for _ in passages))

    monkeypatch.setattr(admission_eval, "CrossEncoderScorer", lambda *args, **kwargs: Scorer())
    monkeypatch.setattr(sys, "argv", ["admission_eval", "evaluate", *common])
    admission_eval.main()
    report = json.loads(output.read_text())
    assert report["split"] == "development"
    assert len(report["measurements"]) == 24 and "quality_gate" not in report
