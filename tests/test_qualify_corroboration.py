"""Exercise the research qualification adapter on synthetic, unreserved inputs."""
import json
from itertools import count

import pytest

from scripts import qualify_corroboration as qualification

FREEZE = {"threshold": .8, "sha256": {"test": "test-fixture"}}


class Reader:
    def __init__(self):
        self.inputs = []

    def measure(self, question, passages):
        self.inputs.append((question, tuple(passages)))
        return [{"score": .9 if source.startswith("supported") else .1,
                 "truncated": source.endswith("clipped")} for source in passages]


@pytest.mark.unit
def test_identical_sources_replay_only_inside_a_single_frozen_synthetic_run():
    reader = Reader()
    scorer = qualification.QualificationScorer(reader, FREEZE)
    result = scorer.score("q", ["supported", "unrelated clipped", "supported"])
    assert result.scores == (.9, .1, .9) and result.truncated_indices == (1,)
    assert scorer.cache_parity_checks == 1 and scorer.native_calls == 3
    scorer.score("q", ["supported"])
    scorer.score("changed q", ["supported"])
    other = qualification.QualificationScorer(reader, FREEZE)
    other.score("q", ["supported"])
    assert scorer.identical_replays == 1 and other.identical_replays == 0
    assert reader.inputs.count(("q", ("supported",))) == 3


@pytest.mark.unit
def test_exact_replay_drift_fails_closed():
    reader = Reader()
    calls = count(1)
    reader.measure = lambda *args: [{"score": .1 * next(calls), "truncated": False}]
    scorer = qualification.QualificationScorer(reader, FREEZE)
    scorer.score("q", ["first"])
    with pytest.raises(ValueError, match="failed parity"):
        scorer.score("q", ["first"])


@pytest.mark.unit
def test_scorer_checks_multi_passage_limits_before_an_inference_or_cache_lookup():
    reader = Reader()
    scorer = qualification.QualificationScorer(reader, FREEZE)
    for question, passages in ((" ", ["p"]), ("q", ["p"] * 21), ("q", ["x" * 100001] * 2)):
        with pytest.raises(ValueError, match="input contract"):
            scorer.score(question, passages)
    assert not reader.inputs


@pytest.mark.unit
def test_incomplete_or_unqualified_freeze_is_refused_before_any_fixture_read(tmp_path):
    freeze = tmp_path / "receipt.json"
    for receipt in ({}, {"schema": "corroboration-freeze-v1", "eligible": True, "threshold": .75, "sha256": {}}):
        freeze.write_text(json.dumps(receipt))
        with pytest.raises(ValueError):
            qualification.verified_recipe(freeze)


@pytest.mark.integration
def test_real_query_evaluator_uses_frozen_research_scorer_and_records_citation_provenance():
    dataset = {
        "documents": [{"id": "policy", "title": "Directions", "text": "supported yellow station closes at noon."}],
        "cases": [{"id": "station-hours", "question": "When does yellow station close?", "modes": ["hybrid"],
                   "relevant_document_ids": ["policy"]}],
    }
    reader = Reader()
    scorer = qualification.QualificationScorer(reader, FREEZE)
    reports = qualification.run_regression(dataset, scorer)
    for label in ("generate_false", "generate_true"):
        actual = reports[label]["hybrid"]
        entry, = actual["measurements"]
        assert actual["valid_citation_records"] == actual["citation_records_checked"] == 1
        assert entry["retrieved_document_ids"] == ["policy"]
        assert entry["admission"]["profile_id"] == scorer.profile["profile_id"]
        assert entry["admission"]["score"] == .9
        assert entry["answer_is_null"] is (label == "generate_false")
    assert all(query == dataset["cases"][0]["question"] for query, _ in reader.inputs)
    assert all(p == ("supported yellow station closes at noon.",) for _, p in reader.inputs)


@pytest.mark.integration
def test_all_qualification_stages_run_on_toy_fixtures_and_preserve_failed_quality(tmp_path, monkeypatch):
    examples = tmp_path / "examples"
    examples.mkdir()
    monkeypatch.setattr(qualification, "ROOT", tmp_path)
    from hashlib import sha256

    data = {
        "documents": [{"id": "station", "title": "Hours", "text": "supported station hours are nine to five."}],
        "cases": [{"id": "hours", "question": "station hours?", "modes": ["hybrid"],
                   "relevant_document_ids": ["station"]}],
    }
    (examples / "eval_v02.json").write_text(json.dumps(data))
    monkeypatch.setattr(qualification, "REGRESSION", sha256((examples / "eval_v02.json").read_bytes()).hexdigest())
    for name, filename in (("ORIGINAL", "admission_holdout_v03.json"), ("BUSINESS", "admission_business_holdout_v1.json"),
                           ("FRESH", "synthetic-third.json")):
        cases = []
        for index in range(32):
            cases.append({"id": f"toy-{name}-{index}", "question": f"Toy question {index}?",
                          "language": "en" if index % 2 else "zh", "answerable": index < 16,
                          "category": "semantic_only" if index < 8 else "other",
                          "passages": [{"text": f"{'supported' if index < 16 else 'absent'} toy fact."}]})
        digest = qualification.canonical_digest(cases)
        monkeypatch.setattr(qualification, name, digest)
        fixture = {"schema_version": "admission-cases-v1", "split": "holdout",
                   "cases_digest": {"value": digest}, "cases": cases}
        (examples / filename).write_text(json.dumps(fixture))

    report = qualification.qualify(FREEZE, examples / "synthetic-third.json", Reader())
    assert len(report["correctness"]["gates"]) == 21 and len(report["quality"]["gates"]) == 11
    assert not report["passed"] and report["exit_status"] == 1  # Missing toy structured/temporal cases.
    assert not report["quality"]["passed"] and "generate_false_structured_exact" in report["quality"]["failures"]
    assert report["fresh_business"]["quality_gate"]["passed"] and report["earlier_business"]["quality_gate"]["passed"]
    assert report["cache_parity_checks"] == 1 and report["identical_source_replays"] >= 32


@pytest.mark.unit
def test_freeze_binds_actual_file_bytes_and_requires_independent_receipt_replay(tmp_path, monkeypatch):
    from hashlib import sha256

    from scripts import corroboration_trial, verify_span_reference

    monkeypatch.setattr(qualification, "ROOT", tmp_path)
    hashes = {}
    for name in qualification.FROZEN_INPUTS:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"threshold": .8, "native": {}}))
        hashes[name] = sha256(path.read_bytes()).hexdigest()
    receipt = {"schema": "corroboration-freeze-v1", "eligible": True, "threshold": .8, "sha256": hashes}
    freeze = tmp_path / "frozen.json"
    freeze.write_text(json.dumps(receipt))
    monkeypatch.setattr(corroboration_trial, "verify_receipts", lambda *_: False)
    with pytest.raises(ValueError, match="eligibility"):
        qualification.verified_recipe(freeze)
    monkeypatch.setattr(corroboration_trial, "verify_receipts", lambda *_: True)
    monkeypatch.setattr(verify_span_reference, "verify_recorded_replay", lambda *_: True)
    assert qualification.verified_recipe(freeze) == receipt
    (tmp_path / qualification.DEVELOPMENT).write_text("{}")
    with pytest.raises(ValueError, match="input mismatch"):
        qualification.verified_recipe(freeze)


@pytest.mark.unit
def test_resident_freeze_verifies_training_components_even_when_decision_is_unchanged():
    reference = {"id": "p", "score": 0., "qwen_score": 0., "span_margin": 7.}
    frozen = {"cases_digest": "cases", "threshold": .5, "measurements": [
        {"id": "case", "score": 0., "passages": [reference]}]}
    spans = {"splits": {"calibration": {"measurements": [{"case_id": "case", "passage_id": "p", "windows": 1}]}}}
    passage = {**reference, "verified_margin": 7., "verified_windows": 1, "span_margin": None,
               "windows": 0, "truncated": False, "exact": True, "peak_rss_bytes": 90}
    replay = {"passed": True, "complete": True, "cases_digest": "cases", "threshold": .5,
              "measurements": [{"id": "case", "accepted": False, "score": 0., "passages": [passage]}]}
    storage = {"qwen_storage": "pread", "passed": True, "development_eligible": True,
               "qwen_weights": {"bytes": {"anonymous": 50}}, "verified_artifact_sha256": {"w": "hash"},
               "generation_eos_token_ids": [151643, 151645], "final": {"peak_rss_bytes": 100},
               "calibration_replay": replay}
    native = {"storage": storage, "peak_rss_bytes": 80}
    qualification.verify_resident_training(frozen, native, spans, {"w": "hash"})
    for bad_peak in (70, 110, 8 * 1024 ** 3):
        with pytest.raises(ValueError, match="peak RSS"):
            passage["peak_rss_bytes"] = bad_peak
            qualification.verify_resident_training(frozen, native, spans, {"w": "hash"})
    passage["peak_rss_bytes"] = 90
    passage["verified_margin"] = 8.
    with pytest.raises(ValueError, match="parity"):
        qualification.verify_resident_training(frozen, native, spans, {"w": "hash"})
