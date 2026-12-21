"""Gate accounting fixtures verify failure visibility, never model quality."""
import copy
import json

import pytest

from scripts.verify_admission_runtime import (CALIBRATION, FROZEN_SHA256, HOLDOUT, REGRESSION,
                                              ROOT, audit_recorded)

from rags.verify_admission import correctness_gates, exit_status, quality_gates, summarize_gates


def regression_fixture():
    common = {"status": "available", "errors": [], "citation_records_checked": 0,
              "valid_citation_records": 0, "measurements": []}
    modes = {"hybrid": {**common, "admitted_evidence": {"recall_at_k": .85}, "true_refusals": 3, "unanswerable_cases": 4},
             "structured": {**common, "structured_exact_accuracy": 1, "structured_cases": 6},
             "temporal": {**common, "temporal_source_accuracy": 1, "temporal_cases": 4}}
    return {name: copy.deepcopy(modes) for name in ("generate_false", "generate_true")}


def holdout_fixture():
    return {"metrics": {"positive_retained": 15, "negative_refused": 13,
                        "semantic_only_retained": 8, "semantic_only_positive": 8}}


def test_quality_failure_has_nonzero_exit_and_explicit_correctness_only_override():
    held, regression = holdout_fixture(), regression_fixture()
    correctness = summarize_gates(correctness_gates(regression))
    assert correctness["passed"]
    assert exit_status(correctness, summarize_gates(quality_gates(held, regression))) == 0
    held["metrics"]["negative_refused"] = 12
    quality = summarize_gates(quality_gates(held, regression))
    assert quality["failed_count"] == 1 and quality["failures"] == ["holdout_negative_refusal"]
    assert exit_status(correctness, quality) == 2
    assert exit_status(correctness, quality, enforce_quality=False) == 0
    assert quality["passed"] is False  # Override affects exit status, never the measurement.
    correctness["passed"] = False
    assert exit_status(correctness, quality, enforce_quality=False) == 1


def test_exact_mechanism_accuracy_cannot_pass_on_only_a_subset():
    regression = regression_fixture()
    regression["generate_false"]["structured"]["structured_cases"] = 5
    regression["generate_true"]["temporal"]["temporal_cases"] = 3
    result = summarize_gates(quality_gates(holdout_fixture(), regression))
    assert result["failures"] == ["generate_false_structured_exact", "generate_true_temporal_exact"]


def test_contract_gate_rejects_refused_citations_and_generation_mode_disagreement():
    regression = regression_fixture()
    invalid = {"id": "case", "outcome": "insufficient_evidence", "refusal_reason": "no_candidates",
               "supported": False, "admission": {"accepted_count": 1, "decision": "abstain"},
               "returned_citation_count": 1, "answer_is_null": True}
    regression["generate_false"]["hybrid"]["measurements"] = [invalid]
    result = summarize_gates(correctness_gates(regression))
    assert result["failures"] == ["generate_false_hybrid_typed_outcomes", "hybrid_generation_mode_consistency"]


@pytest.mark.unit
@pytest.mark.parametrize("experiment", ["search", "joint", "ranked", "reserve"])
def test_reader_verification_is_reproducible_from_frozen_records(experiment):
    from rags.semantic_rank import PROMPT_SHA, RANKER

    hashes = {name: FROZEN_SHA256[name] for name in (CALIBRATION, HOLDOUT, REGRESSION)} | {
        "examples/admission_calibration_joint_v1.json": "b871d53ffea43b7ef2bf02a3a154104264d9ea3aa406e1cf5975132935803496",
        "profiles/admission-qwen-search-v1.json": "db7298ee392d89936b21a19398bc3e200cd6d89e0355805f14333fa552ddab9b",
        "profiles/admission-qwen-joint-v1.json": "4f5fbecaba70969c41ae1e3262d3d08fcf9ff945c810262e7650d6371a8fe12c",
        "reports/admission-verification-qwen-search-v1.json": "dacdc9e198fe6427c08be1d9651cd779ffc630e53365e957099b6600c59b6839",
        "reports/admission-verification-qwen-joint-v1.json": "a38293ee0c2bd72968787853adc990ec1c667b615c76877c3d68775b49a07c11",
        "reports/admission-verification-qwen-ranked-v1.json": "1b499f53f54f97dca5d1f360c9a139806ff40c3286f99a9139c75de8fb392699",
        "reports/admission-verification-qwen-reserve-v1.json": "af619dbb4cb4a52fad240a828b5079a852e9aa6dc3ef030bab331a94d1101c2c",
    }
    profile = "search" if experiment == "search" else "joint"
    calibration = CALIBRATION if profile == "search" else "examples/admission_calibration_joint_v1.json"
    report = f"reports/admission-verification-qwen-{experiment}-v1.json"
    _, _, results = audit_recorded(profile_path=f"profiles/admission-qwen-{profile}-v1.json",
                                   report_path=report, hashes=hashes, calibration_path=calibration)
    assert results["correctness"]["passed_count"] == 21
    if experiment == "ranked":
        assert json.loads((ROOT / report).read_text())["hybrid_rerank"] == {
            "ranker": "qwen-listwise-v1", "prompt_sha256": PROMPT_SHA}
    if experiment == "reserve":
        assert json.loads((ROOT / report).read_text())["hybrid_rerank"] == {
            "ranker": RANKER, "prompt_sha256": PROMPT_SHA}
