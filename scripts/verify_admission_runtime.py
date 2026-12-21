"""Actual admission contract, public-prefill parity, and audit of frozen evidence.

This does not repeat held-out quality scoring or approve profile promotion.
Use rags.verify_admission --enforce-quality for the complete benchmark.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

from rags.admission import EvidenceAdmission, canonical_digest, load_profile
from rags.admission_eval import measurement_report, read_dataset, write_new
from rags.evaluate import run
from rags.verify_admission import correctness_gates, exit_status, quality_gates, summarize_gates


ROOT = Path(__file__).resolve().parents[1]
PROFILE = "profiles/admission-qwen-v03.json"
RECORDED = "reports/admission-verification-qwen-v03.json"
CALIBRATION = "examples/admission_calibration_v03.json"
HOLDOUT = "examples/admission_holdout_v03.json"
REGRESSION = "examples/eval_v02.json"
FROZEN_SHA256 = {
    PROFILE: "b8ed84a9d97f23ab9e49a0b40e8fbbec6b91224e642ef97efb763f71605abf32",
    RECORDED: "a313583f6c6f8cc0ab70c396055be998988552796beb30943fe4d0dbb35a0707",
    CALIBRATION: "1d28f1134a6cd599837e380ba067ff756bb6991fa3cb747d70c1754e7f1830c1",
    HOLDOUT: "c0cb3da867ee7c5cb2cfa79db68e9388ed83a02b1a7f01130953b6e9337167e4",
    REGRESSION: "b088a871deea5ca437a59f0931934cc6398d62cef1636893ae3270d3551a7709",
}
CURRENT_PROFILE = "profiles/admission-qwen-grounded-v1.json"
CURRENT_RECORDED = "reports/admission-verification-qwen-grounded-v1.json"
CURRENT_SHA256 = {name: FROZEN_SHA256[name] for name in (CALIBRATION, HOLDOUT, REGRESSION)} | {
    CURRENT_PROFILE: "aefd69b4030ed86fe7c84af575c6968036b439e27ecc320dbbd73886c08b49bf",
    CURRENT_RECORDED: "2f1b194360920b3a04248029a800e815e18b2df42b05837eaf5a6b5915960ccf",
}
CONTRACT_CASES = (
    ("cal-en-apiary-positive-literal", True),
    ("cal-en-apiary-negative-missing-field", False),
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def audit_recorded(root: Path = ROOT, *, profile_path: str = PROFILE, report_path: str = RECORDED,
                   hashes: dict = FROZEN_SHA256, calibration_path: str = CALIBRATION) -> tuple[dict, dict, dict]:
    """Recompute recorded gates without making any new model-quality claim."""
    for name, expected in hashes.items():
        require(hashlib.sha256((root / name).read_bytes()).hexdigest() == expected,
                "Frozen evidence changed: " + name)
    profile = load_profile(str(root / profile_path))
    calibration, holdout = (read_dataset(str(root / name)) for name in (calibration_path, HOLDOUT))
    require(calibration["split"] == "calibration" and holdout["split"] == "holdout", "Unexpected data split")
    require(profile["calibration"]["cases_digest"] == canonical_digest(calibration["cases"]),
            "Calibration/profile identity mismatch")
    report = json.loads((root / report_path).read_text())
    require(report["profile_id"] == profile["profile_id"]
            and report["profile_file_sha256"] == hashes[profile_path]
            and report["frozen_threshold"] == profile["threshold"], "Recorded profile identity mismatch")
    rows = report["holdout"]["measurements"]
    require([row["id"] for row in rows] == [case["id"] for case in holdout["cases"]], "Held-out coverage changed")
    for row, case in zip(rows, holdout["cases"], strict=True):
        require(all(row[key] == case[key] for key in ("id", "answerable", "language", "category")),
                "Recorded held-out labels do not match the frozen dataset")
    recomputed_holdout = measurement_report(holdout, profile, rows)
    require(recomputed_holdout == report["holdout"], "Recorded held-out metrics or identity changed")
    cases = json.loads((root / REGRESSION).read_text())["cases"]
    regression = report["regression"]
    require(set(regression) == {"generate_false", "generate_true"}, "Missing generation mode")
    for reports in regression.values():
        require(set(reports) == {"hybrid", "structured", "temporal"}, "Missing regression mode")
        for mode, item in reports.items():
            expected = [case["id"] for case in cases if not case.get("modes") or mode in case["modes"]]
            require([row["id"] for row in item["measurements"]] == expected
                    and item["cases"] == item["evaluated_cases"] == len(expected), "Recorded regression coverage changed")
    correctness = summarize_gates(correctness_gates(regression))
    quality = summarize_gates(quality_gates(recomputed_holdout, regression))
    require(correctness == report["correctness"] and quality == report["quality"], "Recorded gate accounting changed")
    expected_exit = exit_status(correctness, quality)
    require(report["promotion_status"] == ("passed" if expected_exit == 0 else "failed")
            and report["enforce_quality"] is True and report["exit_status"] == expected_exit,
            "Recorded enforced benchmark outcome changed")
    return profile, calibration, {
        "report_path": report_path, "report_sha256": hashes[report_path], "measured_at": report["measured_at"],
        "profile_id": profile["profile_id"], "dataset_file_sha256": {name: hashes[name]
                                                                       for name in (calibration_path, HOLDOUT, REGRESSION)},
        "correctness": correctness, "quality": quality, "promotion_status": report["promotion_status"],
        "scope": "Historical complete local measurement; gates recomputed from recorded values, no fresh quality inference",
    }


def verify_public_prefill(scorer, threshold):
    """Compare independent complete forwards with the cached public instruction on ordinary inputs."""
    from concurrent.futures import ThreadPoolExecutor

    examples = [
        ("Where are replacement keys collected?", "Replacement keys are issued at the reception desk."),
        ("What is the weight limit?", "The crates are inspected every Monday."),
        ("週六可以開車進公園嗎？", "假日禁止汽車進入園區，僅開放步行。"),
        ("這個櫃台幾點關閉？", "櫃台可辦理地址更新，申辦時須出示有效證件。"),
    ]
    scores = []
    scorer._load_model()
    with scorer.torch.inference_mode():
        for question, source in examples:
            ids, _, _ = scorer.fit_prompt(question, source)
            inputs = scorer.torch.tensor([ids], dtype=scorer.torch.long, device="cpu")
            logits = scorer.model(input_ids=inputs, attention_mask=scorer.torch.ones_like(inputs),
                                  use_cache=False, logits_to_keep=1).logits[0, -1].float()
            support, abstain = scorer.task.labels
            scores.append((logits[scorer.label_ids[support]] - logits[scorer.label_ids[abstain]]).item())

    def calculate(case):
        return scorer.score(case[0], [case[1]]).scores[0]

    first = [calculate(example) for example in examples]
    with ThreadPoolExecutor(max_workers=2) as workers:
        concurrent = list(workers.map(calculate, reversed(examples)))[::-1]
    require(first == concurrent, "Repeated and concurrent input changed evidence scores")
    difference = max(abs(full - cached) for full, cached in zip(scores, first, strict=True))
    require(difference <= 1.0 and all((full >= threshold) == (cached >= threshold)
                                      for full, cached in zip(scores, first, strict=True)),
            "Public prefix caching changed the full-forward classification or exceeded BF16 tolerance")
    return {"examples": len(examples), "max_absolute_margin_difference": difference,
            "full_forward_decisions_equal": True, "concurrent_replays_identical": True}


def verify_generation_consistency(admission: EvidenceAdmission) -> dict:
    """Rebuild the index independently for each generation setting at a tied cutoff."""
    data = json.loads((ROOT / REGRESSION).read_text())
    data["cases"] = [case for case in data["cases"] if case["id"] == "multi_hop-04"]
    require(len(data["cases"]) == 1, "Expected one tied-cutoff regression case")
    modes = ["hybrid", "structured", "temporal"]
    reports = {
        f"generate_{str(generate).lower()}": run(data, modes, k=3, generate=generate, admission=admission)
        for generate in (False, True)
    }
    checks = summarize_gates(correctness_gates(reports))
    require(checks["passed"], f"Generation regression failed: {checks['failures']}")
    scores = {}
    for mode in modes:
        pair = [report[mode]["measurements"] for report in reports.values()]
        require(all(len(items) == 1 for items in pair), f"Missing {mode} measurement")
        first, second = (items[0]["admission"] for items in pair)
        require(first["candidate_count"] == 3 and first["score"] is not None and first == second,
                f"Admission changed across {mode} index builds")
        scores[mode] = first["score"]
    return {"case_id": data["cases"][0]["id"], "scores": scores, "checks": checks}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir")
    parser.add_argument("--report")
    parser.add_argument("--profile", type=Path, default=ROOT / CURRENT_PROFILE,
                        help="Calibrated profile for the installed model runtime")
    parser.add_argument("--audit-only", action="store_true", help="Verify historical evidence without loading a model")
    args = parser.parse_args()
    _, calibration, historical = audit_recorded()
    if args.profile.resolve() == (ROOT / CURRENT_PROFILE).resolve():
        _, _, recorded = audit_recorded(profile_path=CURRENT_PROFILE, report_path=CURRENT_RECORDED, hashes=CURRENT_SHA256)
    else:
        recorded = historical
    if args.audit_only:
        print(json.dumps({"audit_status": "passed", "new_model_inference": False, "recorded_quality": recorded, "historical_baseline": historical}, indent=2))
        return
    if not args.cache_dir or not args.report:
        parser.error("Actual runtime verification requires --cache-dir and a new --report destination")
    if Path(args.report).exists():
        parser.error("Refusing to overwrite an existing measurement")
    from rags.answerability import AnswerabilityScorer

    started = time.perf_counter()
    profile = load_profile(str(args.profile))
    scorer = AnswerabilityScorer.from_profile(profile, str(Path(args.cache_dir).resolve()))
    admission = EvidenceAdmission("calibrated_required", str(args.profile), scorer=scorer)
    by_id = {case["id"]: case for case in calibration["cases"]}
    results = []
    for case_id, expected in CONTRACT_CASES:
        case = by_id[case_id]
        require(case["answerable"] is expected and len(case["passages"]) == 1, "Contract fixture changed")
        # Only the question and original text enter actual inference; no labels, IDs or reference answers.
        decision = admission.assess(case["question"], [{"content": p["text"]} for p in case["passages"]])
        metadata = decision["admission"]
        require(decision["outcome"] == ("success" if expected else "insufficient_evidence")
                and decision["supported"] is expected
                and decision["refusal_reason"] == (None if expected else "below_admission_threshold"),
                "Actual runtime failed its fixed acceptance/refusal contract")
        require(metadata["profile_id"] == profile["profile_id"] and metadata["threshold"] == profile["threshold"]
                and metadata["basis"] == "calibrated_answerability"
                and metadata["decision"] == ("accept" if expected else "abstain")
                and metadata["candidate_count"] == 1 and metadata["accepted_count"] == int(expected),
                "Actual runtime returned inconsistent profile or admission metadata")
        results.append({"case_id": case_id, "passed": True, **decision})
    result = {"schema_version": "admission-runtime-verification-v1", "status": "passed",
              "measured_at": datetime.now(timezone.utc).isoformat(), "profile_id": profile["profile_id"],
              "cases": results,
              "scope": "Two calibration cases and a tied-cutoff regression with actual pinned inference; no new held-out quality measurement or promotion",
              "generation_consistency": verify_generation_consistency(admission),
              "recorded_quality": recorded, "historical_baseline": historical}
    if scorer.task.source_first:
        result["public_prefix_check"] = verify_public_prefill(scorer, profile["threshold"])
    result["elapsed_seconds"] = round(time.perf_counter() - started, 3)
    write_new(args.report, result)
    print(json.dumps({"status": result["status"], "profile_id": result["profile_id"], "cases": results,
                      "generation_consistency": result["generation_consistency"]["scores"],
                      "scope": result["scope"], "recorded_quality_passed": recorded["quality"]["passed"],
                      "recorded_promotion_status": recorded["promotion_status"]}, indent=2))


if __name__ == "__main__":
    main()
