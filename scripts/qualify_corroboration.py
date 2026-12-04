"""Qualify one frozen research recipe with native CPU inference and the original service gates.

Run from the checkout with python -m scripts.qualify_corroboration. The trial code
never registers a model with the server. The scorer cache exists only inside this
single-process synthetic replay and is discarded before the process returns.
"""
import argparse
import json
import os
import sys
import time
from hashlib import sha256
from pathlib import Path

from rags import evaluate
from rags.admission import EvidenceAdmission, PassageScores, canonical_digest, finite
from rags.admission_eval import measurement_report, read_dataset, score_cases, write_new
from rags.answerability import QWEN_LIMITS
from rags.verify_admission import correctness_gates, quality_gates, summarize_gates

ROOT = Path(__file__).resolve().parents[1]
CALIBRATION = "reports/admission-corroboration-calibration.json"
DEVELOPMENT = "reports/admission-corroboration-development.json"
RESIDENT_DEVELOPMENT = "reports/admission-corroboration-resident-development.json"
SPAN_REPLAY = "reports/admission-corroboration-span-replay.json"
FROZEN_INPUTS = frozenset((
    CALIBRATION, DEVELOPMENT, SPAN_REPLAY, "reports/admission-xlmr-source-margins.json",
    "scripts/verify_span_reference.py",
    "rags/admission_eval.py", "rags/evaluate.py", "rags/verify_admission.py", "rags/answerability.py",
    "rags/admission.py", "rags/retrieval.py",
    "reports/admission-draft-calibration-v2.json", "reports/admission-draft-development-v2.json",
    "profiles/admission-qwen-grounded-v1.json",
    "scripts/qualify_corroboration.py", "scripts/corroboration_trial.py",
    "scripts/qwen_draft_reader.py", "scripts/xlm_span_reader.py",
    "docs/QWEN_XLM_CORROBORATION_SPEC.md", "examples/admission_calibration_grounded_v2.json",
    "examples/admission_development_grounded_v2.json",
))
RESIDENT_INPUTS = frozenset((RESIDENT_DEVELOPMENT, "scripts/qwen_weight_storage.py",
                             "docs/QWEN_PREFIX_RUNTIME_CHECK.md", "requirements/answerability.txt"))
# Canonical case digests predate this qualification. Regression has no cases_digest
# and is bound by the SHA-256 of the complete original documents-and-cases fixture.
ORIGINAL = "0d3de8976b5a1d78e2c54a5a301db5f2602fc8c9561be5e6817fd880f313d773"
REGRESSION = "b088a871deea5ca437a59f0931934cc6398d62cef1636893ae3270d3551a7709"
BUSINESS = "0a668dfad136c7a9d15534812abb36325a06073032ab6d7e0d9b50ce47f9b7f7"
FRESH = "e99de71e2ce6c2b3e63f6134400cf9441598977bc3582334a691d637f36a5483"


def verify_resident_training(calibration, native, spans, expected_artifacts):
    storage = native.get("storage") or {}
    replay = storage.get("calibration_replay") or {}
    if (storage.get("qwen_storage") != "pread" or storage.get("passed") is not True
            or storage.get("development_eligible") is not True
            or storage.get("verified_artifact_sha256") != expected_artifacts
            or storage.get("generation_eos_token_ids") != [151643, 151645]
            or storage["qwen_weights"]["bytes"].get("file", 0) != 0
            or storage["qwen_weights"]["bytes"].get("anonymous", 0) <= 0
            or not 0 < storage["final"]["peak_rss_bytes"] <= 7 * 1024**3
            or replay.get("complete") is not True or replay.get("passed") is not True
            or replay.get("cases_digest") != calibration["cases_digest"]
            or replay.get("threshold") != calibration["threshold"]):
        raise ValueError("Incomplete resident-weight calibration or resource evidence")
    peak = native["peak_rss_bytes"]
    final_peak = storage["final"]["peak_rss_bytes"]
    if type(final_peak) is not int or not 0 < peak <= final_peak:
        raise ValueError("Inconsistent resident-weight process peak RSS")
    windows = {(r["case_id"], r["passage_id"]): r["windows"]
               for r in spans["splits"]["calibration"]["measurements"]}
    for expected, actual in zip(calibration["measurements"], replay["measurements"], strict=True):
        if (actual["id"] != expected["id"] or actual["score"] != expected["score"]
                or actual["accepted"] is not (expected["score"] >= calibration["threshold"])):
            raise ValueError("Resident-weight training result differs from frozen case")
        for ref, row in zip(expected["passages"], actual["passages"], strict=True):
            # Linux reports a cumulative high-water mark for this same process.
            source_peak = row["peak_rss_bytes"]
            if type(source_peak) is not int or not peak <= source_peak <= final_peak:
                raise ValueError("Inconsistent resident-weight training peak RSS")
            peak = source_peak
            required_windows = windows[(expected["id"], ref["id"])]
            if (row["id"] != ref["id"] or row["score"] != ref["score"] or row["qwen_score"] != ref["qwen_score"]
                    or row["verified_margin"] != ref["span_margin"] or row["verified_windows"] != required_windows
                    or row["span_margin"] != (ref["span_margin"] if ref["qwen_score"] else None)
                    or row["windows"] != (required_windows if ref["qwen_score"] else 0)
                    or row["truncated"] is not False or row["exact"] is not True):
                raise ValueError("Resident-weight training parity failed")


def verified_recipe(path):
    freeze = json.loads(Path(path).read_text(encoding="utf-8"))
    if (freeze.get("schema") != "corroboration-freeze-v1" or freeze.get("eligible") is not True
            or not finite(freeze.get("threshold")) or not 0 < freeze["threshold"] <= 1):
        raise ValueError("Qualification requires a frozen, eligible corroboration recipe")
    storage = freeze.get("qwen_storage", "mapped")
    if storage not in ("mapped", "pread"):
        raise ValueError("Unknown frozen CPU storage method")
    dev_path = RESIDENT_DEVELOPMENT if storage == "pread" else DEVELOPMENT
    required = FROZEN_INPUTS | RESIDENT_INPUTS if storage == "pread" else FROZEN_INPUTS
    files = freeze.get("sha256")
    if not isinstance(files, dict) or not required.issubset(files):
        raise ValueError("Missing required pinned development or implementation input")
    for name, expected in files.items():
        local = (ROOT / name).resolve()
        if not local.is_relative_to(ROOT) or sha256(local.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Frozen input mismatch for {name}")
    calibration, development = (json.loads((ROOT / name).read_text(encoding="utf-8"))
                                for name in (CALIBRATION, dev_path))
    from scripts.corroboration_trial import verify_receipts
    from scripts.verify_span_reference import verify_recorded_replay

    if (calibration["threshold"] != freeze["threshold"] or development["threshold"] != freeze["threshold"]
            or verify_receipts(calibration, development) is not True):
        raise ValueError("Frozen recipe failed eligibility or threshold verification")
    spans = json.loads((ROOT / SPAN_REPLAY).read_text(encoding="utf-8"))
    verify_recorded_replay(spans)
    if storage == "pread":
        profile = json.loads((ROOT / "profiles/admission-qwen-grounded-v1.json").read_text(encoding="utf-8"))
        verify_resident_training(calibration, development["native"], spans, profile["scorer"]["artifacts"])
    elif development["native"].get("storage"):
        raise ValueError("Unexpected memory placement for original full-forward recipe")
    return freeze


class QualificationScorer:
    def __init__(self, reader, freeze):
        self.reader = reader
        self.profile = {"profile_id": canonical_digest(freeze), "threshold": freeze["threshold"],
                        "scorer": {"model": "Qwen/Qwen3-1.7B+deepset/xlm-roberta-base-squad2",
                                   "revision": canonical_digest(freeze["sha256"]), "limits": QWEN_LIMITS}}
        self.cache = {}
        self.identical_replays = 0
        self.native_calls = 0
        self.cache_parity_checks = 0

    def verify(self, profile):
        if self.profile != profile:
            raise ValueError("Unexpected qualification scorer identity")

    def _native(self, question, passage):
        row, = self.reader.measure(question, [passage])
        if (not finite(row["score"]) or not 0 <= row["score"] <= 1
                or type(row["truncated"]) is not bool):
            raise ValueError("Invalid native corroboration result")
        self.native_calls += 1
        return row["score"], row["truncated"]

    def score(self, question, passages):
        if (not isinstance(question, str) or not question.strip() or len(question) > QWEN_LIMITS["max_question_chars"]
                or not 1 <= len(passages) <= QWEN_LIMITS["max_candidates"]
                or any(not isinstance(p, str) or not p.strip() for p in passages)
                or sum(map(len, passages)) > QWEN_LIMITS["max_total_passage_chars"]):
            raise ValueError("Qualification request exceeds the frozen scorer input contract")
        scores = []
        truncated = []
        for index, passage in enumerate(passages):
            key = (question, passage)
            if key in self.cache:
                if not self.cache_parity_checks:
                    if self._native(question, passage) != self.cache[key]:
                        raise ValueError("Repeated native inference failed parity with the exact-input cache")
                    self.cache_parity_checks += 1
                else:
                    self.identical_replays += 1
            else:
                self.cache[key] = self._native(question, passage)
            value, shortened = self.cache[key]
            scores.append(value)
            if shortened:
                truncated.append(index)
        # The paired model has no single shared pair token count across its stages.
        return PassageScores(tuple(scores), tuple(truncated), ())


def measure_holdout(path, digest, scorer):
    dataset = read_dataset(str(path))
    if dataset["split"] != "holdout" or canonical_digest(dataset["cases"]) != digest:
        raise ValueError("Reserved fixture does not match its registered case digest")
    def progress(done, total):
        if done % 4 == 0 or done == total:
            print(f"{Path(path).name} {done}/{total}", file=sys.stderr, flush=True)

    rows = score_cases(dataset, scorer, progress=progress)
    report = measurement_report(dataset, scorer.profile, rows)
    if report["metrics"]["semantic_only_positive"] != 8:
        raise ValueError("Registered holdout must contain eight semantic positives")
    return report


def run_regression(dataset, scorer):
    # Exercise the same store, query, packing, admission and citation paths as
    # the official replay. The research profile exists only in this evaluator.
    admission = EvidenceAdmission(policy="calibrated_required", scorer=scorer)
    admission.profile = scorer.profile
    reports = {}
    for generate in (False, True):
        label = f"generate_{str(generate).lower()}"
        reports[label] = evaluate.run(dataset, ["hybrid", "structured", "temporal"], 3,
                                      generate=generate, admission=admission)
    return reports


def qualify(freeze, fresh_path, reader):
    scorer = QualificationScorer(reader, freeze)
    before = time.perf_counter()
    data = (ROOT / "examples/eval_v02.json").read_bytes()
    if sha256(data).hexdigest() != REGRESSION:
        raise ValueError("Regression fixture hash mismatch")
    official = measure_holdout(ROOT / "examples/admission_holdout_v03.json", ORIGINAL, scorer)
    regression = run_regression(json.loads(data), scorer)
    correctness = summarize_gates(correctness_gates(regression))
    quality = summarize_gates(quality_gates(official, regression))
    if len(correctness["gates"]) != 21 or len(quality["gates"]) != 11:
        raise ValueError("Incomplete original gate inventory")
    historical = measure_holdout(ROOT / "examples/admission_business_holdout_v1.json", BUSINESS, scorer)
    fresh = measure_holdout(fresh_path, FRESH, scorer)
    passed = quality["passed"] and fresh["quality_gate"]["passed"]
    result = {
        "schema": "corroboration-qualification-v1", "candidate_id": scorer.profile["profile_id"],
        "frozen_threshold": freeze["threshold"], "correctness": correctness, "quality": quality,
        "official_holdout": official, "regression": regression, "earlier_business": historical,
        "fresh_business": fresh, "passed": correctness["passed"] and passed,
        "exit_status": 1 if not correctness["passed"] else (0 if passed else 2),
        "native_source_calls": scorer.native_calls, "identical_source_replays": scorer.identical_replays,
        "cache_parity_checks": scorer.cache_parity_checks,
        "scope": "Local synthetic qualification. Both generation modes use the original extractive provider. "
                 "The previous business fixture is reported as a regression; original gates and the independently "
                 "registered fresh business gates determine qualification. Identical question and passage strings "
                 "reuse only the score and truncation flag from this one frozen candidate in this process. "
                 "Truncation reports the XLM overflow cap; there is no combined token count across model stages.",
        "elapsed_seconds": round(time.perf_counter() - before, 3),
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("freeze", "qwen-cache", "xlm-cache", "fresh-dataset", "report"):
        parser.add_argument(f"--{flag}", required=True, type=Path)
    args = parser.parse_args()
    if args.report.exists():
        parser.error("Refusing to overwrite a qualification report")
    frozen = verified_recipe(args.freeze)
    from scripts.corroboration_trial import PairedReader

    os.environ.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    import torch
    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    reader = PairedReader(args.qwen_cache, args.xlm_cache, qwen_storage=frozen.get("qwen_storage", "mapped"))
    result = qualify(frozen, args.fresh_dataset, reader)
    write_new(str(args.report), result)
    return result["exit_status"]


if __name__ == "__main__":
    raise SystemExit(main())
