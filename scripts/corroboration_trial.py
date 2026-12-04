"""Reproduce the registered Qwen/XLM-R trial on its calibration and development splits."""
import argparse
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from rags.admission_eval import choose_threshold, gap_midpoint, outcome_metrics, read_dataset, write_new
from scripts.qwen_draft_reader import QwenDraftReader
from scripts.xlm_span_reader import XlmSpanReader

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
CALIBRATION = REPORTS / "admission-corroboration-calibration.json"
DEVELOPMENT = REPORTS / "admission-corroboration-development.json"
REFERENCE = REPORTS / "admission-xlmr-source-margins.json"
COLD_CASE = "cal-zh-baking-positive-literal"
SPLITS = {"calibration": "34efdc9f39994c6ec663070350bd62d2158416127045d2cda182bb18b3fa33ab",
          "development": "938df635f0816013db01d48e66e4701fb272d1917eb6a05405c51c0844ba0a4e"}


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def combine(q, margin):
    """Discount the odds of a substantive draft by its independent span support."""
    if not math.isfinite(q) or not 0 <= q <= 1:
        raise ValueError("Invalid draft score")
    if q == 0:
        return 0.0
    if margin is None or not math.isfinite(margin):
        raise ValueError("A substantive draft requires a finite span margin")
    if margin < -700:
        factor = math.exp(margin) / (1 + math.exp(margin))
    else:
        factor = 1 / (1 + math.exp(-margin))
    p = min(q, math.nextafter(1.0, 0.0))
    scaled = p * factor
    return scaled / ((1 - p) + scaled)


class PairedReader:
    def __init__(self, qwen_cache, xlm_snapshot):
        self.qwen = QwenDraftReader(qwen_cache)
        self.xlm = XlmSpanReader(xlm_snapshot)

    def measure(self, question, passages):
        if (not isinstance(question, str) or not question.strip() or len(question) > 2000
                or not isinstance(passages, list) or not 1 <= len(passages) <= 20
                or any(not isinstance(p, str) or not p.strip() for p in passages)
                or sum(map(len, passages)) > 200_000):
            raise ValueError("Evidence candidate input exceeds its registered bounds")
        rows = []
        for text in passages:
            start = time.monotonic()
            q = self.qwen.score(question, text)
            span = self.xlm.score(question, text) if q else None
            margin = span.margin if span else None
            rows.append({"qwen_score": q, "span_margin": margin, "score": combine(q, margin),
                         "windows": span.windows if span else 0, "truncated": span.truncated if span else False,
                         "elapsed_seconds": time.monotonic() - start})
        return rows


def fixture(split):
    path = ROOT / "examples" / f"admission_{split}_grounded_v2.json"
    data = read_dataset(path)
    if data["split"] != split or data["cases_digest"]["value"] != SPLITS[split]:
        raise ValueError(f"Unexpected {split} fixture")
    return data


def reference_rows(split):
    data = fixture(split)
    span_split = load(REFERENCE)["splits"][split]
    path = ROOT / "examples" / f"admission_{split}_grounded_v2.json"
    if hashlib.sha256(path.read_bytes()).hexdigest() != span_split["source_sha256"]:
        raise ValueError("XLM-R reference belongs to a different fixture")
    draft = load(REPORTS / f"admission-draft-{split}-v2.json")
    if split == "calibration":
        q_rows, digest = draft["measurements"], draft["cases_digest"]
    else:
        q_rows, digest = draft["development_measurements"], draft["development_cases_digest"]
    if digest != SPLITS[split]:
        raise ValueError("Qwen reference belongs to a different fixture")
    rows = []
    for case, q, x in zip(data["cases"], q_rows, span_split["rows"], strict=True):
        if q["id"] != case["id"] or x["id"] != case["id"]:
            raise ValueError("Mismatched evidence identity")
        # The historical development receipt records the maximum. It is a source score
        # only where the fixture has exactly one passage.
        q_scores = q.get("passage_scores")
        if q_scores is None:
            if len(case["passages"]) != 1:
                raise ValueError("Missing individual Qwen source scores")
            q_scores = [q["score"]]
        scores = []
        for passage, score, span in zip(case["passages"], q_scores, x["passages"], strict=True):
            if passage["id"] != span["id"]:
                raise ValueError("Mismatched evidence passage")
            margin = span["span_minus_null"]
            scores.append({"id": passage["id"], "qwen_score": score, "span_margin": margin,
                           "score": combine(score, margin)})
        rows.append({k: case[k] for k in ("id", "language", "answerable", "category")}
                    | {"passages": scores, "score": max(p["score"] for p in scores)})
    return rows


def calibrate():
    rows = reference_rows("calibration")
    initial, _ = choose_threshold(rows)
    threshold = gap_midpoint(rows, initial)
    return {"schema": "corroboration-calibration-v1", "cases_digest": SPLITS["calibration"],
            "threshold": threshold, "metrics": outcome_metrics(rows, threshold), "measurements": rows}


def summarize_native(cal, native):
    if not native["complete"] or native["threshold"] != cal["threshold"]:
        raise ValueError("A complete run at the frozen threshold is required")
    rows = reference_rows("development")
    cold = next(r for r in cal["measurements"] if r["id"] == COLD_CASE)
    times, misses = [], []
    exact, window_limit = True, True
    for expected, actual in zip([cold, *rows], [native["cold"], *native["development"]], strict=True):
        if actual["id"] != expected["id"]:
            raise ValueError("Unexpected native case or order")
        scores = []
        for ref, measurement in zip(expected["passages"], actual["passages"], strict=True):
            q = measurement["qwen_score"]
            margin = measurement["span_margin"]
            score = combine(q, margin)
            windows = measurement["span_windows"]
            if (measurement["score"] != score or (q == 0 and (margin is not None or windows != 0))
                    or (q > 0 and not 1 <= windows <= 8)):
                raise ValueError("Invalid native source record")
            exact &= q == ref["qwen_score"] and (q == 0 or margin == ref["span_margin"]) and score == ref["score"]
            window_limit &= not measurement["span_truncated"]
            scores.append(score)
            if actual is not native["cold"]:
                elapsed = measurement["elapsed_seconds"]
                if not math.isfinite(elapsed) or elapsed <= 0:
                    raise ValueError("Invalid source duration")
                times.append(elapsed)
        if actual["score"] != max(scores) or actual["accepted"] != (max(scores) >= cal["threshold"]):
            raise ValueError("Invalid case score")
        if actual is not native["cold"]:
            expected["score"] = max(scores)
            if actual["accepted"] != expected["answerable"]:
                misses.append(actual["id"])
    durations = [native["cold_elapsed_seconds"], native["init_elapsed_seconds"], native["elapsed_seconds"]]
    if (any(not math.isfinite(t) or t <= 0 for t in durations)
            or not durations[1] <= durations[0] <= durations[2] or durations[0] + sum(times) > durations[2] + 0.001
            or native["maximum_seconds_per_source"] != max(times)
            or native["median_seconds_per_source"] != statistics.median(times)):
        raise ValueError("Inconsistent native timing record")
    peaks = [native["init_peak_rss"], native["cold_peak_rss_bytes"],
             *(p["peak_rss_bytes"] for c in [native["cold"], *native["development"]] for p in c["passages"])]
    if any(type(n) is not int or not 0 < n <= native["peak_rss_bytes"] for n in peaks):
        raise ValueError("Inconsistent native peak RSS")
    metrics = outcome_metrics(rows, cal["threshold"])
    train = cal["metrics"]
    checks = {"calibration_quality": train["positive_retained"] >= 38 and train["negative_refused"] >= 33,
              "development_quality": metrics["positive_retained"] >= 11 and metrics["negative_refused"] >= 10,
              "native_parity": exact, "native_window_limit": window_limit,
              "cpu_threads": native["threads"] == {"intraop": 2, "interop": 2},
              "cold_start": native["cold"]["accepted"] and 0 < native["cold_elapsed_seconds"] <= 180,
              "peak_rss": 0 < native["peak_rss_bytes"] <= 7 * 1024**3,
              "maximum_source_seconds": max(times) <= 150, "median_source_seconds": statistics.median(times) <= 35}
    return {"schema": "corroboration-development-v1", "cases_digest": SPLITS["development"],
            "threshold": cal["threshold"], "metrics": metrics, "development_misses": misses,
            "eligibility": checks, "native": native}


def verify_receipts(calibration, development):
    if calibration != calibrate():
        raise ValueError("Calibration differs from the fixed reference measurements")
    if (development != summarize_native(calibration, development["native"])
            or not all(development["eligibility"].values())):
        raise ValueError("Native development eligibility failed")
    return True


def native_run(cache, snapshot, threshold, started):
    # Linux ru_maxrss is in KiB, including resident memory for mapped model weights.
    if sys.platform != "linux":
        raise RuntimeError("The registered resource experiment requires Linux")
    import resource

    def elapsed():
        return (time.monotonic_ns() - started) / 1e9

    def rss():
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024

    stamp = datetime.now(UTC).isoformat()
    reader = PairedReader(cache, snapshot)
    import torch
    report = {"started_utc": stamp, "threshold": threshold,
              "threads": {"intraop": torch.get_num_threads(), "interop": torch.get_num_interop_threads()},
              "init_elapsed_seconds": elapsed(), "init_peak_rss": rss(), "development": []}

    def measured(case):
        records = reader.measure(case["question"], [p["text"] for p in case["passages"]])
        for rec in records:
            rec["span_windows"] = rec.pop("windows")
            rec["span_truncated"] = rec.pop("truncated")
            rec["peak_rss_bytes"] = rss()
        score = max(p["score"] for p in records)
        return {"id": case["id"], "passages": records, "score": score, "accepted": score >= threshold}

    cold = next(c for c in fixture("calibration")["cases"] if c["id"] == COLD_CASE)
    report.update(cold=measured(cold), cold_elapsed_seconds=elapsed(), cold_peak_rss_bytes=rss())
    for case in fixture("development")["cases"]:
        report["development"].append(measured(case))
        print(f"Development {len(report['development'])}/24", file=sys.stderr, flush=True)
    times = [p["elapsed_seconds"] for c in report["development"] for p in c["passages"]]
    report.update(complete=True, elapsed_seconds=elapsed(), peak_rss_bytes=rss(),
                  maximum_seconds_per_source=max(times), median_seconds_per_source=statistics.median(times))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    cal = sub.add_parser("calibrate")
    cal.add_argument("--output", required=True)
    dev = sub.add_parser("develop")
    dev.add_argument("--qwen-cache", required=True)
    dev.add_argument("--xlm-snapshot", required=True)
    dev.add_argument("--calibration", required=True)
    dev.add_argument("--output", required=True)
    dev.add_argument("--process-start-ns", type=int, help=argparse.SUPPRESS)
    options = parser.parse_args()
    if Path(options.output).exists():
        parser.error("Select a new report path")
    if options.action == "calibrate":
        result = calibrate()
    else:
        if options.process_start_ns is None:
            args = [sys.executable, "-m", "scripts.corroboration_trial", *sys.argv[1:],
                    "--process-start-ns", str(time.monotonic_ns())]
            raise SystemExit(subprocess.call(args, env={**os.environ, "HF_HUB_OFFLINE": "1"}))
        frozen = load(options.calibration)
        if frozen != calibrate():
            parser.error("Invalid frozen calibration")
        native = native_run(options.qwen_cache, options.xlm_snapshot, frozen["threshold"], options.process_start_ns)
        result = summarize_native(frozen, native)
    write_new(options.output, result)


if __name__ == "__main__":
    main()
