"""Reproduce the registered Qwen/XLM-R trial on its calibration and development splits."""
import argparse
import hashlib
import json
import math
import os
import signal
import statistics
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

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


def validate_sources(question, passages):
    if (not isinstance(question, str) or not question.strip() or len(question) > 2000
            or not isinstance(passages, list) or not 1 <= len(passages) <= 20
            or any(not isinstance(p, str) or not p.strip() for p in passages)
            or sum(map(len, passages)) > 200_000):
        raise ValueError("Evidence candidate input exceeds its registered bounds")


class PairedReader:
    def __init__(self, qwen_cache, xlm_snapshot, *, qwen_storage="mapped"):
        self.qwen = QwenDraftReader(qwen_cache, qwen_storage=qwen_storage)
        self.xlm = XlmSpanReader(xlm_snapshot)

    def measure(self, question, passages):
        validate_sources(question, passages)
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
    registered_windows = None
    if native.get("storage", {}).get("qwen_storage") == "pread":
        from scripts.verify_span_reference import verify_recorded_replay

        span_replay = load(REPORTS / "admission-corroboration-span-replay.json")
        verify_recorded_replay(span_replay)
        registered_windows = {(row["case_id"], row["passage_id"]): row["windows"]
                              for split in span_replay["splits"].values() for row in split["measurements"]}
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
            if registered_windows is not None:
                required = registered_windows[expected["id"], ref["id"]] if q else 0
                window_limit &= type(windows) is int and windows == required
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


def native_run(cache, snapshot, threshold, started, *, qwen_storage="mapped", progress=None):
    # Linux ru_maxrss is in KiB, including resident memory for mapped model weights.
    if sys.platform != "linux":
        raise RuntimeError("The registered resource experiment requires Linux")
    import resource

    def elapsed():
        return (time.monotonic_ns() - started) / 1e9

    def rss():
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024

    stamp = datetime.now(UTC).isoformat()
    # The default signature is also used by stand-alone comparison runners.
    reader = (PairedReader(cache, snapshot) if qwen_storage == "mapped" else
              PairedReader(cache, snapshot, qwen_storage=qwen_storage))
    import torch
    report = {"started_utc": stamp, "threshold": threshold,
              "threads": {"intraop": torch.get_num_threads(), "interop": torch.get_num_interop_threads()},
              "init_elapsed_seconds": elapsed(), "init_peak_rss": rss(), "development": []}

    resident = qwen_storage == "pread"
    if resident:
        from scripts.qwen_weight_storage import counters, mapping_class
        placement = mapping_class(reader.qwen.runtime.model)
        if placement["bytes"].get("file", 0) or not placement["bytes"].get("anonymous", 0):
            raise ValueError("The active Qwen parameter storage is not wholly anonymous")
        report["storage"] = {"qwen_storage": "pread", "qwen_weights": placement,
                             "xlm_weights": mapping_class(reader.xlm.model), "pair_loaded": counters(),
                             "verified_artifact_sha256": reader.qwen.runtime.identity["artifacts"],
                             "generation_eos_token_ids": sorted(reader.qwen.eos_ids)}
        if progress:
            progress(report)

    def measured(case):
        validate_sources(case["question"], [p["text"] for p in case["passages"]])
        records = []
        for passage in case["passages"]:
            before = counters() if resident else None
            rec, = reader.measure(case["question"], [passage["text"]])
            rec["span_windows"] = rec.pop("windows")
            rec["span_truncated"] = rec.pop("truncated")
            rec["peak_rss_bytes"] = rss()
            if resident:
                after = counters()
                rec["minor_faults"] = after["minor_faults"] - before["minor_faults"]
                rec["major_faults"] = after["major_faults"] - before["major_faults"]
            records.append(rec)
        score = max(p["score"] for p in records)
        return {"id": case["id"], "passages": records, "score": score, "accepted": score >= threshold}

    cold = next(c for c in fixture("calibration")["cases"] if c["id"] == COLD_CASE)
    report.update(cold=measured(cold), cold_elapsed_seconds=elapsed(), cold_peak_rss_bytes=rss())
    if progress:
        progress(report)
    for case in fixture("development")["cases"]:
        report["development"].append(measured(case))
        if progress:
            progress(report)
        print(f"Development {len(report['development'])}/24", file=sys.stderr, flush=True)
    times = [p["elapsed_seconds"] for c in report["development"] for p in c["passages"]]
    report.update(complete=True, elapsed_seconds=elapsed(), peak_rss_bytes=rss(),
                  maximum_seconds_per_source=max(times), median_seconds_per_source=statistics.median(times))
    if resident:
        frozen = load(CALIBRATION)
        if threshold != frozen["threshold"]:
            raise ValueError("The storage trial requires the original frozen threshold")
        eligible = all(summarize_native(frozen, report)["eligibility"].values())
        report["storage"]["development_eligible"] = eligible
        report["storage"]["calibration_replay"] = None
        if progress:
            progress(report)
        if eligible:
            from scripts.qwen_weight_storage import replay_calibration
            replay_calibration(reader, frozen, report, progress)
        report["storage"]["final"] = counters()
        replay = report["storage"]["calibration_replay"]
        report["storage"]["passed"] = bool(eligible and replay["passed"]
                                            and report["storage"]["final"]["peak_rss_bytes"] <= 7 * 1024**3)
        report["storage"]["process_elapsed_seconds"] = elapsed()
    return report


def last_checkpoint(progress):
    if progress is None:
        return None
    path = Path(progress)
    saved = {"path": str(path)}
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return {**saved, "stage": "no_checkpoint_published"}
    except OSError:
        return {**saved, "stage": "unreadable_checkpoint"}
    saved["sha256"] = hashlib.sha256(raw).hexdigest()
    try:
        data = json.loads(raw)
        development = len(data["development"])
        replay = data.get("storage", {}).get("calibration_replay")
        training = len(replay["measurements"]) if replay else 0
    except (KeyError, TypeError, ValueError, AttributeError):
        return {**saved, "stage": "unreadable_checkpoint"}
    if replay:
        stage = "calibration_replayed" if replay.get("complete") else "calibration_replay"
    elif data.get("complete"):
        stage = "development_measured"
    elif development or "cold" in data:
        stage = "development"
    elif "threads" in data:
        stage = "models_loaded"
    else:
        stage = "before_first_model_measurement"
    return {**saved, "stage": stage, "development_cases": development, "calibration_cases": training}


def run_development_worker(command, output, progress, storage):
    """Publish a native report, or record a Linux worker killed before completing it."""
    environment = {**os.environ, "HF_HUB_OFFLINE": "1"}
    if sys.platform != "linux":
        return subprocess.call(command, env=environment)
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    # The parent alone publishes this run. A kill while the child serializes a
    # large report must not leave a partial JSON file at the final destination.
    with TemporaryDirectory(dir=target.parent) as staging:
        child_report = Path(staging) / "development.json"
        with subprocess.Popen([*command, "--output", str(child_report)], env=environment) as worker:
            try:
                _, status, usage = os.wait4(worker.pid, 0)
            except BaseException:
                worker.kill()
                raise
            worker.returncode = os.waitstatus_to_exitcode(status)
        if worker.returncode >= 0:
            if worker.returncode == 0 and not child_report.is_file():
                raise RuntimeError("The native worker exited successfully without a report")
            # Only successful measurements and completed ineligible trials publish
            # final reports. An ordinary exception can leave a partial staged file.
            if worker.returncode in (0, 2) and child_report.is_file():
                os.link(child_report, target)  # Same filesystem, exclusive publication.
            return worker.returncode
        number = -worker.returncode
        code = 128 + number
        try:
            name = signal.Signals(number).name
        except ValueError:
            name = signal.strsignal(number)  # Linux can also deliver an unnamed real-time signal.
        receipt = {"schema": "corroboration-interrupted-worker-v1", "complete": False,
                   "qwen_storage": storage, "observed_at": datetime.now(UTC).isoformat(),
                   "child_returncode": worker.returncode, "signal_number": number,
                   "signal_name": name, "exit_status": code,
                   "linux_wait4": {"peak_rss_bytes": usage.ru_maxrss * 1024, "major_faults": usage.ru_majflt,
                                   "minor_faults": usage.ru_minflt},
                   "last_checkpoint": last_checkpoint(progress)}
        interrupted = Path(staging) / "interrupted.json"
        write_new(str(interrupted), receipt)
        os.link(interrupted, target)
        return code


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
    dev.add_argument("--qwen-storage", choices=("mapped", "pread"), default="mapped")
    dev.add_argument("--progress", type=Path, help="Optional distinct, new native measurement checkpoint")
    dev.add_argument("--process-start-ns", type=int, help=argparse.SUPPRESS)
    options = parser.parse_args()
    if Path(options.output).exists():
        parser.error("Select a new report path")
    if options.action == "calibrate":
        result = calibrate()
    else:
        if options.progress and (options.progress.exists() or options.progress.resolve() == Path(options.output).resolve()):
            parser.error("Select a distinct, new progress path")
        if options.process_start_ns is None:
            args = [sys.executable, "-m", "scripts.corroboration_trial", *sys.argv[1:],
                    "--process-start-ns", str(time.monotonic_ns())]
            raise SystemExit(run_development_worker(args, options.output, options.progress, options.qwen_storage))
        if options.qwen_storage == "pread" and hashlib.sha256(Path(options.calibration).read_bytes()).hexdigest() != (
                "f0f3ce046a3396786cdb9db059b24eaa81330cadbd6f22f90184f75ffcc3fdfc"):
            parser.error("The CPU storage experiment requires the registered original calibration receipt")
        frozen = load(options.calibration)
        if frozen != calibrate():
            parser.error("Invalid frozen calibration")
        def checkpoint(report):
            temporary = options.progress.with_name(options.progress.name + ".tmp")
            temporary.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8")
            temporary.replace(options.progress)

        if options.progress:
            write_new(str(options.progress), {"complete": False, "development": []})
        native = native_run(options.qwen_cache, options.xlm_snapshot, frozen["threshold"], options.process_start_ns,
                            qwen_storage=options.qwen_storage, progress=checkpoint if options.progress else None)
        if options.progress:
            checkpoint(native)
        result = summarize_native(frozen, native)
    write_new(options.output, result)
    if options.action == "develop" and options.qwen_storage == "pread" and not result["native"]["storage"]["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
