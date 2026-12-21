"""Replay every registered calibration and development passage with the pinned XLM-R reader."""
import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

from rags.admission_eval import write_new
from scripts.corroboration_trial import REFERENCE, ROOT, SPLITS, fixture, reference_rows
from scripts.xlm_span_reader import MAX_WINDOWS, MODEL_ID, REVISION, SNAPSHOT_SHA256, XlmSpanReader


def replay_split(reader, split, source_digest):
    dataset = fixture(split)
    rows = []
    for case, reference in zip(dataset["cases"], reference_rows(split), strict=True):
        for passage, expected in zip(case["passages"], reference["passages"], strict=True):
            result = reader.score(case["question"], passage["text"])
            rows.append({
                "case_id": case["id"], "passage_id": passage["id"], "margin": result.margin,
                "exact": result.margin == expected["span_margin"], "windows": result.windows,
                "truncated": result.truncated, "qwen_abstained": expected["qwen_score"] == 0,
            })
    return summarize_split(dataset, source_digest, rows)


def summarize_split(dataset, source_digest, rows):
    return {
        "fixture_sha256": source_digest, "cases_digest": dataset["cases_digest"]["value"],
        "cases": len(dataset["cases"]), "passages": len(rows), "qwen_abstentions": sum(row["qwen_abstained"] for row in rows),
        "exact_margins": sum(row["exact"] for row in rows), "max_windows": max(row["windows"] for row in rows),
        "truncated_passages": sum(row["truncated"] for row in rows),
        "passed": all(row["exact"] and 1 <= row["windows"] <= MAX_WINDOWS and not row["truncated"] for row in rows),
        "measurements": rows,
    }


def verify_recorded_replay(report):
    """Validate a complete successful receipt using the original source identities and margins."""
    reference_bytes = REFERENCE.read_bytes()
    reference = json.loads(reference_bytes)
    if (reference["revision"] != REVISION or reference["weights_sha256"] != SNAPSHOT_SHA256["model.safetensors"]
            or report.get("schema") != "corroboration-span-replay-v1" or report.get("model_id") != MODEL_ID
            or report.get("revision") != REVISION or report.get("verified_snapshot_sha256") != SNAPSHOT_SHA256
            or report.get("reference_sha256") != hashlib.sha256(reference_bytes).hexdigest()
            or report.get("cpu") != {"intraop": 2, "interop": 2} or report.get("passed") is not True
            or set(report.get("splits", {})) != set(SPLITS)):
        raise ValueError("Invalid XLM-R replay identity or incomplete split inventory")
    lock = (ROOT / "requirements/answerability.txt").read_text(encoding="utf-8").splitlines()
    pinned = dict(line.split("==", 1) for line in lock if line.split("==", 1)[0] in ("torch", "transformers", "tokenizers"))
    if set(pinned) != {"torch", "transformers", "tokenizers"} or report.get("packages") != pinned:
        raise ValueError("Span replay package versions differ from the registered runtime")
    for name in SPLITS:
        dataset = fixture(name)
        checked = report["splits"][name]
        rows = checked["measurements"]
        expected = ((item["id"], source) for item in reference_rows(name) for source in item["passages"])
        for row, (case_id, source) in zip(rows, expected, strict=True):
            if (row["case_id"] != case_id or row["passage_id"] != source["id"]
                    or type(row["margin"]) is not float or row["margin"] != source["span_margin"]
                    or row["qwen_abstained"] is not (source["qwen_score"] == 0) or row["exact"] is not True
                    or type(row["windows"]) is not int or not 1 <= row["windows"] <= MAX_WINDOWS
                    or row["truncated"] is not False):
                raise ValueError(f"Span replay disagrees with source {source['id']}")
        actual = summarize_split(dataset, reference["splits"][name]["source_sha256"], rows)
        if json.dumps(checked, sort_keys=True, allow_nan=False) != json.dumps(actual, sort_keys=True, allow_nan=False):
            raise ValueError(f"Invalid {name} span replay summary")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xlm-snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Select a new report path")
    reference_bytes = REFERENCE.read_bytes()
    reference = json.loads(reference_bytes)
    if reference["revision"] != REVISION or reference["weights_sha256"] != SNAPSHOT_SHA256["model.safetensors"]:
        raise ValueError("The original margins do not identify the pinned XLM-R checkpoint")

    import torch

    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    reader = XlmSpanReader(args.xlm_snapshot)
    splits = {name: replay_split(reader, name, reference["splits"][name]["source_sha256"])
              for name in ("calibration", "development")}
    report = {
        "schema": "corroboration-span-replay-v1", "model_id": MODEL_ID, "revision": REVISION,
        "verified_snapshot_sha256": SNAPSHOT_SHA256, "reference_sha256": hashlib.sha256(reference_bytes).hexdigest(),
        "cpu": {"intraop": torch.get_num_threads(), "interop": torch.get_num_interop_threads()},
        "packages": {name: version(name) for name in ("torch", "transformers", "tokenizers")},
        "passed": all(split["passed"] for split in splits.values()), "splits": splits,
    }
    write_new(args.output, report)
    if not report["passed"]:
        raise SystemExit("XLM-R reference replay failed. See the output report.")


if __name__ == "__main__":
    main()
