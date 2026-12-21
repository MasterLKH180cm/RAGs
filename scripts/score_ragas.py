# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["ragas==0.4.4"]
# ///
"""Score a complete rags.evaluate report before and after admission, without a model."""
import argparse
import asyncio
import json
import math
import os
from pathlib import Path
from statistics import fmean


def ids(values):
    if not isinstance(values, list) or len(values) > 1000 or any(
            not isinstance(v, str) or not 1 <= len(v) <= 128 for v in values):
        raise ValueError("Invalid document ID list")
    return list(dict.fromkeys(values))


async def faithfulness(question: str, result: dict, *, judge, timeout_seconds: float = 60) -> float | None:
    """Explicit judge for a reviewed /query result. Refusals never reach the judge."""
    if result.get("supported") is not True or result.get("outcome") == "insufficient_evidence":
        return None
    answer = result.get("answer")
    contexts = [entry["text"] for entry in result["citations"]]
    if (not 1 <= len(contexts) <= 20 or not all(isinstance(v, str) and v.strip()
                                               for v in [question, answer, *contexts])
            or len(question) + len(answer) + sum(map(len, contexts)) > 64_000):
        raise ValueError("Expected a bounded question, answer and evidence")
    os.environ["RAGAS_DO_NOT_TRACK"] = "true"
    from ragas.metrics.collections import Faithfulness
    async with asyncio.timeout(timeout_seconds):
        value = (await Faithfulness(llm=judge).ascore(
            user_input=question, response=answer, retrieved_contexts=contexts)).value
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("Unscorable response")
    return float(value)


async def score(report: dict) -> dict:
    os.environ["RAGAS_DO_NOT_TRACK"] = "true"
    from ragas.dataset_schema import SingleTurnSample
    from ragas.metrics import IDBasedContextPrecision, IDBasedContextRecall

    precision, recall = IDBasedContextPrecision(), IDBasedContextRecall()
    result = {}
    if not isinstance(report, dict) or not 1 <= len(report) <= 64:
        raise ValueError("Expected one or more retrieval modes")
    for mode, group in report.items():
        rows = group["measurements"]
        if (group["status"] != "available" or group["errors"] or
                not 0 < len(rows) == group["evaluated_cases"] == group["cases"] <= 10000):
            raise ValueError("Score only complete successful evaluations")
        summary = {}
        for phase, key in (("raw", "raw_candidate_document_ids"), ("admitted", "retrieved_document_ids")):
            recalls, precisions = [], []
            for row in rows:
                refs = ids(row["reference_diagnostics"]["reference_document_ids"])
                if not refs:
                    continue
                retrieved = ids(row[key])
                sample = SingleTurnSample(reference_context_ids=refs, retrieved_context_ids=retrieved)
                recalls.append(await recall.single_turn_ascore(sample))
                if retrieved:
                    precisions.append(await precision.single_turn_ascore(sample))
            if not recalls:
                raise ValueError("No labelled positive examples")
            summary[phase] = {"reference_cases": len(recalls), "excluded_without_reference": len(rows)-len(recalls),
                              "empty_retrievals": len(recalls)-len(precisions), "recall": fmean(recalls),
                              "precision_nonempty": fmean(precisions) if precisions else None}
        summary["recall_delta"] = summary["admitted"]["recall"] - summary["raw"]["recall"]
        result[mode] = summary
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    with args.report.open("rb") as stream:
        data = stream.read(16_000_001)
    if len(data) > 16_000_000:
        parser.error("Report too large")
    print(json.dumps(asyncio.run(score(json.loads(data))), allow_nan=False, indent=2))
