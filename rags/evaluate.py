"""Repeatable offline evaluation with explicit unavailable-engine reporting.

The synthetic corpus is a regression set, not a production-quality benchmark.
Domain outcomes drive refusal metrics with or without generation. Optional
--admission-profile explicitly selects real scoring; paid generation stays off.
"""
import argparse
import json
import math
import re
import statistics
import tempfile
import time
from collections import Counter
from pathlib import Path

from rags.admission import EvidenceAdmission
from rags.backends import BackendUnavailable
from rags.config import Settings
from rags.providers import Providers
from rags.registry import UPSTREAM_IDS, CapabilityError
from rags.retrieval import MODES, RAGService
from rags.storage import Store, timestamp


def percentile(values, fraction):
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def answer_scores(actual: str, reference: str) -> tuple[float, float]:
    def tokens(text):
        return re.findall(r"[a-z0-9]+|[^\W\x00-\x7f]", text.casefold())
    a, b = tokens(actual), tokens(reference)
    common = sum((Counter(a) & Counter(b)).values())
    f1 = 2 * common / (len(a) + len(b)) if a or b else 1.0
    return float(a == b), f1


def retrieval_metrics(found: list[str], relevant: set[str], k: int) -> dict:
    good = sum(key in relevant for key in found)
    first = next((index + 1 for index, key in enumerate(found) if key in relevant), None)
    dcg = sum(1 / math.log2(index + 2) for index, key in enumerate(found) if key in relevant)
    ideal = sum(1 / math.log2(index + 2) for index in range(min(k, len(relevant))))
    return {"recall_at_k": good / len(relevant), "precision_at_k": good / k,
            "mrr": 1 / first if first else 0.0, "ndcg_at_k": dcg / ideal}


def mean_metrics(rows: list[dict]) -> dict:
    return {name: round(statistics.mean(row[name] for row in rows), 4) if rows else None
            for name in ("recall_at_k", "precision_at_k", "mrr", "ndcg_at_k")}


def refusal_metrics(rows: list[dict]) -> dict:
    negatives = sum(row["unanswerable"] for row in rows)
    positives = len(rows) - negatives
    refused = sum(row["outcome"] == "insufficient_evidence" for row in rows)
    true_refused = sum(row["unanswerable"] and row["outcome"] == "insufficient_evidence" for row in rows)
    false_refused = refused - true_refused
    return {"cases": len(rows), "answerable_cases": positives, "unanswerable_cases": negatives,
            "abstentions": refused, "true_refusals": true_refused, "false_refusals": false_refused,
            "abstention_rate": refused / len(rows) if rows else None,
            "refusal_precision": true_refused / refused if refused else None,
            "refusal_recall": true_refused / negatives if negatives else None,
            "false_refusal_rate": false_refused / positives if positives else None}


REFERENCE_COVERAGE = ("not_applicable", "none", "partial", "complete")
REFERENCE_REMOVAL_CAUSES = ("admission_refusal", "context_budget", "unattributed")


def reference_diagnostics(relevant: set[str], raw_found: list[str], found: list[str], *,
                          outcome: str, refusal_reason: str | None) -> dict:
    """Describe labelled document coverage, never semantic evidence sufficiency."""
    raw = list(dict.fromkeys(raw_found))
    admitted = list(dict.fromkeys(found))
    raw_reference = [key for key in raw if key in relevant]
    admitted_reference = [key for key in admitted if key in relevant]
    admitted_ids = set(admitted_reference)
    removed = [key for key in raw_reference if key not in admitted_ids]
    coverage = ("not_applicable" if not relevant else "none" if not raw_reference
                else "complete" if len(raw_reference) == len(relevant) else "partial")
    cause = None
    if removed:
        cause = "unattributed"
        if outcome == "insufficient_evidence":
            if refusal_reason in {"below_admission_threshold", "model_rejected"}:
                cause = "admission_refusal"
            elif refusal_reason == "context_budget_exhausted":
                cause = "context_budget"
    return {"reference_document_ids": sorted(relevant),
            "raw_reference_document_ids": raw_reference,
            "admitted_reference_document_ids": admitted_reference,
            "missing_raw_reference_document_ids": sorted(relevant - set(raw_reference)),
            "removed_reference_document_ids": removed,
            "raw_reference_coverage": coverage, "reference_removal_cause": cause}


def reference_diagnostic_summary(rows: list[dict]) -> dict:
    coverage = dict.fromkeys(REFERENCE_COVERAGE, 0)
    answerable_refusals = dict.fromkeys(REFERENCE_COVERAGE, 0)
    removals = {cause: {"cases": 0, "document_occurrences": 0} for cause in REFERENCE_REMOVAL_CAUSES}
    for row in rows:
        diagnostic = row["reference_diagnostics"]
        category = diagnostic["raw_reference_coverage"]
        coverage[category] += 1
        if not row["unanswerable"] and row["outcome"] == "insufficient_evidence":
            answerable_refusals[category] += 1
        removed = diagnostic["removed_reference_document_ids"]
        if removed:
            counts = removals[diagnostic["reference_removal_cause"]]
            counts["cases"] += 1
            counts["document_occurrences"] += len(removed)
    return {"scope": "document_id_coverage_only", "cases": len(rows),
            "raw_reference_coverage": coverage,
            "answerable_refusals_by_raw_reference_coverage": answerable_refusals,
            "reference_removals": {"cases": sum(item["cases"] for item in removals.values()),
                                   "document_occurrences": sum(item["document_occurrences"] for item in removals.values()),
                                   "by_cause": removals}}


def _packed_prefixes(service, question: str, result: dict, authorized: dict) -> dict:
    """Reconstruct declared truncated excerpts from the authorized source snapshot."""
    budget = result.get("budget") or {}
    if not budget.get("truncated_ids") or not service.admission.profile or not result["citations"]:
        return {}
    candidates = result["retrieval_diagnostics"]["candidate_ids"]
    if any(key not in authorized for key in candidates):
        return {}
    packed = service._evidence(question, [authorized[key] for key in candidates], result.get("as_of"))
    if (budget.get("included_ids") != packed.included_ids or budget.get("truncated_ids") != packed.truncated_ids
            or budget.get("dropped_ids") != packed.dropped_ids):
        return {}
    return {item.id: item.text for item in packed.items if item.id in packed.truncated_ids}


def _valid_at(source, citation, as_of):
    if any(key not in source or key not in citation or source[key] != citation[key]
           for key in ("valid_from", "valid_to")):
        return False
    valid_from, valid_to = source["valid_from"], source["valid_to"]
    return bool(valid_from) and as_of >= valid_from and (valid_to is None or as_of < valid_to)


def _valid_citation(source: dict | None, citation: dict, packed_prefix: str | None, *, as_of: str | None = None) -> bool:
    if source is None or source["role"] not in {"leaf", "parent"} or source["id"] != citation.get("chunk_id"):
        return False
    if any(source.get(field) != citation.get(field) for field in ("document_id", "revision", "profile_id")):
        return False
    if as_of is not None and not _valid_at(source, citation, as_of):
        # Store.scope returns canonical UTC bounds for local document revisions.
        # A present null end is a verified open interval; an absent end is unknown.
        return False
    start, end = source.get("start_char"), source.get("end_char")
    if "start_char" not in citation or type(citation["start_char"]) is not type(start) or citation["start_char"] != start:
        return False
    text = source["content"]
    if packed_prefix is not None:
        if not packed_prefix or len(packed_prefix) >= len(text) or not text.startswith(packed_prefix):
            return False
        contiguous = type(start) is int and type(end) is int and end - start == len(text)
        end = start + len(packed_prefix) if contiguous else None
        text = packed_prefix
    return (citation.get("text") == text and "end_char" in citation
            and type(citation["end_char"]) is type(end) and citation["end_char"] == end)


def _validate_cases(cases, documents, k):
    if not cases or not documents or not 1 <= k <= 20:
        raise ValueError("Evaluation requires documents, labelled cases and k=1..20")
    identifiers = {doc["id"] for doc in documents}
    for case in cases:
        relevant = case.get("relevant_document_ids")
        if not isinstance(relevant, list) or not set(relevant) <= identifiers:
            raise ValueError("Each case needs valid labelled document IDs")
        if not relevant and not case.get("unanswerable", False):
            raise ValueError("Empty relevance labels require unanswerable=true")


def _validate_citations(case, service, result, citations):
    valid_citations = all_citations = 0
    requested = case.get("options", {}).get("as_of")
    as_of = timestamp(requested) if requested is not None else None
    authorized = {c["id"]: c for c in service.store.scope(
        "evaluation", as_of=as_of,
        filters=case.get("options", {}).get("filters"), include_embeddings=False)}
    prefixes = _packed_prefixes(service, case["question"], result, authorized)
    for citation in citations:
        all_citations += 1
        chunk_id = citation.get("chunk_id")
        valid_citations += (as_of is None or result.get("as_of") == as_of) and _valid_citation(
            authorized.get(chunk_id), citation, prefixes.get(chunk_id), as_of=as_of)
    return valid_citations, all_citations


def _score_answer(generate, result, case, exact, f1s):
    if generate:
        answer = result.get("answer") or ""
        if case.get("reference_answer") is not None and not case.get("unanswerable"):
            em, f1 = answer_scores(answer, str(case["reference_answer"]))
            exact.append(em)
            f1s.append(f1)


def _evidence_decision(result, case, relevant, raw_found, found):
    outcome = result.get("outcome")
    if outcome not in {"success", "insufficient_evidence"}:
        raise ValueError("Query result lacks a valid typed evidence outcome")
    language = case.get("language") or ("zh" if re.search(r"[\u3400-\u9fff]", case["question"]) else "en")
    diagnostic = reference_diagnostics(relevant, raw_found, found, outcome=outcome,
                                       refusal_reason=result["refusal_reason"])
    return {"outcome": outcome, "unanswerable": bool(case.get("unanswerable")),
                      "language": language, "category": case.get("category", "unspecified"),
                      "reference_diagnostics": diagnostic}


def _decision_metrics(decisions):
    def grouped(field):
        groups = {}
        for row in decisions:
            groups.setdefault(row[field], []).append(row)
        return {key: refusal_metrics(groups[key]) for key in sorted(groups)}

    summary = refusal_metrics(decisions)
    summary.pop("cases", None)
    return {**summary, "reference_diagnostics": reference_diagnostic_summary(decisions),
            "refusal_by_language": grouped("language"), "refusal_by_category": grouped("category")}


def _measurement_status(selected, completed, errors):
    if not selected:
        return "not_applicable"
    if not completed:
        return "unavailable"
    return "partial" if errors else "available"


def _evaluate_mode(cases, mode, service, k, generate, admission, progress, reports, admission_profile):
    selected_cases = [c for c in cases if not c.get("modes") or mode in c["modes"]]
    admitted_ranking, raw_ranking, decisions, latency, exact, f1s = [], [], [], [], [], []
    valid_citations = all_citations = 0
    errors, measurements, structured_checks, temporal_checks = [], [], [], []
    for case in selected_cases:
        started = time.perf_counter()
        try:
            if mode in UPSTREAM_IDS or mode == "federated":
                raise CapabilityError("offline_evaluation", "Offline evaluation disables external engines and federation")
            result = service.query("evaluation", case["question"], mode, k, generate,
                                   **case.get("options", {}))
        except (CapabilityError, BackendUnavailable) as exc:
            errors.append({"case": case.get("id", case["question"]), "reason": str(exc),
                           "code": getattr(exc, "code", "requires_backend")})
            continue
        latency.append((time.perf_counter() - started) * 1000)
        citations = result["citations"]
        found = list(dict.fromkeys(c["document_id"] for c in citations))[:k]
        raw_found = list(dict.fromkeys(result["retrieval_diagnostics"]["candidate_document_ids"]))[:k]
        relevant = set(case["relevant_document_ids"])
        if relevant:
            admitted_ranking.append(retrieval_metrics(found, relevant, k))
            raw_ranking.append(retrieval_metrics(raw_found, relevant, k))
        decision = _evidence_decision(result, case, relevant, raw_found, found)
        decisions.append(decision)
        valid, total = _validate_citations(case, service, result, citations)
        valid_citations += valid
        all_citations += total
        if "expected_aggregate" in case:
            actual = result.get("structured_result", {}).get("aggregate") or {}
            structured_checks.append(actual.get("value") == case["expected_aggregate"])
        if "expected_text" in case:
            temporal_checks.append(any(case["expected_text"] in c["text"] for c in citations))
        _score_answer(generate, result, case, exact, f1s)
        measurements.append({"id": case.get("id"), "category": case.get("category", "unspecified"),
                             "language": decision["language"], "raw_candidate_document_ids": raw_found,
                             "retrieved_document_ids": found, "mode_used": result["mode_used"],
                             "reference_diagnostics": decision["reference_diagnostics"],
                             "outcome": decision["outcome"], "refusal_reason": result["refusal_reason"],
                             "supported": result["supported"], "admission": result["admission"],
                             "returned_citation_count": len(citations), "answer_is_null": result["answer"] is None,
                             "budget": result.get("budget"), "usage": result.get("usage")})
        if progress:
            progress(mode, len(measurements) + len(errors), len(selected_cases))
    def mean(values):
        return round(statistics.mean(values), 4) if values else None
    reports[mode] = {
        "status": _measurement_status(selected_cases, latency, errors),
        "cases": len(selected_cases), "evaluated_cases": len(latency), "k": k,
        **mean_metrics(admitted_ranking), "raw_candidates": mean_metrics(raw_ranking),
        "admitted_evidence": mean_metrics(admitted_ranking), "ranking_cases": len(admitted_ranking),
        "mean_latency_ms": mean(latency),
        "p50_latency_ms": round(percentile(latency, .5), 3) if latency else None,
        "p95_latency_ms": round(percentile(latency, .95), 3) if latency else None,
        "answer_exact_match": mean(exact), "answer_token_f1": mean(f1s),
        "answer_metric_reason": None if generate else "Generation disabled",
        "citation_record_validity": valid_citations / all_citations if all_citations else None,
        "citation_records_checked": all_citations, "valid_citation_records": valid_citations,
        "citation_entailment": None,
        "citation_entailment_reason": "Record existence does not measure semantic support",
        "structured_exact_accuracy": mean(structured_checks),
        "temporal_source_accuracy": mean(temporal_checks),
        "structured_cases": len(structured_checks), "temporal_cases": len(temporal_checks),
        **_decision_metrics(decisions),
        "language_assignment": "dataset label, otherwise presence of Han characters",
        "provider_tokens": None, "estimated_cost_usd": None,
        "usage_reason": "Hash/extractive evaluation with optional explicit local admission; no paid provider usage",
        "admission_profile": (admission.profile["profile_id"] if admission and admission.profile else admission_profile),
        "latency_scope": "retrieval_and_generation" if generate else "retrieval_only",
        "errors": errors, "measurements": measurements,
    }


def run(dataset: dict, modes: list[str], k: int = 5, *, generate: bool = False,
        admission_profile: str | None = None, hybrid_rerank: bool = False, progress=None, admission: EvidenceAdmission | None = None) -> dict:
    if admission is not None and admission_profile:
        raise ValueError("Choose either a profile path or an evaluator-supplied admission policy")
    documents, cases = dataset["documents"], dataset["cases"]
    _validate_cases(cases, documents, k)
    reports = {}
    with tempfile.TemporaryDirectory(prefix="rags-eval-") as directory:
        # The regression harness must not inherit provider credentials, source
        # endpoints, tokenizer settings, or admission profiles from production.
        settings = Settings(db_path=str(Path(directory) / "eval.db"), keys={"evaluation-fixture": "evaluation"},
                            embedding_provider="local", model_provider="extractive", openai_key="",
                            openai_base_url="https://api.openai.com/v1", embedding_model="text-embedding-3-small",
                            chat_model="", anthropic_key="", anthropic_model="",
                            admission_policy="calibrated_required" if admission_profile else "compatibility",
                            admission_profile=admission_profile, hybrid_rerank=hybrid_rerank)
        service = RAGService(Store(settings.db_path), Providers(settings))
        if admission is not None:
            service.admission = admission
        for doc in documents:
            service.ingest("evaluation", doc["title"], doc["text"], doc.get("source", "evaluation"),
                           metadata=doc.get("metadata"), document_id=doc["id"],
                           **{key: doc[key] for key in ("rows", "valid_from", "valid_to", "chunking", "tokenizer", "index_features") if key in doc})
        for mode in modes:
            _evaluate_mode(cases, mode, service, k, generate, admission, progress, reports, admission_profile)
    return reports


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--mode", choices=[*MODES, "all"], default="all")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--admission-profile", help="Explicit frozen local scorer profile; default baseline disables admission models")
    args = parser.parse_args()
    if not 1 <= args.k <= 20:
        parser.error("--k must be 1..20")
    dataset = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    modes = list(MODES) if args.mode == "all" else [args.mode]
    print(json.dumps(run(dataset, modes, args.k, generate=args.generate, admission_profile=args.admission_profile), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
