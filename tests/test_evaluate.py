import json
from pathlib import Path

import pytest

from rags.evaluate import reference_diagnostic_summary, reference_diagnostics, run


def test_labelled_retrieval_evaluation_is_repeatable(monkeypatch):
    monkeypatch.setenv("RAGS_ENV", "test")
    path = Path(__file__).resolve().parents[1] / "examples" / "eval_baseline.json"
    data = json.loads(path.read_text())
    result = run(data, ["sparse", "hybrid", "adaptive"], k=3)
    for name in ["sparse", "hybrid"]:
        report = result[name]
        assert report["cases"] == 3
        assert 0 <= report["recall_at_k"] <= 1
        assert 0 <= report["mrr"] <= 1
    assert result["sparse"]["recall_at_k"] >= 0.66
    assert result["adaptive"]["status"] == "unavailable"
    assert result["adaptive"]["recall_at_k"] is None
    assert result["adaptive"]["errors"]


def test_answer_metrics_and_unanswerable_cases(monkeypatch):
    monkeypatch.setenv("RAGS_ENV", "test")
    from rags.evaluate import answer_scores
    assert answer_scores("30 minutes", "30 minutes") == (1.0, 1.0)
    assert answer_scores("30 minutes plus unrelated words", "30 minutes")[1] < 1
    report = run({"documents": [{"id": "alpha", "title": "Alpha", "text": "Alpha facts"}],
                  "cases": [{"id": "no-answer", "question": "Missing zeppelin wings?",
                             "relevant_document_ids": [], "unanswerable": True}]}, ["sparse"], generate=True)
    assert report["sparse"]["evaluated_cases"] == 1
    assert report["sparse"]["refusal_recall"] == 1
    assert report["sparse"]["citation_entailment"] is None


def test_v02_labelled_categories_and_exact_mechanisms(monkeypatch):
    monkeypatch.setenv("RAGS_ENV", "test")
    path = Path(__file__).resolve().parents[1] / "examples" / "eval_v02.json"
    data = json.loads(path.read_text())
    assert len(data["cases"]) >= 30
    assert {c["category"] for c in data["cases"]} == {
        "lexical", "semantic", "multi_hop", "structured", "temporal", "no_answer"}
    result = run(data, ["structured", "temporal", "sparse"], k=3, generate=True)
    assert result["structured"]["structured_exact_accuracy"] == 1
    assert result["temporal"]["temporal_source_accuracy"] == 1
    assert all(r["citation_record_validity"] == 1 for r in result.values())
    assert result["sparse"]["recall_at_k"] >= .65
    assert result["sparse"]["citation_entailment"] is None


def test_offline_evaluation_never_uses_configured_external_engines(monkeypatch):
    monkeypatch.setenv("RAGS_ENV", "test")
    monkeypatch.setenv("RAGS_SOURCES_JSON", json.dumps({"remote": {
        "url": "http://forbidden.invalid", "tenant_keys": {"evaluation": "fixture"}}}))
    monkeypatch.setenv("RAGS_RESEARCH_BACKENDS_JSON", json.dumps({"lightrag": {
        "url": "http://forbidden.invalid", "tenant_tokens": {"evaluation": "fixture"}}}))
    def forbidden(*args, **kwargs):
        raise AssertionError("Offline evaluation must not open an HTTP client")
    monkeypatch.setattr("httpx.Client", forbidden)
    data = {"documents": [{"id": "alpha", "title": "Alpha", "text": "Alpha facts"}],
            "cases": [{"question": "Alpha facts?", "relevant_document_ids": ["alpha"]}]}
    result = run(data, ["hybrid", "federated", "lightrag", "colbert"])
    assert result["hybrid"]["status"] == "available"
    for mode in ("federated", "lightrag", "colbert"):
        assert result[mode]["status"] == "unavailable"
        assert result[mode]["errors"][0]["code"] == "offline_evaluation"
        assert result[mode]["reference_diagnostics"]["cases"] == 0


@pytest.mark.unit
@pytest.mark.parametrize(("relevant", "raw", "found", "coverage", "missing", "removed"), [
    (set(), ["other"], [], "not_applicable", [], []),
    ({"a"}, [], [], "none", ["a"], []),
    ({"a"}, ["other"], [], "none", ["a"], []),
    ({"a", "b"}, ["a", "other", "a"], ["a", "a"], "partial", ["b"], []),
    ({"a", "b"}, ["b", "other", "a", "b"], ["a"], "complete", [], ["b"]),
])
def test_reference_coverage_counts_unique_document_ids(relevant, raw, found, coverage, missing, removed):
    diagnostic = reference_diagnostics(relevant, raw, found, outcome="success", refusal_reason=None)
    assert diagnostic["reference_document_ids"] == sorted(relevant)
    assert diagnostic["raw_reference_document_ids"] == list(dict.fromkeys(key for key in raw if key in relevant))
    assert diagnostic["admitted_reference_document_ids"] == list(dict.fromkeys(key for key in found if key in relevant))
    assert diagnostic["raw_reference_coverage"] == coverage
    assert diagnostic["missing_raw_reference_document_ids"] == missing
    assert diagnostic["removed_reference_document_ids"] == removed
    assert diagnostic["reference_removal_cause"] == ("unattributed" if removed else None)


@pytest.mark.unit
@pytest.mark.parametrize(("outcome", "reason", "cause"), [
    ("insufficient_evidence", "below_admission_threshold", "admission_refusal"),
    ("insufficient_evidence", "model_rejected", "admission_refusal"),
    ("insufficient_evidence", "context_budget_exhausted", "context_budget"),
    ("insufficient_evidence", "no_candidates", "unattributed"),
    ("success", None, "unattributed"),
    ("success", "below_admission_threshold", "unattributed"),
])
def test_reference_removal_requires_an_observed_refusal_cause(outcome, reason, cause):
    diagnostic = reference_diagnostics({"a"}, ["a"], [], outcome=outcome, refusal_reason=reason)
    summary = reference_diagnostic_summary([
        {"outcome": outcome, "unanswerable": False, "reference_diagnostics": diagnostic},
    ])
    assert diagnostic["reference_removal_cause"] == cause
    assert summary["reference_removals"]["cases"] == 1
    assert summary["reference_removals"]["document_occurrences"] == 1
    assert summary["reference_removals"]["by_cause"][cause] == {"cases": 1, "document_occurrences": 1}
    assert sum(summary["answerable_refusals_by_raw_reference_coverage"].values()) == int(outcome == "insufficient_evidence")


@pytest.mark.integration
@pytest.mark.parametrize("generate", [False, True])
def test_evaluation_separates_retrieval_coverage_from_admission_refusals(monkeypatch, generate):
    """Actual retrieval/admission control flow; fixed scores are not model-quality evidence."""
    from rags.admission import PassageScores

    monkeypatch.setenv("RAGS_ENV", "test")
    calls = []

    class RefusalScorer:
        def verify(self, profile):
            assert profile["scorer"]["model"] == "Qwen/Qwen3-1.7B"

        def score(self, question, passages):
            calls.append((question, passages))
            return PassageScores(tuple(-100.0 for _ in passages), (), tuple(10 for _ in passages))

    path = Path(__file__).resolve().parents[1] / "profiles" / "admission-qwen-v03.json"
    identity = json.loads(path.read_text())["scorer"]

    def refusal_scorer(model, revision, cache_dir, *, prompt_sha256):
        assert (model, revision, prompt_sha256) == (identity["model"], identity["revision"], identity["prompt_sha256"])
        return RefusalScorer()

    monkeypatch.setattr("rags.admission.scorer_for", refusal_scorer)
    data = {"documents": [
        {"id": "copper", "title": "Copper", "text": "Copper is the first fixture material."},
        {"id": "zinc", "title": "Zinc", "text": "Zinc is the second fixture material."},
    ], "cases": [
        {"id": "available", "question": "Copper?", "relevant_document_ids": ["copper"]},
        {"id": "miss", "question": "Copper?", "relevant_document_ids": ["zinc"]},
        {"id": "partial", "question": "Copper?", "relevant_document_ids": ["copper", "zinc"]},
        {"id": "no-answer", "question": "Copper?", "relevant_document_ids": [], "unanswerable": True},
    ]}
    report = run(data, ["sparse"], k=1, generate=generate, admission_profile=str(path))["sparse"]
    assert len(calls) == 4
    assert report["false_refusals"] == 3 and report["true_refusals"] == 1
    diagnostic = report["reference_diagnostics"]
    assert diagnostic["scope"] == "document_id_coverage_only"
    assert diagnostic["cases"] == report["evaluated_cases"] == 4
    assert diagnostic["raw_reference_coverage"] == {"not_applicable": 1, "none": 1, "partial": 1, "complete": 1}
    assert diagnostic["answerable_refusals_by_raw_reference_coverage"] == {
        "not_applicable": 0, "none": 1, "partial": 1, "complete": 1,
    }
    assert diagnostic["reference_removals"] == {
        "cases": 2, "document_occurrences": 2,
        "by_cause": {"admission_refusal": {"cases": 2, "document_occurrences": 2},
                     "context_budget": {"cases": 0, "document_occurrences": 0},
                     "unattributed": {"cases": 0, "document_occurrences": 0}},
    }
    rows = {row["id"]: row for row in report["measurements"]}
    assert all(row["raw_candidate_document_ids"] == ["copper"] for row in rows.values())
    assert all(row["retrieved_document_ids"] == [] for row in rows.values())
    assert rows["miss"]["reference_diagnostics"]["removed_reference_document_ids"] == []
    assert rows["partial"]["reference_diagnostics"]["missing_raw_reference_document_ids"] == ["zinc"]


@pytest.mark.unit
def test_frozen_qwen_report_has_reproducible_reference_attribution():
    """Read historical records only; no inference, retuning, or artifact rewrite."""
    root = Path(__file__).resolve().parents[1]
    recorded = json.loads((root / "reports" / "admission-verification-qwen-v03.json").read_text())
    dataset = json.loads((root / "examples" / "eval_v02.json").read_text())
    cases = {case["id"]: case for case in dataset["cases"]}
    for generation in ("generate_false", "generate_true"):
        report = recorded["regression"][generation]["hybrid"]
        rows = []
        for measurement in report["measurements"]:
            case = cases[measurement["id"]]
            diagnostic = reference_diagnostics(
                set(case["relevant_document_ids"]), measurement["raw_candidate_document_ids"],
                measurement["retrieved_document_ids"], outcome=measurement["outcome"],
                refusal_reason=measurement["refusal_reason"],
            )
            rows.append({"id": measurement["id"], "outcome": measurement["outcome"],
                         "unanswerable": bool(case.get("unanswerable")), "reference_diagnostics": diagnostic})
        summary = reference_diagnostic_summary(rows)
        assert summary["raw_reference_coverage"] == {"not_applicable": 4, "none": 3, "partial": 0, "complete": 17}
        assert summary["answerable_refusals_by_raw_reference_coverage"] == {
            "not_applicable": 0, "none": 2, "partial": 0, "complete": 3,
        }
        assert sum(summary["answerable_refusals_by_raw_reference_coverage"].values()) == report["false_refusals"]
        assert {row["id"] for row in rows if row["reference_diagnostics"]["raw_reference_coverage"] == "none"} == {
            "semantic-01", "semantic-03", "semantic-06",
        }
        assert {row["id"] for row in rows if row["reference_diagnostics"]["reference_removal_cause"] == "admission_refusal"} == {
            "semantic-05", "multi_hop-01", "multi_hop-02",
        }
        assert summary["reference_removals"]["cases"] == 3
        assert summary["reference_removals"]["document_occurrences"] == 5
        assert summary["reference_removals"]["by_cause"]["admission_refusal"] == {"cases": 3, "document_occurrences": 5}


@pytest.mark.integration
@pytest.mark.parametrize("partial_source_span", [False, True])
def test_evaluation_verifies_prefix_and_offsets_of_real_budget_truncated_citation(monkeypatch, partial_source_span):
    from functools import partial

    from rags import evaluate
    from rags.admission import PassageScores

    profile = Path(__file__).resolve().parents[1] / "profiles" / "admission-qwen-v03.json"
    monkeypatch.setattr(evaluate, "Settings", partial(evaluate.Settings, context_budget=650,
                                                      output_budget=128, envelope_budget=64))
    evidence = []

    class AcceptScorer:
        def verify(self, profile):
            pass

        def score(self, question, passages):
            evidence.extend(passages)
            return PassageScores(tuple(20. for _ in passages), (), tuple(map(len, passages)))

    monkeypatch.setattr("rags.admission.scorer_for", lambda *args, **kwargs: AcceptScorer())
    ingest = evaluate.RAGService.ingest
    def ingest_profile(self, *args, **kwargs):
        result = ingest(self, *args, **kwargs)
        if partial_source_span:
            # Legacy source intervals may retain a known start without a verified end.
            with self.store.connect() as db:
                db.execute("UPDATE chunks SET end_char = NULL WHERE role = 'leaf'")
        return result
    monkeypatch.setattr(evaluate.RAGService, "ingest", ingest_profile)
    query = evaluate.RAGService.query
    outputs = []
    def record_query(self, *args, **kwargs):
        response = query(self, *args, **kwargs)
        outputs.append(response)
        return response
    monkeypatch.setattr(evaluate.RAGService, "query", record_query)

    body = "工廠使用 copper 標籤。 " * 80
    data = {"documents": [{"id": "copper", "title": "Copper", "text": body,
                           "chunking": {"strategy": "fixed", "max_tokens": 4096, "overlap_tokens": 0}}],
            "cases": [{"id": "tags", "question": "copper?", "relevant_document_ids": ["copper"]}]}
    report = run(data, ["sparse"], k=1, generate=True, admission_profile=str(profile))["sparse"]
    response, = outputs
    citation, = response["citations"]
    assert response["budget"]["truncated_ids"] == [citation["chunk_id"]]
    assert citation["text"] == evidence[0] and body.startswith(citation["text"]) and len(citation["text"]) < len(body)
    assert citation["start_char"] == 0
    assert citation["end_char"] == (None if partial_source_span else len(citation["text"]))
    assert report["valid_citation_records"] == report["citation_records_checked"] == 1


@pytest.mark.unit
def test_citation_validator_rejects_modified_text_offsets_and_unsupported_truncation():
    from rags.evaluate import _valid_citation

    source = {"id": "c", "document_id": "d", "revision": "r", "profile_id": "p", "role": "leaf",
              "content": "開門 at noon", "start_char": 10, "end_char": 20}
    excerpt = "開門 at"
    citation = {"chunk_id": "c", "document_id": "d", "revision": "r", "profile_id": "p",
                "text": excerpt, "start_char": 10, "end_char": 15}
    assert _valid_citation(source, citation, excerpt)
    assert not _valid_citation(source, citation, None)
    assert not _valid_citation(source, citation, "門 at")
    for changes in ({"text": "開人 at"}, {"text": "門 at", "start_char": 11},
                    {"text": "開門", "end_char": 12}, {"end_char": 20}, {"end_char": None},
                    {"end_char": 15.0}, {"start_char": None}, {"document_id": "other"},
                    {"revision": "old"}, {"profile_id": "new"}, {"chunk_id": "other"}):
        assert not _valid_citation(source, citation | changes, excerpt)
    for start, end in ((10, None), (None, 20), (None, None), (10, 50)):
        partial = source | {"start_char": start, "end_char": end}
        returned = citation | {"start_char": start, "end_char": None}
        assert _valid_citation(partial, returned, excerpt)
        assert not _valid_citation(partial, returned | {"end_char": 15}, excerpt)
        assert not _valid_citation(partial, {k: v for k, v in returned.items() if k != "end_char"}, excerpt)


@pytest.mark.unit
def test_evaluation_requires_truncation_for_the_exact_included_source():
    from types import SimpleNamespace

    from rags.evaluate import _packed_prefixes
    from rags.tokenization import ContextItem

    packed = SimpleNamespace(items=[ContextItem("c", "retained")], included_ids=["c"],
                             truncated_ids=["c"], dropped_ids=["d"])
    service = SimpleNamespace(admission=SimpleNamespace(profile={"threshold": .8}),
                              _evidence=lambda *args: packed)
    budget = {"included_ids": ["c"], "truncated_ids": ["c"], "dropped_ids": ["d"]}
    result = {"budget": budget, "citations": [{"chunk_id": "c"}],
              "retrieval_diagnostics": {"candidate_ids": ["c", "d"]}}
    authorized = {"c": {"id": "c"}, "d": {"id": "d"}}
    assert _packed_prefixes(service, "question", result, authorized) == {"c": "retained"}
    for change in ({"truncated_ids": ["d"]}, {"truncated_ids": []}, {"included_ids": []}, {"dropped_ids": []}):
        assert not _packed_prefixes(service, "question", result | {"budget": budget | change}, authorized)
    assert not _packed_prefixes(service, "question", result, {"d": {"id": "d"}})


@pytest.mark.unit
def test_explicit_snapshot_requires_authoritative_half_open_revision_bounds():
    from rags.evaluate import _valid_citation
    from rags.storage import timestamp

    began, ended = map(timestamp, ("2024-01-01T00:00:00Z", "2024-02-01T00:00:00Z"))
    source = {"id": "c", "document_id": "d", "role": "leaf", "content": "blue",
              "revision": "r", "profile_id": "p", "start_char": 0, "end_char": 4,
              "valid_from": began, "valid_to": ended}
    citation = {k: source[k] for k in ("document_id", "revision", "profile_id", "start_char", "end_char",
                                       "valid_from", "valid_to")} | {"chunk_id": "c", "text": "blue"}
    assert _valid_citation(source, citation, None, as_of=began)
    assert not _valid_citation(source, citation, None, as_of=timestamp("2023-12-31T23:59:59.999999Z"))
    assert _valid_citation(source, citation, None, as_of=timestamp("2024-01-31T23:59:59.999999Z"))
    assert not _valid_citation(source, citation, None, as_of=ended)
    assert _valid_citation(source | {"valid_to": None}, citation | {"valid_to": None}, None, as_of=ended)
    for bound in ("valid_from", "valid_to"):
        missing = {k: v for k, v in citation.items() if k != bound}
        assert not _valid_citation(source, missing, None, as_of=began)
        assert not _valid_citation(source, citation | {bound: None}, None, as_of=began)
        assert _valid_citation(source, missing, None)
    assert not _valid_citation(source | {"valid_to": None},
                               {k: v for k, v in citation.items() if k != "valid_to"}, None, as_of=began)


@pytest.mark.integration
@pytest.mark.parametrize("mutation", ["none", "remove_end", "wrong_start", "wrong_snapshot"])
def test_temporal_query_evaluation_checks_reported_validity_and_requested_instant(monkeypatch, mutation):
    from rags import evaluate

    query = evaluate.RAGService.query
    def observed(self, *args, **kwargs):
        result = query(self, *args, **kwargs)
        citation, = result["citations"]
        if mutation == "remove_end":
            del citation["valid_to"]
        elif mutation == "wrong_start":
            citation["valid_from"] = "2020-01-01T00:00:00.000000+00:00"
        elif mutation == "wrong_snapshot":
            result["as_of"] = "2030-01-01T00:00:00.000000+00:00"
        return result
    monkeypatch.setattr(evaluate.RAGService, "query", observed)
    data = {"documents": [{"id": "policy", "title": "Policy", "text": "copper label", "valid_from": "2024-01-01T00:00:00Z"}],
            "cases": [{"id": "at-start", "question": "copper?", "options": {"as_of": "2024-01-01T08:00:00+08:00"},
                       "relevant_document_ids": ["policy"]}]}
    report = run(data, ["temporal"], k=1, generate=True)["temporal"]
    assert report["citation_records_checked"] == 1 and report["valid_citation_records"] == int(mutation == "none")


@pytest.mark.integration
def test_generation_modes_score_identical_passages_after_revision_ids_change(monkeypatch):
    from itertools import count

    from rags.admission import EvidenceAdmission

    monkeypatch.setenv("RAGS_ENV", "test")
    data = json.loads((Path(__file__).resolve().parents[1] / "examples" / "eval_v02.json").read_text())
    data["cases"] = [case for case in data["cases"] if case["id"] == "multi_hop-04"]
    modes = ["hybrid", "structured", "temporal"]
    passages = []

    class Capture(EvidenceAdmission):
        def assess(self, question, chunks, **kwargs):
            passages.append([chunk["content"] for chunk in chunks])
            return super().assess(question, chunks, **kwargs)

    for generate, identifiers in [(False, count()), (True, count(10000, -1))]:
        # Reverse every opaque ID ordering, without changing any candidate text.
        monkeypatch.setattr("rags.ingestion._identifier", lambda *_, ids=identifiers: f"{next(ids):032x}")
        reports = run(data, modes, k=3, generate=generate, admission=Capture())
        assert all(report["status"] == "available" for report in reports.values())
    assert len(passages) == 2 * len(modes)
    assert all(len(items) == 3 for items in passages)
    assert passages[:len(modes)] == passages[len(modes):]
