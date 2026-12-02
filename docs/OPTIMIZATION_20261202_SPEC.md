# Complete regression and measured optimization — 2026-12-02

Status: specified before implementation.
Baseline: `5f90a7f80f6bc10065aa0c262a6eb95f1bdd23d8`.
Companion baseline: Agentic `6c16d8968e33b1e9e7cfbf13a706929959beb147`.

## Goal and scope

Run the complete supported test layers, correct reproducible defects, and reduce
measured work without changing retrieval semantics, tenant authorization,
citations, model identities, tokenizer profiles, or frozen quality criteria.
Use synthetic public fixtures and offline/local services. Actual external
models, PostgreSQL/pgvector, browser and deployment gates remain explicit CI
requirements; deselection is never counted as execution.

## O-RAG-01: remove repeated full-suffix token-window work

A read-only operation-count profile found that `_SpanTokenizer._truncate_from`
repeatedly slices and validates the whole remaining source. With 160,000 Unicode
characters and 715 windows, `_text` processed 57,771,360 characters. This is an
algorithmic-work observation, not a wall-time performance result.

- Validate the complete source before producing any windows, including invalid
  Unicode beyond the first window.
- Limit per-window candidate work using a backend-specific, justified bound.
  Preserve the old truncation, overlap, source-offset and token-count behavior
  exactly for Unicode, UTF-8-byte and tiktoken backends.
- Do not rely on an assumed characters-per-token average. A tiktoken bound must
  follow its actual encoding vocabulary and preserve prefix behavior.
- Do not add document-content caches or weaken per-request token budgets.
- Add adversarial/multilingual parity tests against the baseline algorithm and
  actual chunk-plan/source paths. Tests must exercise boundaries and provenance,
  not merely duplicate the optimized implementation.
- Add a reproducible benchmark with workload sizes, tokenizer identity,
  operation counts and before/after timings. Use identical inputs and report
  warm/cold behavior explicitly. Measure timing without competing pytest jobs;
  do not claim model-inference, PostgreSQL or production throughput improvement
  from a local tokenizer microbenchmark.

## O-RAG-02: independent correctness and resilience review

Review the new least-privilege MCP integration and affected tokenization paths.
Require a concrete reproducer before widening a change. Preserve auth before
retrieval, provider contracts, source revisions, deletion and tenant isolation.
Record any additional defect and its acceptance contract in this specification
before changing production behavior.

## O-RAG-03: acceptance and evidence

- Run disjoint unit and non-external integration selections with strict
  inventory/JUnit evidence and zero selected skips/xfails.
- Measure the complete production package. Retain the existing 80% line and
  72% branch floors, with no new omissions or suppression rules.
- Retain actual PostgreSQL/pgvector, trained encoders, research runtime,
  browser, HTTP, deployment and cross-project MCP/workflow CI checks.
- Preserve the distinction between frozen model-quality evidence and functional
  runtime checks; no threshold/profile promotion is implied by green CI.
- Run required lint, documentation validation, locked-dependency and source
  consistency checks. Publish a dated review and bounded machine-readable
  benchmark evidence with exact source revisions and measurement limitations.
- Request code review using only `@codex review`; resolve actionable findings,
  verify the final PR head and required CI, then merge the tested source.
