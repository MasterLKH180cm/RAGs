# Quality release specification

## Acceptance contract

1. Run the published Qwen generation artifact on CPU with locally bound
   inference, hash validation, synthetic cases and no production credentials.
   Measure both candidate and baseline on unseen prompts. Do not promote an
   optimization on a tie. Keep frozen admission separate and enforce its
   existing thresholds. A failed quality gate remains a failed gate.
2. Score cited answers and unsupported statements automatically. Refusals,
   unavailable judges, and invalid predictions are distinct outcomes.
3. Support versioned planner instructions and rollback by immutable selection.
   Resolve the tenant before looking up any version. Snapshot the resolved
   version. Policy and approval checks remain authoritative.
4. Branch a read-only DAG from completed dependencies in a new run. Recheck
   the current policy and isolate the source run. Do not carry credentials,
   effects or approvals. Bound parallel subgraphs and use the ordinary queue.
5. Provide a LangGraph adapter and a portable, independently installable
   cross-service contract with no required hosted tooling.
6. Inspect tracked sources, dependency locks and configuration. Separate
   automated findings from verified defects. Split large modules by ownership,
   preserve public imports, and run regression, process and CI checks.

Acceptance evidence and limitations are recorded alongside the release.

## Reproduce the local model experiment

Use a dedicated Python 3.12 environment and a loopback llama.cpp b12631
server. Verify Qwen/Qwen3-1.7B-GGUF revision
`90862c4b9d2787eaed51d12237eafdfe7c5f6077`, file `Qwen3-1.7B-Q8_0.gguf`,
SHA-256 `061b54daade076b5d3362dac252678d17da8c68f07560be70818cace6590cb1a`.
Use synthetic examples only. Keep hosted tracing disabled.

```sh
llama-server --model Qwen3-1.7B-Q8_0.gguf --alias qwen/Qwen3-1.7B \
  --host 127.0.0.1 --port 18081 --ctx-size 8192 --parallel 1 --threads 4 \
  --n-gpu-layers 0 --no-webui --reasoning off --jinja --temp 0 --seed 42
```

In another shell run `uv run --script scripts/evaluate_faithfulness.py`.
Ragas classifies three supported and three contradictory synthetic answers
in English and Chinese. The CLI fails on incomplete or incorrect scoring.
The first run hit one 60 s timeout. The CPU test now allows 150 s per row,
with the helper's 60 s default retained. The [repeat run](qwen-faithfulness.json)
classified 6/6 correctly and excluded one refusal. The unsupported fraction
is one minus the judge's faithfulness score. It cannot measure general
accuracy or provide a production hallucination rate.

The calibrated admission classifier has a separate release gate. Use
`full_admission_benchmark` on manual dispatch or put `[full-admission]` in
a same-repository PR description before pushing. The latter runs the full
grounded-v1 profile on subsequent updates. Remove the marker after the run.
Keep unapproved profiles off. Never tune against the frozen holdout.

## Code and security review

- Ingestion, hierarchy construction and reindexing live in `rags.ingestion`.
  Structured and upstream evidence checks have distinct paths.
  `rags.benchmark_contracts` owns benchmark input validation. Imports from
  `rags.model_benchmark` remain available. Comparison validation recomputes
  sample metrics and checks warmup coverage separately.
- The byte-identical trace contract in `rags/quality_contracts` follows the
  standalone agentic-system package. Pair revisions in agentic-system CI.
  The default install has no cross-repository or hosted dependency.
- `uv audit --locked` checked 115 core packages. Updated filelock and
  setuptools pins in the isolated environments. `python scripts/audit_research_locks.py`
  checks six research locks against OSV in an independent blocking CI job.
  The [GraphRAG rebuild](GRAPHRAG_DEPENDENCY_BUILD.md) removes the orjson
  release affected by PYSEC-2026-4403 through PYSEC-2026-4406. All six
  [research locks](research-osv-20261221.json) passed the repeat scan.
  The optional Ragas scripts still depend on archived langchain-community.
  Keep these scripts in disposable environments and track the upstream migration.
- Bandit reported no high-severity issues after marking the HippoRAG
  compatibility hash as non-security use. The source collision guard remains.
  Review dynamic SQL fragments (B608) and locally pinned model loading
  (B615) when changing backends. Gitleaks flagged report hashes, public
  model IDs and a development credential in the checkout. Historical
  matches also include example commands. No live credential was confirmed.
- Reproduce static checks with `bandit -r rags scripts tests`,
  `gitleaks git --redact`, `actionlint`, `radon cc rags -s` and
  `vulture rags scripts tests --min-confidence 80`. The sentence runtime
  fixture enforces an external test prerequisite. Retain it.

## Container and static scan boundary

[Trivy image inventory and advisory IDs](container-scan-20261221.json)
records the Linux amd64 inputs on 2026-12-21. Python 3.12 slim had
51 high package findings. The PostgreSQL 17 image with pgvector 0.8.7
had 4 critical and 141 high findings. Critical packages include libxml2,
libsqlite3, zlib and the Go standard library in gosu. Neither tested
Trixie alternative cleared the critical findings. A distribution or
extension upgrade requires a database compatibility and restore test.
Keep database ports private and review patched images before deployment.
The optional telemetry collector has six high findings. Confirm an updated
binary against the authenticated OTLP tests before enabling it.

Recheck each recorded digest with `trivy image --platform linux/amd64 --scanners vuln IMAGE`.
Trivy flagged DS-0026 on the shared image. Compose defines the API probe
at service level. An HTTP probe would be unsuitable for a background worker.
These checks do not cover a production network, mounted secrets or host policy.

Bandit found no high-severity alerts across the package, scripts and tests.
Application medium alerts by rule were B608 (35), B615 (4).
The SQL alerts concern constructed query text. Bind values separately and
review identifier and clause sources on each change. Review findings before
release even when the dependency audit is clean.

Radon measured `_retrieve` at 64 (previously 114), `Settings.from_env`
at 67 (128), and `_validated_comparison_report` at 24 (97). Indexing
and strategy dispatch still warrant further decomposition.
The measurements describe individual functions. They do not imply a
corresponding reduction in total program complexity.
