# Core regression and measured tokenizer optimization — 2026-12-02

This report records the local source snapshot tested under the separately
committed [optimization specification](OPTIMIZATION_20261202_SPEC.md).
The comparison baseline is **`5f90a7f80f6bc10065aa0c262a6eb95f1bdd23d8`**;
the specification was committed as `96b277c167b12350c19d03f199ee37f86a65d21e`
before implementation. The measured implementation is identified by the content
hashes below. The [November 21 test review](TEST_REVIEW.md) remains a historical
record of its own baseline and results.

**Local result:** 2,819 core cases passed with zero selected skips or failures.
The localized tokenizer change preserves complete chunk plans and stored source
provenance while reducing repeated validation work. Its two fallback counters
show substantial improvement in the measured warm chunking workloads; tiktoken
does not show a material timing improvement. Peak Python allocations are unchanged.

External, browser, deployment and actual model-runtime results are supplied by
the corresponding PR's CI artifacts for its exact commit. This local report
does not establish those gates as passed or imply a model-quality promotion.

## Change and correctness boundary

The production change adds **15 lines in
[rags/tokenization.py](../rags/tokenization.py)**. Previously, each source window
used the generic `_SpanTokenizer._truncate_from` fallback: it copied the remaining
source suffix and passed it to `truncate`, which validated that entire suffix
before selecting a small prefix. At a fixed window budget, this repeated work
grows with both source length and the number of windows.

The three affected backends now override that private method with a bounded
source slice before calling their existing `truncate` implementation:

| Backend | Candidate bound in source characters | Reason the bound preserves the existing output |
| --- | --- | --- |
| `unicode` | `budget` | Each counting unit is one Unicode code point. |
| `utf8_bytes` | `budget` | Every valid source character occupies at least one UTF-8 byte. |
| `tiktoken` | `budget × maximum token byte length` | The maximum comes from the actual encoding vocabulary; this is the same candidate context already used inside `truncate`. |

The complete source still passes Unicode validation before the first window is
yielded, including malformed input beyond that first window. Public counting and
truncation semantics, overlap handling, character offsets, tokenizer identities,
algorithm IDs and index/profile fingerprints are preserved. No content cache or
new dependency is introduced. The already bounded local-artifact tokenizer path
is unchanged.

The regression cases cover multilingual text, combining marks, emoji, high
overlap, literal special-token spellings and early record-limit rejection.
Complete `ChunkPlan` dataclass equality and fingerprint equality are checked
against the previous window path for fixed, recursive, structure and parent-child
chunking with all three affected backends. The benchmark separately loads the
tokenizer implementation from the immutable baseline commit and compares the
canonical SHA-256 of every complete plan.

The [API regression](../tests/test_tokenization_window_api.py) creates an actual
SQLite-backed index through the API using the previous window path, then
reindexes the persisted source with the optimized path. Comparisons are scoped
to each **source revision**: the current chunks match the original content,
offsets, token counts, tokenizer metadata and offline hash embeddings, and the historical
revision remains intact. The cases also check stable index/profile identity,
unchanged-ingestion detection, query citations that match the current source
substring and revision, denied cross-tenant access, removal of stale query
evidence after an update, and deletion through the API. Historical revisions
are retained by design and are not collapsed to make the comparison pass.
These API cases use the offline hash encoder and extractive model; they do not
invoke a trained embedding or generation service.

## Measured workloads and results

The [complete machine-readable report](tokenization-optimization-20261202.json)
contains every timing sample, source and plan digest, tokenizer profile, chunk
configuration and environment field. It was measured on 2026-12-02 with Python
3.12.16 on Linux x86_64. Both versions run the same current `chunk_document`
implementation and deterministic multilingual synthetic source. Only the
tokenizer implementation differs.

All three workloads use fixed chunking with a budget of 256 counting units and
32 overlap units. Each version has one unmeasured parity execution, one warmup
and seven measured executions. Pair order alternates to reduce order effects;
no competing test suite was running during this measurement. The timings cover
complete plan construction. Initialization and correctness hashing are outside
the timed region; operation counting and `tracemalloc` run separately.

| Backend | Source characters | Chunks | Wall p50, baseline → optimized (ms) | Wall p95, baseline → optimized (ms) | Baseline p50 / optimized p50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `unicode` | 160,000 | 715 | 80.66 → 8.39 | 88.93 → 8.78 | 9.61× |
| `utf8_bytes` | 40,000 | 276 | 16.76 → 3.87 | 24.46 → 4.13 | 4.33× |
| `tiktoken` / `cl100k_base` | 80,000 | 243 | 980.55 → 972.76 | 1,054.03 → 985.11 | 1.008×; no material gain |

Each row compares identical input and output within that backend. Source sizes
and counting units differ between rows, so this table does not rank the
backends against one another. With seven samples, the interpolated p95 describes
this run; it is not a production tail-latency guarantee. The approximately 0.8%
tiktoken p50 difference is too small to support a practical speedup claim.

| Backend | Characters passed through `_text`, baseline → optimized | Peak Python allocated bytes, baseline → optimized |
| --- | ---: | ---: |
| `unicode` | 58,319,936 → 1,279,904 | 1,419,360 → 1,419,360 |
| `utf8_bytes` | 5,804,221 → 344,062 | 445,056 → 445,056 |
| `tiktoken` | 16,823,246 → 13,417,665 | 1,600,804 → 1,600,804 |

The work counts sum input lengths across all validation calls during complete
plan construction, including repeated visits; they are not unique source
characters or token counts. They include more work than the preliminary
window-only profile in the specification. All measured complete-plan digests
match the baseline. The peak allocation results support **no peak-memory
improvement claim**; `tracemalloc` also does not measure total process RSS or all
native-library allocations.

This is a warm, in-process, concurrency-one chunking benchmark with synthetic
fixtures. It measures neither cold tokenizer loading nor embedding, database,
network, model inference or end-to-end retrieval throughput. The encoding is
initialized before timing; its first-use asset-loading cost is excluded. It
does not establish retrieval quality, model equivalence, a production SLO, or
performance at other source sizes and concurrency levels.

### Exact measured sources

The baseline is fetched by its full commit SHA; the benchmark fails if that
source is unavailable. It does not silently substitute the working tree.

| Source | SHA-256 |
| --- | --- |
| Baseline `rags/tokenization.py` | `f741db69084fe07b8d221208aecce638c53ad811be5fdd53b3c380855ed3f24e` |
| Optimized `rags/tokenization.py` | `82d43b2ae9255b8953a430583cfc729e0bb62b076d9ed591891f4f97a28ece89` |
| Shared `rags/chunking.py` | `1405478e8c1d5eee68129e4fcc272b6b3a69f9549c05d2e270404799fd830145` |
| `scripts/benchmark_tokenization.py` | `70fd7f76fae50cdb2e50efb22676220a271b95017ac29258dcb3ca12a59a9081` |

## Local regression evidence

| Selection or gate | Measured result |
| --- | --- |
| Unit cases | 1,915 passed |
| Non-external integration cases | 904 passed |
| Unique core cases | **2,819 passed; 0 selected skips, failures or errors** |
| Other collected cases | 88 deliberately deselected: 85 external-resource cases and 3 additional HTTP E2E cases |
| Focused tokenizer, chunking, resource-bound, API and benchmark gate | 144 passed; this is an overlapping subset of the core total |
| Complete production package | 68 Python files, none omitted |
| Line coverage | **85.42193426042984%**, existing floor **80%** |
| Branch coverage | **78.93411665967268%**, existing floor **72%** |

The final inventory collected 2,907 cases. Its raw local outputs are
`reports/testing/optimization-final-inventory.json`,
`reports/testing/optimization-final-junit.xml` and
`reports/testing/optimization-final-coverage.json`. The complete-package coverage
gate passed without new omissions, suppression pragmas or exclusion rules.
Coverage is parent-process core coverage; it does not measure all subprocess
or external-model execution.

The new regression coverage comprises 33 window/resource/complete-plan cases,
3 actual API/revision cases and 18 benchmark CLI/report cases. Six resource-bound
negative controls failed on the previous implementation before the production
change and pass with the bounded windows. The benchmark tests also reject a
mutable baseline reference, unavailable baseline source and invalid workload
arguments. They use the quick fixture for report-contract checks, not as
performance evidence.

The existing [CI workflow](../.github/workflows/ci.yml) retains separate actual
PostgreSQL/pgvector, trained encoder, research-runtime, browser, HTTP and
deployment gates. Cross-project MCP/API/worker validation also requires the
companion Agentic workflow and its matched source revisions. These gates are
outside the core count above. Frozen admission/model-quality evidence remains
separate from runtime checks; this change modifies neither its profiles nor
acceptance thresholds. The tokenizer CI benchmark records exact-output parity
and timing artifacts without treating a noisy speed ratio as a pass threshold.

## Reproduce the checks

From the repository root, install the locked core extras used by these checks:

```bash
uv sync --locked --extra dev --extra pdf --extra mcp --extra vision --extra postgres --extra tokenizers
```

Run the same union of unit and non-external integration cases with explicit
inventory, JUnit and complete-package coverage. CI also runs these disjoint
layers as separate selections with appended coverage.

```bash
uv run --no-sync python -m pytest -q \
  -m "unit or (integration and not external)" --require-no-skips \
  --test-inventory reports/testing/optimization-final-inventory.json \
  --junitxml reports/testing/optimization-final-junit.xml \
  --cov=rags --cov-branch --cov-config=pyproject.toml \
  --cov-report=json:reports/testing/optimization-final-coverage.json
uv run --no-sync python scripts/check_coverage.py \
  --report reports/testing/optimization-final-coverage.json
```

Run the focused behavior and benchmark-contract gate:

```bash
uv run --no-sync python -m pytest -q \
  tests/test_tokenization_window_performance.py \
  tests/test_tokenization_window_api.py \
  tests/test_tokenization_benchmark.py \
  tests/test_tokenization.py tests/test_chunking.py \
  tests/test_chunk_resource_limits.py --require-no-skips
```

Fetch the immutable comparison baseline, including when using a shallow
checkout, and run the full benchmark while other test suites are idle:

```bash
git fetch --no-tags --depth=1 origin 5f90a7f80f6bc10065aa0c262a6eb95f1bdd23d8
uv run --no-sync python scripts/benchmark_tokenization.py \
  --baseline-ref 5f90a7f80f6bc10065aa0c262a6eb95f1bdd23d8 \
  --iterations 7 --warmup 1 \
  --report reports/testing/tokenization-optimization.json
```

Do not use `--quick` to reproduce the published workload: that option reduces
source sizes to one tenth for fast report-contract fixtures. Wall times vary
with hardware and load; exact plan parity and bounded validation work are the
deterministic acceptance criteria. The published JSON is the complete recorded
run rather than a reduced summary.

Check documentation links and patch whitespace:

```bash
uv run --no-sync python scripts/check_readme.py
git diff --check
```
