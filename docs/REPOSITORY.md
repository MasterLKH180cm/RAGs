# Repository layout and integration record

## Where to work

| Area | Source | Responsibility |
| --- | --- | --- |
| Browser | [frontend](../frontend/) | HTML, CSS and ordered JavaScript files |
| Tests | [tests](../tests/) | Unit, integration and end-to-end checks |
| Automation | [scripts](../scripts/) and [CI](../.github/workflows/ci.yml) | Verifiers, benchmarks and release checks |
| Evidence | [reports](../reports/) | Recorded runs. Historical paths refer to the commit measured. |
| HTTP | [api.py](../rags/api.py) and [admin.py](../rags/admin.py) | Application routes, dashboard and sessions |
| Knowledge | [ingestion.py](../rags/ingestion.py), [retrieval.py](../rags/retrieval.py), [federation.py](../rags/federation.py) | Index, retrieve and combine authorized sources |
| Collections | [collections](../rags/collections/) | Contracts, CLI, API, service, records, storage and ranking |
| Models | [embeddings](../rags/embeddings/) and [providers.py](../rags/providers.py) | Profiles, runtime and provider adapters |
| Agents | [agents](../rags/agents/) | RAG-side orchestration and routing |
| Research | [research](../rags/research/) | Isolated optional retrieval adapters |

The Python SDK remains at `rags.client`. Internal `rags.collection_*` modules
moved to `rags.collections.*`. `rags.embedding_runtime` moved to
`rags.embeddings.runtime`. Use [collection profiles](COLLECTIONS.md#operator-profiles-and-copying-vectors) for selecting approved encoders.

## Acceptance criteria

- Keep a single editable browser source in the top-level `frontend/` directory. Test both the checkout and the installed wheel. Preserve HTTP routes, authentication, feature switches and browser controls.
- Group related backend code by ownership. Keep documented clients, command entry points and public API contracts stable. Retain the original coverage gates and scan all reachable history.
- Merge into the existing default branch `master` without rewriting it. Keep remote branches available for audit.

## Previously integrated snapshots

Each tip below has exactly the same Git tree as the historical mainline commit shown. Join these histories without replaying stale edits over newer code. Compare both commits with `git diff --exit-code` and verify ancestry with `git branch -r --no-merged origin/master` after fetching all remote heads.

| Branch | Tip | Identical mainline snapshot |
| --- | --- | --- |
| `bench/inkling-mini-validation-20261123` | `97d9b76022` | `3620f77` |
| `docs/readme-coverage-flowcharts` | `45434ec15d` | `68d6d7a` |
| `feat/admin-dashboard-otlp-v07` | `791c79153f` | `c6fb2ae` |
| `feat/agent-platform-v08` | `a276d07658` | `2010ea5` |
| `feat/cli-diagnostics-pgvector-perf` | `56da956faf` | `87c55b5` |
| `feat/production-rag-platform` | `442cee6c42` | `76ac10b` |
| `feat/tenant-rbac-oauth2-introspection-v06` | `20b2905c68` | `295cff8` |

## Divergent embedding branch

`055ba29` and the later model selector in #18 started from the same baseline.
Resolve overlapping UI, provider, tokenizer and lockfile changes using the
maintained runtime. Integrate operator profiles, metadata-only discovery, copy
and re-embedding, scoped SQLite reads, transaction cleanup and the bounded
backend cache. Use the current model-specific complete-input validator and
file reader. Legacy runtime recipes and benchmark snapshots remain in the
original parent. The frozen admission datasets and promotion thresholds do
not change. #24 is already an ancestor of the integration branch.
