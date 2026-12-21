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

## Maintainability and service boundaries

Keep one deployable service per repository. RAGs owns ingestion, index selection,
tenant-filtered retrieval and citation provenance. Its built-in agents and
checkpointed templates support standalone knowledge tasks. Agentic System owns
distributed jobs, lease fencing, policy, approvals for side effects and retries.
For a combined deployment, use the Agent worker's authenticated POST /query tool
for evidence. A run has one orchestration owner. Keep separate credentials,
memory scopes, cost accounting and independent server-side validation.

Refactor without changing URLs, authorization, feature defaults, model prompts,
stored data, public SDK entry points or error handling. Check the production
package with Ruff complexity, branch, return and statement limits. Test offline
and with the paired services. Inspect coverage for both lines and branches.

### Choosing an execution path

| Work | Owner in a combined deployment | Standalone behavior |
| --- | --- | --- |
| Document versions, embeddings, ranking, citations | RAGs | Same RAGs API |
| Evidence review and human approval | Agent workflow if part of a larger job | RAGs evidence_review template for a local review |
| Planning, tools, retries, deadlines | Agent worker and durable queue | Native RAGs loop for knowledge tools |
| Conversation and approved observations | RAGs for its own sessions | Never copy to workflow memory implicitly |
| Cross-step memory and checkpoints | Agent workflow namespace | Keep separate from the knowledge index |
| Model credentials and accounting | Each service authorizes and accounts for its own requests | A common model gateway is optional |

For example, a purchase request can retrieve the policy through rag.search,
present the evidence for approval, then invoke the authorized business tool.
The workflow owns the idempotency key and final status. Do not launch a second
RAGs workflow for that same request. A normal knowledge-base question can go
straight to RAGs. Keep both sides of the evidence contract tested, especially
tenant scope, historical cutoffs, refusals and cited source IDs.

### Quality checks

Run the following from the repository root. CI enforces the default Ruff limits
of 10 for cyclomatic complexity, 12 for branches, 6 for returns and 50 for
statements. These are per-function limits. Web routes, model validation and
execution logic can evolve independently.

```sh
uv run --locked --extra dev ruff check rags --select B,SIM,C901,PLR0911,PLR0912,PLR0915,PERF,RET,RUF
```

Start with [request scoping](../rags/retrieval.py), [local ranking](../rags/ranking.py),
[agent tools](../rags/agents/engine.py) and the [review template](../rags/agents/templates.py).
The companion [Agent tools](https://github.com/MasterLKH180cm/agentic-system/blob/master/agentic/tools.py)
consume evidence through HTTP.
