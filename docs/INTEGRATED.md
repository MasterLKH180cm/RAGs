# Integrated execution and evidence contract

A standalone service retains its existing defaults. Integrated mode delegates
workflow execution, approval, retry and cross-step memory to agentic-system.
RAGs still authenticates the caller, selects the visible revision and scores
evidence. Ordinary direct knowledge queries stay available. The Agent worker
requests evidence with generation disabled and rejects incompatible responses.
No implicit transfer of keys, conversations or model credentials is permitted.

Acceptance requires a real two-service run, successful direct retrieval,
a denied second workflow, a rejected incompatible contract, independent tenant
checks, and the existing standalone, approval, cancellation and trace suites.
Keep the gateway optional, keep separate virtual keys and budgets, and never
add a second scheduler for LangGraph or a second tracing pipeline for LangSmith.


## Deployment and upgrade

| Deployment | Owner | Configuration |
| --- | --- | --- |
| RAGs alone | RAGs | Default standalone mode keeps its agent, approval and memory settings |
| Agent alone | Agent | The default does not require a RAG service to run other tools |
| Shared stack | Agent | The Agent Compose file sets `AI_PLATFORM_MODE=integrated` on both APIs and the worker |

Start a new shared stack from the agentic-system checkout with its sibling
RAGs checkout. Use the revisions tested together in the Agent CI workflow.

```sh
python scripts/bootstrap_compose.py
python scripts/check_compose.py
docker compose up -d --build --wait
python scripts/check_compose.py --live
```

The combined Compose stack uses RAGs API key authentication for the
worker. The OAuth2-only RAGs configuration does not accept these credentials.
Do not mix authentication modes on one instance. The Agent public API can
keep its own authentication settings. Keep administrative credentials out
of the worker environment.

For an existing stack, drain or finish any local RAGs workflows before
switching modes. Keep the existing database and application credentials.
Do not re-run bootstrap over an existing configuration. For each tenant,
create an independent random service token using your secret manager.
Add that token to `RAGS_KEYS_JSON` with its tenant and map it to only
`["evidence"]` in `RAGS_KEY_ROLES_JSON`. The roles map must explicitly cover
every key. Keep the intended roles for the original user keys. Replace the
tenant's `AGENT_RAG_KEYS_JSON` entry and any `AGENT_RAG_API_KEY` fallback
with the new service credential. Remove any previous privileged RAGs token
from the worker. Protect the environment file and roll out all three processes
together. An older server cannot acknowledge the contract. To roll back,
restore the paired versions and configuration after draining jobs. No workflow
state is automatically copied, resumed or deleted by the switch.

## Check the rollout

1. Use an ordinary RAGs credential to check `GET /capabilities`. Expect
   `execution.workflow_owner` to equal `agentic-system` and
   `features.agents` to be false. The RAGs admin UI hides agent controls.
2. Submit a workflow to the Agent API. Inspect the run for one retrieval
   step with contract version 2 and source identifiers from the right tenant.
3. Stop the deployment if the worker sees 403, 409 or a missing contract.
   Check the key mapping, platform mode and pinned revision together.
   Never retry with the administrator key.

## Data flow

For a direct question use the RAGs API. For a workflow the Agent worker
calls `POST /query` with `generate=false`, `X-RAG-Evidence-Contract: 2`
and `X-RAG-Tenant`. The tenant must match the authenticated credential. This interface requires
a dedicated evidence key even if an admin key would otherwise allow queries.
The tenant header can narrow access only. It never establishes identity.
The evidence key cannot list or write documents, run local agents, call
MCP directly, or use strategies that require generation. Use ordinary
hybrid retrieval for agent loops. A separately authorized direct RAGs
caller can still request advanced retrieval. The Agent is the only owner
of checkpoints, retries, tool effects, human decisions and workflow memory.
A rejected retrieval cannot become evidence through later summarization.

The [versioned response schema](../contracts/evidence-v2.schema.json) is tested against live positive
and refusal responses. The consumer also checks version, question, requested
and actual modes, size, historical instant, source identifiers and admission
policy. Treat a rejected contract as a deployment error. Never fall back to
another tenant, a privileged credential or an unversioned response.

The optional `compose.litellm.yaml` overlay uses a common gateway with
separate service keys. Keep budgets and route authorizations per service.
External inference and trace export remain opt-in. A LangGraph host can
submit and observe the durable Agent job. Reuse the existing OpenTelemetry
chain for an optional LangSmith export. Trust incoming trace context only
at a controlled ingress. The Worker health probe checks its own polling
heartbeat, independently of the HTTP API.

## Evidence experiment

Freeze a new search-oriented reader for short requests and prose. Use the
original 48 calibration cases, unchanged 95% retention floor, specificity
first and the midpoint of the winning gap. Run the established holdout and
regression with all 21 correctness and 11 quality gates. Their historical
scores have been seen, so this is regression evidence only. Keep the original
profile intact. Never promote a new default on synthetic results alone.

The search reader failed the negative refusal and admitted recall gates.
Per-passage scoring cannot combine complementary facts. For the next experiment
score the complete ordered JSON array of visible texts in one window. Refuse
oversized inputs rather than silently dropping evidence. Add independent
English and Chinese calibration pairs with complementary and missing facts
to the original split. Preserve disjoint held-out cases and unchanged metrics.
The original qualification suite is a regression suite, not a new blind set.

Both candidates use the same locally pinned Qwen3-1.7B checkpoint.
`qwen-search` keeps the maximum individual margin. `qwen-joint` scores one
JSON array and rejects the entire request with a typed 422 when the complete
input exceeds 1024 model tokens. It cannot admit a truncated multi-source
answer. Lower top_k or use shorter chunks before enabling joint inference.

Reproduce in the pinned admission environment with the model cache populated.
Use a new report path. The evaluator never overwrites a previous measurement.

```sh
python -m rags.verify_admission \
  --profile profiles/admission-qwen-joint-v1.json \
  --holdout examples/admission_holdout_v03.json \
  --regression examples/eval_v02.json \
  --cache-dir "$RAGS_MODEL_CACHE" --report /tmp/verify-joint.json --enforce-quality
```

The joint reader met the refusal checks but hybrid recall at three remained
below target. Evaluate a separate, opt-in local ranking stage on authorized
hybrid candidates. Pick one best semantic match from up to nine distinct
documents, retain the original fusion order for the others and fill with
additional chunks if needed. Keep the frozen reader, gates and data unchanged.

### Local ranking

Set `RAGS_HYBRID_RERANK=true` only in a RAGs process with the pinned CPU
answerability runtime, readable model cache and a verified Qwen profile.
These are optional dependencies. The default Compose image does not install
the model. To reproduce the final reserved-slot run, add `--hybrid-rerank` to the command
above and change its output filename. Set `RAGS_ADMISSION_POLICY=calibrated_required`
and `RAGS_ADMISSION_PROFILE` to the reviewed profile path for enforcement.
Use the same policy and allowlisted profile ID on the Agent. Keep the flag
off until local latency and quality are acceptable.

The ranking pass uses one local forward with no generation or shared request
cache. It sees only the complete question and bounded previews of authorized
documents. If the prompt cannot fit, preserve the original ordering and
record the skip in the trace. Inference errors stop the query. The scores
remain original RRF scores. The admission check sees the selected evidence,
never just the previews. A matching profile identifies the reader. The trace
identifies the separate ranking algorithm and prompt.

### Release boundary

The [separate development set](../reports/admission-development-qwen-joint-v1.json)
retained 10 of 12 positives and refused 7 of 12 negatives with the frozen
joint reader. This is below the [independent development requirements](QWEN_EVIDENCE_V2_SPEC.md)
of 11 and 10 respectively. This test supplies its own passages and does not
measure search ranking. The new blind suite was left untouched. No new
reader is enabled by default or approved for production. Before promotion,
review errors on independent domain data, meet the development requirements
and run the reserved evaluation without revising its criteria. A passing
original regression run alone does not satisfy those requirements.

### Ordering experiment

The first ranking experiment moved the selected document to the front.
[Its raw Recall@3 rose to 95%](../reports/admission-verification-qwen-ranked-v1.json)
but raw MRR fell from 0.80 to 0.6833. Admitted recall fell to 75%.
The final experiment keeps the first k−1 distinct fusion hits unchanged.
Only when the model nominates a document from outside the first k hits
can it fill the last slot. Original documents, admission policy, calibration,
benchmark questions and gates stay fixed. Assess both raw and admitted recall.
No further ranking variants will be selected on this regression suite.

### Frozen regression results

| Profile and ranking | Correctness | Quality | Hybrid admitted Recall@3 without / with generation |
| --- | --- | --- | --- |
| [Grounded reader](../reports/admission-verification-qwen-grounded-v1.json) | 21/21 | 6/11 | 70% / 70% |
| [Search reader](../reports/admission-verification-qwen-search-v1.json) | 21/21 | 8/11 | 70% / 70% |
| [Joint reader](../reports/admission-verification-qwen-joint-v1.json) | 21/21 | 9/11 | 80% / 80% |
| [Joint reader with front promotion (historical)](../reports/admission-verification-qwen-ranked-v1.json) | 21/21 | 9/11 | 75% / 75% |
| [Joint reader with a reserved last slot](../reports/admission-verification-qwen-reserve-v1.json) | 21/21 | 9/11 | 75% / 75% |

The full regression uses 32 holdout questions and 164 retrieval runs.
The reserved-slot method had raw Recall@3 of 95% / 95% before admission.
Only the reserved-slot method is available under the ranking flag.
Both ranking experiments missed the 85% admitted threshold with and without
generation. Keep ranking off for evidence admission. Its raw retrieval
improvement did not survive joint scoring. The best measured admitted
recall here was 80% with the joint reader alone. Do not use this suite to
select another ranking variant or to lower the admission threshold.
The next evaluation should separate errors caused by irrelevant context
from missing evidence on new, independently labeled requests.

### RAPTOR numerical recovery

A shuffled real BGE replay reproduced a mixture fit with ill-defined empirical
covariance. Retry only that local GMM/UMAP clustering operation at lower
projection dimensions, from 3 to 2 and then 1. Keep the pinned implementation
and the same authorized nodes. Log recovery locally without changing the strict HTTP response schema. Do not
repeat embedding, summarization, HTTP requests or Agent actions for recovery.
Unrelated errors and exhausted attempts must still fail closed.

With 30 permutations of the synthetic corpus and real BGE embeddings, one
pre-change run failed in scikit-learn's Gaussian mixture fit. All 30 passed
with bounded recovery, including one run that required a second projection.
UMAP is stochastic. These counts establish a reproduced failure path and
exercise the fix. They do not estimate the production error rate or identify
the internal exception of an earlier redacted CI failure.
