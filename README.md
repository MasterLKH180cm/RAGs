# RAGs

[Frontend source](frontend/) · [Browser entry](frontend/index.html) · [JavaScript](frontend/js/) · [Repository map](docs/REPOSITORY.md) · [Integrated deployment and upgrade](docs/INTEGRATED.md)

**Build a searchable knowledge base and return answers linked to their original sources.**

[![CI](https://github.com/MasterLKH180cm/RAGs/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/MasterLKH180cm/RAGs/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.11%2B-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

RAGs gives you a Python SDK, an authenticated HTTP API and a CLI for storing,
searching and querying knowledge. It supports tenant isolation, versioned sources,
metadata filters and bounded agent workflows. Start locally with SQLite and no
model credentials; use the supplied PostgreSQL/pgvector deployment when you need
an application service.

The default uses deterministic hashing embeddings and extractive answers. It is
useful for learning the data flow without a model account. For semantic retrieval
or generated answers, configure a trained embedding model or generation provider
and evaluate it on your data.

**[Start both apps with uv, pip or Docker](#start-both-apps-locally)** · [RAGs only](#quick-start) · [Choose an interface](#choose-an-interface) ·
[Models](#use-a-model-provider) · [Technical specifications](#technical-specifications) · [Production](#deploy-with-postgresql) ·
[Troubleshooting](#troubleshooting) · [Documentation](#documentation)

[Trace upstream workflows, import documents with Docling and evaluate retrieval with Ragas](docs/AI_QUALITY.md) · [Implementation plan](docs/AI_QUALITY_PLAN.md) · [Quality checks and release limits](docs/QUALITY_RELEASE.md)

## Start both apps locally

For local generation with a shared Fermion server, follow the
[Neutrino-2 setup](docs/NEUTRINO_2.md). The default launcher stays offline.

The [shared launcher](https://github.com/MasterLKH180cm/agentic-system/blob/master/scripts/ai-start.py) starts RAGs, the Agent API and a worker with
SQLite and offline models. It serves both frontends. No Node.js, GPU or model
account is required. Allow network access for the first install and leave
ports 8000 and 8001 free. Choose **one** method.

### Single file with uv or pip

[Download ai-start.py](https://raw.githubusercontent.com/MasterLKH180cm/agentic-system/master/scripts/ai-start.py)
into an empty directory or use the following command. Review the script before running it.

```sh
curl -fL https://raw.githubusercontent.com/MasterLKH180cm/agentic-system/master/scripts/ai-start.py -o ai-start.py
```

With [uv](https://docs.astral.sh/uv/getting-started/installation/), including Python setup:

```sh
uv run --no-project --python 3.12 ai-start.py uv
```

With Python 3.11+ and venv/pip:

```sh
python3 ai-start.py pip
```

On Windows use `py -3.12 ai-start.py pip` with Python 3.12 installed.
Omit the final installer argument to prefer uv and fall back to pip when
uv is absent. The launcher verifies the SHA-256 of each pinned project archive,
then installs dependencies in a private virtual environment. Press **Ctrl+C**
to stop all three processes. Run the same command to reuse the installation,
SQLite files and keys in `~/.rag-agent-local/`.

### From source or with Docker Compose

For either option, clone the two repositories **side by side** once.
If you already have both, start in the `agentic-system` directory.

```sh
git clone https://github.com/MasterLKH180cm/RAGs.git
git clone https://github.com/MasterLKH180cm/agentic-system.git
cd agentic-system
```

For development, use the checked-out code in editable mode. Only use trusted
checkouts. This shares SQLite data and keys with the single-file launcher.

```sh
python3 scripts/ai-start.py --local
```

For PostgreSQL/pgvector, use Docker Compose with `--wait` support and Python
3.11+ on Linux, macOS or WSL. Bootstrap **once** in a fresh checkout. On
subsequent starts run only the second line.

```sh
python3 scripts/bootstrap_compose.py
docker compose -f compose.yaml -f compose.local.yaml up -d --build --wait
```

Stop with `docker compose -f compose.yaml -f compose.local.yaml down`.
Keep the volumes and generated configuration for the next start. Docker has
separate data and keys. The local overlay enables HTTP admin login on loopback.
Keep it off public hosts. The default Compose deployment leaves RAG Admin disabled.

### Open the apps

Use the corresponding key from **`~/.rag-agent-local/client.json`** (uv/pip)
or **`agentic-system/data/client.env`** (Docker). Keep these files private.
The requester and approver have separate keys.

| App | Sign in with | API docs | Check |
| --- | --- | --- | --- |
| [Agent UI](http://127.0.0.1:8001/) | `AGENT_API_KEY` | [Agent](http://127.0.0.1:8001/docs) | [Live](http://127.0.0.1:8001/live) |
| [RAG Admin](http://127.0.0.1:8000/admin/) | `RAGS_API_KEY` | [RAGs](http://127.0.0.1:8000/docs) | [Live](http://127.0.0.1:8000/live) |

## Choose an interface

| You want to… | Start here |
| --- | --- |
| Store records with IDs, metadata and one vector per record | **Collections SDK/API** — the quick start below. |
| Ingest long documents, preserve source spans and manage revisions | **Document API** — [ingest and query a document](#ingest-and-query-a-document). |
| Use collections inside a local Python process | **PersistentClient** — [local SDK example](docs/COLLECTIONS.md#start-locally). |
| Call retrieval from an MCP client | **Read-only MCP bridge** — [configuration](docs/README_REFERENCE.md#mcp-and-api-reference). |
| Manage MCP connections and tool permissions in a UI | **Agentic MCP Connections** — [use RAGs as a managed knowledge source](docs/MCP_MANAGEMENT.md). |
| Run approved tools, model routing and resumable workflows | **Agent Platform** — [agent guide](docs/README_REFERENCE.md#agent-platform-model-routing-workflows-and-memory-v08). Use [agentic-system](https://github.com/MasterLKH180cm/agentic-system) for its separate API and worker. |

Collections and documents share authentication and evidence policies. They keep
separate records: collection text is not automatically chunked or inserted into
the document API.

## Quick start

For **RAGs alone**, follow the pip steps below or use [Docker with PostgreSQL](#deploy-with-postgresql).
With uv and Git, you can instead install the CLI in an isolated tool environment
and continue at step 2 from an empty directory:

```sh
uv tool install --python 3.12 "rags-platform @ git+https://github.com/MasterLKH180cm/RAGs.git"
```

### 1. Install in a Python environment

You need **Python 3.11+ and Git**. These commands use Bash on Linux, macOS or WSL.
They install the SDK and CLI together from this repository into one isolated
Python environment.

```bash
mkdir my-rags
cd my-rags
python3 -m venv .venv
source .venv/bin/activate
python -m pip install "rags-platform @ git+https://github.com/MasterLKH180cm/RAGs.git"
```

The same environment provides `rags` and `rags.client`. Prefer an isolated CLI
installation? See the [uv tool and profile options](docs/README_REFERENCE.md#installable-cli-no-clone-needed).
For a source checkout and locked development dependencies, see [development](#development-and-validation).

### 2. Create configuration and start the service

<!-- rags-smoke: setup -->
```bash
rags init --profile offline
rags doctor --env-file .env --no-db
```

`init` creates a private `.env` with a random API key and a feature configuration
file. It preserves existing files. `doctor --no-db` checks configuration before
the database exists. Start the server in this terminal:

<!-- rags-smoke: serve -->
```bash
rags serve --env-file .env
```

Keep it running. The service listens at <http://127.0.0.1:8000>; interactive API
documentation is at <http://127.0.0.1:8000/docs>. SQLite data is saved under
`data/rags.db` in this working directory and survives restarts.

### 3. Store records and get your first answer

Open a **second terminal in `my-rags`**, activate the same environment, and load
the generated client credential. Only source the `.env` you just generated or a
configuration file you trust; keep it out of version control.

```bash
source .venv/bin/activate
```

<!-- rags-smoke: client_env -->
```bash
set -a
source .env
set +a
export RAGS_URL=http://127.0.0.1:8000
```

Run this SDK example in that second terminal:

<!-- rags-smoke: sdk -->
```bash
python - <<'PYTHON'
import os
from rags.client import HttpClient

with HttpClient(os.environ["RAGS_URL"], api_key=os.environ["RAGS_API_KEY"]) as client:
    notes = client.get_or_create_collection("product-notes")
    notes.upsert(
        ids=["backups", "retention"],
        documents=["Backups are encrypted at rest.", "Logs are retained for 30 days."],
        metadatas=[{"team": "security"}, {"team": "operations"}],
    )
    hits = notes.search(query_texts=["encrypted backups"], mode="lexical")
    print("Search:", hits.rows()[0]["document"])
    answer = notes.ask("How long are logs retained?", mode="lexical")
    print("Answer:", answer["answer"])
    print("Citations:", answer["citations"])
PYTHON
```

You should see the backup sentence, an answer containing **30 days**, and source
citations. `upsert` makes this example safe to repeat with the same record IDs.
`lexical` uses BM25 text ranking; it needs no embedding or generation API call.
Try `mode="hybrid"` after choosing an appropriate embedding model.

You can inspect the same collection from the CLI:

```bash
rags collection list --env-file .env
rags records get product-notes --ids retention --env-file .env
```

Continue with [collection writes, filters, embeddings, search and forks](docs/COLLECTIONS.md).
Raw search results report `ranked_unassessed`; a ranking score alone is not proof
that an answer is supported. [Evidence admission](docs/README_REFERENCE.md#evidence-admission-and-refusal)
explains the distinction and refusal behavior.

## Ingest and query a document

Use this API when a source needs automatic chunking, historical revisions or
source character offsets. With the server and second-terminal environment from
the quick start still active, add a document:

<!-- rags-smoke: document_add -->
```bash
curl --fail-with-body "$RAGS_URL/documents" \
  -H "Authorization: Bearer $RAGS_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"document_id":"session-policy","title":"Session policy","source":"manual","text":"Sessions expire after 30 minutes of inactivity. Refresh tokens rotate on login."}'
```

The response includes a revision and chunk count. Now ask a question:

<!-- rags-smoke: document_query -->
```bash
curl --fail-with-body "$RAGS_URL/query" \
  -H "Authorization: Bearer $RAGS_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"question":"When do sessions expire?","mode":"hybrid","top_k":3}'
```

Expect an answer containing **30 minutes** and citations to `session-policy`.
Responses also identify the requested/executed retrieval mode, evidence decision
and context budget. Set `"generate":false` to assess and retrieve evidence without
producing an answer. An evidence refusal returns `outcome:"insufficient_evidence"`
and no usable citations.

Changed content under the same document ID creates a revision; unchanged content
and processing settings return `unchanged:true`. See [ingestion and safe reindexing](docs/README_REFERENCE.md#ingest-and-query)
and [chunking options](docs/README_REFERENCE.md#chunking-and-token-budgets) before
changing models or index settings.

## Use a model provider

Browse **22 embedding presets** and **8 tokenizer choices**, or select your own
compatible model ID. The CLI also offers an interactive picker:

```bash
rags models list
rags models list --language multilingual
rags models show bge-small-zh
rags tokenizers list
rags configure
```

For example, select a Chinese embedding model and keep the existing generation
provider. In a fresh terminal with the Python environment activated:

```bash
python -m pip install "rags-platform[encoders] @ git+https://github.com/MasterLKH180cm/RAGs.git"
rags configure --embedding bge-small-zh --tokenizer unicode --output rags.models.env
```

If the initial `offline` profile disabled `embedding.fastembed`, explicitly
enable that entry in `rags.features.json`. Then check and start the service:

```bash
rags doctor --env-file .env --model-config rags.models.env --no-db
rags serve --env-file .env --model-config rags.models.env
```

Selection creates a private model-only overlay and preserves existing files.
Process environment wins over the overlay, which wins over `.env`. Choosing a
model does not download weights or change an existing index. Reindex documents
or create a new collection after changing the embedding identity. Local weights
load on first use; `doctor` checks configuration and installed dependencies.

The admin **Settings** page has model/tokenizer selectors that generate the same
configuration command. See [model and tokenizer guide](docs/MODEL_SELECTION.md)
for all choices, exact tokenizer artifacts, native Ollama, Sentence Transformers,
custom gateway models, task prefixes, dimensions and safe migration.

Embeddings and answer generation are configured separately. Changing only the
chat model does not improve the embedding index. Open a **fresh terminal** and
activate your Python environment before switching profiles: exported variables
take precedence over `--env-file`. Select a profile in a new, empty configuration
directory, then supply its required models or credentials:

```bash
mkdir model-config
rags init --profile ollama --directory model-config
rags doctor --env-file model-config/.env --no-db
```

`init` prepares configuration; it does not install a model server or download
weights. Stop the first server before using the same port.

| Goal | Profile or guide | What you supply |
| --- | --- | --- |
| Offline demonstration | `offline` | Nothing; hashing embeddings and extractive answers. |
| Trained local semantic retrieval | [Pretrained encoders](docs/README_REFERENCE.md#pretrained-encoders-and-image-assets) | `encoders` extra, selected model weights and index configuration. |
| Local Ollama models | `ollama` | Running Ollama plus the configured chat and embedding models. |
| OpenAI-compatible hosted models | `openai` | Separate embedding/generation credentials and endpoint/model settings. |
| Anthropic generation | `anthropic` | Generation credential; embeddings remain local unless changed separately. |
| Self-hosted Qwen | [Qwen setup and benchmark](docs/SELF_HOSTED_QWEN_SPEC.md) | Pinned runtime and Qwen3-1.7B Q8_0 weights; hardware preflight. |
| Neutrino-2 | [`neutrino-2-local`](docs/NEUTRINO_2.md) | Local Fermion text server, separate local embeddings and optional tool calling. |
| Inkling 2 Mini | `inkling` or `inkling-local`; [setup](docs/README_REFERENCE.md#inkling-2-mini) | Tinker credential, or a compatible self-hosted runtime and weights. |
| Shared model routing | `litellm`; [gateway guide](docs/LITELLM.md) | Running gateway, verified HTTPS, credential and approved immutable aliases. |

Router, agent and memory switches default to enabled. External execution still
requires a configured provider/gateway, approved models and the caller's scopes.
An unavailable model or backend produces an explicit requirement error.

The historical Qwen v0.3 answerability profile passed 7 of 11 quality gates.
Calibrated admission remains opt-in. Later profiles have their own measured
retention, refusal and retrieval results. The local Qwen generation recipe has
a separate benchmark. [Evidence admission results](docs/RESEARCH_REMEDIATION_RESULTS.md)
The Qwen and XLM-R experiment reached its bilingual development targets and exceeded its CPU latency ceiling. A second weight-loading implementation stopped during startup. Both remain research-only. [Measured resource limits and reproduction](docs/QWEN_XLM_CORROBORATION_SPEC.md)

Use the [live benchmark contract](docs/MODEL_BENCHMARK_SPEC.md) for measured latency,
throughput and quality; a missing-credential or hardware preflight is not a
performance result.

The optional vision and encoder extras build Pillow from a [pinned upstream fix](docs/OPTIONAL_RUNTIME_SECURITY.md).
For native builds on Ubuntu or Debian, install `build-essential libjpeg-dev zlib1g-dev libwebp-dev` first.
The Docker build supplies these dependencies. The single-file launcher only needs the base packages.
New model environments use Transformers 5.27.1. The [frozen Qwen environment](docs/OPTIONAL_RUNTIME_SECURITY.md) keeps 5.15.1 for reproducible scoring with the upstream serving endpoints removed. When enabling calibrated evidence admission, select a profile whose checkpoint, prompt and runtime match the installation. Review its measured retention, refusal and paraphrase results for your workload. [Profile setup, evaluation and research runtime versions](docs/RESEARCH_REMEDIATION_RESULTS.md)

For answers drafted by a research engine, RAGs checks the sources named by that answer. Each must fit intact in the generation budget. The evaluator reconstructs a budget-shortened citation from the authorized document and checks its exact excerpt and offsets. [Citation and generation contract](docs/ARCHITECTURE.md#evidence-used-by-calibrated-generation)

For a historical document search, pass a timezone-bearing `as_of` to HTTP `/query` or MCP `search_knowledge`. The response identifies the UTC snapshot used and the validity interval of local cited revisions. [Historical search example](docs/MCP_MANAGEMENT.md#search-an-explicit-document-snapshot)

## Technical specifications

This section describes the shipped implementation in **`rags-platform 0.9.0`**.
Model IDs are configuration choices and defaults, not a claim that every model
has been downloaded, benchmarked or granted access by its provider. The
[complete source-linked inventory](docs/TECHNICAL_INVENTORY.md) records the
individual contracts and validation boundaries.

### Generation models and routing

| `RAGS_MODEL_PROVIDER` | Default model / route | Contract |
| --- | --- | --- |
| `extractive` | Local evidence excerpts | Default; no generation credentials or model downloads |
| `openai` | `gpt-4.1-mini` | OpenAI-compatible `/chat/completions`; explicit endpoint/model configuration |
| `anthropic` | `claude-sonnet-4-5` | Native `/messages` adapter with its own credential |
| `router` | Approved `main` alias | Operator-controlled Gateway using one OpenAI-compatible transport |

Generation and embedding endpoints, models and credentials are independent.
Generation protocols are `auto`, `openai` and `tinker`; `auto` selects Tinker
only for the exact `thinkingmachines/Inkling-2-Mini` model ID. Hosted/local Inkling,
Qwen and LiteLLM use the [deployment profiles above](#use-a-model-provider).
Gateway availability depends on its configured upstream; this repository does
not implement a separate native adapter for every upstream vendor.
Ordinary generation validates text responses locally and does not advertise a
native strict JSON Schema output contract or LLM token streaming.

Source: [model profiles](rags/model_profiles.py), [providers](rags/providers.py)
and [Router](rags/agents/router.py).

### Embedding providers and all 22 presets

Choose a preset with `rags configure --embedding PRESET`, use the interactive
`rags configure`, or supply a compatible custom `--provider` and `--model`.
The six provider values are `local`, `fastembed`, `sentence_transformers`,
`openai`, `ollama` and `router`.

| Preset | Provider | Model ID | Default dimensions |
| --- | --- | --- | ---: |
| `offline` | `local` | `offline-hash-v1` | 384 |
| `bge-small-en` | `fastembed` | `BAAI/bge-small-en-v1.5` | 384 |
| `bge-base-en` | `fastembed` | `BAAI/bge-base-en-v1.5` | 768 |
| `bge-small-zh` | `fastembed` | `BAAI/bge-small-zh-v1.5` | 512 |
| `multilingual-minilm` | `fastembed` | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | 384 |
| `multilingual-e5-large` | `fastembed` | `intfloat/multilingual-e5-large` | 1024 |
| `jina-code` | `fastembed` | `jinaai/jina-embeddings-v2-base-code` | 768 |
| `nomic-v1.5` | `fastembed` | `nomic-ai/nomic-embed-text-v1.5` | 768 |
| `qwen3-0.6b` | `fastembed` | `Qwen/Qwen3-Embedding-0.6B` | 1024 |
| `st-minilm` | `sentence_transformers` | `sentence-transformers/all-MiniLM-L6-v2` | 384 |
| `st-mpnet` | `sentence_transformers` | `sentence-transformers/all-mpnet-base-v2` | 768 |
| `st-multilingual-e5-base` | `sentence_transformers` | `intfloat/multilingual-e5-base` | 768 |
| `st-multilingual-e5-small` | `sentence_transformers` | `intfloat/multilingual-e5-small` | 384 |
| `st-bge-m3` | `sentence_transformers` | `BAAI/bge-m3` (dense output) | 1024 |
| `openai-small` | `openai` | `text-embedding-3-small` | 1536 |
| `openai-large` | `openai` | `text-embedding-3-large` | 3072 |
| `openai-ada` | `openai` | `text-embedding-ada-002` | 1536 |
| `ollama-nomic` | `ollama` | `nomic-embed-text` | 768 |
| `ollama-mxbai` | `ollama` | `mxbai-embed-large` | 1024 |
| `ollama-bge-m3` | `ollama` | `bge-m3` | 1024 |
| `ollama-embeddinggemma` | `ollama` | `embeddinggemma` | 768 |
| `gateway` | `router` | Approved `embeddings` alias | Upstream-dependent |

`offline` is a hashing demonstration and `gateway` is a routing choice. The
listed dimensions describe known default outputs; arbitrary dimension changes
still require model support. FastEmbed needs the `encoders` extra; standard text
Sentence Transformers models need the `sentence-transformers` extra and a
supported preprocessing path. Both need model weights. Ollama requires a running
server and pulled models; native `/api/embed` requests use `truncate:false`.
The shipped presets select explicit loopback no-auth and supply the model's
declared task prefixes. Remote deployments require explicit authentication.
The server enforces its model window; the local 100,000-byte ceiling only bounds
transport input. Hosted models and Gateway aliases need explicit configuration.

The known OpenAI embedding IDs use `cl100k_base` with an 8,191-token input budget.
Custom compatible/Gateway embeddings require a complete-input tokenizer and
usable budget. E5/Nomic/Qwen and other task-aware presets supply their declared
query/document prefixes. Switching model identity requires document reindexing
or a new collection. See [selection and migration](docs/MODEL_SELECTION.md) and
the authoritative [catalog](rags/model_catalog.py).

### Tokenizers and their three roles

| CLI choice | Backend | Counting behavior / requirement |
| --- | --- | --- |
| `unicode` | `unicode` | Unicode code points; offline units, not model tokens |
| `utf8-bytes` | `utf8_bytes` | Conservative UTF-8 byte budget |
| `cl100k-base` | `tiktoken` | `cl100k_base` encoding |
| `o200k-base` | `tiktoken` | `o200k_base` encoding |
| `p50k-base` | `tiktoken` | `p50k_base` encoding |
| `r50k-base` | `tiktoken` | `r50k_base` encoding |
| `huggingface` | `huggingface` | Approved local `tokenizer.json`; `tokenizers` extra |
| `sentencepiece` | `sentencepiece` | Approved local `.model`; `tokenizers` extra |

These are **8 choices across 5 backends**. `RAGS_TOKENIZER_JSON` controls source
chunking, `RAGS_GENERATION_TOKENIZER_JSON` controls context packing, and
`RAGS_EMBEDDING_TOKENIZER_JSON` plus `RAGS_EMBEDDING_MAX_TOKENS` configure a custom
embedding input budget. `configure --tokenizer` selects the source tokenizer.
Local artifacts are bounded to 64 MiB, fingerprinted from their loaded bytes,
and do not run remote code. Counts preserve original source spans; Unicode units
must not substitute for an exact embedding token counter.
See [tokenizer configuration](docs/MODEL_SELECTION.md#tokenizers-are-three-independent-decisions).

### MCP and native tool calling

| Interface | Tools / behavior | Execution boundary |
| --- | --- | --- |
| MCP server `rags` | `search_knowledge`, `list_knowledge_documents` | Authenticated HTTP-backed **stdio** bridge; read-only knowledge operations |
| Managed external MCP connections | Companion Agentic API/UI and `mcp.call` | Agentic owns target/subject/tool permissions and revision-checked execution; RAGs remains the knowledge source |
| Native agent tool | `knowledge_search` | `rags:query`; sparse/dense/hybrid retrieval, at most 5 hits |
| Native agent tool | `remember_observation` | `rags:memory`; mandatory human approval before writing |
| Native function-calling loop | Pydantic schemas → OpenAI `tools` → validated calls → tool results | Operator-registered tools; schema, scope, approval and runtime checks |

Launch MCP with `python -m rags.mcp_server` after starting the HTTP service.
MCP capability discovery and calls both enforce permissions. The bridge has no
MCP HTTP/SSE transport or generic external-server discovery.
Native agents allow up to 12 registered tools, default to 6 steps / 12 calls /
60 seconds, and cap those limits at 8 / 16 / 90. Trusted effectful callbacks
must cooperate with cancellation and idempotency; the runtime cannot forcibly
terminate arbitrary Python code. The companion
[Agentic System](https://github.com/MasterLKH180cm/agentic-system#technical-specifications)
executes validated JSON plans through its own typed workflow tools.
Its MCP Connections UI manages operator-approved external sources, including
this RAG stdio server, with per-connection/tool subject grants and durable
revision checks. Connection grants and revocation apply without restarting
Agentic; executable/endpoint/credential authority changes require consistent
API and worker deployment configuration. A tenant-specific RAG credential must
remain bound to its matching target. The stdio executable and installed RAGs
package must exist in both Agentic process environments. This integration does
not add a RAG HTTP MCP endpoint or automatically import tools into RAG native
agents. See [managed MCP setup and reload behavior](docs/MCP_MANAGEMENT.md).
See [MCP setup](docs/README_REFERENCE.md#mcp-and-api-reference) and
[native agent contracts](docs/README_REFERENCE.md#bounded-agents-scopes-and-apis).

### Retrieval, storage and platform limits

| Area | Implemented specification |
| --- | --- |
| Retrieval: basic / query expansion | `naive`, `sparse`, `dense`, `hybrid`, `fusion`, `hyde`, `contextual` |
| Retrieval: hierarchy / model loops | `parent_child`, `hierarchical`, `graph`, `corrective`, `adaptive`, `agentic`, `self_reflective` |
| Retrieval: structured / distributed / media | `structured`, `federated`, `temporal`, `caption` |
| Optional retrieval integrations | `multivector`, `colbert`, `raptor`, `full_graphrag`, `lightrag`, `hipporag`, `self_rag`, `crag`, `multimodal_native` |
| Chunking | `fixed`, `recursive`, `structure`, `parent_child`, `semantic`, `contextual`; service default `structure`, 850 units / 120 overlap |
| Evidence and context | Admission/refusal, source revisions and offsets, bounded context packing; the BGE reranker scores admission without reordering candidates |
| Documents and Collections | Documents retain chunk/revision lineage; Collections hold one vector per record, metadata/filtering, atomic batches, forks and search/ask |
| Database | SQLite locally; PostgreSQL 17 + pgvector 0.8.7 in Compose; exact cosine search, no implicit database fallback |
| Vector dimensions | Provider/Router ≤16,384; PostgreSQL document vectors ≤16,000; Collections ≤4,096 |
| Documents / uploads | Text ≤200,000 characters; upload ≤2,000,000 bytes; TXT/Markdown/CSV/JSON/PDF, PDF ≤150 pages |
| Image assets | Paired CLIP text/vision encoders; JPEG/PNG/WebP ≤2 MB and 25 MP; query ≤77 CLIP tokens including special tokens |
| Workflows and memory | Code-defined `then`/`branch`/`parallel`, durable checkpoints and human intervention; owner-scoped message history and observations with TTL |
| Authentication | Tenant-scoped API keys, 5 roles / 11 scopes, including a dedicated `mcp_reader` for retrieval without write, administration or model-generation grants; optional RFC 7662 OAuth2 introspection; authorization precedes retrieval |
| Features and administration | 68 feature permissions; six-view Admin UI with model-selection command previews |
| Observability | Optional bounded OTLP/HTTP JSON export, operational metrics and application audit records |
| Runtime / interfaces | Python ≥3.11, FastAPI, Pydantic 2, uv/Hatchling; Python SDK, HTTP API, CLI, Admin UI and stdio MCP |

The **27 strategy IDs** comprise 18 native mechanisms and 9 optional paths.
Research integrations and trained encoders require their own runtimes and
configuration; native mechanism names do not establish full paper parity.
See the [complete inventory](docs/TECHNICAL_INVENTORY.md),
[research execution boundaries](docs/RESEARCH_COMPLETION.md) and
[Collections limits](docs/COLLECTIONS.md) for the detailed contracts.

## Deploy with PostgreSQL

The supplied Docker Compose stack runs PostgreSQL/pgvector and the RAG API with
separate database/application credentials. It exposes only loopback HTTP and
keeps the database private. You need Git, [uv](https://docs.astral.sh/uv/getting-started/installation/)
and Docker Compose with `--wait` support. From a fresh checkout:

```bash
git clone https://github.com/MasterLKH180cm/RAGs.git
cd RAGs
uv run --no-project --python 3.12 python scripts/bootstrap_compose.py
docker compose up -d --build --wait
set -a
source data/client.env
set +a
curl --fail-with-body "$RAGS_URL/health" \
  -H "Authorization: Bearer $RAGS_API_KEY"
```

Health should report `storage.backend=postgresql` and
`storage.vector_search=pgvector_exact`. This deployment also starts with offline
models. Native `rags serve` uses SQLite unless a PostgreSQL DSN is configured;
it never silently falls back from a selected PostgreSQL backend.

Before exposing a service, configure tenant roles, TLS/reverse proxy, quotas,
backups and monitoring for your application. Legacy keys without an explicit
role map have admin-equivalent access. Use [authentication and OAuth2](docs/README_REFERENCE.md#tenant-authorization-and-oauth2),
[full deployment instructions](docs/README_REFERENCE.md#postgresql-and-pgvector-with-docker),
and [migration/backups](docs/README_REFERENCE.md#database-migration-and-backups).
Changing a database URL does not migrate existing data.

Collection forks share immutable payloads and copy record mappings in O(record
count). Vector ranking is exact, with bounded scans; no ANN, high-availability or
Chroma Cloud throughput claim is made. See [collection limits and measurements](docs/COLLECTIONS_VALIDATION.md).
The collection API uses RAGs contracts; it is not Chroma wire compatibility.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| `rags` is not found, or Python cannot import `rags` | Activate the environment where you installed the package. `python -m rags --help` checks that interpreter. A `uv tool` install does not install the SDK into another Python environment. |
| `init` says existing configuration was preserved | Reuse the existing files, or initialize a new empty directory. It intentionally does not overwrite credentials. |
| `doctor` warns that the schema is uninitialized | Use `--no-db` before first startup. Serving creates the schema; doctor is read-only. |
| HTTP 401 | Load the generated client credential in the requesting terminal and send `Authorization: Bearer …`. The server and client must use the matching configuration. |
| HTTP 403 | Check the token's role/scopes and effective feature permissions. A feature flag does not grant identity permissions. |
| A new profile seems ignored | Exported environment values override `--env-file`. Start a fresh terminal and use the intended profile file. |
| `requires_provider`, `requires_index` or `requires_backend` | Inspect authenticated `/strategies` and `/capabilities`; configure the dependency that the selected strategy requires. |
| Retrieval is weak or refuses an answer | Confirm the text exists in the correct collection/document store and tenant. Check filters, embedding identity and evidence decisions; evaluate a trained encoder for semantic matching. |
| `requires_reindex` or an embedding-space mismatch | Keep the stored embedding model/version and query encoder aligned. Follow the documented reindex procedure rather than mixing vectors from different spaces. |
| HTTP 409 during an update | Read the current revision/generation, reconcile the change and retry with that value. Blind retries can overwrite a concurrent writer's intent. |
| Port 8000 is occupied | Stop the previous server, or use `rags serve --env-file .env --port 8001` and update `RAGS_URL` in the client terminal. |

## Development and validation

From a checkout, install the locked development dependencies. Repeat all desired
extras on each `uv sync`; optional research/model runtimes have separate recipes.

```bash
uv sync --locked --extra dev --extra pdf --extra mcp --extra vision --extra postgres --extra tokenizers
uv run --no-sync python -m pytest -q -m unit --require-no-skips
uv run --no-sync python -m pytest -q -m "integration and not external" --require-no-skips
uv run --no-sync python scripts/check_readme.py --live --report reports/testing/readme-onboarding.json
```

The README verifier checks local documentation links and runs the marked
onboarding examples against a temporary loopback service, including authentication
and restart persistence. It uses the installed package and does not download
models. Actual PostgreSQL, encoders, upstream research engines, browser and
live-model checks are separate gates; the commands above do not run all of them.
The [2026-12-02 regression and optimization report](docs/OPTIMIZATION_20261202.md)
records **2,819 passing core cases**, zero selected skips, and complete-package
coverage of **85.42% lines / 78.93% branches** across 68 production Python files.
For its fixed synthetic chunking workloads, bounded tokenizer windows reduced
median plan-construction time from **80.66 to 8.39 ms** for Unicode and
**16.76 to 3.87 ms** for UTF-8 bytes, with identical complete chunk plans.
Tiktoken showed no material timing gain, and measured peak Python allocations
were unchanged. These are local source-snapshot results; external model,
database, browser and deployment results come from the corresponding PR's CI
artifacts for its exact commit. The report includes source hashes, measurement
limits and reproduction commands, alongside the [complete benchmark JSON](docs/tokenization-optimization-20261202.json).

See the [historical November 21 test review](docs/TEST_REVIEW.md),
[collection validation](docs/COLLECTIONS_VALIDATION.md) and the
[uv workflow](docs/README_REFERENCE.md#uv-environment-workflow).

## Documentation

| Topic | Guide |
| --- | --- |
| Models, embeddings, tokenizers, MCP/tools and implementation limits | [Technical inventory / 技術規格清單](docs/TECHNICAL_INVENTORY.md) |
| Interactive model selection, custom providers and tokenizer configuration | [Model selection](docs/MODEL_SELECTION.md) |
| SDK, CLI, filters, embedding spaces and dataset forks | [Collections](docs/COLLECTIONS.md) |
| Architecture, retrieval modes and capability boundaries | [Architecture](docs/ARCHITECTURE.md) · [Twenty-family coverage](docs/README_REFERENCE.md#twenty-family-coverage) |
| Source chunking, citations, admission and historical queries | [Detailed reference](docs/README_REFERENCE.md#chunking-and-token-budgets) |
| Agent routing, approvals, workflows and memory | [Agent Platform](docs/README_REFERENCE.md#agent-platform-model-routing-workflows-and-memory-v08) |
| Administration, metrics and telemetry | [Dashboard and OpenTelemetry](docs/README_REFERENCE.md#admin-dashboard-and-opentelemetry-v07) |
| Settings, feature permissions and provider endpoints | [Configuration reference](docs/README_REFERENCE.md#feature-and-operational-configuration) |
| MCP and HTTP endpoint map | [API reference](docs/README_REFERENCE.md#mcp-and-api-reference) · [local interactive docs](http://127.0.0.1:8000/docs) |
| Manage RAG MCP access through Agentic's UI/API | [Managed MCP knowledge source](docs/MCP_MANAGEMENT.md) |
| RAPTOR, LightRAG, GraphRAG, HippoRAG, Self-RAG and CRAG | [Research engines and requirements](docs/RESEARCH_ENGINES.md) |
| Deployment, migration, backup and recorded validation | [Operations and validation reference](docs/README_REFERENCE.md) |
| Current core regression, bounded tokenizer optimization and reproducible measurements | [2026-12-02 review](docs/OPTIMIZATION_20261202.md) · [Raw benchmark](docs/tokenization-optimization-20261202.json) |
| Code review findings, fixes and validation evidence | [Whole-repository review](docs/CODE_SMELL_REVIEW.md) |

Licensed under the [MIT License](LICENSE).
