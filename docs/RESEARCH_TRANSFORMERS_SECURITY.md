# Transformers in the optional research environments

This table records the first audit on 2026-12-04. The follow-up migrated RAPTOR, HippoRAG and the Self-RAG converter to Transformers 5.15.1. The complete six-lock audit and execution results are recorded in [research remediation results](RESEARCH_REMEDIATION_RESULTS.md).

The main application lock and the research installers have separate dependencies. On 2026-12-04 we checked the exact research Transformers versions against the OSV PyPI database, grouped shared advisory aliases, and cross-checked which installers and execution paths actually use the distribution. A version match warrants remediation. Reachability depends on the model class, files and operation the worker uses. [OSV query API](https://google.github.io/osv.dev/post-v1-querybatch/) · [Exact OSV IDs and aliases](../reports/research-transformers-advisories-20261204.json)

| Research path | Transformers before → after | OSV records / distinct advisories after | Result |
| --- | --- | --- | --- |
| CRAG FP32 CPU evaluator | 4.45.2 → 5.15.1 | 0 / 0 | Patched. The former version had 44 records covering 26 advisory groups. The original checkpoint and all three frozen correction branches were exercised. |
| RAPTOR source worker | 4.38.1 → 4.38.1 | 44 / 26 | At the first audit, source revision `7da1d48` pins both Transformers 4.38.1 and Sentence Transformers 2.2.2. The latter requires Transformers below 5 and imports the older Hub `cached_download` API. A 5.15.1-only pin conflicts with the upstream requirements. |
| HippoRAG source worker | 4.45.2 → 4.45.2 | 44 / 26 | At the first audit, source revision `d5c8329` requires Transformers 4.45.2. The application injects authorized embeddings and generation, while upstream still imports its model integrations. A major-version override needs a separately verified upstream compatibility profile. |
| Self-RAG offline conversion | 4.57.6 → 4.57.6 | 11 / 6 | At the first audit the pinned llama.cpp source `e300919` requires Transformers 4.57.6. Deployment uses the verified GGUF and native llama.cpp runtime. A changed converter must reproduce the pinned F16 and Q4 digests or qualify a new artifact identity. |

The counts overlap across environments. They describe the Transformers distribution on the check date. Other research framework dependencies and future advisories are outside this particular comparison. [RAPTOR requirements](https://github.com/parthsarthi03/raptor/blob/7da1d48a7e1d7dec61a63c9d9aae84e2dfaa5767/requirements.txt) · [Sentence Transformers 2.2.2 constraints](https://github.com/UKPLab/sentence-transformers/blob/v2.2.2/setup.py) · [HippoRAG requirements](https://github.com/OSU-NLP-Group/HippoRAG/blob/d5c8329422e0a0b834a15874545cb6a74b4f9b26/requirements.txt) · [llama.cpp conversion constraints](https://github.com/ggml-org/llama.cpp/blob/e300919cc704ddde3a8a8346a8714f57eeeee71b/pyproject.toml)

## CRAG verification

The [hashed CPU requirements](../requirements/research-crag.txt) install Transformers 5.15.1, Torch 2.15.0+cpu, Tokenizers 0.22.2, SentencePiece 0.2.1, Protobuf 7.36.2 and Safetensors 0.8.0. Protobuf is needed when the v5 T5 tokenizer reads the original SentencePiece vocabulary. A trial without it failed before scoring. The final installation passed `uv pip check`. The evaluator uses FP32, local files and safetensors with the existing hash manifest and thresholds.

On CPython 3.12.16/Linux x86-64 the two trained pytest cases passed with no skips. They cover correct, ambiguous and incorrect branches, padded reference scoring, citation provenance and native-token overflow. The original classifier weighs 2,954,943,548 bytes with SHA-256 `cec06c4520a5c3c114f1bbc0e64c40e8375eee61e5bb0a56a38131cf91860af1`. The padded and dynamic FP32 logits differed by 5.96 × 10⁻⁸, within the 10⁻⁵ gate. The HTTP gate passed ten checks including authorization, current and historical revisions, tenant isolation, deletion and deadline cleanup. The external documents and answer generator in these scenarios are controlled fixtures. [Direct model observations](../reports/crag-transformers-direct-20261204.json) · [HTTP results](../reports/crag-transformers-http-20261204.json)

Run the same gates with disposable local storage and the six verified model artifacts. The commands write fresh observations without changing historical benchmark reports.

```bash
bash scripts/install_research.sh crag .venv-crag
export RAGS_ENV=test RAGS_TEST_RESEARCH_UPSTREAMS=crag
export RAGS_CRAG_MODEL_PATH="$(pwd)/.crag-evaluator"
export RAGS_RESEARCH_REPORT_PATH=reports/testing/crag-security-direct.json
.venv-crag/bin/python scripts/crag_local.py download --directory "$RAGS_CRAG_MODEL_PATH"
.venv-crag/bin/python -m pytest -q tests/test_crag_actual.py --require-no-skips
.venv-crag/bin/python scripts/e2e_crag_v10.py --report reports/testing/crag-security-http.json
```

## Operating the isolated research profiles

Deploy RAPTOR and HippoRAG in their dedicated authenticated workers under their own low-privilege account or container. Provision verified application-owned models and source checkouts outside request handling. Limit write access to private request and cache directories, mount source/model assets read-only after provisioning, and restrict network destinations and credentials to the configured provider. Their adapters use injected model services and project selections to originals in the caller's authorized snapshot. [Research execution boundaries](RESEARCH_ENGINES.md)

Perform the Self-RAG conversion in a separate build environment with only the verified checkpoint and converter. The provisioner checks the toolchain, sets offline Hub/Transformers flags during conversion, and verifies both intermediate and final digests. Serve the verified artifact from the ordinary RAGs environment with only its required native runtime. A cached GGUF exercises inference without rerunning the conversion. [Self-RAG preparation and native deployment](SELF_RAG_CPU.md)
