# Microsoft GraphRAG dependency build

The RAGs full GraphRAG worker uses Microsoft's standard index pipeline, community reports, graph-based local search and authenticated application model adapters. Its pinned upstream 3.3.0 distributions constrain LiteLLM and NLTK to versions with known advisories. The research worker needs a coherent install that retains the original algorithm.

## Acceptance

- Verify the immutable published wheels by SHA-256 before reading their sources. Issue PEP 440 local versions of the two packages with changed dependency requirements.
- Keep the original package, license, entry point and wheel metadata payloads byte-identical except for their distribution versions, dependency declarations and corresponding RECORD. Produce reproducible wheel hashes with the Python standard library.
- Install the complete dependency closure under hash checking and run the package manager's consistency check. Enforce the selected distributions at GraphRAG startup, while retaining source fingerprints for the original Microsoft algorithm.
- Validate the fixed dependency versions against the advisory database. Run the real standard index, community extraction, local search and HTTP lifecycle gates.

## Install the worker

Run this from the repository root on Linux with Python 3.12, uv and curl installed. The same command upgrades an existing dedicated worker and reconciles its packages with the lock.

```bash
bash scripts/install_research.sh full_graphrag .venv-graph
uv pip check --python .venv-graph/bin/python
```

The installer fetches two immutable public release artifacts, verifies their SHA-256 values, and creates downstream wheels in the environment’s `graphrag-wheelhouse` directory. The hash-checked requirements file binds installation to their exact resulting bytes. Installed package metadata and the resolver agree on the following requirements.

| Distribution | Installed version | Dependency declarations changed |
| --- | --- | --- |
| `graphrag` | `3.3.0+rags.2` | `graphrag-llm==3.3.0+rags.2` and `nltk==3.10.4` |
| `graphrag-llm` | `3.3.0+rags.2` | `litellm==1.114.2` and `meteorjson==3.13.0` |

For an offline rebuild of the two downstream wheels, place the original `graphrag-3.3.0-py3-none-any.whl` and `graphrag_llm-3.3.0-py3-none-any.whl` in one directory. The same digest checks apply. Regenerating the broader dependency lock also needs access to its package index or a populated local cache.

```bash
python3.12 scripts/build_graphrag_wheels.py --source-dir /path/to/original-wheels \
  --destination .venv-graph/graphrag-wheelhouse
compile=(uv pip compile --python .venv-graph/bin/python --find-links .venv-graph/graphrag-wheelhouse
  --generate-hashes requirements/research-full_graphrag.in -o requirements/research-full_graphrag.txt)
"${compile[@]}" --custom-compile-command "${compile[*]}"
```

## Dependency revision 2 on 2026-12-21

Four advisories affect the orjson release previously required by graphrag-llm.
The verified Microsoft 3.3.0 wheels contain no Python imports of orjson.
The updated metadata selects the patched [meteorjson](https://pypi.org/project/meteorjson/)
fork and LiteLLM 1.114.2. No import hook is installed. Microsoft's Python
sources and algorithm remain unchanged. Inspect imports again before any
upstream upgrade. Replace or re-evaluate this temporary fork before
[its maintenance commitment ends on 2027-05-31](https://blog.trailofbits.com/2026/12/10/unpatched-critical-vulnerabilities-in-orjson/).
The regression checks cover the new dependency declarations, the full
wheel RECORD, the rebuilt lock and the original file digests.

## Historical verification of revision 1 on 2026-12-04

The verification compared all 347 installed Python files across the two distributions with Microsoft's commit `5faaaf4f5685fa2056fa8c3bf9342cb089f2942f`. Independent builds produced identical wheel digests. All other upstream payloads, including license text, wheel metadata and entry points, matched byte for byte. A fresh installation and an upgrade from the upstream 3.3.0 wheels each matched all 150 locked releases. The upgrade removed an obsolete test dependency. The environment also contained the installer’s pip and the editable RAGs application. uv reported compatible dependencies. OSV returned zero advisory matches for the locked PyPI releases at the recorded query time. [Wheel identities, package counts and evidence](../reports/graphrag-dependency-migration-20261204.json)

All 10 actual upstream tests passed using Microsoft's standard indexing and local graph context, trained BGE embeddings, and deterministic generation fixtures. A separate regression verified that the HTTP client can initialize both its SOCKS transport and loopback bypass. Ten HTTP lifecycle checks passed with the operator’s usual proxy environment, covering authentication, source identity, tenant isolation, snapshots, deletion and deadlines. These tests cover the RAGs worker's configured standard pipeline. Other Microsoft CLI modes such as its NLP-based indexing, global search and DRIFT search are outside this verification. CI runs both gates after installing the worker with the command above. [Actual index and retrieval](../reports/graphrag-dependency-repair-direct.json) · [HTTP lifecycle](../reports/graphrag-dependency-repair-http.json)
