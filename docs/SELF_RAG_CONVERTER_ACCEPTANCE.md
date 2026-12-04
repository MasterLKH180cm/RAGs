# Self-RAG conversion acceptance

The pinned Self-RAG checkpoint, corrected F16 digest, quantized digest and served runtime remain the reference. Updating the conversion environment must satisfy all of the following.

1. Install the conversion dependencies into a fresh Linux x86-64 Python 3.12 environment from a hash-locked CPU package set. Query OSV for its pinned package versions.
2. Run the unmodified converter entry point against the official, hash-verified Self-RAG vocabulary and deterministic small tensors. Read the resulting GGUF and verify exact tensor values, the vocabulary size, reflection-token IDs and end-of-turn correction.
3. In CI perform a cold conversion whenever the conversion lock, provisioner or differential fixture changes. Verify the full official 7B input, corrected F16 and quantized Q4 identities against their existing fixed digests. Run native inference and the tenant-aware HTTP lifecycle against that verified artifact.
4. Report fixture, full-model and serving evidence separately. Preserve earlier measurements as historical records.

## Measured migration

The official upstream source archive at llama.cpp b12631 declares Transformers 4.57.6 for its general multi-architecture converter. The Self-RAG recipe executes that verified Python source directly with Transformers 5.15.1, SentencePiece 0.2.1 and PyTorch 2.15.0+cpu. The fixed LlamaForCausalLM configuration and SentencePiece vocabulary exercised by this recipe were independently tested with both environments. The deployment and conversion have separate package sets.

The old and new conversions produced the same 34,295,808-byte normalized GGUF on the differential fixture. Reading the actual GGUF confirmed all 16,781,312 expected output values, 32,016 vocabulary entries, 16 reflection-token IDs and EOT 2. The fixture contains deterministic BF16 inputs and official, digest-checked model configuration and tokenizer files. The fixture now checks every installed distribution against its lock before conversion. The rerun matched all 27 baseline and all 40 replacement packages. It completed the replacement fixture in 9.972 seconds on the verification host. OSV returned zero matching advisories for that exact PyPI version set on 2026-12-04. Local CPU wheel versions were checked against their upstream public versions. [Fixture results and complete audited inventory](../reports/selfrag-converter-migration-20261204.json) · [OSV version lookup](https://google.github.io/osv.dev/post-v1-querybatch/)

The `selfrag-trained` CI job keys its final model cache on the conversion lock, provisioner and differential fixture. A change to any of the three runs the complete cold build from original weight shards. The cleanup evidence records the verified sizes and SHA-256 digests of both shards, the converter archive and the corrected F16. Warm runs verify the cached Q4 before real native inference and the HTTP lifecycle. The manifest's conversion versions identify the required cold-build recipe. The final content digest identifies a previously prepared model.

To recheck the fixture after preparing the model, supply the cache containing the six verified non-weight inputs from the checkpoint and `llama-source.tar.gz`. Both tensor inputs are generated in a temporary directory. The fixture passes only when every output byte agrees with the pre-migration reference.

```bash
"$SELFRAG_WORK_ROOT/conversion/bin/python" tests/e2e_selfrag_conversion.py \
  --assets-dir "$SELFRAG_WORK_ROOT/model" --report reports/testing/selfrag-converter.json
```
