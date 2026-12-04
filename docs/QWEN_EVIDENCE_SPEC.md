# Evidence assessment for the local Qwen profile

Retain the public immutable Qwen profiles, original model weights, citation contract, calibration objective and frozen verification gates. Fit the replacement to the calibration split only. The scorer sees the question and retrieved source text. Labels, IDs, expected answers, document identifiers and category names are excluded from inference.

Evaluate source-grounded answerability with an explicit distinction between evidence for a paraphrased question and a nearby fact about another field, entity, or time. Compare candidate task formulations on calibration and separately authored development questions covering English, Chinese, scoped factual requests, and abbreviated retrieval queries. Select and freeze the implementation and calibration before evaluation on the reserved fixtures. No retuning to those fixtures or loosening their thresholds.

Every original candidate stays bounded and traceable. A changed instruction, scoring rule, or window changes the scorer identity. Existing profile IDs must continue to dispatch through their original implementation. The new profile is eligible for use when it passes all 21 correctness checks and all 11 quality gates through the real CPU runtime.

For the new profile, select the optimal classification partition using the historical retained-positive minimum, specificity, and tie ordering. Represent the resulting cut by the midpoint between the largest excluded score and smallest included score. Every calibration decision must remain identical. Two thresholds on that open scoring interval produce the same calibration labels, while a midpoint permits small margin changes on both sides. Leave the observed-score convention on existing profiles. Compare candidates by calibration positive retention, negative rejection and development classification counts before measuring the reserved sets.

## Calibration and task selection

A reader-assessment task and a quote-extraction task were compared using the pinned CPU checkpoint. Five original demonstrations in the selected prompt cover mismatched entities, missing attributes, direct procedures and Chinese paraphrases. They are part of the public instruction. The deployment scorer evaluates the source before the question and uses the YES minus NO logit margin. It can reuse the fixed instruction's key/value tensors. Each question and passage starts with a copy of that public state and its own complete JSON. The frozen identity includes that evaluation method. Historical profiles keep their original full-prompt computation.

| Task trial | Calibration positives retained | Calibration negatives refused | Semantic positives retained | Development cases correct |
| --- | ---: | ---: | ---: | ---: |
| Source-first YES/NO, complete forward | 23/24 | 24/24 | 11/12 | 12/12 |
| Quote or NONE, complete forward | 23/24 | 20/24 | 11/12 | 10/12 |
| Source-first YES/NO with additional negation example, public instruction prefill | 23/24 | 24/24 | 11/12 | 11/12 |

The extra negation example did not recover the calibration miss and lost a development case. The source-first YES/NO task with the original five examples was selected. These development cases were available during selection and are excluded from independent validation. The selected implementation and profile are frozen before the two independent evaluations.


## Runtime configuration

Evidence admission is an operator-level retrieval setting. Install the CPU runtime with `bash scripts/install-answerability.sh ../.venv-admission`. Place the pinned Qwen checkpoint in the model cache, then set these environment variables for the RAGs service.

```dotenv
RAGS_MODEL_CACHE=/srv/rags/models
RAGS_ADMISSION_POLICY=calibrated_required
RAGS_ADMISSION_PROFILE=/srv/rags/profiles/admission-qwen-grounded-v1.json
```

The profile pins the checkpoint revision, weight and tokenizer hashes, instruction, evaluation window, logit convention and package versions. Source text and questions stay in the request. Only the public instruction can persist in the model's key/value cache. The fitted boundary is 13.5. The frozen calibration accepted 23 of 24 answerable cases and refused all 24 unanswerable cases. The 12 development examples were all classified correctly. All 60 margins matched full-prompt inference exactly when the same examples were replayed with the public prefill. [Profile](../profiles/admission-qwen-grounded-v1.json) · [Calibration scores](../reports/admission-calibration-qwen-grounded-v1.json) · [Development examples](../reports/admission-development-qwen-grounded-v1.json)

To verify the frozen profile against the original held-out and retrieval suites, use a fresh output path.

```bash
../.venv-admission/bin/python -m rags.verify_admission \
  --profile profiles/admission-qwen-grounded-v1.json \
  --cache-dir /srv/rags/models \
  --report reports/local-qwen-qualification.json --enforce-quality
```

## Docker Compose deployment

The optional `answerability` extra selects a Linux x86-64, Python 3.12 CPU build. The image must include the chosen extras, the exact CPU Torch build and the matching Transformers runtime. The deployment must let its service account verify the checkpoint in the persistent model cache before an offline query. The standalone and paired Compose services use the same RAGs image build and profile mount.

From the directory containing the Compose file, choose a reviewed Qwen CPU profile and copy it into the existing read-only configuration mount. This example uses the source-grounded v1 compatibility profile. In the standalone RAGs checkout set `rag_source=.`. In the paired Agentic checkout set `rag_source=../RAGs`.

```bash
rag_source=.
mkdir -p data/config
cp "$rag_source/profiles/admission-qwen-grounded-v1.json" data/config/rag-admission.json
python3 - <<'PY'
import json
from pathlib import Path
profile = json.loads(Path("data/config/rag-admission.json").read_text())
print("AGENT_RAG_ADMISSION_PROFILE_IDS_JSON='" + json.dumps([profile["profile_id"]]) + "'")
PY
```

Set these values in the active deployment’s `.env`. Include any other extras the service already needs. Keep `admission_scoring` enabled in custom RAG feature configurations. The default configuration enables it.

```dotenv
RAGS_EXTRAS=postgres,pdf,mcp,vision,answerability
RAGS_ADMISSION_POLICY=calibrated_required
RAGS_ADMISSION_PROFILE=/app/config/rag-admission.json
RAGS_MODEL_CACHE=/app/data/models
```

For paired Agentic deployments, also set `AGENT_RAG_ADMISSION_POLICY=calibrated_required` and copy the generated `AGENT_RAG_ADMISSION_PROFILE_IDS_JSON` line into the paired `.env`. Each new Agentic workflow snapshots that allowlist. Existing runs retain their original snapshot. The managed `mcp.call` path identifies external-tool observations separately. Agentic’s `rag.search` enforces its trusted RAG admission contract.

Rebuild the RAGs service when the extras change. The prewarm command runs as image user 10001 with network access to Hugging Face and verifies the selected profile against the pinned checkpoint and installed runtime. It stores public weights in the existing `rag-data` volume. Subsequent service queries load that snapshot offline.

```bash
docker compose build rags
docker compose run --rm --no-deps -T rags python - <<'PY'
import os
from rags.admission import load_profile
from rags.answerability import AnswerabilityScorer
profile = load_profile(os.environ["RAGS_ADMISSION_PROFILE"])
AnswerabilityScorer.from_profile(profile, os.environ["RAGS_MODEL_CACHE"], allow_download=True)
print("Verified", profile["profile_id"])
PY
docker compose up -d --force-recreate rags
```

In the paired checkout also run `docker compose up -d --force-recreate api worker` to load their policy and allowlist. To change a deployed profile, repeat the copy, ID lookup, prewarm and service recreation. The CPU image was validated for Linux x86-64. It installs the selected application extras from `uv.lock`, replaces the GPU Torch dependency tree with a hash-checked CPU closure and uses the profile’s own checkpoint and runtime identity checks. [CPU dependency hashes](../requirements/torch-cpu.txt) · [RAGs standalone Compose](../compose.yaml)

## Frozen grounded-v1 outcome

The original enforced benchmark at implementation revision `b8c0c31` returned exit status 2. It passed 21/21 execution and citation correctness checks and 6/11 quality checks. The profile remains experimental. An independently registered bilingual business holdout also missed its acceptance targets. [Original complete measurement](../reports/admission-verification-qwen-grounded-v1.json) · [Independent business measurement](../reports/admission-business-grounded-v1.json)

| Original frozen measure | Grounded-v1 | Required |
| --- | ---: | ---: |
| Answerable holdout retained | 15/16 | At least 15/16 |
| Unanswerable holdout refused | 16/16 | At least 13/16 |
| Semantic holdout retained | 7/8 | 8/8 |
| Admitted hybrid Recall@3 in each generation mode | 0.70 | At least 0.85 |
| Hybrid unanswerable refused in each generation mode | 4/4 | At least 3/4 |
| Exact structured cases in each generation mode | 6/6 | 6/6 |
| Temporal source accuracy in each generation mode | 0/4 | 4/4 |

Of the 82 generation-enabled regression requests, 45 returned a context-packing record, 15 per retrieval mode. Every record had empty dropped and truncated citation lists. The other 37 requests returned no packing record. The 82 retrieval-only requests also returned no packing record. This run did not exercise partial context packing.

Subsequent training-only experiments preserve this profile and the original gates. [Expanded calibration and development protocol](QWEN_EVIDENCE_V2_SPEC.md)

The runtime verification accepted one fixed calibration request and refused a second. It compared full-prompt and public-prefix logits on four separately authored bilingual requests, then repeated the public-prefix path in reverse order with concurrent calls. All four decisions matched, the largest absolute margin difference was 0.0, and the concurrent replays returned identical scores. [Actual CPU contract and numerical replay](../reports/admission-runtime-qwen-grounded-v1.json)
