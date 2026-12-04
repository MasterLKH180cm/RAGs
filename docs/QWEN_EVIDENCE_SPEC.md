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
