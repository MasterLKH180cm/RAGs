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
