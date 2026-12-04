# Bilingual evidence assessment with two readings of each passage

The first source-grounded profile improved calibration and development scores but did not clear every independently registered business target. Keep that profile, its full original qualification and the first business measurement. Do not use their evaluation rows, example texts or labels in task development.

## Protocol before evaluation

A separate author prepares 32 balanced new calibration cases and 24 development cases independently of the reserved suites. The augmented training set includes the original 48 calibration items unchanged. It adds short lookup requests, procedures, scoped quantities, compound requests and instructions with an explicit negative outcome. Development covers English and Traditional Chinese.

Compare a single reader judgment with an equal-weight combination of two tasks. Both use the original local checkpoint, tokenizer and public-prefix isolation. The reader task uses the exact frozen grounded-v1 prompt. The second task starts an actual source-only short answer with `Answer` followed by the requested detail or `Missing` followed by the absent field. Its examples include indirect negation, conditions, date/entity scope and a short keyword request. Both labels are single tokens. Each view sees only the source and request. The model scores its first output token, so neither judgment requires free-form generation.

Normalize each task's margin using the negative and positive class medians measured on the 48 original calibration cases. Subtract the negative median and divide by the positive-minus-negative median. Average both normalized margins per passage, then take the maximum over the retrieved candidates. Fit the acceptance threshold only on the augmented calibration split, using at least 95% positive retention, maximum specificity, and the midpoint of the chosen gap. Also measure the single reader with the same augmented calibration. Compare calibration retention, refusal, paraphrase retention and predeclared development coverage. Preserve the single-view method if the two-view result fails to improve measured development accuracy without sacrificing calibration specificity. Publish the chosen profile and all development misses before any fresh reserved test.

The frozen original verification still enforces its 21 correctness and 11 quality criteria. A separate 32-question blind fixture was registered independently before selection. A new profile must pass the unchanged original and fresh independent targets. Record the earlier business suite as a regression measurement with its previous exposure disclosed.

## Fallback experiment before reserved evaluation

On the expanded 80-case calibration, the reader judgment alone reached its 38/40 positive floor by reducing its threshold to −5.25. It then refused 27/40 missing-answer cases. A new candidate must demonstrate at least 38/40 retained positives and 33/40 refused negatives on that training suite before spending the newly reserved blind. Check the 24 development cases separately for at least 11/12 positive retention and 10/12 negative refusal. Record misses and every attempted method.

The fallback tests a different question for the model. First, greedily generate a short answer using the source or the reserved answer `UNKNOWN`. Stop at the first complete abstention, end-of-turn or 36 generated tokens. A complete abstention receives score zero. For a substantive draft, a second fixed instruction grades the source, request and draft together with the single tokens `Valid` and `Invalid`. A missing-detail response is invalid for a factual lookup. Use the logistic transform of the Valid minus Invalid margin. A positive score expresses relative support. It does not establish a probability of correctness. No free-form draft is returned to a user or shared between requests.

The feasibility pilot takes the first four augmentation cases in each language and answerability class, in the authored order. It has 16 cases. Continue to the complete calibration and development splits if seven of eight answerable pilot cases produce a substantive draft and a single pilot threshold can distinguish at least seven positives and six negatives. This pilot, calibration, and development data remain eligible for development only. The original official suite and all independent business fixtures stay excluded from implementation choices.

## Fixed single-forward alternative

A second bounded fallback scores four distinct possible forms of a source-grounded answer. The single-token labels are FACT for an evidenced value or procedure, YES and NO for the two established answers to a polar question, and UNKNOWN for absent information. An explicit negative answer is a supported class. Compute the log-sum-exp of the three supported logits minus the UNKNOWN logit. Use the same augmented calibration, midpoint objective, and 38/40 positive, 33/40 negative, 11/12 development positive and 10/12 development negative entry requirements. Measure the one-forward method on its own. Keep the draft verification pilot and measurements distinct. No reserved suite selects between these alternatives. If both meet the requirements, select by development correct count, calibration negative refusal, then the lower inference cost.

Development data has an explicit `development` split. Use a frozen profile and a new report path to measure it. The CLI accepts qualification flags only for reserved holdouts.

```bash
python -m rags.admission_eval evaluate \
  --dataset examples/admission_development_grounded_v2.json \
  --profile profiles/admission-qwen-grounded-v1.json \
  --cache-dir /srv/rags/models --report reports/local-development.json
```

The single reader and paired reader/answer-start failed the expanded training and development criteria. The four-answer-type trial retained 39/40 calibration positives and refused 29/40 negatives. On development it retained 11/12 positives and refused 6/12 negatives. Neither approach advanced to the new blind. The bounded-generation feasibility pilot retained 8/8 positives and refused 7/8 negatives. Its median duration on the shared CPU was 18.5 seconds per passage, with 83.9 seconds for the slowest of the 16. [Reader and answer-start trials](../reports/admission-grounded-v2-development-trials.json) · [Answer-type trial](../reports/admission-answer-types-development-v2.json) · [Generated-answer pilot](../reports/admission-draft-pilot-v2.json)

On the full 80-case training set, the generated-answer method retained 38/40 positives and refused 37/40 negatives. Its fitted threshold was 0.9894789881291204. Independent development workers then measured 11/12 retained positives and 9/12 refused negatives. The refusal requirement was 10/12. This method stayed outside the service's selectable profiles and did not advance to the newly reserved business blind. Median observed development time was 17.1 seconds per source and the slowest measurement was 116.0 seconds. [80 training scores](../reports/admission-draft-calibration-v2.json) · [All development decisions and timings](../reports/admission-draft-development-v2.json)
