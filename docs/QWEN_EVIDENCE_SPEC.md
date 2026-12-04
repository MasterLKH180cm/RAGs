# Evidence assessment for the local Qwen profile

Retain the public immutable Qwen profiles, original model weights, citation contract, calibration objective and frozen verification gates. Fit the replacement to the calibration split only. The scorer sees the question and retrieved source text. Labels, IDs, expected answers, document identifiers and category names are excluded from inference.

Evaluate source-grounded answerability with an explicit distinction between evidence for a paraphrased question and a nearby fact about another field, entity, or time. Compare candidate task formulations on calibration and separately authored development questions covering English, Chinese, scoped factual requests, and abbreviated retrieval queries. Select and freeze the implementation and calibration before evaluation on the reserved fixtures. No retuning to those fixtures or loosening their thresholds.

Every original candidate stays bounded and traceable. A changed instruction, scoring rule, or window changes the scorer identity. Existing profile IDs must continue to dispatch through their original implementation. The new profile is eligible for use when it passes all 21 correctness checks and all 11 quality gates through the real CPU runtime.
