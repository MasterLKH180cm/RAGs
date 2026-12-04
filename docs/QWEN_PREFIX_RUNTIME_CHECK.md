# Public instruction prefill for the draft and verifier

The registered single-worker trial observed a 151.819-second development source with its 150-second ceiling. Its result and resource decision remain part of the record. The baseline computes the same public system instruction on each draft and each validation. A separate implementation check may precompute those two token prefixes and immutable key/value states once per process, cloning the applicable state per invocation. Questions, document text and draft answers belong only to the invocation. The XLM-R algorithm, model files, token budgets, prompt bytes, scores, calibration threshold, eligibility limits and independent gates stay frozen.

Check the mechanism first on separate synthetic bilingual questions. Compare the generated token sequence, abstention and exact binary64 verification score with a complete-prompt forward pass, including reversed request order. Measure elapsed time with both paths on the same hardware. Before qualifying an implementation, verify every previously measured calibration and development score, the model hashes, window sizes and all of the original single-worker resource limits. Record this implementation's own process-cold start and all warmed development timings. Disclose any parity mismatch or gate failure. The reserved datasets are only available to an eligible implementation with a frozen recipe.

## Public prefix probe results

Both paths produced identical draft token sequences and exactly equal verification scores on all four cases. The two public prefixes contained 292 and 264 tokens. Computing them took 8.967 seconds once. Their SHA-256 fingerprint was identical before and after the four cases. Peak process RSS was 3,854,831,616 bytes (3.59 GiB).

| Probe | First path | Generated tokens | Full prompt (s) | Cached prefix (s) |
| --- | --- | ---: | ---: | ---: |
| English lookup | Full prompt | 4 | 105.420 | 115.784 |
| Chinese lookup | Cached prefix | 11 | 369.070 | 178.209 |
| English abstention | Full prompt | 0 | 25.219 | 39.410 |
| English multi-detail request | Cached prefix | 36 | 1192.079 | 1151.740 |

The cached path finished faster on two cases and slower on two. Each case ran once per path on a host experiencing heavy paging. The first path alternated by case. A full replay in reverse request order remains unmeasured. The timings cover Qwen draft and verification work only. A decision to use prefix caching would require the complete calibration, development and resource checks above. [Complete native measurement](../reports/admission-draft-prefix-probe.json)

From the repository root on Linux, use the pinned CPU environment and a local Qwen model cache to reproduce the four comparisons. Choose a new output path.

```bash
HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
  python -m scripts.probe_draft_prefix --qwen-cache /srv/rags/models --output reports/local-draft-prefix-probe.json
```

## CPU weight storage check

The full-forward and public-prefix timing probe encountered heavy host paging. File-residency samples alone cannot show which tensor incurred a fault because the decoder can tie its output matrix to the input embeddings. A separate runtime check keeps the baseline's complete-prompt computation and changes only how Qwen weights enter memory. Read each tensor from the verified safetensors shard using the pinned library's CPU `pread` backend. Pass the exact state dictionary to the native Qwen3 loader with the original model configuration, both generation end-of-sequence IDs, eager attention and bfloat16. Keep one model per worker and use the registered XLM-R reader. A tiny two-shard Qwen3 fixture checks both tied and distinct input/output weights, all tensor values and native logits before the full checkpoint run.

Use a fresh two-thread process after the prefix probe exits. Record the active parameter storage, resident peak, per-source process page faults, process-cold first supported source and all 24 development scores and times. Apply the same fixed threshold and all original CPU and quality limits. Verify every archived training source score before freezing an eligible implementation. Report this measurement separately from the original full-forward result. The independent cases cannot guide the choice of weight storage, prompt or threshold.

### Full-size CPU storage result

Both tiny two-shard fixtures reproduced every weight, the native logits, the end-of-sequence IDs and the expected embedding alias. The full-size process received SIGKILL during startup, before it recorded a loaded model pair or scored the cold source. The supervisor recorded a peak of 3,833,004,032 bytes (3.57 GiB), 198 major faults and 962,384 minor faults. The host reported 5,084,704 KiB available and zero swap before launch. The available diagnostics do not establish what sent the signal. The experiment produced no full-size residency, latency or quality measurement. The candidate remained ineligible for independent evaluation. [Original checkpoint and supervisor measurements](../reports/admission-corroboration-storage-interruption.json)

The supervisor now records the exact child signal, kernel resource counts and last checkpoint in an interruption report. On Linux, a worker killed by SIGKILL returns shell status 137. The original attempt preceded this change and its wrapper returned 247.

Run the registered storage experiment with fresh output paths and the pinned local model caches.

```bash
HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false python -m scripts.corroboration_trial develop \
  --qwen-storage pread --calibration reports/admission-corroboration-calibration.json \
  --qwen-cache /srv/models/qwen-cache --xlm-snapshot /srv/models/xlm-squad2 \
  --progress /tmp/corroboration-pread-progress.json --output /tmp/corroboration-pread-result.json
```
