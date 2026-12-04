# Independent span corroboration of a source-grounded draft

This final training trial uses two different pretrained model families on the same original passage. The Qwen draft/verification method and the XLM-R SQuAD2 reader were previously measured independently. No joined per-case XLM scores or outcomes were reviewed before registering this rule. There is one combination, with no weight or threshold search on development data.

## Fixed computation

1. Generate the bounded source-only Qwen draft and compute its Valid/Invalid verification score `q` exactly as in the [draft trial](QWEN_EVIDENCE_V2_SPEC.md). If the proposal abstains or the score is zero, the final score is zero and the span reader can be skipped.
2. For a substantive proposal, run the independently pretrained, pinned `deepset/xlm-roberta-base-squad2` reader on the original question and source. Use its existing maximum span length of 30 tokens, 256-token input and 128-token overlap. Let `m` be its best valid source-span margin over the null span, using the previously recorded overflow-window rule. Compute the corroboration factor `s = sigmoid(m)`. Model inputs exclude labels, dataset IDs, references and fixture categories.
3. Scale the Qwen verification odds by the corroboration factor. For `p = min(q, nextafter(1, 0))`, compute `p*s / ((1-p) + p*s)` in double precision. This function is monotone in both independent scores, and the span reader can only reduce the draft's support. An exact abstention stays zero. Use the maximum combined score over the original candidate passages. Neither component is interpreted as a calibrated probability of factual correctness.
4. Use the historical 95% positive-retention floor and greatest specificity, then retention and gap-midpoint tie rule on the fixed 80-case training split. Require at least 38/40 positives and 33/40 refused negatives. Freeze that one result before measuring the fixed 24 development cases. Require at least 11/12 retained positives and 10/12 negative refusals. Development does not select a different score or threshold. Any eligible candidate must pass native parity and resource checks before its recipe is frozen for independent qualification.

## Runtime qualification limits

Run locally without downloads, with pinned CPU weights and two PyTorch intra-op and inter-op threads per worker. Load at most one copy of each model per worker. Keep the existing 20-passage, 2,000-question-character and 200,000-total-source-character bounds, the Qwen 1,024-token prompt bound for each stage and the 36-token maximum draft. Bound XLM-R evaluation to the first eight overflow windows of each source and record whether this shortened the input. Confirm that every measured calibration/development example used at most eight windows.

Check peak single-worker resident memory at or below 7 GiB and process-cold elapsed time at or below 180 seconds for loading the locally cached, hash-verified checkpoints and scoring one supported bilingual-fixture source. The warmed 24-case development check requires a maximum of 150 seconds per source and a median at or below 35 seconds per source on this CPU. Report per-case timings, peak memory, startup and overall elapsed time. A candidate that misses any eligibility target stays outside the service and the newly registered blind remains sealed. No further combination variants are authorized by this specification.

## Reproduction

Run the commands from the repository root with Python 3.12 on Linux x86-64. The native replay uses the CPU runtime in the grounded-v1 profile, including PyTorch 2.15.0+cpu, Transformers 5.15.1 and tokenizers 0.22.2. The measured environment also had sentencepiece 0.2.3 and protobuf 7.36.2. Prepare the Qwen cache at its grounded-v1 revision and the XLM-R snapshot at revision `a5fab9908c8d856e8c583fd41ba6d92444e46477`. The readers check the local files against the recorded hashes.

Prepare the research Python environment before switching off the network. Use the resulting interpreter for all three commands below.

```bash
bash scripts/install-answerability.sh ../.venv-corroboration
uv pip install --python ../.venv-corroboration/bin/python -c requirements/answerability.txt \
  'sentencepiece==0.2.3' 'protobuf==7.36.2'
uv pip check --python ../.venv-corroboration/bin/python
source ../.venv-corroboration/bin/activate
```

```bash
python -m scripts.corroboration_trial calibrate --output /tmp/corroboration-calibration.json
HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false python -m scripts.corroboration_trial develop \
  --calibration /tmp/corroboration-calibration.json --qwen-cache /srv/models/qwen-cache \
  --xlm-snapshot /srv/models/xlm-squad2 --output /tmp/corroboration-development.json
HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false python -m scripts.verify_span_reference \
  --xlm-snapshot /srv/models/xlm-squad2 --output /tmp/corroboration-span-replay.json
```

Calibration joins the previously measured Qwen and XLM-R scores by fixture, case and passage, then fits the registered cutoff. The native development run repeats the actual Qwen generation and verification and the independent XLM-R check in one process. The separate span replay checks all 104 sources, including the ones where the native workflow skipped XLM-R after a Qwen abstention. The independent replay reproduced the original XLM-R margin for each of the 104 sources. Every source fit one window, including the 47 where Qwen abstained. [Per-source window and margin replay](../reports/admission-corroboration-span-replay.json)

Each command requires a new output path. [Original XLM-R per-source margins](../reports/admission-xlmr-source-margins.json) · [Frozen calibration](../reports/admission-corroboration-calibration.json)

## Measured single-worker result

Calibration retained 38/40 answerable cases and refused 36/40 missing-answer cases at 0.4743978838440918. Native development retained 11/12 positives and refused 10/12 negatives. Its per-source component and combined scores exactly reproduced the reference calculations. Process-cold loading and the first Chinese source took 32.12 seconds. Peak resident memory was 3.63 GiB. The median warmed development source took 12.58 seconds. The slowest took 151.82 seconds on the shared CPU host, exceeding the registered 150-second limit. This implementation was ineligible for independent qualification. The fresh business set was not used in this trial. [All 24 native decisions, source timings and eligibility checks](../reports/admission-corroboration-development.json) · [Public-instruction prefill implementation check](QWEN_PREFIX_RUNTIME_CHECK.md)

The public-prefix diagnostic reproduced token sequences and scores on four additional examples, with faster execution on two and slower execution on two. A separate full-forward run using resident Qwen weights received SIGKILL during startup. It completed zero development cases and supplied no eligible runtime to freeze. [Runtime diagnostics and raw measurements](QWEN_PREFIX_RUNTIME_CHECK.md)
