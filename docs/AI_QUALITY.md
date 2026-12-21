# Tracing, document conversion and evaluation

See the [delivery plan](AI_QUALITY_PLAN.md). All three integrations are
optional. The API keeps its existing locked environment. The scripts use
Python 3.12 and inline dependencies in isolated uv environments. The first
run needs package downloads. Cache dependencies before working offline.

## Receive an authenticated workflow trace

Deploy this receiver before enabling the Agentic sender. The default
`RAGS_OTEL_TRUST_TRACEPARENT=false` keeps independent HTTP spans. For a
private service reached only through trusted ingress, set the following.

```sh
export RAGS_OTEL_ENABLED=true
export RAGS_OTEL_ENDPOINT=http://127.0.0.1:4318
export RAGS_OTEL_ALLOW_INSECURE=true
export RAGS_OTEL_TRUST_TRACEPARENT=true
```

Use HTTPS and disable the insecure flag outside a private development
network. Compose containers need a reachable collector hostname. A gateway
must remove or replace untrusted trace headers. Callers controlling IDs
could otherwise join unrelated traces or suppress sampling. The flag applies
to every authenticated request. IDs never grant permissions.

A single version-00 header with lowercase hexadecimal nonzero trace and
parent IDs links a child span. A clear sampling bit suppresses that span
while aggregate metrics continue. Invalid, repeated, untrusted and missing
headers start independent traces. Raw headers, baggage, source text and
tenant values stay out of OTLP. A query span measures the entire HTTP
operation. It does not measure embedding and vector search separately.

The companion [Agentic repository](https://github.com/MasterLKH180cm/agentic-system)
includes docs/AI_QUALITY.md in the coordinated release. That guide covers the collector and end-to-end check. Disable trust to restore
independent traces or disable OTLP to stop exports.

## Convert a local document

```sh
umask 077
uv run --script scripts/docling_import.py policy.pdf --document-id policy-v1 \
  --title "Returns policy" > policy.json
```

The output is a single request body for the existing authenticated
`POST /documents` route. Review the JSON locally before submitting it.
The command accepts local PDF, Markdown, DOCX and XLSX files up to 2 MB.
The converter limits page count to 150, text to 200,000 characters and
archive expansion to 32 MB. Run converters on untrusted files in isolated
workers with CPU, memory, time and network limits. Keep outputs private.

The source URN identifies the input bytes by SHA-256. Keep the original
separately. Citation offsets refer to converted Markdown. Confirm column
order, dates, units and numeric values against the original before use.
Default PDF conversion uses the model-free native pipeline. Scanned pages
require separate OCR dependencies and model provisioning. To request OCR
and table recognition in a prepared Docling environment, run its Python
interpreter directly with `scripts/docling_import.py ... --ocr`. The slim
script environment alone does not supply OCR models. Partial conversions
and empty results fail closed.

## Compare raw retrieval and admitted evidence

```sh
uv run --locked python -m rags.evaluate --dataset examples/eval_v02.json \
  --mode hybrid --k 3 --generate > evaluation.json
uv run --script scripts/score_ragas.py evaluation.json
```

The CLI accepts a complete successful evaluation, up to 16 MB, and sends
no questions or documents to a model. It uses Ragas 0.4.4 ID-based metrics.
Recall includes empty results as zero. Precision averages nonempty results
using distinct IDs, so it can differ from the existing fixed-denominator
Precision@K. Unlabelled cases are counted separately. Keep the existing
refusal and citation checks. Ragas has deprecated these two ID-based imports
ahead of 1.0. Revalidate before updating the pinned version.

For semantic scoring, an offline evaluation harness can call
`await faithfulness(question, query_result, judge=approved_judge)` from
`scripts.score_ragas` in the Ragas environment. Supply an approved
InstructorBaseRagasLLM. A supported response sends the question, answer and
cited text to that judge. Use synthetic or authorized de-identified inputs.
Unsupported responses return None. Undefined scores raise an error. The
60-second timeout bounds this evaluation, subject to judge cancellation.

## Local verification on 2026-12-21

The synthetic hybrid run evaluated 24 cases. Twenty had reference IDs.
Raw and admitted recall were both 0.85. Mean precision among nonempty
results was 0.5417 for each. Four cases had no reference IDs. This check
establishes metric compatibility on one dataset. A scripted judge exercised
both statement extraction and entailment schemas without a paid provider.

Native PDF, Markdown table, DOCX and XLSX fixtures were converted and passed to
the document API. The owner retrieved four citations and a second tenant
retrieved zero. No OCR weights or production documents were used.
