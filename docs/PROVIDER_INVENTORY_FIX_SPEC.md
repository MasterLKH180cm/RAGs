# Provider compatibility and technical inventory correction

## Scope

The December 2026 inventory found two inconsistencies in the existing embedding
configuration path. This change repairs those paths and publishes a source-linked
technical inventory; it does not add a new provider, retrieval algorithm or model
quality claim.

## Required behavior

1. A fresh `rags init --profile ollama` must resolve to the native Ollama embedding
   adapter at the loopback server root. It must explicitly select local no-auth,
   apply the Nomic search query/document prefixes, and send `truncate: false`.
   The adapter's native input-window enforcement and bounded transport remain
   authoritative. Generation keeps its supported OpenAI-compatible endpoint.
   No fabricated embedding credential or approximate tokenizer may be used to
   bypass the embedding input contract. Existing files remain protected from
   overwrite. Previously generated configuration requires an explicit update and
   reindexing if its embedding identity changes.
2. Router request validation, returned vector validation and the typed embedding
   reply must agree with the supported 1..16,384 embedding-dimension contract.
   Reject out-of-range dimensions, mismatched vector lengths and non-finite or
   non-numeric values before accepting a result. When a one-input response
   supplies an `index`, require the integer `0` rather than silently accepting a
   different input's vector or a boolean. Omitted indexes remain compatible.
   PostgreSQL document vectors retain their 16,000-dimension storage limit;
   collection records retain their independent 4,096-dimension limit.
3. Publish a maintained technical inventory with links to implementation sources
   and deeper guides. Include generation, all embedding presets, tokenizers,
   retrieval/chunking, storage, SDK/API, MCP, native tools, workflows, memory,
   security, observability, model selection UX and material limits. Distinguish
   optional integrations and verified execution from model-quality claims. Fix
   superseded provider/tokenizer tables and add README navigation.

## Acceptance evidence

- Exercise a generated Ollama profile through actual configuration resolution
  and a bounded loopback HTTP embedding server, covering ingestion and retrieval,
  task prefixes, no embedding Authorization header and `truncate: false`.
- Cover router dimension boundaries 16,000, 16,001, 16,384 and rejection at
  16,385, including the real response parsing path and existing malformed-vector
  protections. Tests must not require model credentials or download weights.
- Run the affected tests, existing core regression suite, lint, document/link
  checks and repository CI. Keep coverage and no-skip gates unchanged.
- Review the exact published head and merge only after required CI and review
  findings are resolved. The companion execution-plane inventory must point to
  the corrected RAG implementation for its model and tokenizer catalog.

## README publication requirements

The repository README must contain the technical specifications directly, with
navigation to its in-page section and deeper links to the complete inventory.
List generation providers and shipped defaults, all 22 embedding preset IDs and
model IDs, all 8 tokenizer choices and their independent configuration roles,
MCP transport/tool names, native function calling, retrieval/chunking, storage,
workflows, authentication, observability and material limits. Preserve the quick
start and its executable markers. Mark optional runtimes and distinguish catalog
availability from trained inference or quality evidence. Validate source counts,
Markdown links/anchors and live README onboarding; retain existing CI/review gates.
