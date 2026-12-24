# Neutrino-2 local generation

## Integration contract

The opt-in `neutrino-2-local` profile connects text generation and the
standalone agent router to one operator-started Fermion process on
`http://127.0.0.1:18082/v1`. Ports 8000 and 8001 belong to the applications.
Keep the offline defaults, tenant authorization, retrieval, evidence checks,
index identity, existing model protocols and tool permissions intact. No model
download, credential discovery, network probe or database creation during init
or configuration checks.

- Use the approved ID `fermion/neutrino-2` internally and send the default
  served ID `neutrino-2` over Chat Completions. Require that ID on replies.
  Use bounded `max_tokens`, low reasoning effort and UTF-8 byte budgeting.
  Keep reasoning out of answers, tool arguments, replays and usage records.
- Restrict keyless HTTP to literal loopback, bypass proxies and redirects.
  Reject ambiguous credentials, incompatible model or effort settings,
  incomplete replies and unadvertised tools. Keep embeddings independent.
  Reject vision and embedding calls to this text model before dispatch.
- Verify generated configuration and direct answers, source isolation and
  tool turns over loopback HTTP. Add a preset to the six-case benchmark.
  Require deployment provenance for live runs. Keep fixture results distinct
  from hardware speed, memory use and answer quality.
- The Collider bridge sets the local `model_generation` feature to false.
  Its search schema must default to retrieval only, even when a caller omits
  `generate`. Explicit generation requests still require authorization.

## Run the model once

Use [Fermion's supported hardware](https://www.fermionresearch.com/docs/backends/).
Neutrino-2 needs Apple silicon with Metal 4 or Linux x86-64 with a supported
NVIDIA GPU. CPU-only Linux cannot run this model. Install the runtime outside
the application environment. The first serve downloads model artifacts.

```sh
uv tool install --python 3.12 fermion-research==0.3.29
fermion doctor --port 18082
fermion serve neutrino-2 --host 127.0.0.1 --port 18082 --ctx 32k --kv auto
```

Wait for `curl --noproxy '*' -fsS http://127.0.0.1:18082/v1/models` to list
`neutrino-2`. Keep this unauthenticated service on a trusted machine. Anyone
with local access to the port can use it. Leave the server running and
choose one application setup below.

### RAGs alone

In a clean shell with this checkout installed, create a private profile.
Existing environment variables take precedence. Use a new directory for
each profile so existing credentials and indexes stay intact.

```sh
mkdir -m 700 model-neutrino
rags init --profile neutrino-2-local --directory model-neutrino
rags doctor --env-file model-neutrino/.env --no-db
rags agent doctor --env-file model-neutrino/.env
rags serve --env-file model-neutrino/.env
```

The first three RAGs commands work without a running model. Keep the generated
files private. Use the usual [document and query flow](../README.md#quick-start)
with this profile's credentials. Set `generate` to `true` for a cited answer or
`false` for retrieval only. Standalone agent calls select the alias `neutrino`.
The local hashing embedder handles indexing. The text model cannot produce
embeddings or image captions. The profile allows 24,576 units with conservative
UTF-8 byte counting and caps each completion at 2,048 tokens including reasoning.

### RAGs with agentic-system

Use compatible sibling checkouts of both projects. From `agentic-system`, run
`python3 scripts/ai-start.py --local --neutrino-2` in a second terminal. This
starts RAGs on port 8000, the Agent API on 8001 and an independent worker.
It uses its own data under `~/.rag-agent-local`. The worker requests evidence
without asking RAGs to generate a second answer. See `docs/NEUTRINO_2.md` in
the agentic-system checkout for Collider and MCP. Stop the launcher before
switching modes. Omit `--neutrino-2` to resume offline execution.

## Verify behavior and measure performance

For live task checks, supply the actual
[deployment manifest](MODEL_BENCHMARK_SPEC.md) for
`FermionResearch/Neutrino-2`, including the runtime and model revisions,
artifact digest, quantization, context and hardware. Set `MANIFEST` to its path.
Missing deployment evidence blocks the live run before inference.

```sh
python -m rags.model_benchmark run --preset neutrino-2-local \
  --deployment-manifest "$MANIFEST" --concurrency 1 --repetitions 1 \
  --output-tokens 2048 --timeout-seconds 90 --max-duration-seconds 900 \
  --output reports/testing/neutrino-2.json
```

The six synthetic tasks check application behavior. To measure raw decode speed,
stop the server to free GPU memory, then run the two commands below on the
same machine. Record the hardware, runtime, context, KV mode and draft setting.
A larger server window does not raise the application's budgets automatically.

```sh
fermion bench neutrino-2 --ctx 32k --kv auto --tokens 256
fermion bench neutrino-2 --ctx 32k --kv auto --tokens 256 --no-spec
```

[Vendor results and model card](https://huggingface.co/FermionResearch/Neutrino-2)
describe specific workloads. HTTP fixtures exercise parsing, accounting and
access controls. They provide no measurement of model speed or accuracy.
