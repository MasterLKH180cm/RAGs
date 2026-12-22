# syntax=docker/dockerfile:1
FROM python:3.12-slim AS base
RUN apt-get update && apt-get install -y --no-install-recommends libjpeg62-turbo libwebp7 libwebpdemux2 libwebpmux3 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.13.9 /uv /uvx /bin/
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 RAGS_ENV=production \
    UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 UV_PYTHON_DOWNLOADS=never \
    PATH="/app/.venv/bin:$PATH"
WORKDIR /app
FROM base AS build
RUN apt-get update && apt-get install -y --no-install-recommends build-essential libjpeg-dev zlib1g-dev libwebp-dev \
    && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml uv.lock ./
COPY scripts/restrict_frozen_inference.py /tmp/
COPY requirements/torch-cpu.txt /tmp/rags-torch-cpu.txt
ARG RAGS_EXTRAS=postgres,pdf,mcp,vision
RUN --mount=type=cache,target=/root/.cache/uv \
    set -eu; set --; cpu_admission=false; \
    for extra in $(printf '%s' "$RAGS_EXTRAS" | tr ',' ' '); do \
      set -- "$@" --extra "$extra"; \
      if [ "$extra" = answerability ]; then cpu_admission=true; fi; \
    done; \
    if [ "$cpu_admission" = true ]; then \
      test "$(uname -m)" = x86_64 || { echo "The CPU answerability image requires Linux x86-64" >&2; exit 1; }; \
      uv export --locked --no-dev --no-emit-project --no-annotate --prune torch \
        --prune transformers --prune tokenizers --prune huggingface-hub "$@" \
        --output-file /tmp/rags-image-deps.txt --quiet; \
      uv venv .venv; \
      uv pip sync --python .venv/bin/python --torch-backend cpu --require-hashes \
        /tmp/rags-image-deps.txt /tmp/rags-torch-cpu.txt; \
      .venv/bin/python -I /tmp/restrict_frozen_inference.py; \
    else \
      uv sync --locked --no-dev --no-install-project "$@"; \
    fi
COPY README.md ./
COPY rags ./rags
COPY frontend ./frontend
RUN --mount=type=cache,target=/root/.cache/uv \
    set --; for extra in $(printf '%s' "$RAGS_EXTRAS" | tr ',' ' '); do set -- "$@" --extra "$extra"; done; \
    if [ -f /tmp/rags-image-deps.txt ]; then \
      uv pip install --python .venv/bin/python --no-deps . && uv pip check --python .venv/bin/python; \
    else \
      uv sync --locked --no-dev --no-editable "$@"; \
    fi

FROM base
COPY --from=build /app/.venv /app/.venv
RUN useradd --uid 10001 --create-home appuser \
    && mkdir -p /app/data && chown appuser:appuser /app/data
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=4s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import http.client; c=http.client.HTTPConnection('127.0.0.1',8000,timeout=3); c.request('GET','/live'); raise SystemExit(c.getresponse().status != 200)"]
CMD ["uvicorn", "rags.api:app", "--host", "0.0.0.0", "--port", "8000"]
