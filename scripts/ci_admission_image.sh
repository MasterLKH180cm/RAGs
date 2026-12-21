#!/usr/bin/env bash
# Use the job-owned public model cache and a disposable image to exercise the shipped HTTP service.
set -euo pipefail
profile=admission-qwen-grounded-v1.json
image="rags-admission-cpu:${GITHUB_RUN_ID:-local}"
work="$(mktemp -d)"
container=""
cleanup() {
  if [[ -n "$container" ]]; then docker rm -f "$container" >/dev/null; fi
  rm -rf "$work"
}
trap cleanup EXIT

mkdir -p "${RAGS_MODEL_CACHE:?Set a job-owned public model cache}" "$work/config"
# Share only the job's public model cache with the image user; newly created directories inherit this group.
find "$RAGS_MODEL_CACHE" -type d -exec chmod g+rwsx {} +
find "$RAGS_MODEL_CACHE" -type f -exec chmod g+rw {} +
cp "profiles/$profile" "$work/config/$profile"
docker build --build-arg RAGS_EXTRAS=postgres,pdf,mcp,vision,answerability --tag "$image" .
options=(--group-add "$(id -g)" --env RAGS_ADMISSION_POLICY=calibrated_required
  --env "RAGS_ADMISSION_PROFILE=/app/config/$profile" --env RAGS_MODEL_CACHE=/app/data/models
  --env HF_HUB_DISABLE_TELEMETRY=1 --mount "type=bind,src=$work/config,dst=/app/config,readonly")
docker run --rm -i "${options[@]}" --mount "type=bind,src=$RAGS_MODEL_CACHE,dst=/app/data/models" "$image" python - <<'PY'
import os
from importlib.metadata import distributions
import torch
from rags.admission import load_profile
from rags.answerability import AnswerabilityScorer

assert os.getuid() == 10001 and torch.version.cuda is None
names = [d.metadata["Name"].lower() for d in distributions()]
assert not any(n.startswith(("cuda-", "nvidia-", "triton")) for n in names)
profile = load_profile(os.environ["RAGS_ADMISSION_PROFILE"])
AnswerabilityScorer.from_profile(profile, os.environ["RAGS_MODEL_CACHE"], allow_download=True)
print("Prepared profile", profile["profile_id"])
PY

RAGS_KEYS_JSON="$(python3 -c 'import json,secrets; print(json.dumps({secrets.token_urlsafe(32):"fixture"}))')"
export RAGS_KEYS_JSON
container="$(docker run -d --network none "${options[@]}" --env RAGS_KEYS_JSON \
  --env HF_HUB_OFFLINE=1 --mount "type=bind,src=$RAGS_MODEL_CACHE,dst=/app/data/models,readonly" "$image")"
docker exec -i "$container" python - <<'PY'
import json
import os
import time
import httpx
from rags.admission import load_profile

key = next(iter(json.loads(os.environ["RAGS_KEYS_JSON"])))
profile = load_profile(os.environ["RAGS_ADMISSION_PROFILE"])
with httpx.Client(base_url="http://127.0.0.1:8000", headers={"Authorization": f"Bearer {key}"},
                  trust_env=False, timeout=180) as client:
    for attempt in range(60):
        try:
            if client.get("/health").is_success:
                break
        except httpx.ConnectError:
            pass
        time.sleep(1)
    else:
        raise RuntimeError("Container HTTP service did not become ready")
    document = {"document_id": "field-visits", "title": "Inspection times",
                "text": "The apiary inspection takes place every Wednesday. Visitors meet the beekeeper beside the east gate."}
    client.post("/documents", json=document).raise_for_status()
    response = client.post("/query", json={"question": "On which weekday is the apiary inspection?",
                                           "mode": "naive", "top_k": 1, "generate": False})
    response.raise_for_status()
    decision = response.json()["admission"]
    assert decision["profile_id"] == profile["profile_id"] and decision["decision"] == "accept"
    print("Offline CPU HTTP admission:", decision["profile_id"], decision["decision"])
PY
