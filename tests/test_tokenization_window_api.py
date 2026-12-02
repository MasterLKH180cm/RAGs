"""Real ingestion/reindex/query parity across the bounded tokenizer windows."""
import pytest
from fastapi.testclient import TestClient

from rags.api import create_app
from rags.config import Settings
from rags.tokenization import _SpanTokenizer, resolve_tokenizer


pytestmark = pytest.mark.integration


@pytest.mark.parametrize("backend", ["unicode", "utf8_bytes", "tiktoken"])
def test_reindex_preserves_index_profile_source_spans_and_tenant_evidence(tmp_path, monkeypatch, backend):
    tokenizer_config = {"backend": backend}
    if backend == "tiktoken":
        tokenizer_config["encoding"] = "cl100k_base"
    settings = Settings(
        db_path=str(tmp_path / "windows.db"), keys={"owner-key": "owner", "other-key": "other"},
        key_roles={"owner-key": ("admin",), "other-key": ("admin",)},
        embedding_provider="local", model_provider="extractive", openai_key="",
        openai_base_url="https://api.openai.com/v1", embedding_model="offline-hash-v1",
        chat_model="extractive", anthropic_key="", anthropic_model="",
        tokenizer_config=tokenizer_config,
        chunking_config={"strategy": "fixed", "max_tokens": 128, "overlap_tokens": 16},
    )
    source = "windowanchorpolicy Session timeout is 30 minutes.\n" + "繁體中文 e\u0301 👩🏽‍💻 policy text.\n" * 200
    payload = {"document_id": "policy", "title": "Synthetic policy", "source": "fixture:window-policy",
               "text": source}
    headers = {"Authorization": "Bearer owner-key"}
    other = {"Authorization": "Bearer other-key", "X-RAGS-Tenant": "owner"}
    app = create_app(settings)

    def retained_chunks(revision):
        with app.state.service.store.connect() as connection:
            return [tuple(row) for row in connection.execute(
                "SELECT ordinal,content,start_char,end_char,token_count,tokenizer_id,token_unit,embedding "
                "FROM chunks WHERE tenant=? AND document_id=? AND revision=? ORDER BY ordinal",
                ("owner", "policy", revision),
            )]

    with TestClient(app) as client:
        # Build the actual persisted index using the previously used generic
        # source-window path, then reindex it using the optimized implementation.
        with monkeypatch.context() as previous:
            previous.setattr(type(resolve_tokenizer(tokenizer_config)), "_truncate_from", _SpanTokenizer._truncate_from)
            created = client.post("/documents", headers=headers, json=payload)
        assert created.status_code == 201, created.text
        baseline = created.json()
        original_chunks = retained_chunks(baseline["revision"])
        assert len(original_chunks) == baseline["chunks"] > 2
        query = {"question": "windowanchorpolicy", "mode": "sparse", "generate": False, "top_k": 1}
        before = client.post("/query", headers=headers, json=query).json()["citations"]
        assert before

        rebuilt = client.post("/documents/policy/reindex", headers=headers,
                              json={"expected_revision": baseline["revision"]})
        assert rebuilt.status_code == 200, rebuilt.text
        result = rebuilt.json()
        assert result["revision"] != baseline["revision"]
        assert result["profile_id"] == baseline["profile_id"]
        assert result["index_profile"] == baseline["index_profile"]
        assert retained_chunks(result["revision"]) == original_chunks
        assert retained_chunks(baseline["revision"]) == original_chunks
        assert client.post("/documents", headers=headers, json=payload).json()["unchanged"]
        after = client.post("/query", headers=headers, json=query).json()["citations"]
        assert [(item["text"], item["start_char"], item["end_char"]) for item in after] == [
            (item["text"], item["start_char"], item["end_char"]) for item in before
        ]
        assert all(item["text"] == source[item["start_char"]:item["end_char"]]
                   and item["revision"] == result["revision"]
                   and item["profile_id"] == baseline["profile_id"] for item in after)
        assert client.get("/documents/policy", headers=other).status_code == 404
        assert client.post("/query", headers=other, json=query).json()["citations"] == []
        changed = client.post("/documents", headers=headers, json={
            **payload, "text": "replacementpolicy Evidence changed after reindex.",
            "expected_revision": result["revision"],
        })
        assert changed.status_code == 201, changed.text
        assert client.post("/query", headers=headers, json=query).json()["citations"] == []
        assert client.delete("/documents/policy", headers=headers).status_code == 200
        assert client.get("/documents/policy", headers=headers).status_code == 404
