"""Relational schema, record serialization and integrity checks."""
from __future__ import annotations

import json
from typing import Any

from rags import postgres
from rags.collections.models import (
    MAX_DIMENSIONS,
    MAX_DOCUMENT_CHARS,
    canonical_dense,
    canonical_metadata,
    canonical_sparse,
    record_ids,
    valid_text,
)
from rags.registry import CapabilityError

SCHEMA = """
CREATE TABLE IF NOT EXISTS rag_collections (
 tenant TEXT NOT NULL, id TEXT NOT NULL, name TEXT NOT NULL,
 metadata TEXT NOT NULL, configuration TEXT NOT NULL,
 generation BIGINT NOT NULL CHECK(generation>=0),
 created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
 fork_source_id TEXT, fork_source_generation BIGINT,
 PRIMARY KEY(tenant,id), UNIQUE(tenant,name)
);
CREATE TABLE IF NOT EXISTS rag_collection_versions (
 tenant TEXT NOT NULL, id TEXT NOT NULL, document TEXT,
 metadata TEXT NOT NULL, embedding TEXT NOT NULL,
 embedding_dimensions INTEGER NOT NULL CHECK(embedding_dimensions BETWEEN 1 AND 4096),
 sparse_embedding TEXT NOT NULL, created_at TEXT NOT NULL,
 PRIMARY KEY(tenant,id)
);
CREATE TABLE IF NOT EXISTS rag_collection_records (
 tenant TEXT NOT NULL, collection_id TEXT NOT NULL, id TEXT NOT NULL,
 version TEXT NOT NULL, created_at TEXT NOT NULL,
 PRIMARY KEY(tenant,collection_id,id),
 FOREIGN KEY(tenant,collection_id) REFERENCES rag_collections(tenant,id),
 FOREIGN KEY(tenant,version) REFERENCES rag_collection_versions(tenant,id)
);
CREATE INDEX IF NOT EXISTS rag_collection_version_refs
 ON rag_collection_records(tenant,version);
CREATE INDEX IF NOT EXISTS rag_collection_names ON rag_collections(tenant,name);
"""

TABLE_FIELDS = {
    "rag_collections": (
        "tenant", "id", "name", "metadata", "configuration", "generation",
        "created_at", "updated_at", "fork_source_id", "fork_source_generation",
    ),
    "rag_collection_versions": (
        "tenant", "id", "document", "metadata", "embedding", "embedding_dimensions",
        "sparse_embedding", "created_at",
    ),
    "rag_collection_records": ("tenant", "collection_id", "id", "version", "created_at"),
}
MAX_RECORDS = 10_000
MAX_SCAN_BYTES = 16 * 1024 * 1024
MAX_BATCH = 100
PAGE_SIZE = 32
MAX_GENERATION = 2 ** 63 - 1


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))


def _error(code: str, reason: str, status: int = 422) -> CapabilityError:
    return CapabilityError(code, reason, status)


def _invalid() -> CapabilityError:
    return _error("invalid_collection_input", "Collection input does not satisfy its bounded contract")


def _generation(value: int | None, *, optional: bool = True) -> None:
    if value is None and optional:
        return
    if type(value) is not int or not 0 <= value <= MAX_GENERATION:
        raise _invalid()


def _next_generation(current: int) -> int:
    if current >= MAX_GENERATION:
        raise _error("collection_limit_exceeded", "Collection generation limit has been reached")
    return current + 1


def _configuration(value: Any) -> dict:
    if not isinstance(value, dict) or set(value) != {"embedding", "sparse_space_id"}:
        raise ValueError("Invalid collection configuration")
    embedding = value["embedding"]
    fields = {"mode", "model", "endpoint", "space_id", "dimensions", "normalization"}
    if not isinstance(embedding, dict) or set(embedding) not in (fields, fields | {"profile_id"}):
        raise ValueError("Invalid embedding configuration")
    if embedding["mode"] not in {"configured", "external"} or embedding["normalization"] != "l2-f32-v1":
        raise ValueError("Invalid embedding configuration")
    if "profile_id" in embedding:
        from rags.embeddings.profiles import PROFILE_ID
        if (embedding["mode"] != "configured" or not isinstance(embedding["profile_id"], str)
                or not PROFILE_ID.fullmatch(embedding["profile_id"])):
            raise ValueError("Invalid embedding profile binding")
    valid_text(embedding["model"], 160)
    valid_text(embedding["endpoint"], 4096)
    valid_text(embedding["space_id"], 160)
    dimensions = embedding["dimensions"]
    if dimensions is not None and (type(dimensions) is not int or not 1 <= dimensions <= MAX_DIMENSIONS):
        raise ValueError("Invalid embedding dimensions")
    if embedding["mode"] == "external" and (dimensions is None or embedding["endpoint"] != "external"):
        raise ValueError("Invalid external embedding configuration")
    if value["sparse_space_id"] is not None:
        valid_text(value["sparse_space_id"], 160)
    return json.loads(_json(value))


def _prepared(records: list[dict]) -> list[dict]:
    try:
        if not isinstance(records, list) or not 1 <= len(records) <= MAX_BATCH:
            raise ValueError("Invalid record batch")
        record_ids([record["id"] for record in records])
        result = []
        for record in records:
            if set(record) != {"id", "document", "metadata", "embedding", "sparse_embedding"}:
                raise ValueError("Prepared records require every field")
            document = record["document"]
            if document is not None:
                valid_text(document, MAX_DOCUMENT_CHARS, allow_empty=True)
            result.append({
                "id": record["id"], "document": document,
                "metadata": canonical_metadata(record["metadata"]),
                "embedding": canonical_dense(record["embedding"]),
                "sparse_embedding": canonical_sparse(record["sparse_embedding"]),
            })
        if len(_json(result).encode("utf-8")) > MAX_SCAN_BYTES:
            raise _error("collection_limit_exceeded", "Prepared collection batch exceeds its byte limit")
        return result
    except (KeyError, TypeError, ValueError, UnicodeError) as exc:
        raise _invalid() from exc


def _decode_vector(raw: Any) -> list[float]:
    """Restore exact float32 values even from pgvector's shortest text format."""
    values = json.loads(raw) if isinstance(raw, str) else raw
    return json.loads(postgres.vector_literal(values, code="invalid_collection_input"))
