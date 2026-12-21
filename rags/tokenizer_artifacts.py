"""Operator-only local tokenizer registrations and verified artifact reads.

Registry validation performs no filesystem access or optional native imports.
Tenant requests select aliases; paths are never accepted as tokenizer selectors.
"""
from __future__ import annotations

from collections.abc import Mapping
import json
from pathlib import Path
import re


MAX_TOKENIZER_ARTIFACTS = 16
MAX_TOKENIZER_REGISTRY_BYTES = 128 * 1024
TOKENIZER_ALIAS = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}\Z")
SHA256 = re.compile(r"[0-9a-f]{64}\Z")
ARTIFACT_BACKENDS = frozenset({"huggingface", "sentencepiece"})


def _distinct_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Tokenizer registry contains duplicate fields")
        result[key] = value
    return result


def _artifact_mapping(value):
    if value is None:
        value = {}
    if isinstance(value, str):
        try:
            if len(value.encode("utf-8")) > MAX_TOKENIZER_REGISTRY_BYTES:
                raise ValueError("Tokenizer registry exceeds its byte budget")
            value = json.loads(value, object_pairs_hook=_distinct_object)
        except (json.JSONDecodeError, UnicodeError) as exc:
            raise ValueError("Tokenizer registry must be a JSON object") from exc
    if not isinstance(value, Mapping) or len(value) > MAX_TOKENIZER_ARTIFACTS:
        raise ValueError("Tokenizer registry requires at most 16 named artifacts")
    return value


def parse_tokenizer_artifacts(value) -> dict[str, dict[str, str]]:
    """Return a validated copy of a bounded operator registry, without loading it."""
    value = _artifact_mapping(value)
    result = {}
    for alias, entry in value.items():
        if not isinstance(alias, str) or not TOKENIZER_ALIAS.fullmatch(alias):
            raise ValueError("Tokenizer artifact aliases must be bounded simple names")
        if not isinstance(entry, Mapping) or set(entry) != {"backend", "path", "sha256"}:
            raise ValueError("Tokenizer artifacts require backend, absolute path and sha256")
        backend, path, digest = entry["backend"], entry["path"], entry["sha256"]
        if not isinstance(backend, str) or backend not in ARTIFACT_BACKENDS:
            raise ValueError("Tokenizer artifacts support huggingface or sentencepiece")
        if (not isinstance(path, str) or not path or len(path) > 4096
                or "\x00" in path or not Path(path).is_absolute()):
            raise ValueError("Tokenizer artifact requires a bounded absolute local path")
        try:
            path.encode("utf-8", errors="strict")
        except UnicodeError as exc:
            raise ValueError("Tokenizer artifact path contains invalid Unicode") from exc
        if not isinstance(digest, str) or not SHA256.fullmatch(digest):
            raise ValueError("Tokenizer artifact requires a lowercase SHA256 digest")
        result[alias] = {"backend": backend, "path": path, "sha256": digest}
    return result
