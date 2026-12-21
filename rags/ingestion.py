"""Document indexing, hierarchy construction and reindexing."""
from dataclasses import asdict
import hashlib
import json
import math
import re
import uuid


from rags.chunking import (
    ALGORITHM_VERSION, MAX_INDEX_RECORDS, MAX_MATERIALIZED_BYTES,
    SENTENCE_BOUNDARY, chunk_document, index_fingerprint,
)
from rags.native import cluster_vectors
from rags.registry import CapabilityError
from rags.storage import timestamp
from rags.tokenization import ContextItem, pack_context, resolve_tokenizer



def now() -> str:
    return timestamp()


def _identifier(*parts: str) -> str:
    return hashlib.sha256("\0".join(parts).encode()).hexdigest()[:32]


def _text(value, field: str, maximum: int = 2000) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > maximum:
        raise CapabilityError("invalid_model_output", f"Invalid {field} in model output", 502)
    return value.strip()


class Ingestion:
    @staticmethod
    def _source_fields(metadata, rows, text):
        metadata = dict(metadata or {})
        if any(k.startswith("_rags_") for k in metadata):
            raise ValueError("Metadata keys starting _rags_ are reserved")
        if rows is not None:
            if not rows or len(rows) > 1000 or any(not isinstance(r, dict) or not r for r in rows):
                raise ValueError("Structured documents require 1..1000 non-empty row objects")
            for row in rows:
                if any(not isinstance(k, str) or not 1 <= len(k) <= 128 or type(v) not in (str, int, float, bool, type(None)) for k, v in row.items()):
                    raise ValueError("Structured rows require scalar fields")
            text = "\n".join(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) for row in rows)
            metadata["_rags_rows"] = rows
        if not isinstance(text, str) or not text.strip() or len(text) > 200_000:
            raise ValueError("Source text must contain 1..200000 characters")
        return metadata, text

    def _index_profile(self, existing, config, tok, features) -> dict:
        """Preserve known dimensions only for an unchanged embedding identity."""
        embedding_endpoint = self.provider.embedding_endpoint
        context_endpoint = self.settings.generation_endpoint if self.settings.model_provider != "extractive" else "extractive"
        old_profile = existing["index_profile"] if existing else {}
        previous_dimensions = old_profile.get("embedding_dimensions") if (
            old_profile.get("embedding_model") == self.provider.embedding_model
            and old_profile.get("embedding_endpoint") == embedding_endpoint
            and old_profile.get("embedding_space_id", "") == self.settings.embedding_space_id
        ) else None
        profile = {
            "algorithm": ALGORITHM_VERSION, "chunking": asdict(config), "tokenizer": tok.profile,
            "semantic_model": self.provider.embedding_model if config.strategy == "semantic" else None,
            "context_model": self.provider.model_identity if config.strategy == "contextual" else None,
            "embedding_model": self.provider.embedding_model, "features": features,
            "embedding_endpoint": embedding_endpoint, "embedding_dimensions": previous_dimensions,
            "context_endpoint": context_endpoint if config.strategy == "contextual" or features else None,
            "prompt_revision": "native-context-graph-summary-v2.0",
            "summary_model": self.provider.model_identity if "hierarchy" in features else None,
            "graph_extractor": self.provider.model_identity if "graph" in features and self.provider.has_generation else "explicit-edges-v1",
        }
        if self.settings.embedding_space_id:
            profile["embedding_space_id"] = self.settings.embedding_space_id
        return profile

    @staticmethod
    def _same_source(existing, checksum, title, source, metadata) -> bool:
        return (existing is not None and existing["checksum"] == checksum and existing["title"] == title
                and existing["source"] == source and existing["metadata"] == metadata)

    def ingest(self, tenant: str, title: str, text: str, source: str, metadata: dict | None = None,
               document_id: str | None = None, *, chunking: dict | None = None, tokenizer: dict | None = None,
               index_features: list[str] | None = None, rows: list[dict] | None = None,
               valid_from: str | None = None, valid_to: str | None = None,
               expected_revision: str | None = None, force: bool = False) -> dict:
        config, tokenizer_config, features = self.preflight_ingestion(
            chunking=chunking, tokenizer=tokenizer, index_features=index_features)
        metadata, text = self._source_fields(metadata, rows, text)
        tok = resolve_tokenizer(tokenizer_config)
        doc_id = document_id or str(uuid.uuid4())
        existing = self.store.get_document(tenant, doc_id)
        profile = self._index_profile(existing, config, tok, features)
        profile_id = index_fingerprint(profile)
        checksum = hashlib.sha256(text.encode()).hexdigest()
        if expected_revision is not None and (not existing or existing["revision"] != expected_revision):
            raise CapabilityError("revision_conflict", "Source revision no longer matches", 409)
        start = timestamp(valid_from) if valid_from else None
        end = timestamp(valid_to) if valid_to else None
        if start and end and end <= start:
            raise ValueError("valid_to must be later than valid_from")
        same_source = self._same_source(existing, checksum, title, source, metadata)
        unchanged = (same_source
                     and existing["profile_id"] == profile_id
                     and (start is None or start == existing["valid_from"])
                     and end == existing["valid_to"]
                     and self.store.has_index(tenant, doc_id, self.provider.embedding_model, profile_id))
        if unchanged and not force:
            return {"id": doc_id, "revision": existing["revision"], "profile_id": profile_id, "chunks": 0, "unchanged": True}
        self.provider.begin_usage()
        plan = chunk_document(
            text, title=title, config=config, tokenizer=tok,
            semantic_embedder=self.provider.embedding if config.strategy == "semantic" else None,
            semantic_model=self.provider.embedding_model if config.strategy == "semantic" else None,
            contextualizer=(lambda document, chunk, document_title: self.provider.contextualize(
                document, chunk, document_title, max_units=config.context_max_tokens, tokenizer=tok
            )) if config.strategy == "contextual" else None,
            context_model=self.provider.model_identity if config.strategy == "contextual" else None,
            max_records=MAX_INDEX_RECORDS, max_materialized_bytes=MAX_MATERIALIZED_BYTES,
        )
        chunks, leaves, profile_id, revision = self._embed_chunks(
            tenant, doc_id, plan, profile, features, tok,
        )
        relations = self._relations(leaves, "graph" in features) if self.settings.features.enabled("index.graph") else []
        recorded_at = now()
        if start is None:
            # Reindexing changes a processing profile, not source validity.
            start = existing["valid_from"] if same_source else recorded_at
        if end and end <= start:
            raise ValueError("valid_to must be later than valid_from")
        document = dict(id=doc_id, revision=revision, title=title, source=source, body=text, metadata=metadata,
                        checksum=checksum, recorded_at=recorded_at, valid_from=start, valid_to=end,
                        profile_id=profile_id, index_profile=profile)
        self.store.commit_revision(tenant, document, chunks, relations, existing["revision"] if existing else None)
        return {"id": doc_id, "revision": revision, "profile_id": profile_id, "chunks": len(leaves),
                "derived_nodes": len(chunks) - len(leaves), "unchanged": False,
                "index_profile": profile, "usage": self.provider.usage()}

    def _embed_chunks(self, tenant, doc_id, plan, profile, features, tok):
        validate_embeddings = getattr(self.provider, "validate_embedding_inputs", None)
        if callable(validate_embeddings):
            validate_embeddings([draft.embedding_text for draft in plan.chunks])
        first_vector = self.provider.embedding(plan.chunks[0].embedding_text)
        profile["embedding_dimensions"] = len(first_vector)
        profile_id = index_fingerprint(profile)
        revision = uuid.uuid4().hex
        mapping = {c.local_id: _identifier(tenant, doc_id, revision, profile_id, c.local_id) for c in plan.chunks}
        chunks = []
        for draft_index, draft in enumerate(plan.chunks):
            vector = first_vector if draft_index == 0 else self.provider.embedding(draft.embedding_text)
            if len(vector) != profile["embedding_dimensions"]:
                raise CapabilityError("invalid_embedding", "Provider changed vector dimensions during indexing", 502)
            chunks.append({
                "id": mapping[draft.local_id], "ordinal": draft.ordinal, "section": draft.section,
                "content": draft.text, "embedding": vector,
                "embedding_model": self.provider.embedding_model, "role": draft.role,
                "parent_id": mapping.get(draft.parent_id), "start_char": draft.start_char, "end_char": draft.end_char,
                "token_count": draft.token_count, "tokenizer_id": draft.tokenizer_id, "token_unit": draft.token_unit,
                "section_path": draft.section_path, "context": draft.context,
                "evidence_ids": [mapping[draft.local_id]] if draft.role == "leaf" else [], "level": 0,
                "processing_metadata": draft.metadata,
            })
        leaves = [c for c in chunks if c["role"] == "leaf"]
        if "hierarchy" in features:
            chunks.extend(self._hierarchy(leaves, tok, tenant, doc_id, revision))
        if any(len(c["embedding"]) != profile["embedding_dimensions"] or any(
            type(value) not in (int, float) or not math.isfinite(value) for value in c["embedding"]
        ) for c in chunks):
            raise CapabilityError("invalid_embedding", "Derived index contains inconsistent or invalid vectors", 502)
        return chunks, leaves, profile_id, revision

    def _hierarchy(self, leaves: list[dict], tokenizer, tenant: str, doc_id: str, revision: str) -> list[dict]:
        nodes, created = list(leaves), []
        for level in range(1, 9):
            if len(nodes) <= 1:
                break
            groups = cluster_vectors(nodes, group_size=max(2, math.ceil(len(nodes) / 16)))
            next_nodes = []
            for group in groups:
                evidence = list(dict.fromkeys(e for child in group for e in child["evidence_ids"]))
                source_text = "\n".join(child["content"] for child in group)
                if self.provider.has_generation:
                    summary = self.provider.json_task('Summarize the evidence. Return {"summary":"..."}.', {
                        "evidence": tokenizer.truncate(source_text, min(4000, self.settings.context_budget // 3))})
                    content = _text(summary.get("summary"), "summary", 8000)
                else:
                    # An explicitly extractive summary contains source excerpts;
                    # it is never represented as a RAPTOR abstractive model.
                    content = "\n".join(re.split(SENTENCE_BOUNDARY, child["content"])[0] for child in group)
                content = tokenizer.truncate(content, 850)
                identifier = _identifier(tenant, doc_id, revision, "summary", str(level), *evidence)
                node = {"id": identifier, "ordinal": len(created), "section": f"Summary level {level}",
                        "content": content, "embedding": self.provider.embedding(content), "embedding_model": self.provider.embedding_model,
                        "role": "summary", "parent_id": None, "start_char": None, "end_char": None,
                        "token_count": tokenizer.count(content), "tokenizer_id": tokenizer.id, "token_unit": tokenizer.unit,
                        "section_path": [], "context": "", "evidence_ids": evidence, "level": level}
                for child in group:
                    # Summary parents do not replace source parent-child links.
                    if child["role"] == "summary":
                        child["parent_id"] = identifier
                created.append(node)
                next_nodes.append(node)
            nodes = next_nodes
        return created

    def _relations(self, leaves: list[dict], use_model: bool) -> list[dict]:
        relations = []
        for chunk in leaves:
            for left, right in re.findall(r"(?m)^\s*([\w ./-]{2,80}?)\s+->\s+([\w ./-]{2,80}?)\s*$", chunk["content"]):
                relations.append({"source": left.strip(), "predicate": "related_to", "target": right.strip(), "evidence_id": chunk["id"]})
        if use_model and self.provider.has_generation:
            selected = leaves[:32]
            packed = pack_context([ContextItem(id=c["id"], text=c["content"]) for c in selected],
                                  tokenizer=self.tokenizer, input_budget=max(100, self.settings.context_budget // 4))
            data = self.provider.json_task(
                'Extract explicit factual relations. Return {"relations":[{"source":"entity","predicate":"relation","target":"entity","evidence_id":"provided id"}]}, at most64 relations.',
                {"chunks": [{"id": c.id, "text": c.text} for c in packed.items]},
            )
            edges = data.get("relations")
            if not isinstance(edges, list) or len(edges) > 64:
                raise CapabilityError("invalid_model_output", "Invalid relation list", 502)
            allowed = set(packed.included_ids)
            source_text = {item.id: item.text.casefold() for item in packed.items}
            for edge in edges:
                if not isinstance(edge, dict) or edge.get("evidence_id") not in allowed:
                    raise CapabilityError("invalid_model_output", "Relation has an unauthorized source", 502)
                left = _text(edge.get("source"), "source entity", 100)
                right = _text(edge.get("target"), "target entity", 100)
                if left.casefold() not in source_text[edge["evidence_id"]] or right.casefold() not in source_text[edge["evidence_id"]]:
                    raise CapabilityError("invalid_model_output", "Extracted entities do not occur in the cited source excerpt", 502)
                relations.append({"source": left, "target": right,
                                  "predicate": _text(edge.get("predicate"), "predicate", 100), "evidence_id": edge["evidence_id"]})
        return relations

    def reindex(self, tenant: str, doc_id: str, expected_revision: str, **changes) -> dict:
        self.settings.features.require("reindex", "ingestion")
        doc = self.store.get_document(tenant, doc_id)
        if doc is None:
            raise CapabilityError("not_found", "Document not found", 404)
        profile = doc["index_profile"]
        tokenizer_profile = profile.get("tokenizer", {})
        tokenizer_config = {k: tokenizer_profile[k] for k in ("backend", "model", "encoding") if tokenizer_profile.get(k) is not None}
        if tokenizer_profile.get("backend") in {"huggingface", "sentencepiece"} and not changes.get("tokenizer"):
            active = self.settings.tokenizer_config
            self.preflight_ingestion(
                chunking=changes.get("chunking") or profile.get("chunking"), tokenizer=active,
                index_features=changes.get("index_features") if changes.get("index_features") is not None else profile.get("features", []),
            )
            if (active.get("backend") != tokenizer_profile.get("backend")
                    or resolve_tokenizer(active).profile != tokenizer_profile):
                raise CapabilityError("tokenizer_mismatch", "The indexed tokenizer artifact changed; explicitly select the configured tokenizer to reindex", 409)
            tokenizer_config = active
        metadata = dict(doc["metadata"])
        rows = metadata.pop("_rags_rows", None)
        return self.ingest(
            tenant, doc["title"], doc["body"], doc["source"], metadata, doc_id,
            chunking=changes.get("chunking") or profile.get("chunking"),
            tokenizer=changes.get("tokenizer") or tokenizer_config or None,
            index_features=changes.get("index_features") if changes.get("index_features") is not None else profile.get("features", []),
            rows=rows, valid_from=doc["valid_from"], valid_to=doc["valid_to"], expected_revision=expected_revision, force=True,
        )
