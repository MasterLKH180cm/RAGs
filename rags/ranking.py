"""Local ranking over the tenant and time scope already selected by RAGService."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import re
from typing import Protocol

from rags.ingestion import _text
from rags.native import graph_search, rrf
from rags.providers import Providers
from rags.registry import CapabilityError
from rags.storage import Store, timestamp

STOP = {"the", "a", "an", "is", "are", "of", "in", "to", "for", "what", "how", "and", "does", "when"}


def terms(value: str) -> list[str]:
    return [t for t in re.findall(r"\w+", value.casefold()) if t not in STOP]


def generated_queries(value, maximum: int = 5) -> list[str]:
    if not isinstance(value, list) or not 1 <= len(value) <= maximum:
        raise CapabilityError("invalid_model_output", "Model must return a bounded query list", 502)
    return list(dict.fromkeys(_text(v, "query") for v in value))


class RankingBackend(Protocol):
    """Operations required to score candidates within an authorized scope."""

    provider: Providers
    store: Store

    def _sparse(self, tenant: str, question: str, candidates: list[dict], limit: int) -> list[str]:
        """Return candidate IDs in lexical relevance order."""

    def _dense(self, tenant: str, question: str, candidates: list[dict], limit: int,
               vector: list[float] | None = None) -> list[str]:
        """Return candidate IDs by similarity to the question or supplied vector."""

    def _hybrid(self, tenant: str, question: str, candidates: list[dict], limit: int) -> list[tuple[str, float]]:
        """Return scored candidate IDs after fusing lexical and vector rankings."""


@dataclass(frozen=True)
class LocalRanking:
    """Authorized candidates and ranking parameters for one retrieval."""

    service: RankingBackend
    tenant: str
    question: str
    leaves: list[dict]
    limit: int
    lookup: dict
    scope: list[dict]
    options: dict

    def _fusion_search(self, trace: list[dict]):
        generated = generated_queries(
            self.service.provider.json_task(
                'Generate2\N{EN DASH}5 distinct search queries. Return {"queries":["..."]}.',
                {"question": self.question},
            ).get("queries")
        )
        if len(generated) < 2:
            raise CapabilityError(
                "invalid_model_output", "Fusion requires at least two distinct generated queries", 502
            )
        rankings = [
            [key for key, _ in self.service._hybrid(self.tenant, q, self.leaves, self.limit)]
            for q in generated
        ]
        scored = rrf(rankings, self.limit, chunks=self.lookup)
        trace.append({"action": "query_fusion", "queries": generated})
        return scored

    def _hyde_search(self, trace: list[dict]):
        hypothetical = generated_queries(
            self.service.provider.json_task(
                'Generate1\N{EN DASH}3 hypothetical answer documents for retrieval only. Return {"documents":["..."]}.',
                {"question": self.question},
            ).get("documents"),
            3,
        )
        vectors = [self.service.provider.embedding(text) for text in hypothetical]
        if len({len(v) for v in vectors}) != 1:
            raise CapabilityError(
                "invalid_embedding", "Hypothetical embeddings have different dimensions", 502
            )
        vector = [sum(values) / len(vectors) for values in zip(*vectors, strict=True)]
        scored = [
            (key, 1 / (i + 1))
            for i, key in enumerate(
                self.service._dense(self.tenant, self.question, self.leaves, self.limit, vector)
            )
        ]
        trace.append(
            {"action": "hypothetical_embedding", "hypotheses": len(hypothetical), "used_as_evidence": False}
        )
        return scored

    def _parent_search(self, trace: list[dict]):
        indexed = [
            c
            for c in self.leaves
            if c["parent_id"] in self.lookup and self.lookup[c["parent_id"]]["role"] == "parent"
        ]
        if not indexed:
            raise CapabilityError("requires_index", "Ingest a parent_child index first", 409)
        parent_scores = {}
        for key, score in self.service._hybrid(self.tenant, self.question, indexed, self.limit):
            parent = self.lookup[key]["parent_id"]
            parent_scores[parent] = max(parent_scores.get(parent, 0.0), score)
        scored = sorted(parent_scores.items(), key=lambda pair: (-pair[1], pair[0]))
        trace.append({"action": "parent_expansion", "matched_children": len(indexed), "parents": len(scored)})
        return scored

    def _hierarchical_search(self, trace: list[dict]):
        summaries = [c for c in self.scope if c["role"] == "summary"]
        if not summaries:
            raise CapabilityError("requires_index", "Ingest with the hierarchy index feature first", 409)
        nodes = self.service._dense(self.tenant, self.question, [*self.leaves, *summaries], self.limit)
        source_scores = {}
        summary_ids = []
        for rank, key in enumerate(nodes):
            node = self.lookup[key]
            if node["role"] == "summary":
                summary_ids.append(key)
            for source_id in node["evidence_ids"]:
                if source_id in self.lookup and self.lookup[source_id]["role"] == "leaf":
                    source_scores[source_id] = source_scores.get(source_id, 0.0) + 1 / (rank + 1)
        scored = sorted(source_scores.items(), key=lambda pair: (-pair[1], pair[0]))
        trace.append(
            {
                "action": "recursive_summary_search",
                "levels": sorted({c["level"] for c in summaries}),
                "summary_nodes": summary_ids,
                "citations": "original_leaves",
            }
        )
        return scored

    def _graph_search(self, trace: list[dict]):
        edges = self.service.store.relations(self.tenant, {c["id"] for c in self.leaves})
        if not edges:
            raise CapabilityError("requires_index", "No authorized entity relations are indexed", 409)
        scored, graph_trace = graph_search(edges, terms(self.question), max_hops=2)
        trace.append({"action": "graph_traversal", **graph_trace})
        return scored

    def _rank_index(self, mode: str, trace: list[dict]):
        if mode == "contextual":
            indexed = [
                c
                for c in self.leaves
                if c["context"] and c["index_profile"].get("chunking", {}).get("strategy") == "contextual"
            ]
            if not indexed:
                raise CapabilityError(
                    "requires_index", "Ingest documents with contextual chunking first", 409
                )
            scored = self.service._hybrid(self.tenant, self.question, indexed, self.limit)
        elif mode == "parent_child":
            scored = self._parent_search(trace)
        elif mode == "hierarchical":
            scored = self._hierarchical_search(trace)
        elif mode == "graph":
            scored = self._graph_search(trace)
        else:
            raise CapabilityError("unknown_strategy", "Strategy has no implementation", 422)
        return scored

    def rank(self, mode: str, trace: list[dict]) -> list[tuple[str, float]]:
        if mode == "sparse":
            scored = [
                (key, 1 / (i + 1))
                for i, key in enumerate(
                    self.service._sparse(self.tenant, self.question, self.leaves, self.limit)
                )
            ]
        elif mode in {"dense", "naive"}:
            scored = [
                (key, 1 / (i + 1))
                for i, key in enumerate(
                    self.service._dense(self.tenant, self.question, self.leaves, self.limit)
                )
            ]
        elif mode == "hybrid":
            scored = self.service._hybrid(self.tenant, self.question, self.leaves, self.limit)
        elif mode == "fusion":
            scored = self._fusion_search(trace)
        elif mode == "hyde":
            scored = self._hyde_search(trace)
        elif mode == "temporal":
            at = datetime.fromisoformat(timestamp(self.options.get("as_of")))
            scored = self.service._hybrid(self.tenant, self.question, self.leaves, self.limit)

            def recency(pair):
                key, score = pair
                start = datetime.fromisoformat(self.lookup[key]["valid_from"])
                age_days = max(0, (at - start).total_seconds()) / 86400
                return key, score + 0.01 / (1 + age_days)

            scored = sorted(map(recency, scored), key=lambda pair: -pair[1])
            trace.append(
                {
                    "action": "temporal_query",
                    "as_of": at.isoformat(),
                    "versions": sorted({c["revision"] for c in self.leaves}),
                    "recency_half_life_days": 1,
                }
            )
        elif mode == "caption":
            indexed = [c for c in self.leaves if c["metadata"].get("kind") == "image"]
            if not indexed:
                raise CapabilityError("requires_index", "No image captions are indexed", 409)
            scored = self.service._hybrid(self.tenant, self.question, indexed, self.limit)
            trace.append({"action": "caption_text_search", "native_image_vectors": False})
        else:
            scored = self._rank_index(mode, trace)
        return scored
