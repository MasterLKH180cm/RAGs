"""Federated source validation, isolation, bounded search and provenance."""
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
import re

import httpx

from rags import provider_transport
from rags.admission import metadata as admission_metadata, validate_remote_decision
from rags.agents.deadline import remaining_timeout
from rags.native import rrf
from rags.registry import CapabilityError, strategy
from rags.storage import timestamp


MAX_FEDERATED_RESPONSE_BYTES = 2_000_000
FEDERATED_TIMEOUT_SECONDS = 10


def _federated_metadata(citation: dict) -> dict:
    """Keep remote provenance typed and bounded; never stringify identities."""
    result = {}
    for key, limit, default in (("title", 200, ""), ("source", 500, ""), ("section", 200, ""),
                                ("revision", 100, None), ("profile_id", 100, None)):
        value = citation.get(key)
        if value is not None and (not isinstance(value, str) or len(value) > limit):
            raise ValueError("Invalid federated source metadata")
        result[key] = default if value is None else value
    for key in ("start_char", "end_char"):
        value = citation.get(key)
        if value is not None and (type(value) is not int or not 0 <= value <= 2 ** 63 - 1):
            raise ValueError("Invalid federated source offset")
        result[key] = value
    if result["start_char"] is not None and result["end_char"] is not None and result["start_char"] > result["end_char"]:
        raise ValueError("Reversed federated source offsets")
    return result


class FederatedSearch:
    @staticmethod
    def _federated_hits(citations, source_id):
        result = []
        seen = set()
        for citation in citations:
            if not isinstance(citation, dict) or any(not isinstance(citation.get(key), str) for key in ("chunk_id", "document_id", "text")):
                raise ValueError("Invalid federated citation")
            if (len(citation["text"]) > 200_000 or not citation["text"].strip()
                    or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,200}", citation["chunk_id"])
                    or len(source_id) + 1 + len(citation["chunk_id"]) > 200
                    or not 1 <= len(citation["document_id"]) <= 249 - len(source_id)):
                raise ValueError("Oversized federated source")
            if citation["chunk_id"] in seen:
                raise ValueError("Duplicate federated source identifier")
            seen.add(citation["chunk_id"])
            provenance = _federated_metadata(citation)
            result.append({"id": source_id + ":" + citation["chunk_id"], "document_id": source_id + ":" + citation["document_id"],
                           "origin_chunk_id": citation["chunk_id"], "origin_source": source_id,
                           "content": citation["text"], **provenance, "role": "leaf", "metadata": {}})
        return result

    def _remote_search(self, configured, source_id, question, top_k, options, tenant):
        source = configured[source_id]
        payload = {"question": question, "mode": "hybrid", "top_k": top_k, "generate": False}
        for key in ("filters", "as_of"):
            if options.get(key):
                payload[key] = options[key]
        response = provider_transport.post(
            source["url"].rstrip("/") + "/query",
            headers={"Authorization": "Bearer " + source["tenant_keys"][tenant]}, json=payload,
            timeout=remaining_timeout(FEDERATED_TIMEOUT_SECONDS), max_response_bytes=MAX_FEDERATED_RESPONSE_BYTES,
            client_factory=httpx.AsyncClient,
        )
        body = response.json()
        if not isinstance(body, dict):
            raise ValueError("Invalid federated result object")
        if "as_of" in payload:
            echoed = body.get("as_of")
            if not isinstance(echoed, str) or timestamp(echoed) != timestamp(payload["as_of"]):
                raise ValueError("Federated source did not confirm the requested historical snapshot")
        citations = body.get("citations")
        if not isinstance(citations, list) or len(citations) > 20:
            raise ValueError("Invalid federated citation response")
        decision = validate_remote_decision(body, len(citations))
        if decision["outcome"] == "insufficient_evidence":
            return source_id, [], decision
        result = self._federated_hits(citations, source_id)
        return source_id, result, decision

    def _federated(self, tenant: str, question: str, leaves: list[dict], top_k: int, options: dict) -> dict:
        configured = self.settings.federated_sources
        selected = options.get("sources") or [key for key, value in configured.items() if tenant in value["tenant_keys"]]
        if not selected or selected == ["local"]:
            raise CapabilityError("requires_backend", "Federation requires an authorized remote source")
        if len(set(selected)) != len(selected) or len(selected) > 8:
            raise ValueError("Choose at most eight distinct federated source IDs")
        for source_id in selected:
            if source_id != "local" and (source_id not in configured or tenant not in configured[source_id]["tenant_keys"]):
                raise CapabilityError("source_not_authorized", "Federated source is not authorized", 403)

        def search(source_id):
            if source_id == "local":
                lookup = {c["id"]: c for c in leaves}
                local = self._selected(self._hybrid(tenant, question, leaves, top_k), lookup, top_k)
                decision = {"outcome": "success", "supported": None, "refusal_reason": None,
                            "admission": admission_metadata("unassessed", "ranked_unassessed", len(local), len(local))}
                return source_id, [dict(c, id="local:" + c["id"], origin_chunk_id=c["id"], origin_source="local") for c in local], decision
            return self._remote_search(configured, source_id, question, top_k, options, tenant)
        try:
            with ThreadPoolExecutor(max_workers=min(4, len(selected))) as pool:
                # Each worker needs its own Context object while inheriting this
                # request's deadline and synchronized provider-usage accumulator.
                pending = [pool.submit(copy_context().run, search, source_id) for source_id in selected]
                responses = [future.result() for future in pending]
        except Exception as exc:
            raise CapabilityError("federated_source_failed", "An authorized source failed; no partial result was presented", 502) from exc
        lookup = {c["id"]: c for _, hits, _ in responses for c in hits}
        scored = rrf([[c["id"] for c in hits] for _, hits, _ in responses], top_k)
        return {"chunks": self._selected(scored, lookup, top_k), "mode_used": "federated", "engine": strategy("federated").implementation,
                "source_decisions": [{"source_id": source, **decision} for source, _, decision in responses],
                "trace": [{"action": "federated_search", "sources": [{"id": source, "hits": len(hits)} for source, hits, _ in responses]}]}
