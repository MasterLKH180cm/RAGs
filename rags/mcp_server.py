"""Optional stdio MCP integration for Codex and Claude Code.

Install with: uv sync --locked --extra mcp (include other selected extras)
Launch with: uv run --no-sync python -m rags.mcp_server
"""
import os

import httpx

from rags.storage import timestamp
from rags.client import ClientError, validated_api_endpoint
from rags.features import FeatureFlags, strategy_features
from rags.registry import CapabilityError

FEATURES = FeatureFlags.from_env()
# FastMCP derives the tool schema at registration. Retrieval-only clients
# must be able to omit the generation argument with an mcp_reader key.
DEFAULT_GENERATE = FEATURES.enabled("model_generation")
if __name__ == "__main__":
    FEATURES.require("mcp")

try:
    from mcp.server.fastmcp import FastMCP
except ImportError as exc:
    raise SystemExit("Install MCP support: uv sync --locked --extra mcp (include other selected extras)") from exc

mcp = FastMCP("rags")
BASE_URL = os.getenv("RAGS_URL", "http://127.0.0.1:8000")
API_KEY = os.getenv("RAGS_API_KEY", "local-development-key")
HEADERS = {"Authorization": "Bearer " + API_KEY, "X-RAGS-Interface": "mcp"}


def _client(timeout: float) -> httpx.Client:
    allow_http = os.getenv("RAGS_MCP_ALLOW_INSECURE_HTTP", "false").lower()
    if allow_http not in {"true", "false"}:
        raise ValueError("RAGS_MCP_ALLOW_INSECURE_HTTP must be true or false")
    try:
        endpoint = validated_api_endpoint(BASE_URL, allow_insecure_http=allow_http == "true")
    except ClientError:
        raise ValueError("Invalid RAGS_URL. Use HTTPS or loopback HTTP. "
                         "Private-network HTTP needs RAGS_MCP_ALLOW_INSECURE_HTTP=true.") from None
    return httpx.Client(base_url=endpoint, timeout=timeout, trust_env=False, follow_redirects=False)


def capabilities(client: httpx.Client, *requirements: str) -> dict:
    FEATURES.require("mcp", *requirements)
    response = client.get("capabilities", headers=HEADERS)
    response.raise_for_status()
    payload = response.json()
    flags = payload.get("features") if isinstance(payload, dict) else None
    if not isinstance(flags, dict):
        raise CapabilityError("invalid_capabilities", "RAG service did not report feature permissions", 502)
    for name in ("mcp", *requirements):
        if flags.get(name) is not True:
            raise CapabilityError("feature_disabled", "Feature is disabled: " + name, 403)
    return payload


def configure_tools() -> None:
    """Advertise only tools permitted by both the bridge and the HTTP service."""
    FEATURES.require("mcp")
    with _client(20) as client:
        remote = capabilities(client)["features"]
    for tool, feature in (("search_knowledge", "query"), ("list_knowledge_documents", "documents")):
        if not FEATURES.enabled(feature) or remote.get(feature) is not True:
            mcp.remove_tool(tool)


def _read_query(response: httpx.Response) -> dict:
    """Expose only known upstream failure codes to MCP callers."""
    if response.status_code == 502:
        try:
            payload = response.json()
        except (ValueError, RecursionError):
            payload = None
        detail = payload.get("detail") if isinstance(payload, dict) else None
        code = detail.get("code") if isinstance(detail, dict) else None
        if code not in ("upstream_failed", "invalid_worker_output", "provider_failed"):
            code = "gateway_error"
        raise CapabilityError(code, "Evidence query failed (" + code + ")", 502)
    response.raise_for_status()
    return response.json()


@mcp.tool()
def search_knowledge(question: str, mode: str = "hybrid", top_k: int = 5, generate: bool = DEFAULT_GENERATE,
                     as_of: str | None = None) -> dict:
    """Retrieve tenant-authorized documents, optionally at a timezone-aware ISO timestamp."""
    body = {"question": question, "mode": mode, "top_k": top_k, "generate": generate}
    if as_of is not None:
        body["as_of"] = timestamp(as_of)
    requirements = strategy_features(mode)
    FEATURES.require("mcp", *requirements)
    with _client(90) as client:
        remote = capabilities(client, *requirements)
        if generate and remote.get("generation", {}).get("provider") != "extractive":
            FEATURES.require("model_generation")
            if remote["features"].get("model_generation") is not True:
                raise CapabilityError("feature_disabled", "Feature is disabled: model_generation", 403)
        response = client.post(
            "query",
            headers=HEADERS,
            json=body,
        )
        result = _read_query(response)
        if as_of is not None:
            try:
                if not isinstance(result, dict) or not isinstance(result.get("as_of"), str) or timestamp(result["as_of"]) != body["as_of"]:
                    raise ValueError("Historical query echo does not match")
            except ValueError:
                raise CapabilityError("invalid_snapshot", "RAG service did not confirm the requested historical snapshot", 502) from None
        return result


@mcp.tool()
def list_knowledge_documents() -> list[dict]:
    """List the documents available to this configured tenant."""
    FEATURES.require("mcp", "documents")
    with _client(20) as client:
        capabilities(client, "documents")
        response = client.get(
            "documents",
            headers=HEADERS,
        )
        response.raise_for_status()
        return response.json()


if __name__ == "__main__":
    configure_tools()
    mcp.run(transport="stdio")
