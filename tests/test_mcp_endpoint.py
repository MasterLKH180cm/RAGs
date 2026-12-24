"""RAG MCP uses the configured tenant API directly, including the discovery step."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading

import httpx
import pytest

from rags.features import FeatureFlags

pytestmark = pytest.mark.integration
FEATURES = FeatureFlags().as_dict()


@pytest.fixture
def bridge(monkeypatch):
    import rags.mcp_server as module

    monkeypatch.setattr(module, "FEATURES", FeatureFlags())
    monkeypatch.setattr(module, "HEADERS", {"Authorization": "Bearer fixture-only", "X-RAGS-Interface": "mcp"})
    monkeypatch.delenv("RAGS_MCP_ALLOW_INSECURE_HTTP", raising=False)
    return module


@pytest.mark.parametrize("entry", ["configure_tools", "list_knowledge_documents", "search_knowledge"])
def test_plaintext_remote_is_rejected_before_sending_credentials(bridge, monkeypatch, entry):
    monkeypatch.setattr(bridge, "BASE_URL", "http://office.example.test")
    monkeypatch.setattr(bridge.httpx, "Client", lambda **_: pytest.fail("Invalid endpoint opened a client"))
    arguments = ["paper ordering"] if entry == "search_knowledge" else []
    with pytest.raises(ValueError, match="Invalid RAGS_URL"):
        getattr(bridge, entry)(*arguments)


@pytest.mark.parametrize(("endpoint", "setting", "error"), [
    ("http://rags:8000", "tru", "must be true or false"),
    ("https://sample-user:sample-password@office.example.test", "true", "Invalid RAGS_URL"),
    ("https://office.example.test/rag?token=sample-password", "true", "Invalid RAGS_URL"),
    ("https://office.example.test/rag#sample-password", "true", "Invalid RAGS_URL"),
])
def test_invalid_operator_configuration_is_redacted_before_connecting(bridge, monkeypatch, endpoint, setting, error):
    monkeypatch.setenv("RAGS_MCP_ALLOW_INSECURE_HTTP", setting)
    monkeypatch.setattr(bridge, "BASE_URL", endpoint)
    monkeypatch.setattr(bridge.httpx, "Client", lambda **_: pytest.fail("Invalid endpoint opened a client"))
    with pytest.raises(ValueError, match=error) as failure:
        bridge.configure_tools()
    assert "sample-password" not in str(failure.value)


@pytest.mark.parametrize(("endpoint", "allow_http"), [
    ("https://office.example.test/company/knowledge/", False),
    ("http://rags:8000/company/knowledge", True),
])
def test_reverse_proxy_prefix_and_private_compose_opt_in(bridge, monkeypatch, endpoint, allow_http):
    calls = []

    def respond(request):
        calls.append((request.method, str(request.url), request.headers["Authorization"]))
        if request.url.path.endswith("/capabilities"):
            return httpx.Response(200, json={"features": FEATURES})
        return httpx.Response(200, json=[] if request.method == "GET" else {"answer": "A4"})

    real_client = httpx.Client

    def use_fixture(**kwargs):
        assert kwargs["follow_redirects"] is False and kwargs["trust_env"] is False
        return real_client(transport=httpx.MockTransport(respond), **kwargs)

    monkeypatch.setattr(bridge.httpx, "Client", use_fixture)
    monkeypatch.setattr(bridge, "BASE_URL", endpoint)
    if allow_http:
        monkeypatch.setenv("RAGS_MCP_ALLOW_INSECURE_HTTP", "true")
    bridge.configure_tools()
    assert bridge.list_knowledge_documents() == []
    assert bridge.search_knowledge("paper ordering", mode="sparse", generate=False) == {"answer": "A4"}
    expected = [("GET", "capabilities"), ("GET", "capabilities"), ("GET", "documents"),
                ("GET", "capabilities"), ("POST", "query")]
    assert calls == [(method, endpoint.rstrip("/") + "/" + path, "Bearer fixture-only") for method, path in expected]


def test_direct_loopback_ignores_ambient_proxies_and_ca_files(bridge, monkeypatch, tmp_path):
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            calls.append((self.path, self.headers.get("Authorization")))
            content = json.dumps({"features": FEATURES} if self.path.endswith("/capabilities") else []).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def log_message(self, *args):
            pass

    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.setenv(name, "http://127.0.0.1:1")
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.setenv(name, "")
    monkeypatch.setenv("SSL_CERT_FILE", str(tmp_path / "unselected.pem"))
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        monkeypatch.setattr(bridge, "BASE_URL", f"http://127.0.0.1:{server.server_port}/team")
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            assert bridge.list_knowledge_documents() == []
        finally:
            server.shutdown()
            thread.join(timeout=5)
    assert calls == [("/team/capabilities", "Bearer fixture-only"), ("/team/documents", "Bearer fixture-only")]


def test_search_knowledge_forwards_only_an_explicit_normalized_snapshot(bridge, monkeypatch):
    import json

    payloads = []
    def respond(request):
        if request.url.path.endswith("/capabilities"):
            return httpx.Response(200, json={"features": FEATURES})
        payload = json.loads(request.content)
        payloads.append(payload)
        return httpx.Response(200, json={"citations": [], "as_of": payload.get("as_of")})
    real_client = httpx.Client
    monkeypatch.setattr(bridge, "BASE_URL", "https://knowledge.example")
    monkeypatch.setattr(bridge.httpx, "Client", lambda **kw: real_client(transport=httpx.MockTransport(respond), **kw))
    bridge.search_knowledge("Which version?", generate=False, as_of="2024-02-01T08:00:00+08:00")
    bridge.search_knowledge("Which version in 2024?", generate=False)
    assert payloads[0]["as_of"] == "2024-02-01T00:00:00.000000+00:00" and "as_of" not in payloads[1]
    with pytest.raises(ValueError, match="timezone"):
        bridge.search_knowledge("Which version?", as_of="2024-02-01")
    assert len(payloads) == 2


@pytest.mark.parametrize("reply", [{"citations": []}, {"as_of": "not a time", "citations": []},
                                   {"as_of": "2028-01-01T00:00:00Z", "citations": []}])
def test_scoped_mcp_search_rejects_unconfirmed_historical_responses(bridge, monkeypatch, reply):
    def respond(request):
        if request.url.path.endswith("/capabilities"):
            return httpx.Response(200, json={"features": FEATURES})
        return httpx.Response(200, json=reply)
    real_client = httpx.Client
    monkeypatch.setattr(bridge, "BASE_URL", "https://knowledge.example")
    monkeypatch.setattr(bridge.httpx, "Client", lambda **kw: real_client(transport=httpx.MockTransport(respond), **kw))
    with pytest.raises(bridge.CapabilityError) as error:
        bridge.search_knowledge("Which version?", generate=False, as_of="2024-02-01T00:00:00Z")
    assert error.value.code == "invalid_snapshot"


@pytest.mark.parametrize("code", ["upstream_failed", "invalid_worker_output", "provider_failed", "untrusted"])
def test_bridge_reports_only_safe_upstream_error_codes(bridge, code):
    from rags.registry import CapabilityError

    response = httpx.Response(502, json={"detail": {"code": code, "reason": "private diagnostics"}})
    with pytest.raises(CapabilityError) as exc:
        bridge._read_query(response)
    assert exc.value.code == ("gateway_error" if code == "untrusted" else code)
    assert "private diagnostics" not in str(exc.value)


@pytest.mark.parametrize("enabled", [False, True])
def test_search_default_tracks_generation_permission_at_registration(bridge, monkeypatch, enabled):
    import asyncio
    import importlib.util

    from rags.registry import CapabilityError

    monkeypatch.delenv("RAGS_FEATURES_FILE", raising=False)
    monkeypatch.setenv("RAGS_FEATURES_JSON", json.dumps({"model_generation": enabled}))
    spec = importlib.util.spec_from_file_location("isolated_bridge", bridge.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    tools = asyncio.run(module.mcp.list_tools())
    search = next(t for t in tools if t.name == "search_knowledge")
    assert search.inputSchema["properties"]["generate"]["default"] is enabled
    bodies = []

    def respond(request):
        if request.url.path.endswith("/capabilities"):
            return httpx.Response(200, json={"features": FEATURES, "generation": {"provider": "openai"}})
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"citations": []})

    monkeypatch.setattr(module, "_client", lambda _: httpx.Client(
        base_url="http://127.0.0.1:8000", transport=httpx.MockTransport(respond), trust_env=False,
    ))
    module.search_knowledge("paper ordering")
    if not enabled:
        with pytest.raises(CapabilityError, match="model_generation"):
            module.search_knowledge("paper ordering", generate=True)
    assert [body["generate"] for body in bodies] == [enabled]
