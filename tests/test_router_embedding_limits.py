"""Provider-wide dimensions survive the complete router HTTP response contract."""
import json
from dataclasses import replace

import httpx
import pytest

from rags import cli, model_selection
from rags.agents.config import AgentPlatformConfig
from rags.agents.router import ModelRouter
from rags.config import Settings
from rags.registry import CapabilityError

pytestmark = pytest.mark.unit


@pytest.fixture
def router():
    return ModelRouter(AgentPlatformConfig(
        gateway_url="https://gateway.invalid/v1", gateway_key="router-fixture-key",
        models={"embed": "openai/custom-embedding"},
    ))


def mock_gateway(router, monkeypatch, content):
    calls = []

    def respond(request):
        calls.append(request)
        return httpx.Response(200, content=content, headers={"content-type": "application/json"})

    monkeypatch.setattr(router, "_client", lambda *_args: httpx.AsyncClient(
        transport=httpx.MockTransport(respond), trust_env=False))
    return calls


@pytest.mark.parametrize("dimension", [1, 16000, 16001, 16384])
@pytest.mark.parametrize("requested", [False, True], ids=["provider-native", "requested"])
def test_router_accepts_full_dimension_contract(router, monkeypatch, dimension, requested):
    vector = [0.25] * dimension
    calls = mock_gateway(router, monkeypatch, json.dumps({
        "data": [{"embedding": vector, "index": 0}], "usage": {"prompt_tokens": 2},
    }))
    reply = router.embedding(model="embed", text="source", dimensions=dimension if requested else None)

    assert reply.vector == vector
    assert reply.model == "openai/custom-embedding"
    assert reply.usage == {"prompt_tokens": 2}
    assert len(calls) == 1
    assert calls[0].url == "https://gateway.invalid/v1/embeddings"
    assert calls[0].headers["authorization"] == "Bearer router-fixture-key"
    assert json.loads(calls[0].content) == {
        "model": "openai/custom-embedding", "input": "source",
        **({"dimensions": dimension} if requested else {}),
    }


@pytest.mark.parametrize("dimension", [0, -1, 16385, True, False, 1.5, "16384"])
def test_invalid_requested_dimensions_fail_before_transport(router, monkeypatch, dimension):
    calls = mock_gateway(router, monkeypatch, b"{}")
    with pytest.raises(ValueError, match="dimensions must be an integer from 1 to 16384"):
        router.embedding(model="embed", text="source", dimensions=dimension)
    assert calls == []


@pytest.mark.parametrize("vector", [
    [], [0.0] * 16385, [True], ["0.25"], [None], [10 ** 400],
], ids=["empty", "oversized", "bool", "string", "null", "overflow"])
def test_invalid_returned_vectors_fail_closed(router, monkeypatch, vector):
    calls = mock_gateway(router, monkeypatch, json.dumps({"data": [{"embedding": vector}]}))
    with pytest.raises(CapabilityError) as error:
        router.embedding(model="embed", text="source")
    assert error.value.code == "invalid_embedding"
    assert error.value.status_code == 502
    assert str(error.value) == "Invalid Gateway embedding result"
    assert len(calls) == 1


@pytest.mark.parametrize("number", ["NaN", "Infinity", "-Infinity", "1e400"])
def test_nonfinite_json_vectors_fail_before_reply_construction(router, monkeypatch, number):
    calls = mock_gateway(router, monkeypatch, '{"data":[{"embedding":[' + number + ']}]}')
    with pytest.raises(CapabilityError) as error:
        router.embedding(model="embed", text="source")
    assert error.value.code == "embedding_gateway_failed"
    assert error.value.status_code == 502
    assert str(error.value) == "Gateway embedding request failed"
    assert len(calls) == 1


def test_valid_returned_length_must_match_requested_dimensions(router, monkeypatch):
    mock_gateway(router, monkeypatch, json.dumps({"data": [{"embedding": [0.25] * 16001}]}))
    with pytest.raises(CapabilityError) as error:
        router.embedding(model="embed", text="source", dimensions=16384)
    assert error.value.code == "invalid_embedding"


@pytest.mark.parametrize("index", [-1, 1, True, False, "0", 0.0, None])
def test_embedding_index_must_identify_the_single_input(router, monkeypatch, index):
    calls = mock_gateway(router, monkeypatch, json.dumps({"data": [{"embedding": [0.25], "index": index}]}))
    with pytest.raises(CapabilityError) as error:
        router.embedding(model="embed", text="source")
    assert error.value.code == "invalid_embedding"
    assert error.value.status_code == 502
    assert len(calls) == 1


def test_embedding_index_can_be_omitted_for_compatible_gateways(router, monkeypatch):
    mock_gateway(router, monkeypatch, '{"data":[{"embedding":[0.25]}]}')
    assert router.embedding(model="embed", text="source").vector == [0.25]


@pytest.mark.parametrize("dimension", [16000, 16001, 16384])
def test_operator_configuration_and_selection_accept_router_dimensions(dimension):
    settings = Settings(
        db_path=":memory:", keys={}, embedding_provider="router", model_provider="extractive",
        openai_key="", openai_base_url="https://provider.invalid/v1", embedding_model="embed",
        chat_model="", anthropic_key="", anthropic_model="", embedding_dimensions=dimension,
    )
    args = cli.build_parser().parse_args([
        "configure", "--provider", "router", "--model", "embed", "--dimensions", str(dimension),
    ])
    assert model_selection.selection_environment(args)["RAGS_EMBEDDING_DIMENSIONS"] == str(dimension)
    assert settings.embedding_dimensions == dimension
    with pytest.raises(ValueError, match="integer from 1 to 16384"):
        replace(settings, embedding_dimensions=16385)
