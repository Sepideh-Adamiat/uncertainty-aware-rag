"""Unit tests for the Ollama client. They use a fake transport, so no model server is needed."""

import json

import httpx
import pytest

from uarag.config import Settings
from uarag.llm import OllamaClient, OllamaError


def make_client(handler) -> OllamaClient:
    return OllamaClient(Settings(model="test-model"), transport=httpx.MockTransport(handler))


def test_chat_sends_expected_payload_and_parses_result():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "model": "test-model",
                "message": {"role": "assistant", "content": "  CIFAR-10.  "},
                "prompt_eval_count": 50,
                "eval_count": 10,
                "eval_duration": 500_000_000,  # 0.5 s in nanoseconds
            },
        )

    result = make_client(handler).chat(
        [{"role": "user", "content": "Which dataset?"}], temperature=0.7, seed=3
    )

    assert seen["path"] == "/api/chat"
    assert seen["body"]["model"] == "test-model"
    assert seen["body"]["stream"] is False
    assert seen["body"]["think"] is False
    assert seen["body"]["options"] == {"temperature": 0.7, "num_ctx": 4096, "seed": 3}
    assert result.text == "CIFAR-10."
    assert result.completion_tokens == 10
    assert result.tokens_per_s == pytest.approx(20.0)


def test_embed_returns_vectors():
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        return httpx.Response(200, json={"embeddings": [[0.1, 0.2]] * len(body["input"])})

    vectors = make_client(handler).embed(["a", "b"])
    assert vectors == [[0.1, 0.2], [0.1, 0.2]]


def test_server_error_raises_ollama_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, text="model not found")

    with pytest.raises(OllamaError, match="404"):
        make_client(handler).chat([{"role": "user", "content": "hi"}])


def test_unreachable_server_gives_helpful_message():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    with pytest.raises(OllamaError, match="Is the Ollama app running"):
        make_client(handler).chat([{"role": "user", "content": "hi"}])


def test_settings_from_env(monkeypatch):
    monkeypatch.setenv("UARAG_MODEL", "gemma3:4b")
    monkeypatch.setenv("UARAG_NUM_CTX", "8192")
    settings = Settings.from_env()
    assert settings.model == "gemma3:4b"
    assert settings.num_ctx == 8192
