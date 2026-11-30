from __future__ import annotations

import io
import json
import urllib.error
from typing import Any
from unittest import mock

import pytest

from local_ai_toolkit.client import OllamaClient, resolve_host, urllib_transport
from local_ai_toolkit.errors import OllamaAPIError, OllamaUnavailableError


def fake(reply: dict[str, Any]) -> Any:
    calls: list[tuple[str, str, dict[str, Any] | None]] = []

    def transport(
        method: str, url: str, body: dict[str, Any] | None, timeout: float
    ) -> dict[str, Any]:
        calls.append((method, url, body))
        return reply

    transport.calls = calls  # type: ignore[attr-defined]
    return transport


def test_list_models_normal() -> None:
    t = fake({"models": [{"name": "a:1", "size": 5, "modified_at": "x"}, {"name": "b:2"}]})
    models = OllamaClient("localhost:1234", transport=t).list_models()
    assert [m.name for m in models] == ["a:1", "b:2"]
    assert models[0].size_bytes == 5 and models[1].size_bytes is None
    assert t.calls[0][:2] == ("GET", "http://localhost:1234/api/tags")


def test_list_models_empty_is_not_an_error() -> None:
    assert OllamaClient(transport=fake({"models": []})).list_models() == []


def test_list_models_bad_shape() -> None:
    with pytest.raises(OllamaAPIError):
        OllamaClient(transport=fake({"nope": 1})).list_models()
    with pytest.raises(OllamaAPIError):
        OllamaClient(transport=fake({"models": [{"size": 1}]})).list_models()


def test_generate_sends_non_streaming_body() -> None:
    t = fake({"model": "m", "response": "hi", "eval_count": 3, "total_duration": 9})
    gen = OllamaClient(transport=t).generate("m", "hello")
    assert gen.response == "hi" and gen.eval_count == 3 and gen.total_duration_ns == 9
    assert t.calls[0][2] == {"model": "m", "prompt": "hello", "stream": False}


def test_generate_error_field_and_missing_response() -> None:
    with pytest.raises(OllamaAPIError, match="model 'x' not found"):
        OllamaClient(transport=fake({"error": "model 'x' not found"})).generate("x", "p")
    with pytest.raises(OllamaAPIError):
        OllamaClient(transport=fake({"done": True})).generate("x", "p")


def test_resolve_host_variants(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    assert resolve_host() == "http://127.0.0.1:11434"
    monkeypatch.setenv("OLLAMA_HOST", "box:9")
    assert resolve_host() == "http://box:9"
    assert resolve_host("https://h/") == "https://h"


def test_urllib_transport_connection_refused_is_unavailable() -> None:
    err = urllib.error.URLError(ConnectionRefusedError(61, "Connection refused"))
    with mock.patch("urllib.request.urlopen", side_effect=err):
        with pytest.raises(OllamaUnavailableError, match="cannot reach Ollama"):
            urllib_transport("GET", "http://x/api/tags", None, 1.0)


def test_urllib_transport_timeout_is_unavailable() -> None:
    with mock.patch("urllib.request.urlopen", side_effect=TimeoutError("timed out")):
        with pytest.raises(OllamaUnavailableError):
            urllib_transport("POST", "http://x/api/generate", {}, 1.0)


def test_urllib_transport_http_error_carries_server_message() -> None:
    body = io.BytesIO(json.dumps({"error": "model not found"}).encode())
    err = urllib.error.HTTPError("http://x", 404, "Not Found", {}, body)  # type: ignore[arg-type]
    with mock.patch("urllib.request.urlopen", side_effect=err):
        with pytest.raises(OllamaAPIError, match="404.*model not found"):
            urllib_transport("POST", "http://x/api/generate", {}, 1.0)


def test_urllib_transport_invalid_json() -> None:
    resp = mock.MagicMock()
    resp.__enter__.return_value.read.return_value = b"<html>"
    with mock.patch("urllib.request.urlopen", return_value=resp):
        with pytest.raises(OllamaAPIError, match="not valid JSON"):
            urllib_transport("GET", "http://x/api/tags", None, 1.0)


def test_urllib_transport_success() -> None:
    resp = mock.MagicMock()
    resp.__enter__.return_value.read.return_value = b'{"models": []}'
    with mock.patch("urllib.request.urlopen", return_value=resp):
        assert urllib_transport("GET", "http://x/api/tags", None, 1.0) == {"models": []}
