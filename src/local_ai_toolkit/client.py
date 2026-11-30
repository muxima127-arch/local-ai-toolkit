"""Minimal Ollama HTTP client (standard library only, non-streaming).

The transport is injectable so tests and the bundled demo never touch the network.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .errors import OllamaAPIError, OllamaUnavailableError

DEFAULT_HOST = "http://127.0.0.1:11434"

# (method, url, json_body_or_None, timeout_seconds) -> parsed JSON object
Transport = Callable[[str, str, dict[str, Any] | None, float], dict[str, Any]]


@dataclass(frozen=True)
class ModelInfo:
    name: str
    size_bytes: int | None = None
    modified_at: str | None = None


@dataclass(frozen=True)
class Generation:
    model: str
    response: str
    total_duration_ns: int | None = None
    eval_count: int | None = None


def resolve_host(explicit: str | None = None) -> str:
    host = explicit or os.environ.get("OLLAMA_HOST") or DEFAULT_HOST
    if "://" not in host:
        host = "http://" + host
    return host.rstrip("/")


def urllib_transport(
    method: str, url: str, body: dict[str, Any] | None, timeout: float
) -> dict[str, Any]:
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(  # noqa: S310 - scheme comes from the user's own host setting
        url, data=data, method=method, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
            raw = resp.read()
    except urllib.error.HTTPError as exc:
        detail = _error_detail(exc.read())
        raise OllamaAPIError(f"Ollama returned HTTP {exc.code}: {detail}") from exc
    except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
        reason = getattr(exc, "reason", exc)
        raise OllamaUnavailableError(f"cannot reach Ollama at {url}: {reason}") from exc
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise OllamaAPIError("Ollama sent a response that is not valid JSON") from exc
    if not isinstance(parsed, dict):
        raise OllamaAPIError("Ollama sent an unexpected JSON shape (expected an object)")
    return parsed


def _error_detail(raw: bytes) -> str:
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict) and "error" in parsed:
            return str(parsed["error"])
    except json.JSONDecodeError:
        pass
    return raw.decode("utf-8", errors="replace").strip() or "no details"


class OllamaClient:
    def __init__(
        self,
        host: str | None = None,
        transport: Transport = urllib_transport,
        timeout: float = 120.0,
    ) -> None:
        self.host = resolve_host(host)
        self._transport = transport
        self.timeout = timeout

    def list_models(self) -> list[ModelInfo]:
        data = self._transport("GET", f"{self.host}/api/tags", None, min(self.timeout, 10.0))
        models = data.get("models")
        if not isinstance(models, list):
            raise OllamaAPIError("response from /api/tags has no 'models' list")
        out: list[ModelInfo] = []
        for item in models:
            if not isinstance(item, dict) or not isinstance(item.get("name"), str):
                raise OllamaAPIError("response from /api/tags has a model entry without a name")
            size = item.get("size")
            out.append(
                ModelInfo(
                    name=item["name"],
                    size_bytes=size if isinstance(size, int) else None,
                    modified_at=item.get("modified_at")
                    if isinstance(item.get("modified_at"), str)
                    else None,
                )
            )
        return out

    def generate(self, model: str, prompt: str) -> Generation:
        body = {"model": model, "prompt": prompt, "stream": False}
        data = self._transport("POST", f"{self.host}/api/generate", body, self.timeout)
        if isinstance(data.get("error"), str):
            raise OllamaAPIError(data["error"])
        text = data.get("response")
        if not isinstance(text, str):
            raise OllamaAPIError("response from /api/generate has no 'response' text")
        total = data.get("total_duration")
        count = data.get("eval_count")
        return Generation(
            model=str(data.get("model", model)),
            response=text,
            total_duration_ns=total if isinstance(total, int) else None,
            eval_count=count if isinstance(count, int) else None,
        )
