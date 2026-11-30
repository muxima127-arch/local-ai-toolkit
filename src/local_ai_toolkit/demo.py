"""Bundled mock transport used by --demo.

The payloads below were written by hand in the shape of Ollama's /api/tags and
/api/generate responses. Nothing here was produced by a real model.
"""

from __future__ import annotations

from typing import Any

DEMO_TAGS: dict[str, Any] = {
    "models": [
        {"name": "demo-small:latest", "size": 1_900_000_000, "modified_at": "2026-01-01T00:00:00Z"},
        {"name": "demo-large:latest", "size": 4_700_000_000, "modified_at": "2026-01-02T00:00:00Z"},
    ]
}

DEMO_GENERATE: dict[str, Any] = {
    "model": "demo-small:latest",
    "response": (
        "This is a canned reply from the bundled mock transport. "
        "No language model was run to produce it."
    ),
    "total_duration": 1_500_000_000,
    "eval_count": 21,
}


def demo_transport(
    method: str, url: str, body: dict[str, Any] | None, timeout: float
) -> dict[str, Any]:
    if method == "GET" and url.endswith("/api/tags"):
        return DEMO_TAGS
    if method == "POST" and url.endswith("/api/generate"):
        reply = dict(DEMO_GENERATE)
        if body and isinstance(body.get("model"), str):
            reply["model"] = body["model"]
        return reply
    raise ValueError(f"demo transport has no route for {method} {url}")
