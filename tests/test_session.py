from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from local_ai_toolkit import session
from local_ai_toolkit.errors import InputError

NOW = datetime(2026, 11, 30, 12, 0, 0, tzinfo=timezone.utc)


def make(**kw: object) -> session.Session:
    base: dict[str, object] = dict(
        source="ollama",
        model="m:1",
        prompt_file="/some/where/p.txt",
        prompt="hi",
        response="yo",
        eval_count=2,
        total_duration_ns=2_000_000_000,
        now=NOW,
    )
    base.update(kw)
    return session.new_session(**base)  # type: ignore[arg-type]


def test_prompt_file_is_stored_as_basename_only() -> None:
    assert make().prompt_file == "p.txt"


def test_json_roundtrip(tmp_path: Path) -> None:
    s = make()
    path = session.save(s, tmp_path / "sessions")
    assert path.name == f"session-{s.id}.json"
    assert session.load(path) == s
    assert json.loads(path.read_text())["schema"] == 1


def test_markdown_contains_sections_and_metadata() -> None:
    md = session.to_markdown(make())
    assert md.startswith("# Session 20261130T120000000000Z")
    assert "## Prompt" in md and "## Response\n\nyo" in md
    assert "- Total duration: 2.00 s" in md and "- Tokens generated: 2" in md
    assert "Ollama server" in md


def test_markdown_marks_demo_source() -> None:
    assert "mock demo" in session.to_markdown(make(source="demo"))


def test_markdown_fence_survives_backticks_in_prompt() -> None:
    md = session.to_markdown(make(prompt="use ```code``` here"))
    assert "````text\nuse ```code``` here\n````" in md


def test_markdown_omits_missing_stats() -> None:
    md = session.to_markdown(make(eval_count=None, total_duration_ns=None))
    assert "Tokens" not in md and "duration" not in md


def test_invalid_source_rejected() -> None:
    with pytest.raises(ValueError):
        make(source="cloud")


def test_load_errors(tmp_path: Path) -> None:
    with pytest.raises(InputError, match="not found"):
        session.load(tmp_path / "nope.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{oops")
    with pytest.raises(InputError, match="not valid JSON"):
        session.load(bad)
    wrong = tmp_path / "wrong.json"
    wrong.write_text(json.dumps({"schema": 99}))
    with pytest.raises(InputError, match="unsupported session schema"):
        session.load(wrong)
    partial = tmp_path / "partial.json"
    partial.write_text(json.dumps({"schema": 1, "id": "x"}))
    with pytest.raises(InputError, match="missing or invalid fields"):
        session.load(partial)


def test_format_inference() -> None:
    assert session.format_for_path(Path("a.JSON")) == "json"
    assert session.format_for_path(Path("a.md")) == "md"
    with pytest.raises(InputError):
        session.format_for_path(Path("a.txt"))
