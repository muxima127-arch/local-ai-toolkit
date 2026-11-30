"""Local session records: build, save, load and export (JSON / Markdown)."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .errors import InputError

SCHEMA_VERSION = 1
SOURCES = ("ollama", "demo")


@dataclass(frozen=True)
class Session:
    id: str
    created_at: str
    source: str  # "ollama" for a real server, "demo" for the bundled mock
    model: str
    prompt_file: str  # base name only, never a full path
    prompt: str
    response: str
    total_duration_ns: int | None = None
    eval_count: int | None = None
    schema: int = SCHEMA_VERSION


def new_session(
    *,
    source: str,
    model: str,
    prompt_file: str,
    prompt: str,
    response: str,
    total_duration_ns: int | None = None,
    eval_count: int | None = None,
    now: datetime | None = None,
) -> Session:
    if source not in SOURCES:
        raise ValueError(f"source must be one of {SOURCES}")
    moment = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    return Session(
        id=moment.strftime("%Y%m%dT%H%M%S%fZ"),
        created_at=moment.isoformat(timespec="seconds"),
        source=source,
        model=model,
        prompt_file=Path(prompt_file).name,
        prompt=prompt,
        response=response,
        total_duration_ns=total_duration_ns,
        eval_count=eval_count,
    )


def to_json(session: Session) -> str:
    return json.dumps(asdict(session), indent=2, ensure_ascii=False) + "\n"


def to_markdown(session: Session) -> str:
    origin = (
        "mock demo (bundled fixture, no model was run)"
        if session.source == "demo"
        else "Ollama server"
    )
    lines = [
        f"# Session {session.id}",
        "",
        f"- Created: {session.created_at}",
        f"- Model: {session.model}",
        f"- Source: {origin}",
        f"- Prompt file: {session.prompt_file}",
    ]
    if session.eval_count is not None:
        lines.append(f"- Tokens generated: {session.eval_count}")
    if session.total_duration_ns is not None:
        lines.append(f"- Total duration: {session.total_duration_ns / 1e9:.2f} s")
    lines += ["", "## Prompt", "", _fence(session.prompt), "", "## Response", "", session.response]
    return "\n".join(lines).rstrip("\n") + "\n"


def _fence(text: str) -> str:
    longest = max((len(m) for m in re.findall(r"`+", text)), default=0)
    fence = "`" * max(3, longest + 1)
    return f"{fence}text\n{text.rstrip(chr(10))}\n{fence}"


def render(session: Session, fmt: str) -> str:
    if fmt == "json":
        return to_json(session)
    if fmt == "md":
        return to_markdown(session)
    raise InputError(f"unknown export format '{fmt}' (use json or md)")


def format_for_path(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".json":
        return "json"
    if suffix in (".md", ".markdown"):
        return "md"
    raise InputError(f"cannot infer format from '{path.name}': use .json or .md, or pass --format")


def save(session: Session, directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"session-{session.id}.json"
    path.write_text(to_json(session), encoding="utf-8")
    return path


def load(path: Path) -> Session:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise InputError(f"session file not found: {path.name}") from exc
    except (OSError, UnicodeDecodeError) as exc:
        raise InputError(f"cannot read session file {path.name}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise InputError(f"{path.name} is not valid JSON: {exc}") from exc
    return _from_dict(raw, path.name)


def _from_dict(raw: Any, name: str) -> Session:
    if not isinstance(raw, dict):
        raise InputError(f"{name} is not a session object")
    if raw.get("schema") != SCHEMA_VERSION:
        raise InputError(f"{name}: unsupported session schema {raw.get('schema')!r}")
    required = ("id", "created_at", "source", "model", "prompt_file", "prompt", "response")
    missing = [k for k in required if not isinstance(raw.get(k), str)]
    if missing:
        raise InputError(f"{name}: missing or invalid fields: {', '.join(missing)}")
    dur, cnt = raw.get("total_duration_ns"), raw.get("eval_count")
    return Session(
        id=raw["id"],
        created_at=raw["created_at"],
        source=raw["source"],
        model=raw["model"],
        prompt_file=raw["prompt_file"],
        prompt=raw["prompt"],
        response=raw["response"],
        total_duration_ns=dur if isinstance(dur, int) else None,
        eval_count=cnt if isinstance(cnt, int) else None,
    )
