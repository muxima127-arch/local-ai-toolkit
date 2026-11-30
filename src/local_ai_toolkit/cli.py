"""Command line interface: lait models | run | export."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from . import __version__, session
from .client import ModelInfo, OllamaClient, Transport, urllib_transport
from .demo import demo_transport
from .errors import EXIT_OK, InputError, OllamaUnavailableError, ToolkitError

DEFAULT_SESSION_DIR = ".lait-sessions"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="lait", description=__doc__)
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    def common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--host", help="Ollama URL (default: $OLLAMA_HOST or 127.0.0.1:11434)")
        sp.add_argument(
            "--demo",
            action="store_true",
            help="use the bundled mock transport instead of a real Ollama server",
        )

    m = sub.add_parser("models", help="list models installed in Ollama")
    common(m)

    r = sub.add_parser("run", help="run a prompt read from a file")
    common(r)
    r.add_argument("prompt_file", type=Path)
    r.add_argument("-m", "--model", required=True)
    r.add_argument("--timeout", type=float, default=120.0, help="seconds (default 120)")
    r.add_argument(
        "--session-dir",
        type=Path,
        default=Path(DEFAULT_SESSION_DIR),
        help=f"where the session JSON is saved (default ./{DEFAULT_SESSION_DIR})",
    )
    r.add_argument("--no-save", action="store_true", help="do not write a session file")

    e = sub.add_parser("export", help="convert a saved session to JSON or Markdown")
    e.add_argument("session_file", type=Path)
    e.add_argument("-o", "--output", type=Path, help="write here instead of stdout")
    e.add_argument("-f", "--format", choices=("json", "md"), help="default: from -o extension")
    return p


def _client(args: argparse.Namespace, timeout: float = 120.0) -> OllamaClient:
    transport: Transport = demo_transport if args.demo else urllib_transport
    return OllamaClient(host=args.host, transport=transport, timeout=timeout)


def _human_size(n: int | None) -> str:
    if n is None:
        return "?"
    return f"{n / 1e9:.1f} GB"


def cmd_models(args: argparse.Namespace) -> int:
    models: list[ModelInfo] = _client(args).list_models()
    if not models:
        print("No models installed. Pull one with: ollama pull <name>")
        return EXIT_OK
    width = max(len(m.name) for m in models)
    for m in models:
        print(f"{m.name:<{width}}  {_human_size(m.size_bytes):>8}  {m.modified_at or '?'}")
    return EXIT_OK


def read_prompt(path: Path) -> str:
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise InputError(f"prompt file not found: {path.name}") from exc
    except (OSError, UnicodeDecodeError) as exc:
        raise InputError(f"cannot read prompt file {path.name}: {exc}") from exc
    if not text.strip():
        raise InputError(f"prompt file {path.name} is empty")
    return text


def cmd_run(args: argparse.Namespace) -> int:
    prompt = read_prompt(args.prompt_file)
    gen = _client(args, args.timeout).generate(args.model, prompt)
    sess = session.new_session(
        source="demo" if args.demo else "ollama",
        model=gen.model,
        prompt_file=args.prompt_file.name,
        prompt=prompt,
        response=gen.response,
        total_duration_ns=gen.total_duration_ns,
        eval_count=gen.eval_count,
    )
    print(gen.response)
    if not args.no_save:
        saved = session.save(sess, args.session_dir)
        print(f"\n[session saved: {saved.name}]", file=sys.stderr)
    if args.demo:
        print("[demo: response came from the bundled mock, not a model]", file=sys.stderr)
    return EXIT_OK


def cmd_export(args: argparse.Namespace) -> int:
    sess = session.load(args.session_file)
    if args.format:
        fmt = args.format
    elif args.output:
        fmt = session.format_for_path(args.output)
    else:
        fmt = "md"
    text = session.render(sess, fmt)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
        print(f"exported {fmt} to {args.output.name}", file=sys.stderr)
    else:
        sys.stdout.write(text)
    return EXIT_OK


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    handlers = {"models": cmd_models, "run": cmd_run, "export": cmd_export}
    try:
        return handlers[args.command](args)
    except ToolkitError as exc:
        print(f"error: {exc}", file=sys.stderr)
        if isinstance(exc, OllamaUnavailableError):
            print(
                "hint: is the server running? Start it with `ollama serve`, "
                "or try `--demo` for the mock.",
                file=sys.stderr,
            )
        return exc.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
