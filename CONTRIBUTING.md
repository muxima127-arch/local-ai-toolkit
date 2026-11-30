# Contributing

Thanks for looking. The project is small on purpose: standard library at runtime, three commands.

## Setup

You need [uv](https://docs.astral.sh/uv/) and Python 3.10 or newer.

```sh
uv sync --frozen
```

## Before opening a pull request

```sh
uv run ruff format .
uv run ruff check .
uv run mypy
uv run pytest -q
```

CI runs the same four steps.

## Ground rules

- Tests must not need network access, an account, a key or a running Ollama. Mock the transport
  (`OllamaClient(transport=...)`) or patch `urllib.request.urlopen`.
- A new behaviour needs a success test, a failure test and an edge-case test.
- Keep runtime dependencies at zero unless there is a strong reason.
- Never store absolute paths or personal data in session files (only the prompt file's base name).
- Do not claim a real Ollama run in docs unless you ran it and pasted the real output.
