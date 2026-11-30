from __future__ import annotations

import json
import urllib.error
from pathlib import Path
from typing import Any
from unittest import mock

import pytest

from local_ai_toolkit import cli
from local_ai_toolkit.client import Transport
from local_ai_toolkit.errors import EXIT_API, EXIT_INPUT, EXIT_UNAVAILABLE


def patch_transport(monkeypatch: pytest.MonkeyPatch, reply: dict[str, Any]) -> None:
    def transport(
        method: str, url: str, body: dict[str, Any] | None, timeout: float
    ) -> dict[str, Any]:
        return reply

    t: Transport = transport
    monkeypatch.setattr(cli, "urllib_transport", t)


def test_models_prints_table(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    patch_transport(monkeypatch, {"models": [{"name": "llama:8b", "size": 4_700_000_000}]})
    assert cli.main(["models"]) == 0
    assert "llama:8b" in capsys.readouterr().out


def test_models_empty(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    patch_transport(monkeypatch, {"models": []})
    assert cli.main(["models"]) == 0
    assert "No models installed" in capsys.readouterr().out


def test_models_ollama_unavailable_exit_code(capsys: pytest.CaptureFixture[str]) -> None:
    err = urllib.error.URLError(ConnectionRefusedError(61, "Connection refused"))
    with mock.patch("urllib.request.urlopen", side_effect=err):
        assert cli.main(["models"]) == EXIT_UNAVAILABLE
    err_text = capsys.readouterr().err
    assert "cannot reach Ollama" in err_text and "ollama serve" in err_text


def test_run_saves_session_and_prints_response(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    patch_transport(monkeypatch, {"model": "m", "response": "pong", "eval_count": 1})
    prompt = tmp_path / "p.txt"
    prompt.write_text("ping")
    sdir = tmp_path / "s"
    assert cli.main(["run", str(prompt), "-m", "m", "--session-dir", str(sdir)]) == 0
    assert capsys.readouterr().out.startswith("pong")
    files = list(sdir.glob("session-*.json"))
    assert len(files) == 1
    data = json.loads(files[0].read_text())
    assert data["prompt"] == "ping" and data["response"] == "pong" and data["source"] == "ollama"
    assert data["prompt_file"] == "p.txt"


def test_run_no_save(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    patch_transport(monkeypatch, {"response": "x"})
    prompt = tmp_path / "p.txt"
    prompt.write_text("hi")
    sdir = tmp_path / "s"
    assert cli.main(["run", str(prompt), "-m", "m", "--session-dir", str(sdir), "--no-save"]) == 0
    assert not sdir.exists()


def test_run_model_not_found_is_api_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    patch_transport(monkeypatch, {"error": "model 'ghost' not found"})
    prompt = tmp_path / "p.txt"
    prompt.write_text("hi")
    code = cli.main(["run", str(prompt), "-m", "ghost", "--session-dir", str(tmp_path / "s")])
    assert code == EXIT_API
    assert "ghost" in capsys.readouterr().err
    assert not (tmp_path / "s").exists()


def test_run_ollama_unavailable_does_not_write_session(tmp_path: Path) -> None:
    prompt = tmp_path / "p.txt"
    prompt.write_text("hi")
    with mock.patch("urllib.request.urlopen", side_effect=TimeoutError("timed out")):
        code = cli.main(["run", str(prompt), "-m", "m", "--session-dir", str(tmp_path / "s")])
    assert code == EXIT_UNAVAILABLE
    assert not (tmp_path / "s").exists()


@pytest.mark.parametrize("content", [None, "", "   \n\t"])
def test_run_missing_or_empty_prompt_file(
    tmp_path: Path, content: str | None, capsys: pytest.CaptureFixture[str]
) -> None:
    prompt = tmp_path / "p.txt"
    if content is not None:
        prompt.write_text(content)
    assert cli.main(["run", str(prompt), "-m", "m", "--demo"]) == EXIT_INPUT
    assert "error:" in capsys.readouterr().err


def test_run_non_utf8_prompt_file(tmp_path: Path) -> None:
    prompt = tmp_path / "p.txt"
    prompt.write_bytes(b"\xff\xfe\x00bad")
    assert cli.main(["run", str(prompt), "-m", "m", "--demo"]) == EXIT_INPUT


def test_demo_run_and_export_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    prompt = tmp_path / "p.txt"
    prompt.write_text("Explain tests.")
    sdir = tmp_path / "s"
    assert (
        cli.main(
            ["run", str(prompt), "-m", "demo-small:latest", "--demo", "--session-dir", str(sdir)]
        )
        == 0
    )
    captured = capsys.readouterr()
    assert "canned reply" in captured.out
    assert "not a model" in captured.err
    saved = next(sdir.glob("session-*.json"))
    out_md = tmp_path / "out" / "s.md"
    assert cli.main(["export", str(saved), "-o", str(out_md)]) == 0
    text = out_md.read_text()
    assert "## Response" in text and "mock demo" in text
    out_json = tmp_path / "s2.json"
    assert cli.main(["export", str(saved), "-o", str(out_json)]) == 0
    assert json.loads(out_json.read_text())["source"] == "demo"


def test_export_to_stdout_defaults_to_markdown(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    prompt = tmp_path / "p.txt"
    prompt.write_text("x")
    cli.main(["run", str(prompt), "-m", "m", "--demo", "--session-dir", str(tmp_path)])
    capsys.readouterr()
    saved = next(tmp_path.glob("session-*.json"))
    assert cli.main(["export", str(saved)]) == 0
    assert capsys.readouterr().out.startswith("# Session ")


def test_export_errors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["export", str(tmp_path / "missing.json")]) == EXIT_INPUT
    bad = tmp_path / "bad.json"
    bad.write_text("not json")
    assert cli.main(["export", str(bad)]) == EXIT_INPUT
    prompt = tmp_path / "p.txt"
    prompt.write_text("x")
    cli.main(["run", str(prompt), "-m", "m", "--demo", "--session-dir", str(tmp_path)])
    saved = next(tmp_path.glob("session-*.json"))
    assert cli.main(["export", str(saved), "-o", str(tmp_path / "o.txt")]) == EXIT_INPUT


def test_demo_models_lists_fixture(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["models", "--demo"]) == 0
    assert "demo-small:latest" in capsys.readouterr().out
