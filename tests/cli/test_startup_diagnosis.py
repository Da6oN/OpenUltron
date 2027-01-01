"""A cloud key without its package: doctor, serve and server.log all say so (and how
to fix it), and nothing ever shows the key."""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import tomllib
from click.testing import CliRunner

from ultron.cli import cli, daemon_cmd
from ultron.cli import doctor_cmd as doctor_mod
from ultron.cli._startup_log import log_startup_error, log_unexpected_exit
from ultron.engine import cloud_packages as cp

KEY = "AIza-made-up-key-0123456789"
COMMAND = "uv sync --inexact --extra inference-google"
serve_mod = importlib.import_module("ultron.cli.serve")


@pytest.fixture
def server_log(monkeypatch, tmp_path):
    log = tmp_path / "home" / "server.log"
    monkeypatch.setattr(daemon_cmd, "_LOG_FILE", log)
    return log


@pytest.fixture
def gemini_without_package(monkeypatch):
    """GEMINI_API_KEY is the only key set, and google-genai isn't installed."""
    for name in {k for p in cp.CLOUD_PACKAGES for k in p.keys} | {
        "OPENAI_CODEX_API_KEY",
        "NVIDIA_API_KEY",
        "ULTRON_PROVIDER",
    }:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", KEY)
    monkeypatch.setattr(doctor_mod, "_keys_env", lambda: dict(os.environ))
    monkeypatch.setattr(cp, "_importable", lambda module: module != "google.genai")


def test_every_package_is_in_the_extra_it_names():
    root = Path(__file__).resolve().parents[2]
    extras = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))[
        "project"
    ]["optional-dependencies"]
    for p in cp.CLOUD_PACKAGES:
        assert any(dep.startswith(p.package) for dep in extras[p.extra]), p


def test_a_module_that_is_not_there(monkeypatch):
    assert cp._importable("json")
    assert not cp._importable("no_such_package_zz.genai")


def test_only_configured_providers_count(gemini_without_package):
    assert cp.missing_packages({}) == []
    assert cp.missing_packages({"GEMINI_API_KEY": "  "}) == []
    assert cp.missing_packages({"OPENAI_API_KEY": KEY}) == []
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        missing = cp.missing_packages({name: KEY})
        assert cp.install_command(missing) == COMMAND
        assert cp.describe_missing(missing, {name: KEY}).startswith(f"{name} is set")


def test_one_command_for_several_providers(monkeypatch):
    monkeypatch.setattr(cp, "_importable", lambda module: False)
    missing = cp.missing_packages(
        {"OPENAI_API_KEY": KEY, "OPENROUTER_API_KEY": KEY, "GOOGLE_API_KEY": KEY}
    )
    assert (
        cp.install_command(missing)
        == "uv sync --inexact --extra inference-cloud --extra inference-google"
    )


def test_doctor_fails_when_nothing_else_answers(gemini_without_package):
    [got] = doctor_mod._check_provider_packages({})
    assert got.status == "fail"
    assert "GEMINI_API_KEY" in got.message and "google-genai" in got.message
    assert COMMAND in got.fix and "No inference engine available" in got.details
    assert KEY not in repr(got)


def test_doctor_only_warns_when_another_engine_answers(
    gemini_without_package, monkeypatch
):
    ollama = {"ollama": doctor_mod._EngineProbe(engine=None, healthy=True)}
    [got] = doctor_mod._check_provider_packages(ollama)
    assert got.status == "warn" and got.details is None and COMMAND in got.fix
    monkeypatch.setenv("OPENAI_API_KEY", KEY)  # its package is installed
    assert doctor_mod._check_provider_packages({})[0].status == "warn"


def test_doctor_does_not_promise_a_stop_for_the_selected_provider(
    gemini_without_package, monkeypatch
):
    monkeypatch.setenv("ULTRON_PROVIDER", "gemini")
    [got] = doctor_mod._check_provider_packages({})
    assert got.status == "warn" and COMMAND in got.fix
    assert got.details.startswith("If the server stops")
    monkeypatch.setenv("ULTRON_PROVIDER", "deepseek")  # selected, but has no key
    assert doctor_mod._check_provider_packages({})[0].status == "fail"


def test_doctor_is_silent_when_the_package_is_there(
    gemini_without_package, monkeypatch
):
    monkeypatch.setattr(cp, "_importable", lambda module: True)
    assert doctor_mod._check_provider_packages({}) == []


def test_doctor_command_shows_it_without_the_key(gemini_without_package, monkeypatch):
    monkeypatch.setattr(doctor_mod, "_probe_engines", lambda *a, **k: {})
    result = CliRunner().invoke(cli, ["doctor", "--json"])
    checks = {c["name"]: c for c in json.loads(result.stdout)}
    assert checks["Cloud provider package"]["status"] == "fail"
    assert KEY not in result.output


def test_doctor_table_keeps_square_brackets(monkeypatch):
    monkeypatch.setenv("COLUMNS", "200")
    check = doctor_mod.CheckResult("X", "warn", "Not installed (openjarvis[server])")
    monkeypatch.setattr(doctor_mod, "_run_all_checks", lambda **_: [check])
    assert "openjarvis[server]" in CliRunner().invoke(cli, ["doctor"]).output


def _serve(monkeypatch, *args):
    monkeypatch.setattr(serve_mod, "_load_cloud_env", lambda: None)
    monkeypatch.setattr(serve_mod, "inject_credentials", lambda: None)
    monkeypatch.setattr(serve_mod, "get_engine", lambda *a, **k: None)
    return CliRunner().invoke(cli, ["serve", *args])


def test_serve_says_which_package_is_missing(
    gemini_without_package, monkeypatch, server_log
):
    result = _serve(monkeypatch)
    assert result.exit_code == 1
    log = server_log.read_text(encoding="utf-8")
    for text in (result.output, log):
        assert "No inference engine available." in text
        assert "GEMINI_API_KEY is set" in text and COMMAND in text
        assert KEY not in text
    assert str(server_log) in result.output
    assert log.count("ERROR ultron serve") == 1


def test_serve_does_not_blame_a_package_for_another_engine(
    gemini_without_package, monkeypatch, server_log
):
    result = _serve(monkeypatch, "--engine", "ollama")
    assert result.exit_code == 1
    assert "GEMINI_API_KEY" not in result.output
    assert "Make sure an engine is running" in server_log.read_text(encoding="utf-8")


def test_an_unexpected_error_is_logged_without_secrets(monkeypatch, server_log):
    monkeypatch.setenv("GEMINI_API_KEY", KEY)

    @log_unexpected_exit
    def boom():
        raise RuntimeError(f"refused {KEY}")

    with pytest.raises(RuntimeError):
        boom()
    log = server_log.read_text(encoding="utf-8")
    assert "RuntimeError: refused [REDACTED]" in log and KEY not in log


def test_an_exit_keeps_its_cause_and_a_clean_one_is_not_logged(server_log):
    @log_unexpected_exit
    def stop(code):
        try:
            raise OSError("address already in use")
        except OSError:
            sys.exit(code)

    with pytest.raises(SystemExit):
        stop(0)
    assert not server_log.exists()
    with pytest.raises(SystemExit):
        stop(1)
    assert "exit code 1: address already in use" in server_log.read_text("utf-8")


def test_a_log_that_cannot_be_written_hides_nothing(monkeypatch, tmp_path):
    (tmp_path / "file").write_text("")
    monkeypatch.setattr(daemon_cmd, "_LOG_FILE", tmp_path / "file" / "server.log")
    assert log_startup_error("x") is False


def test_output_already_going_to_the_log_is_not_written_twice(tmp_path):
    """What ``ultron start`` does: the server's stderr is server.log itself."""
    code = (
        "from rich.console import Console\n"
        "from ultron.cli._startup_log import fail_startup\n"
        "fail_startup(Console(stderr=True), 'No engine.', 'Help.')\n"
    )
    log = tmp_path / "server.log"
    with open(log, "a") as out:
        done = subprocess.run(
            [sys.executable, "-c", code],
            stderr=out,
            env={**os.environ, "OPENJARVIS_HOME": str(tmp_path)},
        )
    assert done.returncode == 1
    assert log.read_text(encoding="utf-8").count("No engine.") == 1
