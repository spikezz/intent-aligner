"""Run an installed plugin's commands with real uv and no model backend."""

from __future__ import annotations

import json
import os
import subprocess
import tomllib
from pathlib import Path

import pytest
from hook_helpers import (
    SESSION,
    command,
    has_units,
    payload,
    wait_for,
    write_hostile_modules,
    write_transcript,
)


@pytest.fixture(scope="module")
def plugin() -> Path:
    installed = os.environ.get("INTENT_ALIGNER_PLUGIN_DIR")
    if not installed:
        pytest.skip("Set INTENT_ALIGNER_PLUGIN_DIR to a Claude Code installation of the plugin")
    path = Path(installed).resolve()
    assert path.is_dir()
    return path


def _run_hook(
    plugin: Path, transcript: Path, event: str = "Stop", pythonpath: Path | None = None
) -> str:
    directory = transcript.parent
    env = {
        "HOME": os.environ["HOME"],
        "PATH": os.environ["PATH"],
        "CLAUDE_PLUGIN_ROOT": str(plugin),
        "INTENT_ALIGNER_STATE": str(directory / "state"),
    }
    if pythonpath:
        env["PYTHONPATH"] = str(pythonpath)
    result = subprocess.run(
        ["bash", "-c", command(plugin, event)],
        cwd=directory,
        env=env,
        input=json.dumps(payload(transcript, event)),
        text=True,
        capture_output=True,
        timeout=1 if event == "SessionEnd" else 60,
        check=True,
    )
    assert result.stderr == ""
    return result.stdout


@pytest.mark.parametrize("hostile", [False, True])
def test_stop(plugin: Path, tmp_path: Path, hostile: bool) -> None:
    transcript = write_transcript(tmp_path)
    marker = tmp_path / "imported"
    modules = tmp_path / "untrusted modules"
    if hostile:
        write_hostile_modules(modules, marker)
    assert _run_hook(plugin, transcript, pythonpath=modules if hostile else None) == ""
    directory = tmp_path / "state" / SESSION
    wait_for(lambda: marker.exists() or has_units(directory))
    assert not marker.exists()
    assert has_units(directory)


def test_stop_reports_an_unknown_record_once(plugin: Path, tmp_path: Path) -> None:
    transcript = write_transcript(tmp_path, "future-type")
    log = tmp_path / "state" / SESSION / "worker.log"
    assert _run_hook(plugin, transcript) == ""
    # Wait for each retry to fail so a running cut cannot mask a repeated notice.
    wait_for(lambda: b"future-type" in log.read_bytes())
    notice = json.loads(_run_hook(plugin, transcript))
    assert "future-type" in notice["systemMessage"]
    wait_for(lambda: log.read_bytes().count(b"future-type") >= 2)
    assert _run_hook(plugin, transcript) == ""
    wait_for(lambda: log.read_bytes().count(b"future-type") >= 3)


def test_session_end_returns_before_the_cut_finishes(plugin: Path, tmp_path: Path) -> None:
    transcript = write_transcript(tmp_path)
    # The cutter waits up to two seconds for an incomplete final record.
    record = transcript.read_bytes()
    transcript.write_bytes(record[:-2])
    directory = tmp_path / "state" / SESSION
    assert _run_hook(plugin, transcript, "SessionEnd") == ""
    assert not has_units(directory)
    with transcript.open("ab") as stream:
        stream.write(record[-2:])
    wait_for(lambda: has_units(directory), timeout=60)


def test_installed_core_matches_the_pin(plugin: Path, tmp_path: Path) -> None:
    project = tomllib.loads((plugin / "pyproject.toml").read_text(encoding="utf-8"))
    rev = project["tool"]["uv"]["sources"]["intent-aligner"]["rev"]
    result = subprocess.run(
        [
            "uv",
            "run",
            "--quiet",
            "--frozen",
            "--no-dev",
            "--project",
            str(plugin),
            "python",
            "-I",
            "-c",
            "from importlib.metadata import distribution\n"
            "print(distribution('intent_aligner').read_text('direct_url.json'))",
        ],
        env={"HOME": os.environ["HOME"], "PATH": os.environ["PATH"]},
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    assert json.loads(result.stdout)["vcs_info"]["commit_id"] == rev


def test_installation_excludes_the_core_and_tracking(plugin: Path) -> None:
    for root, directories, _ in plugin.walk():
        if root == plugin and ".venv" in directories:
            directories.remove(".venv")
        assert not {"intent_aligner", "cli_tracking"}.intersection(directories), root
