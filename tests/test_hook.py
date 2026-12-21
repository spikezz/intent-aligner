"""Exercise the Claude Code hook with synthetic transcripts and no child processes."""

from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import NoReturn

import pytest

from intent_aligner import hook, replay

type PopenCall = tuple[list[str], dict[str, str], bool]

SESSION = "demo-session"
VERSION = "2.1.300"
UNIT_COUNTS = {"user_message": 1, "ai_text": 1, "tool_call": 1, "observation": 1}


def _append_record(path: Path, second: int, record_id: str, fields: Mapping[str, object]) -> None:
    record = {
        "timestamp": f"2026-01-01T00:00:{second:02d}+00:00",
        "sessionId": SESSION,
        "uuid": record_id,
        "version": VERSION,
        **fields,
    }
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record) + "\n")


def _human_message(text: str) -> dict[str, object]:
    return {
        "type": "user",
        "origin": {"kind": "human"},
        "message": {"role": "user", "content": text},
    }


@pytest.fixture
def transcript(tmp_path: Path) -> Path:
    """Write a turn containing a user request, a tool call, and its result."""
    path = tmp_path / "transcript.jsonl"
    _append_record(path, 1, "u1", _human_message("Rename the config file"))
    _append_record(
        path,
        2,
        "a1",
        {
            "type": "assistant",
            "message": {
                "model": "m",
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "I will rename it."},
                    {
                        "type": "tool_use",
                        "id": "toolu_1",
                        "name": "Bash",
                        "input": {"command": "mv a.toml b.toml"},
                    },
                ],
            },
        },
    )
    result = {
        "type": "tool_result",
        "tool_use_id": "toolu_1",
        "content": "done",
        "is_error": False,
    }
    message = {"role": "user", "content": [result]}
    _append_record(path, 3, "r1", {"type": "user", "message": message})
    return path


@pytest.fixture
def state_env(tmp_path: Path) -> dict[str, str]:
    """Supply an isolated state directory through the hook environment mapping."""
    return {"INTENT_ALIGNER_STATE": str(tmp_path / "state")}


@pytest.fixture
def popen_calls(monkeypatch: pytest.MonkeyPatch) -> list[PopenCall]:
    """Record launch arguments while keeping every subprocess fake."""
    calls: list[PopenCall] = []

    def fake_popen(
        args: Sequence[str], *, env: Mapping[str, str], start_new_session: bool, **_: object
    ) -> SimpleNamespace:
        calls.append((list(args), dict(env), start_new_session))
        return SimpleNamespace(pid=123)

    monkeypatch.setattr("intent_aligner.hook.subprocess.Popen", fake_popen)
    return calls


def _payload(path: Path, event: str = "Stop") -> dict[str, str]:
    return {"session_id": SESSION, "transcript_path": str(path), "hook_event_name": event}


def _session_dir(env: Mapping[str, str]) -> Path:
    return Path(env["INTENT_ALIGNER_STATE"]) / SESSION


def test_stop_writes_merged_transcript_and_units(
    transcript: Path, state_env: dict[str, str]
) -> None:
    """Guard the offline merge, the four unit kinds, and the persisted status."""
    status = hook.handle(_payload(transcript), state_env)
    assert status is not None
    assert status["ok"] is True
    assert status["units"] == UNIT_COUNTS

    directory = _session_dir(state_env)
    merged = (directory / f"claude-{SESSION}.jsonl").read_text(encoding="utf-8")
    assert [json.loads(line)["uuid"] for line in merged.splitlines()] == ["u1", "a1", "r1"]
    units = (directory / "units.jsonl").read_text(encoding="utf-8")
    assert [json.loads(line)["kind"] for line in units.splitlines()] == list(UNIT_COUNTS)
    assert json.loads((directory / "status.json").read_text(encoding="utf-8")) == status


def test_unknown_record_is_reported_with_cli_version(
    transcript: Path, state_env: dict[str, str]
) -> None:
    """Guard fail-open handling and version reporting for an unknown record type."""
    _append_record(transcript, 4, "x1", {"type": "brand-new-type"})
    status = hook.handle(_payload(transcript), state_env)
    assert status is not None
    assert status["ok"] is False
    assert "brand-new-type" in status["error"]
    assert status["cli_version"] == VERSION
    saved = _session_dir(state_env) / "status.json"
    assert json.loads(saved.read_text(encoding="utf-8")) == status
    assert not list(_session_dir(state_env).glob("*.partial"))


def test_stop_recuts_only_after_transcript_changes(
    transcript: Path, state_env: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Guard cache reuse for an unchanged transcript and recutting after an append."""
    payload = _payload(transcript)
    first = hook.handle(payload, state_env)
    assert first is not None
    assert first["ok"] is True

    def unexpected_cut(_: Path) -> NoReturn:
        pytest.fail("The cutter ran on an unchanged transcript")

    with monkeypatch.context() as patch:
        patch.setattr(hook, "conversation_units", unexpected_cut)
        assert hook.handle(payload, state_env) == first

    _append_record(transcript, 4, "u2", _human_message("Check the new name"))
    updated = hook.handle(payload, state_env)
    assert updated is not None
    assert updated["ok"] is True
    assert updated["units"] == {**UNIT_COUNTS, "user_message": 2}


def test_session_end_starts_replayable_build(
    transcript: Path, state_env: dict[str, str], popen_calls: list[PopenCall]
) -> None:
    """Guard the detached build, its child marker, and replay compatibility."""
    backend, model = "hive", "deployment/test-model"
    env = {**state_env, "INTENT_ALIGNER_BACKEND": backend, "INTENT_ALIGNER_MODEL": model}
    status = hook.handle(_payload(transcript, "SessionEnd"), env)
    assert status is not None
    assert status["ok"] is True
    assert status["graph_build"] == "started pid 123"

    directory = _session_dir(env)
    run_dir = directory / "run"
    script = run_dir / "run.sh"
    commands = script.read_text(encoding="utf-8")
    assert "-m intent_aligner.compress" in commands
    assert "-m intent_aligner.extract" in commands
    parsed = replay.parse_run(run_dir)
    assert (parsed.backend, parsed.model, parsed.merged) == (
        backend,
        model,
        directory / f"claude-{SESSION}.jsonl",
    )
    assert popen_calls == [(["bash", str(script)], {**env, hook.CHILD_ENV: "1"}, True)]
    assert json.loads((directory / "status.json").read_text(encoding="utf-8")) == status


@pytest.mark.parametrize(
    ("event", "backend", "expected"),
    [
        ("SessionEnd", "", "off"),
        ("SessionEnd", "invalid-choice", "invalid backend 'invalid-choice'"),
        ("Stop", "hive", None),
    ],
)
def test_build_is_skipped(
    transcript: Path,
    state_env: dict[str, str],
    popen_calls: list[PopenCall],
    event: str,
    backend: str,
    expected: str | None,
) -> None:
    """Guard against launches without a valid backend or outside SessionEnd."""
    if backend:
        state_env["INTENT_ALIGNER_BACKEND"] = backend
    status = hook.handle(_payload(transcript, event), state_env)
    assert status is not None
    assert status["ok"] is True
    if expected is None or expected == "off":
        assert status.get("graph_build") == expected
    else:
        assert status["graph_build"].startswith(expected)
    assert not popen_calls
    assert not (_session_dir(state_env) / "run").exists()


@pytest.mark.parametrize(("event", "child"), [("Stop", True), ("PreToolUse", False)])
def test_ignored_payload_writes_nothing(
    transcript: Path, state_env: dict[str, str], event: str, child: bool
) -> None:
    """Guard the early return for build children and unrelated events."""
    if child:
        state_env[hook.CHILD_ENV] = "1"
    assert hook.handle(_payload(transcript, event), state_env) is None
    assert not Path(state_env["INTENT_ALIGNER_STATE"]).exists()


@pytest.mark.parametrize("case", ["valid", "garbage", "missing transcript"])
def test_main_exits_zero_with_empty_stdout(
    transcript: Path,
    state_env: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    case: str,
) -> None:
    """Guard stdout and the exit code for successful and failing hook input."""
    monkeypatch.delenv(hook.CHILD_ENV, raising=False)
    monkeypatch.delenv("CLAUDE_PLUGIN_OPTION_INTENT_ALIGNER_STATE", raising=False)
    monkeypatch.setenv("INTENT_ALIGNER_STATE", state_env["INTENT_ALIGNER_STATE"])
    path = transcript.with_name("missing.jsonl") if case == "missing transcript" else transcript
    raw = "garbage" if case == "garbage" else json.dumps(_payload(path))
    monkeypatch.setattr(sys, "stdin", io.StringIO(raw))

    assert hook.main() == 0
    assert capsys.readouterr().out == ""
    if case != "garbage":
        saved = _session_dir(state_env) / "status.json"
        status = json.loads(saved.read_text(encoding="utf-8"))
        assert status["ok"] is (case == "valid")
        if case == "missing transcript":
            assert "transcript unreadable" in status["error"]


@pytest.mark.parametrize("session_id", ["", "..", "../x", "a/b"])
def test_unsafe_session_id_is_rejected_without_writes(
    transcript: Path,
    state_env: dict[str, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    session_id: str,
) -> None:
    """Guard against filesystem writes and hook failure for unsafe session IDs."""
    payload = {**_payload(transcript), "session_id": session_id}
    before = set(tmp_path.rglob("*"))

    with pytest.raises(ValueError, match="not a safe directory name"):
        hook.handle(payload, state_env)
    assert set(tmp_path.rglob("*")) == before

    monkeypatch.delenv(hook.CHILD_ENV, raising=False)
    monkeypatch.delenv("CLAUDE_PLUGIN_OPTION_INTENT_ALIGNER_STATE", raising=False)
    monkeypatch.setenv("INTENT_ALIGNER_STATE", state_env["INTENT_ALIGNER_STATE"])
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(payload)))

    assert hook.main() == 0
    assert capsys.readouterr().out == ""
    assert set(tmp_path.rglob("*")) == before


def test_cached_session_end_updates_event_and_starts_build(
    transcript: Path,
    state_env: dict[str, str],
    popen_calls: list[PopenCall],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Guard the event and build launch when SessionEnd reuses a Stop cut."""
    env = {**state_env, "INTENT_ALIGNER_BACKEND": "hive"}
    stopped = hook.handle(_payload(transcript), env)
    assert stopped is not None
    assert stopped["ok"] is True
    assert stopped["event"] == "Stop"
    assert not popen_calls

    def unexpected_cut(_: Path) -> NoReturn:
        pytest.fail("The cutter ran on an unchanged transcript")

    monkeypatch.setattr(hook, "conversation_units", unexpected_cut)
    ended = hook.handle(_payload(transcript, "SessionEnd"), env)

    assert ended is not None
    assert ended["ok"] is True
    assert ended["event"] == "SessionEnd"
    assert ended["graph_build"] == "started pid 123"
    directory = _session_dir(env)
    saved = json.loads((directory / "status.json").read_text(encoding="utf-8"))
    assert saved == ended
    script = directory / "run" / "run.sh"
    assert popen_calls == [(["bash", str(script)], {**env, hook.CHILD_ENV: "1"}, True)]


def test_run_script_exits_when_session_is_locked(
    transcript: Path,
    state_env: dict[str, str],
    popen_calls: list[PopenCall],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Guard against a second build starting while the session lock exists."""
    env = {**state_env, "INTENT_ALIGNER_BACKEND": "hive"}
    directory = _session_dir(env)
    with monkeypatch.context() as patch:
        patch.setattr(sys, "executable", str(directory / "missing-python"))
        status = hook.handle(_payload(transcript, "SessionEnd"), env)
    assert status is not None
    assert status["graph_build"] == "started pid 123"
    assert len(popen_calls) == 1
    run_dir = directory / "run"
    lock = run_dir / "lock"
    lock.mkdir()
    monkeypatch.undo()

    result = subprocess.run(
        ["bash", "run/run.sh"],
        cwd=directory,
        timeout=30,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "already running" in result.stdout
    assert lock.is_dir()
    assert not (run_dir / "digests.jsonl").exists()


@pytest.mark.parametrize("failed_cut", [False, True])
def test_cut_cleans_up_process_specific_partials(
    transcript: Path, state_env: dict[str, str], failed_cut: bool
) -> None:
    """Guard process-specific temporary names and cleanup after either cut outcome."""
    if failed_cut:
        _append_record(transcript, 4, "x1", {"type": "brand-new-type"})

    status = hook.handle(_payload(transcript), state_env)

    assert status is not None
    assert status["ok"] is (not failed_cut)
    if failed_cut:
        assert "brand-new-type" in status["error"]
    directory = _session_dir(state_env)
    assert not list(directory.rglob("*.partial"))
    assert str(os.getpid()) in hook._partial(directory / "units.jsonl").name


def test_plugin_commands_exit_zero_without_uv(tmp_path: Path) -> None:
    """Guard fail-open plugin commands when uv is absent from PATH."""
    bash = shutil.which("bash")
    assert bash is not None
    config_path = Path(hook.__file__).resolve().parent.parent / "hooks" / "hooks.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    commands: list[str] = [
        entry["command"]
        for groups in config["hooks"].values()
        for group in groups
        for entry in group["hooks"]
        if entry["type"] == "command"
    ]
    assert commands

    for command in commands:
        result = subprocess.run(
            [bash, "-c", command],
            env={"PATH": "/nonexistent", "CLAUDE_PLUGIN_ROOT": str(tmp_path)},
            input="{}",
            timeout=30,
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, (command, result.stderr)


@pytest.mark.parametrize("session_id", [None, 7])
def test_non_string_session_id_is_rejected_without_writes(
    transcript: Path, state_env: dict[str, str], session_id: int | None
) -> None:
    """Reject non-string session IDs before creating the state directory."""
    payload = {**_payload(transcript), "session_id": session_id}

    with pytest.raises(ValueError, match="not a safe directory name"):
        hook.handle(payload, state_env)

    assert not Path(state_env["INTENT_ALIGNER_STATE"]).exists()


def test_cached_subagent_stop_persists_event(
    transcript: Path, state_env: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Persist the SubagentStop event when reusing an unchanged Stop cut."""
    stopped = hook.handle(_payload(transcript), state_env)
    assert stopped is not None
    assert stopped["ok"] is True
    assert stopped["event"] == "Stop"

    def unexpected_cut(_: Path) -> NoReturn:
        pytest.fail("The cutter ran on an unchanged transcript")

    monkeypatch.setattr(hook, "conversation_units", unexpected_cut)
    status = hook.handle(_payload(transcript, "SubagentStop"), state_env)

    assert status is not None
    assert status["event"] == "SubagentStop"
    saved = _session_dir(state_env) / "status.json"
    assert json.loads(saved.read_text(encoding="utf-8")) == status


def test_cached_stop_drops_previous_graph_build(
    transcript: Path,
    state_env: dict[str, str],
    popen_calls: list[PopenCall],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Omit the previous build from both returned and persisted Stop status."""
    env = {**state_env, "INTENT_ALIGNER_BACKEND": "hive"}
    ended = hook.handle(_payload(transcript, "SessionEnd"), env)
    assert ended is not None
    assert ended["graph_build"] == "started pid 123"
    saved = _session_dir(env) / "status.json"
    assert json.loads(saved.read_text(encoding="utf-8")) == ended

    def unexpected_cut(_: Path) -> NoReturn:
        pytest.fail("The cutter ran on an unchanged transcript")

    monkeypatch.setattr(hook, "conversation_units", unexpected_cut)
    stopped = hook.handle(_payload(transcript), env)

    assert stopped is not None
    assert stopped["event"] == "Stop"
    assert "graph_build" not in stopped
    assert json.loads(saved.read_text(encoding="utf-8")) == stopped
    assert len(popen_calls) == 1


def test_second_session_end_replaces_run_script(
    transcript: Path, state_env: dict[str, str], popen_calls: list[PopenCall]
) -> None:
    """Swap in a new run script after a transcript append and leave no partials."""
    env = {**state_env, "INTENT_ALIGNER_BACKEND": "hive"}
    payload = _payload(transcript, "SessionEnd")
    first = hook.handle(payload, env)
    assert first is not None
    assert first["graph_build"] == "started pid 123"
    run_dir = _session_dir(env) / "run"
    script = run_dir / "run.sh"
    first_inode = script.stat().st_ino

    _append_record(transcript, 4, "u2", _human_message("Check the new name"))
    second = hook.handle(payload, env)

    assert second is not None
    assert second["graph_build"] == "started pid 123"
    assert len(popen_calls) == 2
    assert script.stat().st_ino != first_inode
    assert not list(run_dir.glob("*.partial"))


def test_run_script_quotes_interpreter_with_spaces(
    transcript: Path,
    state_env: dict[str, str],
    popen_calls: list[PopenCall],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Quote the interpreter in both commands and keep the script replayable."""
    backend, model = "hive", "deployment/test-model"
    env = {**state_env, "INTENT_ALIGNER_BACKEND": backend, "INTENT_ALIGNER_MODEL": model}
    monkeypatch.setattr(sys, "executable", str(tmp_path / "py dir" / "python"))

    status = hook.handle(_payload(transcript, "SessionEnd"), env)

    assert status is not None
    assert status["graph_build"] == "started pid 123"
    assert len(popen_calls) == 1
    directory = _session_dir(env)
    run_dir = directory / "run"
    commands = (run_dir / "run.sh").read_text(encoding="utf-8")
    assert '"$PY" -m intent_aligner.compress' in commands
    assert '"$PY" -m intent_aligner.extract' in commands
    parsed = replay.parse_run(run_dir)
    assert (parsed.backend, parsed.model, parsed.merged) == (
        backend,
        model,
        directory / f"claude-{SESSION}.jsonl",
    )
