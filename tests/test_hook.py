"""Exercise the Claude Code hook with synthetic transcripts and no child processes."""

from __future__ import annotations

import io
import json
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
