"""Exercise the plugin with synthetic transcripts and offline stand-ins for uv and the model."""

from __future__ import annotations

import ast
import errno
import io
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import redirect_stdout, suppress
from pathlib import Path
from unittest.mock import patch

import pytest

from intent_aligner import hook, session
from tests.test_session import (
    SESSION,
    UNIT_COUNTS,
    VERSION,
    _append_record,
    _assert_private,
    _cli,
    _output,
    _wait_for,
    _write_transcript,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def transcript(tmp_path: Path) -> Path:
    return _write_transcript(tmp_path)


@pytest.fixture
def directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, session_python: Path
) -> Iterator[Path]:
    """Isolate plugin options and restore the caller's umask after in-process hooks."""
    for name in ("INTENT_ALIGNER_BACKEND", "INTENT_ALIGNER_MODEL", "INTENT_ALIGNER_STATE"):
        monkeypatch.delenv(f"CLAUDE_PLUGIN_OPTION_{name}", raising=False)
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv(hook.CHILD_ENV, raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "executable", str(session_python))
    root = tmp_path / "session files"
    monkeypatch.setenv("INTENT_ALIGNER_STATE", str(root))
    previous = os.umask(0o077)
    try:
        yield root / SESSION
    finally:
        os.umask(previous)


def _payload(path: Path, event: str = "Stop") -> dict[str, str]:
    return {"session_id": SESSION, "transcript_path": str(path), "hook_event_name": event}


def _invoke(raw: str) -> str:
    output = io.StringIO()
    with (
        io.TextIOWrapper(io.BytesIO(raw.encode()), encoding="cp1252") as stream,
        patch.object(sys, "stdin", stream),
        patch.object(sys, "argv", ["hook"]),
        redirect_stdout(output),
    ):
        assert hook.main() == 0
    return output.getvalue()


def _front(raw: str) -> str:
    """Let the test schedule workers explicitly after each Stop."""
    with patch.object(hook, "_start_worker"):
        return _invoke(raw)


def _message(raw: str) -> str:
    result = json.loads(_front(raw))
    assert set(result) == {"systemMessage"}
    message = result["systemMessage"]
    assert isinstance(message, str) and message
    return message


def _command(event: str) -> str:
    hooks = json.loads((ROOT / "hooks/hooks.json").read_text(encoding="utf-8"))["hooks"]
    assert set(hooks) == {"Stop", "SessionEnd"}
    [group] = hooks[event]
    [command] = group["hooks"]
    assert command["type"] == "command"
    if event == "Stop":
        assert command["timeout"] == 60
    return str(command["command"])


def _cut_finished(directory: Path) -> bool:
    cut = session.status(directory).cut
    return cut is not None and cut.state == "finished"


@pytest.fixture
def uv_env(tmp_path: Path, directory: Path, session_python: Path) -> dict[str, str]:
    """Run the actual hook arguments in the test venv, without installing anything."""
    uv = tmp_path / "uv"
    uv.write_text(
        "#!/bin/sh\n"
        "set -eu\n"
        'test -z "${PYTHONPATH+set}"\n'
        'test "$1 $2 $3 $4 $5 $6" = "run --quiet --frozen --no-dev --project $CLAUDE_PLUGIN_ROOT"\n'
        'while [ "$1" != python ]; do shift; done\n'
        "shift\n"
        'if [ -n "$DELAY" ]; then echo $$ > "$TMPDIR/uv.pid"; sleep "$DELAY"; fi\n'
        f'exec {shlex.quote(str(session_python))} "$@"\n',
        encoding="utf-8",
    )
    uv.chmod(0o700)
    return {
        "HOME": str(tmp_path),
        "TMPDIR": str(tmp_path),
        "PATH": os.pathsep.join((str(tmp_path), os.environ["PATH"])),
        "PYTHONPATH": os.pathsep + str(ROOT),
        "PYTHONDONTWRITEBYTECODE": "1",
        "CLAUDE_PLUGIN_ROOT": str(ROOT),
        "INTENT_ALIGNER_STATE": str(directory.parent),
        "DELAY": "",
    }


@pytest.mark.parametrize("event", ["Stop", "SessionEnd"])
def test_shell_hook_cuts_outside_the_open_repository(
    tmp_path: Path, directory: Path, transcript: Path, event: str, uv_env: dict[str, str]
) -> None:
    """Even an empty PYTHONPATH entry must not expose modules from the open repository."""
    repo = tmp_path / "open repository"
    (repo / "intent_aligner").mkdir(parents=True)
    marker = tmp_path / "imported"
    hostile = f"open({str(marker)!r}, 'w').close()\n"
    (repo / "json.py").write_text(hostile, encoding="utf-8")
    (repo / "intent_aligner/__init__.py").write_text(hostile, encoding="utf-8")
    if event == "SessionEnd":
        uv_env["DELAY"] = "3"
    # A full stdin pipe must not keep Claude Code's output descriptors open during uv startup.
    payload = {**_payload(transcript, event), "extra": "x" * (256 * 1024)}
    started = time.monotonic()
    result = subprocess.run(
        ["sh", "-c", "umask 022\n" + _command(event)],
        cwd=repo,
        env=uv_env,
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        timeout=10,
        check=True,
    )
    elapsed = time.monotonic() - started

    _wait_for(lambda: marker.exists() or _cut_finished(directory))
    assert not marker.exists()
    assert result.stdout == "", result.stderr
    if event == "SessionEnd":
        assert elapsed < 1.0, elapsed
        assert time.monotonic() - started >= 3
    report = json.loads(_cli(Path(sys.executable), "status", directory).stdout)
    assert report["cut"]["state"] == "finished" and report["build"] is None
    output = Path(report["cut"]["output"])
    merged = (output / f"claude-{SESSION}.jsonl").read_text(encoding="utf-8")
    assert [json.loads(line)["uuid"] for line in merged.splitlines()] == ["u1", "a1", "r1"]
    units = (output / "units.jsonl").read_text(encoding="utf-8")
    assert [json.loads(line)["kind"] for line in units.splitlines()] == list(UNIT_COUNTS)
    assert not (directory / "probe.tmp").exists()
    if sys.platform != "win32":
        _assert_private(directory.parent)


@pytest.mark.skipif(not shutil.which("setsid"), reason="Requires setsid")
def test_session_end_survives_killing_the_hook_group(
    tmp_path: Path, directory: Path, transcript: Path, uv_env: dict[str, str]
) -> None:
    """Keep the original group alive until uv has actually started, then kill the group."""
    uv_env["DELAY"] = "1"
    pid_file = tmp_path / "uv.pid"
    with subprocess.Popen(
        ["sh", "-c", _command("SessionEnd") + "\nwait"],
        cwd=tmp_path,
        env=uv_env,
        stdin=subprocess.PIPE,
        start_new_session=True,
    ) as shell:
        try:
            assert shell.stdin is not None
            with shell.stdin:
                shell.stdin.write(json.dumps(_payload(transcript, "SessionEnd")).encode())
            _wait_for(pid_file.exists)
            uv_pid = int(pid_file.read_text())
            group = os.getpgid(uv_pid)
        finally:
            with suppress(ProcessLookupError):
                os.killpg(shell.pid, signal.SIGKILL)
            shell.wait(timeout=5)
    assert group != shell.pid
    _wait_for(lambda: _cut_finished(directory))
    assert len((_output(directory) / "units.jsonl").read_bytes().splitlines()) == len(UNIT_COUNTS)


def test_stop_without_uv(tmp_path: Path) -> None:
    """The fallback must still work when PATH contains no executables."""
    shell = shutil.which("sh")
    assert shell is not None
    result = subprocess.run(
        [shell, "-c", _command("Stop")],
        cwd=tmp_path,
        env={"PATH": str(tmp_path), "CLAUDE_PLUGIN_ROOT": str(tmp_path)},
        input="{}",
        text=True,
        capture_output=True,
        timeout=5,
        check=True,
    )
    message = json.loads(result.stdout)["systemMessage"]
    assert "could not start" in message and "not recorded" in message
    assert "uv sync --frozen --no-dev" in message and "installed" in message


def test_worker_launch_keeps_only_the_three_fields(
    transcript: Path, directory: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Resolve both paths in the front end and send no other session data."""
    monkeypatch.setenv("INTENT_ALIGNER_STATE", directory.parent.name)
    raw = json.dumps({**_payload(Path(transcript.name)), "extra": "never forward"})
    with (
        patch.object(subprocess, "Popen") as start,
        patch.object(hook, "_failures", return_value=[]),
    ):
        assert _invoke(raw) == ""
    assert start.call_args.args == ([sys.executable, "-I", "-m", "intent_aligner.hook", "--work"],)
    options = start.call_args.kwargs
    assert options["cwd"] == directory
    assert options["start_new_session"] is True
    assert options["stdin"] == subprocess.PIPE
    assert options["stdout"].name == str(directory / "worker.log")
    assert options["stdout"].mode == "ab"
    assert options["stderr"] == subprocess.STDOUT
    pipe = start.return_value.stdin
    assert json.loads(pipe.write.call_args.args[0]) == _payload(transcript)
    start.return_value.wait.assert_not_called()


def test_payload_bytes_ignore_the_locale(directory: Path, tmp_path: Path) -> None:
    """The UTF-8 bytes must survive a CP1252 text stream."""
    transcript = tmp_path / "München-会话.jsonl"
    with patch.object(hook, "_start_worker") as start:
        assert _invoke(json.dumps(_payload(transcript), ensure_ascii=False)) == ""
    assert start.call_args.args[0] == directory
    assert start.call_args.args[1].transcript_path == transcript


@pytest.mark.skipif(sys.platform == "win32", reason="Requires POSIX file size limits")
def test_write_failure_prevents_launch(
    directory: Path, transcript: Path, session_python: Path
) -> None:
    """A real write failure must reach stdout before a detached worker can start."""
    program = """
from unittest.mock import patch
from intent_aligner import hook

with patch("subprocess.Popen") as start, patch.object(hook, "_failures", return_value=[]):
    assert hook.main() == 0
    start.assert_not_called()
"""
    result = subprocess.run(
        ["sh", "-c", 'ulimit -f 0 && exec "$@"', "sh", str(session_python), "-I", "-c", program],
        cwd=directory.parent.parent,
        input=json.dumps(_payload(transcript)),
        text=True,
        capture_output=True,
        timeout=10,
        check=True,
    )
    assert f"Errno {errno.EFBIG}" in json.loads(result.stdout)["systemMessage"]


@pytest.mark.parametrize("session_id", ["", "..", "../x", "a/b", None, 7])
def test_unsafe_session_id_is_rejected_without_writes(
    transcript: Path, directory: Path, session_id: object
) -> None:
    """Reject missing, non-string and unsafe session IDs before creating state."""
    raw = json.dumps({**_payload(transcript), "session_id": session_id})
    assert "not a safe directory name" in _message(raw)
    assert not directory.parent.exists()


@pytest.mark.parametrize("raw", ["garbage", "[]", "{}", "", '{"hook_event_name":"Stop"}'])
def test_invalid_payload_reports_immediately(raw: str, directory: Path) -> None:
    """An invalid payload has no worker to report its failure later."""
    assert "intent-aligner" in _message(raw)
    assert not directory.parent.exists()


@pytest.mark.parametrize("fields", [{}, {"transcript_path": None}, {"transcript_path": ""}])
def test_missing_transcript_path(directory: Path, fields: dict[str, str | None]) -> None:
    """Report a missing path before detaching."""
    payload = {"session_id": SESSION, "hook_event_name": "Stop", **fields}
    assert "transcript_path" in _message(json.dumps(payload))
    assert not directory.parent.exists()


def test_unwritable_state(directory: Path, transcript: Path) -> None:
    """An unusable state root must be visible before checking status."""
    directory.parent.touch()
    assert str(directory.parent) in _message(json.dumps(_payload(transcript)))


@pytest.mark.parametrize("event", ["Stop", "PreToolUse", "SubagentStop"])
def test_ignore_children_and_other_events(
    event: str, transcript: Path, directory: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A graph build must not capture its own Claude sessions."""
    if event == "Stop":
        monkeypatch.setenv(hook.CHILD_ENV, "1")
    assert _front(json.dumps(_payload(transcript, event))) == ""
    assert not directory.parent.exists()


def test_options_and_relative_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Nonempty plugin options win, empty options let environment settings through."""
    monkeypatch.chdir(tmp_path)
    env = {"INTENT_ALIGNER_STATE": "rel-state", "CLAUDE_PLUGIN_OPTION_INTENT_ALIGNER_STATE": ""}
    assert hook.state_root(env) == tmp_path / "rel-state"
    env["CLAUDE_PLUGIN_OPTION_INTENT_ALIGNER_STATE"] = "configured"
    assert hook.state_root(env) == tmp_path / "configured"
    assert hook.option("INTENT_ALIGNER_MODEL", env) == ""


def test_hook_imports_only_the_standard_library() -> None:
    tree = ast.parse(Path(hook.__file__).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for name in node.names:
                assert name.name.split(".")[0] in sys.stdlib_module_names
        elif isinstance(node, ast.ImportFrom):
            assert not node.level and node.module
            assert node.module.split(".")[0] in sys.stdlib_module_names


def test_core_and_tracking_do_not_reference_the_hook() -> None:
    for package in ("intent_aligner", "cli_tracking"):
        for path in (ROOT / package).rglob("*.py"):
            if path == Path(hook.__file__):
                continue
            source = path.read_text(encoding="utf-8")
            assert "intent_aligner.hook" not in source, path
            for node in ast.walk(ast.parse(source)):
                if isinstance(node, ast.ImportFrom):
                    assert node.module != "hook" or not node.level, path
                    if node.module == "intent_aligner" or node.level:
                        assert all(name.name != "hook" for name in node.names), path


def test_session_end_launches_without_status(transcript: Path, directory: Path) -> None:
    with patch.object(subprocess, "run") as run, patch.object(hook, "_start_worker") as start:
        assert _invoke(json.dumps(_payload(transcript, "SessionEnd"))) == ""
        run.assert_not_called()
        start.assert_called_once()
    assert directory.is_dir()


def test_stop_reports_new_cut_errors_then_starts_the_next_cut(
    directory: Path, transcript: Path
) -> None:
    """Observe the real command output across a retry, a change and a recovery."""
    raw = json.dumps(_payload(transcript))
    clean = transcript.read_bytes()
    _append_record(transcript, 4, "x", {"type": "future-type"})
    with patch.object(hook, "_start_worker", hook._work):
        assert _invoke(raw) == ""
        report = json.loads(_cli(Path(sys.executable), "status", directory).stdout)
        path = report["cut"]["file"]
        first = json.loads(_invoke(raw))["systemMessage"]
        assert VERSION in first and "future-type" in first and path in first
        transcript.write_bytes(clean)
        _append_record(transcript, 4, "x", {"type": "another-type"})
        assert _invoke(raw) == ""
        transcript.write_bytes(clean)
        assert "another-type" in json.loads(_invoke(raw))["systemMessage"]
    assert _front(raw) == ""
    assert json.loads((directory / "notices.json").read_bytes()) == {}


@pytest.mark.parametrize(
    ("event", "backend", "exit_code"),
    [
        ("Stop", "hive", 0),
        ("SessionEnd", "", 0),
        ("SessionEnd", "hive", 1),
        ("SessionEnd", "codex", 0),
    ],
)
def test_worker_uses_isolated_commands_and_prevents_recursion(
    directory: Path,
    transcript: Path,
    monkeypatch: pytest.MonkeyPatch,
    event: str,
    backend: str,
    exit_code: int,
) -> None:
    if backend:
        monkeypatch.setenv("INTENT_ALIGNER_BACKEND", "other")
        monkeypatch.setenv("CLAUDE_PLUGIN_OPTION_INTENT_ALIGNER_BACKEND", backend)
    monkeypatch.setenv("INTENT_ALIGNER_MODEL", "fallback")
    monkeypatch.setenv("CLAUDE_PLUGIN_OPTION_INTENT_ALIGNER_MODEL", "chosen model")
    directory.mkdir(parents=True)
    with patch.object(
        subprocess, "run", return_value=subprocess.CompletedProcess([], exit_code)
    ) as run:
        hook._work(directory, hook._Request(SESSION, transcript, event))
    core = [sys.executable, "-I", "-m", "intent_aligner"]
    expected = [[*core, "cut", str(transcript), "--session", SESSION, "--out", str(directory)]]
    if event == "SessionEnd" and backend and not exit_code:
        expected.append(
            [*core, "build", str(directory), "--backend", backend, "--model", "chosen model"]
        )
    assert [call.args[0] for call in run.call_args_list] == expected
    for call in run.call_args_list:
        assert call.kwargs["env"] == {**os.environ, hook.CHILD_ENV: "1"}
    assert hook.CHILD_ENV not in os.environ


@pytest.mark.parametrize("backend", ["other", "claude", "codex"])
def test_worker_reports_invalid_build_options_at_next_stop(
    directory: Path, transcript: Path, monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    """The real CLI rejects these options without leaving a build result."""
    monkeypatch.setenv("INTENT_ALIGNER_BACKEND", backend)
    directory.mkdir(parents=True)
    request = hook._Request(SESSION, transcript, "SessionEnd")
    hook._work(directory, request)
    report = json.loads(_cli(Path(sys.executable), "status", directory).stdout)
    assert report["cut"]["state"] == "finished" and report["build"] is None
    raw = json.dumps(_payload(transcript))
    message = _message(raw)
    assert backend in message and "See " in message
    if backend != "other":
        assert "--model" in message
    assert _front(raw) == ""
    monkeypatch.delenv("INTENT_ALIGNER_BACKEND")
    hook._work(directory, request)
    assert _front(raw) == ""
    assert json.loads((directory / "notices.json").read_bytes()) == {}


@pytest.mark.parametrize(
    ("failure", "reason"),
    [
        (FileNotFoundError("missing Python"), "missing Python"),
        (subprocess.TimeoutExpired("status", 5), "timed out"),
        (subprocess.CompletedProcess([], 1, b"", b"unavailable"), "unavailable"),
        (subprocess.CompletedProcess([], 0, b'{"schema_version":2}'), "schema_version"),
    ],
)
def test_reporting_error_does_not_prevent_capture(
    directory: Path,
    transcript: Path,
    failure: Exception | subprocess.CompletedProcess[bytes],
    reason: str,
) -> None:
    with (
        patch.object(subprocess, "run", side_effect=[failure]) as run,
        patch.object(hook, "_start_worker") as start,
    ):
        message = json.loads(_invoke(json.dumps(_payload(transcript))))["systemMessage"]
        assert reason in message and len(message.splitlines()) == 1
        assert run.call_args.args[0] == [
            sys.executable,
            "-I",
            "-m",
            "intent_aligner",
            "status",
            str(directory),
        ]
        assert 0 < run.call_args.kwargs["timeout"] < 60
        start.assert_called_once()
    assert not (directory / "notices.json").exists()


@pytest.mark.parametrize("damaged", [b"{", b'["cut"]', b'{"cut":42}'])
def test_notices_follow_each_command_across_retries(
    directory: Path, transcript: Path, damaged: bytes
) -> None:
    """Both failures share a message. Running defers each notice until the next result."""
    directory.mkdir(parents=True)
    notices = directory / "notices.json"
    notices.write_bytes(damaged)
    raw = json.dumps(_payload(transcript))
    cut = {"state": "failed", "error": "unknown record", "cli_version": VERSION, "file": "cut-file"}
    build = {"state": "interrupted", "error": "was interrupted", "file": "build-file"}

    def report() -> subprocess.CompletedProcess[bytes]:
        data = {"schema_version": 1, "cut": cut, "build": build, "future": True}
        return subprocess.CompletedProcess([], 0, json.dumps(data).encode())

    with patch.object(subprocess, "run") as run:
        run.return_value = report()
        assert _message(raw).splitlines() == [
            f"intent-aligner (Claude Code {VERSION}): unknown record See cut-file.",
            "intent-aligner: was interrupted See build-file.",
        ]
        first = notices.read_bytes()
        assert json.loads(first) == {"cut": "unknown record", "build": "was interrupted"}
        assert _front(raw) == ""
        cut.update(state="running", error="")
        build.update(state="running", error="")
        run.return_value = report()
        assert _front(raw) == "" and notices.read_bytes() == first

        cut.update(state="failed", error="unknown record")
        build.update(state="failed", error="another error")
        run.return_value = report()
        assert _message(raw) == "intent-aligner: another error See build-file."
        assert _front(raw) == ""
        cut.update(state="finished", error="")
        run.return_value = report()
        assert _front(raw) == ""
        assert json.loads(notices.read_bytes()) == {"build": "another error"}

        cut.update(state="failed", error="unknown record")
        build.update(state="finished", error="")
        run.return_value = report()
        assert "unknown record" in _message(raw)
        assert json.loads(notices.read_bytes()) == {"cut": "unknown record"}


def test_options_error_does_not_hide_a_killed_build(
    directory: Path, transcript: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The worker of a valid build can die before it replaces an earlier options error."""
    monkeypatch.setenv("INTENT_ALIGNER_BACKEND", "codex")
    directory.mkdir(parents=True)
    request = hook._Request(SESSION, transcript, "SessionEnd")
    hook._work(directory, request)
    raw = json.dumps(_payload(transcript))
    assert "INTENT_ALIGNER_MODEL" in _message(raw)

    monkeypatch.setenv("INTENT_ALIGNER_MODEL", "m")
    run = subprocess.run

    def die_in_build(args: list[str], **kwargs: object) -> object:
        if "build" in args:
            record = {
                "format": 2,
                "updated": "2026-01-01T00:00:00Z",
                "directory": None,
                "state": "running",
            }
            (directory / "build.json").write_text(json.dumps(record), encoding="utf-8")
            raise KeyboardInterrupt
        return run(args, **kwargs)  # type: ignore[call-overload]

    with patch.object(subprocess, "run", die_in_build), pytest.raises(KeyboardInterrupt):
        hook._work(directory, request)
    assert "was interrupted" in _message(raw)
    assert _front(raw) == ""
