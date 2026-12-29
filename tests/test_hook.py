"""Exercise the plugin with synthetic transcripts and offline stand-ins for uv and the model."""

from __future__ import annotations

import errno
import hashlib
import io
import json
import os
import shlex
import shutil
import signal
import stat
import subprocess
import sys
import sysconfig
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, redirect_stdout, suppress
from pathlib import Path
from unittest.mock import patch

import pytest

from intent_aligner import hook, merge, replay
from intent_aligner.jsonl import DamagedLine, Record, read_jsonl

ROOT = Path(__file__).resolve().parents[1]
SESSION = "demo-session"
VERSION = "2.1.300"
UNIT_COUNTS = {"user_message": 1, "ai_text": 1, "tool_call": 1, "observation": 1}


@pytest.fixture(scope="session")
def hook_python(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Make the checkout and existing dependencies importable even in isolated mode."""
    root = tmp_path_factory.mktemp("hook-venv")
    subprocess.run(
        [sys.executable, "-m", "venv", "--without-pip", str(root)],
        cwd=root,
        check=True,
        timeout=30,
    )
    site = Path(sysconfig.get_path("purelib", scheme="venv", vars={"base": str(root)}))
    # -I also ignores PYTHONDONTWRITEBYTECODE. Keep generated files out of the checkout.
    (site / "hook.pth").write_text(
        f"import sys; sys.dont_write_bytecode = True\n{ROOT}\n{sysconfig.get_path('purelib')}\n",
        encoding="utf-8",
    )
    return root / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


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
def directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Isolate plugin options and restore the caller's umask after in-process hooks."""
    for name in ("INTENT_ALIGNER_BACKEND", "INTENT_ALIGNER_MODEL", "INTENT_ALIGNER_STATE"):
        monkeypatch.delenv(f"CLAUDE_PLUGIN_OPTION_{name}", raising=False)
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv(hook.CHILD_ENV, raising=False)
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "session files"
    monkeypatch.setenv("INTENT_ALIGNER_STATE", str(root))
    previous = os.umask(0o077)
    try:
        yield root / SESSION
    finally:
        os.umask(previous)


def _payload(path: Path, event: str = "Stop") -> dict[str, str]:
    return {"session_id": SESSION, "transcript_path": str(path), "hook_event_name": event}


def _work(directory: Path, transcript: Path, event: str = "Stop") -> None:
    directory.mkdir(parents=True, exist_ok=True)
    hook._work(
        directory,
        hook._Request(session_id=SESSION, transcript_path=transcript, hook_event_name=event),
    )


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


def _wait_for(complete: Callable[[], bool], timeout: float = 10) -> None:
    deadline = time.monotonic() + timeout
    while not complete():
        if time.monotonic() >= deadline:
            pytest.fail(f"Timed out after {timeout} seconds")
        time.sleep(0.02)


@pytest.fixture
def uv_env(tmp_path: Path, directory: Path, hook_python: Path) -> dict[str, str]:
    """Run the actual hook arguments in the test venv, without installing anything."""
    uv = tmp_path / "uv"
    uv.write_text(
        "#!/bin/sh\n"
        "set -eu\n"
        'test "$1 $2 $3 $4 $5 $6" = "run --quiet --frozen --no-dev --project $CLAUDE_PLUGIN_ROOT"\n'
        'while [ "$1" != python ]; do shift; done\n'
        "shift\n"
        'if [ -n "$DELAY" ]; then echo $$ > "$TMPDIR/uv.pid"; sleep "$DELAY"; fi\n'
        f'exec {shlex.quote(str(hook_python))} "$@"\n',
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


def _cut_finished(status: Path) -> bool:
    if not status.exists():
        return False
    data = json.loads(status.read_bytes())
    return bool(data["ok"] or "did not finish" not in data["error"])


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
    status = directory / "status.json"

    _wait_for(lambda: marker.exists() or _cut_finished(status))
    assert not marker.exists()
    assert result.stdout == "", result.stderr
    if event == "SessionEnd":
        assert elapsed < 1.0, elapsed
        assert time.monotonic() - started >= 3
    saved = json.loads(status.read_bytes())
    assert saved["ok"] is True, saved
    assert saved["event"] == event
    assert saved["units"] == UNIT_COUNTS
    merged = (directory / f"claude-{SESSION}.jsonl").read_text(encoding="utf-8")
    assert [json.loads(line)["uuid"] for line in merged.splitlines()] == ["u1", "a1", "r1"]
    units = (directory / "units.jsonl").read_text(encoding="utf-8")
    assert [json.loads(line)["kind"] for line in units.splitlines()] == list(UNIT_COUNTS)
    assert not (directory / "probe.tmp").exists()
    assert not (directory / "build.json").exists()
    if sys.platform != "win32":
        _assert_private(directory.parent)


def _assert_private(root: Path) -> None:
    for path in (root, *root.rglob("*")):
        assert stat.S_IMODE(path.stat().st_mode) == (0o700 if path.is_dir() else 0o600), path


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
    status = directory / "status.json"
    _wait_for(lambda: _cut_finished(status))
    assert json.loads(status.read_bytes())["units"] == UNIT_COUNTS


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
    with patch.object(subprocess, "Popen") as start:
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


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX mode bits")
def test_chmod_without_symlink_keyword(directory: Path, transcript: Path) -> None:
    """Existing session directories must stay usable on platforms with basic chmod."""
    directory.mkdir(parents=True)
    directory.chmod(0o755)
    chmod = Path.chmod

    def basic_chmod(path: Path, mode: int) -> None:
        chmod(path, mode)

    with patch.object(Path, "chmod", basic_chmod), patch.object(hook, "_start_worker") as start:
        assert _invoke(json.dumps(_payload(transcript))) == ""
    start.assert_called_once()
    assert stat.S_IMODE(directory.stat().st_mode) == 0o700


@pytest.mark.skipif(sys.platform == "win32", reason="Requires POSIX file size limits")
def test_write_failure_prevents_launch(
    directory: Path, transcript: Path, hook_python: Path
) -> None:
    """A real write failure must reach stdout before a detached worker can start."""
    program = """
from unittest.mock import patch
from intent_aligner import hook

with patch("subprocess.Popen") as start:
    assert hook.main() == 0
    start.assert_not_called()
"""
    result = subprocess.run(
        ["sh", "-c", 'ulimit -f 0 && exec "$@"', "sh", str(hook_python), "-I", "-c", program],
        cwd=directory.parent.parent,
        input=json.dumps(_payload(transcript)),
        text=True,
        capture_output=True,
        timeout=10,
        check=True,
    )
    assert f"Errno {errno.EFBIG}" in json.loads(result.stdout)["systemMessage"]


def test_stop_quarantines_invalid_files_and_still_cuts(directory: Path, transcript: Path) -> None:
    """Keep invalid JSON and schema violations for inspection, with one notice each."""
    directory.mkdir(parents=True)
    invalid = {"status.json": b'{"ok":', "build.json": b'{"state":"unknown"}'}
    for name, contents in invalid.items():
        (directory / name).write_bytes(contents)
    raw = json.dumps(_payload(transcript))
    with patch.object(hook, "_start_worker", hook._work):
        message = json.loads(_invoke(raw))["systemMessage"]
        for name, contents in invalid.items():
            saved = directory / f"{name}.invalid"
            assert str(saved) in message and saved.read_bytes() == contents
        assert json.loads((directory / "status.json").read_bytes())["ok"]
        assert _invoke(raw) == ""


def test_reporting_error_does_not_prevent_capture(directory: Path, transcript: Path) -> None:
    """A problem reading build status must not stop a new cut."""
    (directory / "build.json").mkdir(parents=True)
    with patch.object(hook, "_start_worker", hook._work):
        message = json.loads(_invoke(json.dumps(_payload(transcript))))["systemMessage"]
    assert "build.json" in message
    assert json.loads((directory / "status.json").read_bytes())["ok"]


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
    """An unusable state root must be visible even when status.json cannot be created."""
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


def test_cached_cut_reuses_status_and_cleans_partials(directory: Path, transcript: Path) -> None:
    """An unchanged SessionEnd keeps the original status even after an interrupted write."""
    _work(directory, transcript)
    path = directory / "status.json"
    first = path.read_bytes()
    (directory / "old.partial").touch()
    with patch("intent_aligner.merge.merge") as merge:
        _work(directory, transcript, "SessionEnd")
        merge.assert_not_called()
    assert path.read_bytes() == first
    assert not list(directory.glob("*.partial"))
    _append_record(transcript, 4, "u2", _human_message("Check the new name"))
    _work(directory, transcript)
    assert json.loads(path.read_bytes())["units"] == {**UNIT_COUNTS, "user_message": 2}


@pytest.mark.parametrize("old", [None, "other"])
def test_cut_requires_the_same_cutter(directory: Path, transcript: Path, old: str | None) -> None:
    """A valid transcript fingerprint alone cannot establish a cache hit."""
    _work(directory, transcript)
    path = directory / "status.json"
    saved = json.loads(path.read_bytes())
    cutter = saved.pop("cutter")
    if old:
        saved["cutter"] = old
    path.write_text(json.dumps(saved), encoding="utf-8")
    with patch.object(merge, "merge", wraps=merge.merge) as recut:
        _work(directory, transcript)
        recut.assert_called_once()
        assert json.loads(path.read_bytes())["cutter"] == cutter
        _work(directory, transcript)
        recut.assert_called_once()


def test_damaged_and_salvaged_counts(directory: Path, transcript: Path) -> None:
    """Keep the lost line count separate from the number of recovered records."""
    transcript.write_bytes(b'{"type":"assistant","message":\n' + b"\x00" + transcript.read_bytes())
    with transcript.open("ab") as stream:
        stream.write(b"\x00")
    _append_record(transcript, 4, "u2", _human_message("Still here"))
    _work(directory, transcript)
    saved = json.loads((directory / "status.json").read_bytes())
    assert saved["ok"], saved
    assert (saved["damaged"], saved["salvaged"]) == (1, 2)


def test_append_between_merge_passes_waits_for_the_next_cut(
    directory: Path, transcript: Path
) -> None:
    """The fingerprint and both passes must describe the same prefix."""
    size = transcript.stat().st_size

    def growing(path: Path, *, byte_limit: int | None = None) -> Iterator[Record | DamagedLine]:
        yield from read_jsonl(path, byte_limit=byte_limit)
        if path.stat().st_size == size:
            _append_record(path, 4, "u2", _human_message("Resumed"))

    with patch.object(hook, "read_jsonl", growing):
        _work(directory, transcript)
    path = directory / "status.json"
    first = json.loads(path.read_bytes())
    assert first["fingerprint"][0] == size and first["units"] == UNIT_COUNTS
    _work(directory, transcript)
    assert json.loads(path.read_bytes())["units"]["user_message"] == 2


def test_cut_waits_for_an_append_in_progress(directory: Path, transcript: Path) -> None:
    """Include the rest of the final record even if it arrives without a newline."""
    complete = transcript.read_bytes().rstrip(b"\n")
    transcript.write_bytes(complete[:-8])

    def finish_append() -> None:
        with transcript.open("ab") as stream:
            stream.write(complete[-8:])

    writer = threading.Timer(0.2, finish_append)
    writer.start()
    try:
        _work(directory, transcript)
    finally:
        writer.join()
    saved = json.loads((directory / "status.json").read_bytes())
    assert saved["fingerprint"] == [len(complete), transcript.stat().st_mtime_ns]
    assert saved["units"] == UNIT_COUNTS and saved["damaged"] == 0


def test_complete_long_last_line_needs_no_delay(directory: Path, transcript: Path) -> None:
    """A valid final record can span several read buffers."""
    _append_record(transcript, 4, "u2", _human_message("x" * 150_000))
    transcript.write_bytes(transcript.read_bytes().rstrip(b"\n"))
    with patch.object(time, "sleep", side_effect=AssertionError("complete JSON")):
        _work(directory, transcript)
    assert json.loads((directory / "status.json").read_bytes())["units"]["user_message"] == 2


def test_torn_tail_still_goes_through_salvage(directory: Path, transcript: Path) -> None:
    """After the grace period keep both the damaged prefix and the recoverable suffix."""
    lines = transcript.read_bytes().splitlines(keepends=True)
    transcript.write_bytes(b"".join(lines[:-1]) + b'{"type":"user","lost":' + lines[-1].rstrip())
    started = time.monotonic()
    _work(directory, transcript)
    elapsed = time.monotonic() - started
    saved = json.loads((directory / "status.json").read_bytes())
    assert 1.9 <= elapsed < 4
    assert saved["ok"] and (saved["damaged"], saved["salvaged"]) == (1, 1)


def test_unknown_record_is_reported_once_until_change_or_success(
    transcript: Path, directory: Path
) -> None:
    """Keep acknowledgement across retries and clear it after a successful cut."""
    raw = json.dumps(_payload(transcript))
    path = directory / "status.json"
    clean = transcript.read_bytes()
    for kind in ("brand-new-type", "another-type"):
        transcript.write_bytes(clean)
        _append_record(transcript, 4, "x1", {"type": kind})
        _work(directory, transcript)
        saved = json.loads(path.read_bytes())
        assert not saved["ok"] and kind in saved["error"], saved
        assert saved["cli_version"] == VERSION
        assert not list(directory.glob("*.partial"))
        message = _message(raw)
        assert kind in message and VERSION in message and str(path) in message
        _work(directory, transcript)
        assert json.loads(path.read_bytes())["reported"] == saved["error"]
        assert _front(raw) == ""
    transcript.write_bytes(clean)
    _work(directory, transcript)
    saved = json.loads(path.read_bytes())
    assert saved["ok"] and not saved.get("reported")
    assert _front(raw) == ""
    _append_record(transcript, 4, "x1", {"type": "another-type"})
    _work(directory, transcript)
    assert "another-type" in _message(raw)


@contextmanager
def _worker_process(
    python: Path, directory: Path, payload: dict[str, str]
) -> Iterator[subprocess.Popen[bytes]]:
    """Own a separate process group so a failed assertion also cleans up orphan builds."""
    with subprocess.Popen(
        [str(python), "-I", "-m", "intent_aligner.hook", "--work"],
        cwd=directory,
        start_new_session=True,
        stdin=subprocess.PIPE,
    ) as worker:
        try:
            assert worker.stdin is not None
            with worker.stdin:
                worker.stdin.write(json.dumps(payload).encode())
            yield worker
        finally:
            with suppress(ProcessLookupError):
                os.killpg(worker.pid, signal.SIGKILL)
            worker.wait(timeout=5)


@pytest.mark.skipif(sys.platform == "win32", reason="Requires a POSIX FIFO")
def test_cut_interrupted_while_holding_lock(
    directory: Path, transcript: Path, hook_python: Path
) -> None:
    """Block the reader on a FIFO so the OS must release the killed worker's lock."""
    directory.mkdir(parents=True)
    blocked = transcript.with_name("blocked.jsonl")
    os.mkfifo(blocked)
    path = directory / "status.json"
    raw = json.dumps(_payload(transcript))
    with _worker_process(hook_python, directory, _payload(blocked)) as worker:
        _wait_for(path.exists)
        assert _front(raw) == ""
        assert worker.poll() is None
    saved = json.loads(path.read_bytes())
    assert saved["ok"] is False
    assert saved["error"] == f"The run that started at {saved['updated']} did not finish."
    assert saved["error"] in _message(raw)
    assert _front(raw) == ""
    _work(directory, transcript)
    assert json.loads(path.read_bytes())["ok"]
    assert not list(directory.glob("*.partial"))


@pytest.fixture
def graph(tmp_path: Path, directory: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Let bash run the generated script, replacing both model commands with a recorder."""
    interpreter = tmp_path / "py dir's" / "python"
    interpreter.parent.mkdir()
    interpreter.write_text(
        "#!/bin/sh\n"
        "set -eu\n"
        'test "$INTENT_ALIGNER_HOOK_CHILD" = 1\n'
        'test -f "$4"\n'
        'printf "%s\\n" "$@"\n'
        'exit "$BUILD_EXIT"\n',
        encoding="utf-8",
    )
    interpreter.chmod(0o700)
    monkeypatch.setattr(sys, "executable", str(interpreter))
    monkeypatch.setenv("INTENT_ALIGNER_BACKEND", "hive")
    monkeypatch.setenv("BUILD_EXIT", "0")
    return directory


def _run(directory: Path, transcript: Path) -> Path:
    _work(directory, transcript, "SessionEnd")
    saved = json.loads((directory / "build.json").read_bytes())
    assert saved["state"] == "finished" and saved["exit_code"] == 0, saved
    assert saved["error"] is None and saved["reported"] is None
    run = Path(saved["directory"])
    assert run.parent == directory / "runs"
    return run


@pytest.mark.parametrize("filename", ["status.json", "build.json"])
def test_worker_ignores_invalid_previous_status(
    graph: Path, transcript: Path, filename: str
) -> None:
    """SessionEnd can precede the next Stop and must still cut and build."""
    graph.mkdir(parents=True)
    (graph / filename).write_bytes(b"not JSON")
    assert _run(graph, transcript).is_dir()
    assert json.loads((graph / "status.json").read_bytes())["ok"]


def test_replay_reads_quoted_commands(
    graph: Path, transcript: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cached cut must produce a standalone script even for paths and models with spaces."""
    _work(graph, transcript)
    assert not (graph / "build.json").exists()
    status = (graph / "status.json").read_bytes()
    model = "team's model/$(touch unwanted)"
    monkeypatch.setenv("CLAUDE_PLUGIN_OPTION_INTENT_ALIGNER_MODEL", model)
    run = _run(graph, transcript)
    assert (graph / "status.json").read_bytes() == status
    parsed = replay.parse_run(run)
    assert (parsed.backend, parsed.model) == ("hive", model)
    assert parsed.merged == run / f"claude-{SESSION}.jsonl"
    assert parsed.digests == run / "digests.jsonl"
    assert parsed.segments == run / "segments.jsonl"
    assert parsed.extract == run / "extract"
    assert parsed.merged.read_bytes() == (graph / parsed.merged.name).read_bytes()
    log = (run / "run.log").read_text(encoding="utf-8")
    assert log.count(model + "\n") == 2
    assert log.count("-I\n-m\nintent_aligner.") == 2
    assert log.count(f"\n{parsed.merged.name}\n") == 2
    assert not (run / "unwanted").exists()
    manual = subprocess.run(
        ["bash", str(run / "run.sh")],
        cwd=graph.parent,
        check=True,
        text=True,
        capture_output=True,
        timeout=5,
    )
    assert manual.stdout == log
    if sys.platform != "win32":
        _assert_private(graph.parent)


def test_build_keeps_model_logs_in_the_run(tmp_path: Path, hook_python: Path) -> None:
    """Import the client in a build child without invoking a backend."""
    result = subprocess.run(
        [str(hook_python), "-I", "-c", "from intent_aligner.llm import LLM_HOME; print(LLM_HOME)"],
        cwd=tmp_path,
        env={**os.environ, hook.CHILD_ENV: "1"},
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert Path(result.stdout.strip()) == tmp_path / "llm-home"


def test_run_identity_includes_backend_exact_model_and_merged_bytes(
    graph: Path, transcript: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only an identical input may resume an existing run, even after sanitizing its name."""
    initial = _run(graph, transcript)
    snapshot = initial / f"claude-{SESSION}.jsonl"
    original = snapshot.read_bytes()
    suffix = hashlib.sha256(b"hive\0deployment/local-model\0" + original).hexdigest()[:12]
    assert initial.name == f"hive-deployment_local-model-{suffix}"
    assert replay.parse_run(initial).model == "deployment/local-model"
    assert _run(graph, transcript) == initial

    monkeypatch.setenv("INTENT_ALIGNER_MODEL", "deployment:local-model")
    collision = _run(graph, transcript)
    assert collision.name[:-12] == initial.name[:-12] and collision != initial
    monkeypatch.setenv("INTENT_ALIGNER_MODEL", "different")
    different = _run(graph, transcript)
    assert different != collision
    monkeypatch.setenv("INTENT_ALIGNER_BACKEND", "codex")
    other_backend = _run(graph, transcript)
    assert other_backend != different

    _append_record(transcript, 4, "u2", _human_message("Another turn"))
    longer = _run(graph, transcript)
    assert longer != other_backend
    assert (longer / snapshot.name).read_bytes() != original
    assert snapshot.read_bytes() == original
    assert _run(graph, transcript) == longer


def test_rule_changes_isolate_resumable_build_files(
    graph: Path, transcript: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The worker reads installed files even when the merged snapshot stays identical."""
    package = tmp_path / "package"
    (package / "rules").mkdir(parents=True)
    code = package / "hook.py"
    schema = package / "rules" / "schema.yaml"
    code.write_bytes(b"first")
    schema.write_bytes(b"first")
    monkeypatch.setattr(hook, "__file__", str(code))
    initial = _run(graph, transcript)
    saved = initial / "digests.jsonl"
    saved.write_bytes(b"previous output")
    (package / "page.html").touch()
    assert _run(graph, transcript) == initial
    status = graph / "status.json"
    cutters = {json.loads(status.read_bytes())["cutter"]}
    runs = {initial}
    for changed in (code, schema):
        changed.write_bytes(b"second")
        current = _run(graph, transcript)
        cutter = json.loads(status.read_bytes())["cutter"]
        assert cutter not in cutters and current not in runs
        assert (current / f"claude-{SESSION}.jsonl").read_bytes() == (
            initial / f"claude-{SESSION}.jsonl"
        ).read_bytes()
        assert not (current / saved.name).exists()
        assert _run(graph, transcript) == current
        cutters.add(cutter)
        runs.add(current)
    assert saved.read_bytes() == b"previous output"


def test_legacy_run_without_a_cutter_cannot_resume(graph: Path, transcript: Path) -> None:
    """An unversioned run can contain valid-looking results from older rules."""
    initial = _run(graph, transcript)
    marker = initial / "cutter.sha256"
    marker.rename(initial / "unrelated")
    current = _run(graph, transcript)
    assert current != initial and not marker.exists()
    assert _run(graph, transcript) == current


@pytest.mark.parametrize("command", ["compress", "extract"])
def test_manual_build_checks_the_installed_cutter_before_loading_results(
    graph: Path, transcript: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    """A saved run.sh sets the child flag even when invoked outside the worker."""
    from intent_aligner import compress, extract

    run = _run(graph, transcript)
    monkeypatch.chdir(run)
    monkeypatch.setenv(hook.CHILD_ENV, "1")
    hook.check_build_cutter()
    monkeypatch.setattr(hook, "_cutter_digest", lambda: "different")
    args = [command, f"claude-{SESSION}.jsonl", "--out", "output"]
    if command == "extract":
        args.extend(["--digests", "digests.jsonl", "--segments", "segments.jsonl"])
    module = compress if command == "compress" else extract
    monkeypatch.setattr(sys, "argv", args)
    with (
        patch.object(module, "conversation_units") as read,
        pytest.raises(ValueError, match="cutter"),
    ):
        module.main()
    read.assert_not_called()


@pytest.mark.parametrize("backend", ["claude", "codex", "other"])
def test_invalid_build_options(
    graph: Path, transcript: Path, backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The hive default must never reach another backend."""
    monkeypatch.setenv("INTENT_ALIGNER_BACKEND", backend)
    _work(graph, transcript, "SessionEnd")
    path = graph / "build.json"
    saved = json.loads(path.read_bytes())
    assert saved["state"] == "failed"
    assert saved["exit_code"] is None and saved["directory"] is None
    assert not (graph / "runs").exists()
    assert backend in saved["error"]
    if backend != "other":
        assert "INTENT_ALIGNER_MODEL" in saved["error"]
    assert saved["error"] in _message(json.dumps(_payload(transcript)))


def test_failed_build_is_reported_once_and_success_clears_it(
    graph: Path, transcript: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Record the failing command's exit code and stop before extraction."""
    raw = json.dumps(_payload(transcript))
    monkeypatch.setenv("BUILD_EXIT", "17")
    _work(graph, transcript, "SessionEnd")
    path = graph / "build.json"
    saved = json.loads(path.read_bytes())
    assert saved["state"] == "failed" and saved["exit_code"] == 17
    log = Path(saved["directory"]) / "run.log"
    assert "intent_aligner.extract" not in log.read_text(encoding="utf-8")
    message = _message(raw)
    assert str(path) in message and "17" in message and str(log) in message
    _work(graph, transcript, "SessionEnd")
    assert json.loads(path.read_bytes())["reported"] == saved["error"]
    assert _front(raw) == ""
    monkeypatch.setenv("BUILD_EXIT", "0")
    assert _run(graph, transcript) == log.parent
    assert _front(raw) == ""


def test_killed_build_and_cut_share_one_message(graph: Path, transcript: Path) -> None:
    """Report both outstanding failures in a single JSON object."""
    raw = json.dumps(_payload(transcript))
    with (
        patch.object(subprocess, "run", side_effect=KeyboardInterrupt),
        pytest.raises(KeyboardInterrupt),
    ):
        _work(graph, transcript, "SessionEnd")
    path = graph / "build.json"
    saved = json.loads(path.read_bytes())
    assert saved["state"] == "running" and saved["exit_code"] is None
    assert saved["error"].startswith(
        f"The worker of the build that started at {saved['updated']} was interrupted."
    )
    _append_record(transcript, 4, "x1", {"type": "another-type"})
    _work(graph, transcript, "SessionEnd")
    assert json.loads(path.read_bytes()) == saved
    message = _message(raw)
    assert saved["error"] in message and "another-type" in message
    assert _front(raw) == ""


@pytest.mark.skipif(sys.platform == "win32", reason="Requires POSIX descriptor inheritance")
def test_build_keeps_lock_after_worker_is_killed(
    tmp_path: Path,
    directory: Path,
    transcript: Path,
    hook_python: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The surviving bash must exclude both the reporter and the next build."""
    directory.mkdir(parents=True)
    bash = shutil.which("bash")
    assert bash is not None
    stub = tmp_path / "bash"
    stub.write_text(
        f"#!{bash}\n"
        "set -eu\n"
        'cd "$TMPDIR"\n'
        'if [[ "$INTENT_ALIGNER_MODEL" == first ]]; then\n'
        "  touch started\n"
        "  while [[ ! -e release ]]; do sleep 0.02; done\n"
        "  touch finished\n"
        "else\n"
        "  test -f finished || exit 23\n"
        "  touch second\n"
        "fi\n",
        encoding="utf-8",
    )
    stub.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=os.pathsep)
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setenv("INTENT_ALIGNER_BACKEND", "hive")
    monkeypatch.setenv("INTENT_ALIGNER_MODEL", "first")
    payload = _payload(transcript, "SessionEnd")
    with _worker_process(hook_python, directory, payload) as first:
        _wait_for((tmp_path / "started").exists)
        first.kill()
        first.wait(timeout=5)
        notice = _front(json.dumps(_payload(transcript)))
        monkeypatch.setenv("INTENT_ALIGNER_MODEL", "second")
        with _worker_process(hook_python, directory, payload) as second:
            _wait_for(lambda: any((directory / "runs").glob("hive-second-*/claude-*.jsonl")))
            with pytest.raises(subprocess.TimeoutExpired):
                second.wait(timeout=0.3)
            assert notice == ""
            (tmp_path / "release").touch()
            assert second.wait(timeout=10) == 0
    assert (tmp_path / "second").exists()
    assert json.loads((directory / "build.json").read_bytes())["state"] == "finished"


def test_two_session_ends_cut_during_build_and_build_in_order(
    graph: Path, transcript: Path
) -> None:
    """The second worker can snapshot immediately but must wait to run bash."""
    entered = threading.Event()
    release = threading.Event()
    calls: list[Path] = []
    merged = f"claude-{SESSION}.jsonl"

    def run_script(
        args: list[str], *, cwd: Path, env: Mapping[str, str], **_: object
    ) -> subprocess.CompletedProcess[bytes]:
        assert args == ["bash", "run.sh"] and env[hook.CHILD_ENV] == "1"
        calls.append(cwd)
        if len(calls) == 1:
            entered.set()
            assert release.wait(timeout=10)
        else:
            assert release.is_set()
        return subprocess.CompletedProcess(args, 0)

    raw = json.dumps(_payload(transcript))
    with patch.object(subprocess, "run", side_effect=run_script), ThreadPoolExecutor(2) as pool:
        first = pool.submit(_work, graph, transcript, "SessionEnd")
        try:
            assert entered.wait(timeout=5)
            assert _front(raw) == ""
            running = json.loads((graph / "build.json").read_bytes())
            assert running["state"] == "running" and not running["reported"]
            original = (calls[0] / merged).read_bytes()
            _append_record(transcript, 4, "u2", _human_message("Resumed"))
            second = pool.submit(_work, graph, transcript, "SessionEnd")
            _wait_for(lambda: len(list((graph / "runs").glob(f"*/{merged}"))) == 2, timeout=5)
            assert (graph / merged).read_bytes() != original
            assert not second.done() and len(calls) == 1
        finally:
            release.set()
        first.result(timeout=5)
        second.result(timeout=5)
    assert len(calls) == 2 and calls[0] != calls[1]
    assert (calls[0] / merged).read_bytes() == original
    assert (calls[1] / merged).read_bytes() == (graph / merged).read_bytes()
    saved = json.loads((graph / "build.json").read_bytes())
    assert saved["state"] == "finished" and saved["directory"] == str(calls[1])
