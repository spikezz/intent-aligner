"""Exercise the session commands with synthetic transcripts and offline model stand-ins."""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import shutil
import signal
import stat
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from pathlib import Path
from unittest.mock import patch

import pytest

from intent_aligner import cutter, merge, replay, session
from intent_aligner.jsonl import DamagedLine, Record, read_jsonl

SESSION = "demo-session"
VERSION = "2.1.300"
UNIT_COUNTS = {"user_message": 1, "ai_text": 1, "tool_call": 1, "observation": 1}
MERGED = f"claude-{SESSION}.jsonl"
OUTPUTS = (MERGED, "units.jsonl")
PUBLISH_SOURCES = (*OUTPUTS, f"{MERGED}.partial", "units.jsonl.partial", "status.tmp")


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


def _write_transcript(tmp_path: Path) -> Path:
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
def transcript(tmp_path: Path) -> Path:
    return _write_transcript(tmp_path)


@pytest.fixture
def directory(tmp_path: Path) -> Iterator[Path]:
    """Restore the umask after exercising the core in process."""
    previous = os.umask(0o077)
    try:
        yield tmp_path / "session files" / SESSION
    finally:
        os.umask(previous)


def _cut(directory: Path, transcript: Path) -> None:
    assert session.cut(transcript, SESSION, directory) is None


def _outputs(directory: Path) -> dict[str, bytes]:
    return {name: (directory / name).read_bytes() for name in OUTPUTS}


def _cli(python: Path, *args: str | Path, code: int = 0) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        [str(python), "-I", "-m", "intent_aligner", *map(str, args)],
        text=True,
        capture_output=True,
        timeout=10,
        check=False,
    )
    assert result.returncode == code, result.stderr
    if code:
        assert result.stderr and not result.stdout
    else:
        assert not result.stderr
    return result


def _wait_for(complete: Callable[[], bool], timeout: float = 10) -> None:
    deadline = time.monotonic() + timeout
    while not complete():
        if time.monotonic() >= deadline:
            pytest.fail(f"Timed out after {timeout} seconds")
        time.sleep(0.02)


def _assert_private(root: Path) -> None:
    for path in (root, *root.rglob("*")):
        assert stat.S_IMODE(path.stat().st_mode) == (0o700 if path.is_dir() else 0o600), path


def test_cached_cut_reuses_status_and_cleans_partials(directory: Path, transcript: Path) -> None:
    """An unchanged transcript keeps the original status even after an interrupted write."""
    directory.mkdir(parents=True)
    unrelated = {"upload.partial": b"upload", "snapshot.partial": b"snapshot"}
    for name, data in unrelated.items():
        (directory / name).write_bytes(data)
    _cut(directory, transcript)
    path = directory / "status.json"
    first = path.read_bytes()
    outputs = _outputs(directory)
    for name in OUTPUTS:
        (directory / f"{name}.partial").touch()
        (directory / f"{name}.previous").write_bytes(b"old")
    with patch("intent_aligner.merge.merge") as merge:
        _cut(directory, transcript)
        merge.assert_not_called()
    assert path.read_bytes() == first
    assert {p.name: p.read_bytes() for p in directory.glob("*.partial")} == unrelated
    assert not list(directory.glob("*.previous"))
    assert _outputs(directory) == outputs
    _append_record(transcript, 4, "u2", _human_message("Check the new name"))
    _cut(directory, transcript)
    assert json.loads(path.read_bytes())["units"] == {**UNIT_COUNTS, "user_message": 2}


def test_cut_distinguishes_transcripts_with_equal_size_and_mtime(
    directory: Path, transcript: Path
) -> None:
    """A copy can retain the size and modification time of the original."""
    _cut(directory, transcript)
    other = transcript.with_name("other.jsonl")
    other.write_bytes(transcript.read_bytes().replace(b"Rename", b"Remove"))
    info = transcript.stat()
    os.utime(other, ns=(info.st_atime_ns, info.st_mtime_ns))
    assert other.stat().st_size == info.st_size
    assert other.stat().st_mtime_ns == info.st_mtime_ns
    _cut(directory, other)
    assert b"Remove the config file" in (directory / MERGED).read_bytes()


@pytest.mark.parametrize(
    "name",
    [
        MERGED,
        "units.jsonl.partial",
        "sample.partial",
        "runs/x/sample.jsonl",
        "link-in",
        "link-out",
        "linked-directory",
    ],
)
def test_cut_refuses_transcript_inside_session(
    directory: Path, transcript: Path, session_python: Path, name: str
) -> None:
    """A refusal must leave even an existing status and a link to the input intact."""
    directory.mkdir(parents=True)
    (directory / "status.json").write_bytes(b"unchanged")
    source = directory / name
    if name == "link-out":
        source.symlink_to(transcript)
    elif name == "linked-directory":
        source.symlink_to(transcript.parent, target_is_directory=True)
        source = source / transcript.name
    elif name == "link-in":
        inside = directory / transcript.name
        inside.write_bytes(transcript.read_bytes())
        source = transcript.with_name(name)
        source.symlink_to(inside)
    else:
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_bytes(transcript.read_bytes())

    def contents() -> dict[Path, bytes | None]:
        return {
            p.relative_to(directory): p.read_bytes() if p.is_file() else None
            for p in directory.rglob("*")
        }

    before = contents()
    failed = _cli(session_python, "cut", source, "--session", SESSION, "--out", directory, code=1)
    assert "outside the session directory" in failed.stderr
    assert contents() == before


def test_cut_refuses_input_through_session_alias(directory: Path, transcript: Path) -> None:
    """The directory and the input can each be named through a different link."""
    directory.mkdir(parents=True)
    alias = directory.with_name("alias")
    alias.symlink_to(directory, target_is_directory=True)
    source = directory / "source"
    source.symlink_to(transcript)
    assert session.cut(source, SESSION, alias)
    assert list(directory.iterdir()) == [source] and source.is_symlink()


def test_refused_cut_does_not_create_directory(directory: Path) -> None:
    assert session.cut(directory / "sample.jsonl", SESSION, directory)
    assert not directory.parent.exists()


def test_cut_accepts_relative_path_outside_session(
    directory: Path, transcript: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A caller in the session directory can refer to an input above it."""
    directory.mkdir(parents=True)
    monkeypatch.chdir(directory)
    _cut(Path.cwd(), transcript.relative_to(directory, walk_up=True))
    assert b"Rename the config file" in (directory / MERGED).read_bytes()


@pytest.mark.parametrize("old", [None, "other"])
def test_cut_requires_the_same_cutter(directory: Path, transcript: Path, old: str | None) -> None:
    """A valid transcript fingerprint alone cannot establish a cache hit."""
    _cut(directory, transcript)
    path = directory / "status.json"
    saved = json.loads(path.read_bytes())
    cutter = saved.pop("cutter")
    if old:
        saved["cutter"] = old
    path.write_text(json.dumps(saved), encoding="utf-8")
    with patch.object(merge, "merge", wraps=merge.merge) as recut:
        _cut(directory, transcript)
        recut.assert_called_once()
        assert json.loads(path.read_bytes())["cutter"] == cutter
        _cut(directory, transcript)
        recut.assert_called_once()


def test_damaged_and_salvaged_counts(directory: Path, transcript: Path) -> None:
    """Keep the lost line count separate from the number of recovered records."""
    transcript.write_bytes(b'{"type":"assistant","message":\n' + b"\x00" + transcript.read_bytes())
    with transcript.open("ab") as stream:
        stream.write(b"\x00")
    _append_record(transcript, 4, "u2", _human_message("Still here"))
    _cut(directory, transcript)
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

    with patch.object(session, "read_jsonl", growing):
        _cut(directory, transcript)
    path = directory / "status.json"
    first = json.loads(path.read_bytes())
    assert first["fingerprint"][0] == size and first["units"] == UNIT_COUNTS
    _cut(directory, transcript)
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
        _cut(directory, transcript)
    finally:
        writer.join()
    saved = json.loads((directory / "status.json").read_bytes())
    info = transcript.stat()
    assert saved["fingerprint"] == [len(complete), info.st_mtime_ns, info.st_ctime_ns, info.st_ino]
    assert saved["units"] == UNIT_COUNTS and saved["damaged"] == 0


def test_complete_long_last_line_needs_no_delay(directory: Path, transcript: Path) -> None:
    """A valid final record can span several read buffers."""
    _append_record(transcript, 4, "u2", _human_message("x" * 150_000))
    transcript.write_bytes(transcript.read_bytes().rstrip(b"\n"))
    with patch.object(time, "sleep", side_effect=AssertionError("complete JSON")):
        _cut(directory, transcript)
    assert json.loads((directory / "status.json").read_bytes())["units"]["user_message"] == 2


def test_torn_tail_still_goes_through_salvage(directory: Path, transcript: Path) -> None:
    """After the grace period keep both the damaged prefix and the recoverable suffix."""
    lines = transcript.read_bytes().splitlines(keepends=True)
    transcript.write_bytes(b"".join(lines[:-1]) + b'{"type":"user","lost":' + lines[-1].rstrip())
    started = time.monotonic()
    _cut(directory, transcript)
    elapsed = time.monotonic() - started
    saved = json.loads((directory / "status.json").read_bytes())
    assert 1.9 <= elapsed < 4
    assert saved["ok"] and (saved["damaged"], saved["salvaged"]) == (1, 1)


def test_failed_cut_preserves_outputs_and_records_last_cli_version(
    transcript: Path, directory: Path, session_python: Path
) -> None:
    _cut(directory, transcript)
    upload = directory / "upload.partial"
    upload.write_bytes(b"upload")
    previous = _outputs(directory)
    for kind in ("brand-new-type", "another-type"):
        clean = transcript.read_bytes()
        _append_record(transcript, 4, "x1", {"type": kind, "version": "2.1.301"})
        failed = _cli(
            session_python, "cut", transcript, "--session", SESSION, "--out", directory, code=1
        )
        report = json.loads(_cli(session_python, "status", directory).stdout)
        error = report["cut"]
        assert error["state"] == "failed"
        assert error["error"] == failed.stderr.strip() and kind in error["error"]
        assert error["cli_version"] == "2.1.301"
        assert Path(error["file"]) == directory / "status.json"
        assert list(directory.glob("*.partial")) == [upload]
        assert upload.read_bytes() == b"upload"
        assert _outputs(directory) == previous
        transcript.write_bytes(clean)
    _cut(directory, transcript)
    assert (
        json.loads(_cli(session_python, "status", directory).stdout)["cut"]["state"] == "finished"
    )


@contextmanager
def _fail_renames(failures: Mapping[str, BaseException]) -> Iterator[None]:
    """Allow running and failed status writes so only the commit can fail."""
    replace = Path.replace

    def fail(source: Path, target: Path) -> Path:
        if source.name in failures and (
            source.name != "status.tmp" or json.loads(source.read_bytes())["ok"]
        ):
            raise failures[source.name]
        return replace(source, target)

    with patch.object(Path, "replace", fail):
        yield


def test_full_disk_records_the_failure(directory: Path, transcript: Path) -> None:
    """The partial outputs can be what fills the disk."""
    _cut(directory, transcript)
    previous = _outputs(directory)
    _append_record(transcript, 4, "u2", _human_message("Another turn"))
    write_text = Path.write_text

    def write(path: Path, data: str, encoding: str) -> int:
        if path.name == "status.tmp" and list(directory.glob("*.partial")):
            raise OSError("No space left on device")
        return write_text(path, data, encoding=encoding)

    with (
        _fail_renames({"units.jsonl.partial": OSError("No space left on device")}),
        patch.object(Path, "write_text", write),
    ):
        assert session.cut(transcript, SESSION, directory) == "OSError: No space left on device"
    saved = session.status(directory).cut
    assert saved and saved.state == "failed"
    assert _outputs(directory) == previous and not list(directory.glob("*.partial"))


def test_cut_recognizes_another_name_of_the_session(directory: Path, transcript: Path) -> None:
    """A case-insensitive file system gives one directory several resolved names."""
    directory.mkdir(parents=True)
    source = directory / MERGED
    source.write_bytes(transcript.read_bytes())
    other = directory.with_name("OTHER")
    other.mkdir()
    samefile = Path.samefile

    def same(path: Path, target: Path) -> bool:
        return samefile(
            directory if path == other else path, directory if target == other else target
        )

    with patch.object(Path, "samefile", same):
        assert session.cut(source, SESSION, other)
    assert source.read_bytes() == transcript.read_bytes() and not list(other.iterdir())


@pytest.mark.parametrize("source", PUBLISH_SOURCES)
def test_failed_publication_restores_previous_cut(
    directory: Path, transcript: Path, source: str
) -> None:
    """A failure writing the successful status must undo even two completed renames."""
    _cut(directory, transcript)
    previous = _outputs(directory)
    _append_record(transcript, 4, "u2", _human_message("Another turn"))
    with _fail_renames({source: OSError("publication failed")}):
        error = session.cut(transcript, SESSION, directory)
    saved = session.status(directory).cut
    assert saved and saved.state == "failed"
    assert saved.error == error == "OSError: publication failed"
    assert _outputs(directory) == previous
    assert not list(directory.glob("*.previous"))
    assert not list(directory.glob("*.partial"))


@pytest.mark.parametrize("source", PUBLISH_SOURCES)
@pytest.mark.parametrize("retry", ["failed", "finished"])
def test_interrupted_publication_recovers_on_next_cut(
    directory: Path, transcript: Path, source: str, retry: str
) -> None:
    """Even a retry that cannot produce new outputs must recover the previous pair."""
    _cut(directory, transcript)
    expected = _outputs(directory)
    _append_record(transcript, 4, "u2", _human_message("Another turn"))
    with _fail_renames({source: KeyboardInterrupt()}), pytest.raises(KeyboardInterrupt):
        session.cut(transcript, SESSION, directory)
    interrupted = session.status(directory).cut
    assert interrupted and interrupted.state == "interrupted"

    if retry == "failed":
        _append_record(transcript, 5, "x", {"type": "future-type"})
        assert session.cut(transcript, SESSION, directory)
    else:
        clean = directory.with_name("clean")
        _cut(clean, transcript)
        expected = _outputs(clean)
        _cut(directory, transcript)
    saved = session.status(directory).cut
    assert saved and saved.state == retry
    assert _outputs(directory) == expected
    assert not list(directory.glob("*.previous"))
    assert not list(directory.glob("*.partial"))


def test_cut_retries_failed_restore(directory: Path, transcript: Path) -> None:
    """The publication error remains visible when rollback also fails."""
    _cut(directory, transcript)
    previous = _outputs(directory)
    _append_record(transcript, 4, "u2", _human_message("Another turn"))
    failures = {
        "status.tmp": OSError("commit failed"),
        "units.jsonl.previous": OSError("restore failed"),
    }
    with _fail_renames(failures):
        error = session.cut(transcript, SESSION, directory)
    saved = session.status(directory).cut
    assert saved and saved.state == "failed" and saved.error == error == "OSError: commit failed"
    assert (directory / "units.jsonl.previous").read_bytes() == previous["units.jsonl"]
    _append_record(transcript, 5, "x", {"type": "future-type"})
    assert session.cut(transcript, SESSION, directory)
    assert _outputs(directory) == previous
    assert not list(directory.glob("*.previous"))


@pytest.mark.parametrize("orphan", OUTPUTS)
@pytest.mark.parametrize("fail", [False, True])
def test_first_cut_discards_an_incomplete_pair(
    directory: Path, transcript: Path, orphan: str, fail: bool
) -> None:
    """A lone file cannot serve as a previous cut if publication fails."""
    directory.mkdir(parents=True)
    (directory / orphan).write_bytes(b"orphan")
    if fail:
        with _fail_renames({f"{MERGED}.partial": OSError("publish failed")}):
            assert session.cut(transcript, SESSION, directory) == "OSError: publish failed"
        assert not list(directory.glob("*.jsonl"))
    else:
        _cut(directory, transcript)
        assert b"orphan" not in _outputs(directory).values()
    assert not list(directory.glob("*.previous"))


@contextmanager
def _command_process(python: Path, *args: str | Path) -> Iterator[subprocess.Popen[bytes]]:
    """Own a separate process group so a failed assertion also cleans up orphan builds."""
    with subprocess.Popen(
        [str(python), "-I", "-m", "intent_aligner", *map(str, args)],
        start_new_session=True,
        stdin=subprocess.DEVNULL,
    ) as worker:
        try:
            yield worker
        finally:
            with suppress(ProcessLookupError):
                os.killpg(worker.pid, signal.SIGKILL)
            worker.wait(timeout=5)


@pytest.mark.skipif(sys.platform == "win32", reason="Requires a POSIX FIFO")
def test_cut_interrupted_while_holding_lock(
    directory: Path, transcript: Path, session_python: Path
) -> None:
    """Block the reader on a FIFO so the OS must release the killed worker's lock."""
    directory.mkdir(parents=True)
    blocked = transcript.with_name("blocked.jsonl")
    os.mkfifo(blocked)
    path = directory / "status.json"
    with _command_process(
        session_python, "cut", blocked, "--session", SESSION, "--out", directory
    ) as worker:
        _wait_for(path.exists)
        running = json.loads(_cli(session_python, "status", directory).stdout)["cut"]
        assert running["state"] == "running" and running["error"] is None
        assert worker.poll() is None
    saved = json.loads(path.read_bytes())
    assert saved["ok"] is False
    report = json.loads(_cli(session_python, "status", directory).stdout)["cut"]
    assert report["state"] == "interrupted" and "interrupted" in report["error"]
    assert report == json.loads(_cli(session_python, "status", directory).stdout)["cut"]
    _cut(directory, transcript)
    assert not list(directory.glob("*.partial"))


@pytest.fixture
def graph(tmp_path: Path, directory: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Let bash run the generated script, replacing the Python commands with a recorder."""
    interpreter = tmp_path / "py dir's" / "python"
    interpreter.parent.mkdir()
    interpreter.write_text(
        "#!/bin/sh\n"
        "set -eu\n"
        'test "$INTENT_ALIGNER_LLM_HOME" = "$PWD/llm-home"\n'
        'if [ "$3" = intent_aligner.cutter ]; then printf "%s\\n" "$@"; exit 0; fi\n'
        'test -f "$4"\n'
        'printf "%s\\n" "$@"\n'
        'exit "$BUILD_EXIT"\n',
        encoding="utf-8",
    )
    interpreter.chmod(0o700)
    monkeypatch.setattr(sys, "executable", str(interpreter))
    monkeypatch.setenv("BUILD_EXIT", "0")
    return directory


def _run(
    directory: Path, transcript: Path, model: str = "deployment/local-model", backend: str = "hive"
) -> Path:
    _cut(directory, transcript)
    assert session.build(directory, backend, model) is None
    saved = json.loads((directory / "build.json").read_bytes())
    assert saved["state"] == "finished", saved
    assert saved["error"] is None and "reported" not in saved
    run = Path(saved["directory"])
    assert run.parent == directory / "runs"
    return run


@pytest.mark.parametrize("filename", ["status.json", "build.json"])
def test_next_command_replaces_invalid_status(graph: Path, transcript: Path, filename: str) -> None:
    """Damage to an earlier record must not prevent a new cut or build."""
    graph.mkdir(parents=True)
    (graph / filename).write_bytes(b"not JSON")
    assert _run(graph, transcript).is_dir()
    assert json.loads((graph / "status.json").read_bytes())["ok"]


def test_replay_reads_quoted_commands(graph: Path, transcript: Path) -> None:
    """A cached cut must produce a standalone script even for paths and models with spaces."""
    _cut(graph, transcript)
    assert not (graph / "build.json").exists()
    status = (graph / "status.json").read_bytes()
    model = "team's model/$(touch unwanted)"
    run = _run(graph, transcript, model)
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
    assert log.count("-I\n-m\nintent_aligner.") == 4
    assert log.startswith(f"-I\n-m\nintent_aligner.cutter\n{run.name[-12:]}\n")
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


def test_build_keeps_model_logs_in_the_run(tmp_path: Path, session_python: Path) -> None:
    """Import the client in a build child without invoking a backend."""
    result = subprocess.run(
        [
            str(session_python),
            "-I",
            "-c",
            "from intent_aligner.llm import LLM_HOME; print(LLM_HOME)",
        ],
        cwd=tmp_path,
        env={**os.environ, "INTENT_ALIGNER_LLM_HOME": str(tmp_path / "custom")},
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert Path(result.stdout.strip()) == tmp_path / "custom"


def test_run_identity_includes_backend_exact_model_and_merged_bytes(
    graph: Path, transcript: Path
) -> None:
    """Only an identical input may resume an existing run, even after sanitizing its name."""
    initial = _run(graph, transcript)
    snapshot = initial / f"claude-{SESSION}.jsonl"
    original = snapshot.read_bytes()
    suffix = hashlib.sha256(b"hive\0deployment/local-model\0" + original).hexdigest()[:12]
    cutter = json.loads((graph / "status.json").read_bytes())["cutter"]
    assert initial.name == f"hive-deployment_local-model-{suffix}-{cutter[:12]}"
    assert replay.parse_run(initial).model == "deployment/local-model"
    assert _run(graph, transcript) == initial

    collision = _run(graph, transcript, "deployment:local-model")
    assert collision.name[:-25] == initial.name[:-25] and collision != initial
    different = _run(graph, transcript, "different")
    assert different != collision
    other_backend = _run(graph, transcript, "different", "codex")
    assert other_backend != different

    _append_record(transcript, 4, "u2", _human_message("Another turn"))
    longer = _run(graph, transcript, "different", "codex")
    assert longer != other_backend
    assert (longer / snapshot.name).read_bytes() != original
    assert snapshot.read_bytes() == original
    assert _run(graph, transcript, "different", "codex") == longer


def test_rule_changes_isolate_resumable_build_files(
    graph: Path, transcript: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The digest covers installed files even when the merged snapshot stays identical."""
    package = tmp_path / "package"
    (package / "rules").mkdir(parents=True)
    code = package / "cutter.py"
    schema = package / "rules" / "schema.yaml"
    code.write_bytes(b"first")
    schema.write_bytes(b"first")
    monkeypatch.setattr(cutter, "__file__", str(code))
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
        digest = json.loads(status.read_bytes())["cutter"]
        assert digest not in cutters and current not in runs
        assert (current / f"claude-{SESSION}.jsonl").read_bytes() == (
            initial / f"claude-{SESSION}.jsonl"
        ).read_bytes()
        assert not (current / saved.name).exists()
        assert _run(graph, transcript) == current
        cutters.add(digest)
        runs.add(current)
    assert saved.read_bytes() == b"previous output"


@pytest.mark.skipif(sys.platform == "win32", reason="Requires POSIX descriptor inheritance")
def test_build_keeps_lock_after_worker_is_killed(
    tmp_path: Path,
    directory: Path,
    transcript: Path,
    session_python: Path,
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
        'if [[ "$PWD" == */hive-first-* ]]; then\n'
        '  touch "$TMPDIR/started"\n'
        '  while [[ ! -e "$TMPDIR/release" ]]; do sleep 0.02; done\n'
        '  touch "$TMPDIR/finished"\n'
        "else\n"
        '  test -f "$TMPDIR/finished" || exit 23\n'
        '  touch "$TMPDIR/second"\n'
        "fi\n",
        encoding="utf-8",
    )
    stub.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=os.pathsep)
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    _cut(directory, transcript)
    args = ("build", directory, "--backend", "hive", "--model")
    with _command_process(session_python, *args, "first") as first:
        _wait_for((tmp_path / "started").exists)
        first.kill()
        first.wait(timeout=5)
        running = json.loads(_cli(session_python, "status", directory).stdout)["build"]
        with _command_process(session_python, *args, "second") as second:
            _wait_for(lambda: any((directory / "runs").glob("hive-second-*/claude-*.jsonl")))
            with pytest.raises(subprocess.TimeoutExpired):
                second.wait(timeout=0.3)
            assert running["state"] == "running" and running["error"] is None
            (tmp_path / "release").touch()
            assert second.wait(timeout=10) == 0
    assert (tmp_path / "second").exists()
    assert json.loads((directory / "build.json").read_bytes())["state"] == "finished"


def test_cut_during_build_and_build_in_order(graph: Path, transcript: Path) -> None:
    """The second build can snapshot immediately but must wait to run bash."""
    entered = threading.Event()
    release = threading.Event()
    calls: list[Path] = []
    merged = f"claude-{SESSION}.jsonl"

    def run_script(
        args: list[str], *, cwd: Path, **_: object
    ) -> subprocess.CompletedProcess[bytes]:
        assert args == ["bash", "run.sh"]
        calls.append(cwd)
        if len(calls) == 1:
            entered.set()
            assert release.wait(timeout=10)
        else:
            assert release.is_set()
        return subprocess.CompletedProcess(args, 0)

    with patch.object(subprocess, "run", side_effect=run_script), ThreadPoolExecutor(2) as pool:
        _cut(graph, transcript)
        first = pool.submit(session.build, graph, "hive", "model")
        try:
            assert entered.wait(timeout=5)
            report = session.status(graph)
            assert report.build and report.build.state == "running"
            running = json.loads((graph / "build.json").read_bytes())
            assert running["state"] == "running" and "reported" not in running
            original = (calls[0] / merged).read_bytes()
            _append_record(transcript, 4, "u2", _human_message("Resumed"))
            _cut(graph, transcript)
            second = pool.submit(session.build, graph, "hive", "model")
            _wait_for(lambda: len(list((graph / "runs").glob(f"*/{merged}"))) == 2, timeout=5)
            assert (graph / merged).read_bytes() != original
            assert not second.done() and len(calls) == 1
        finally:
            release.set()
        assert first.result(timeout=5) is None
        assert second.result(timeout=5) is None
    assert len(calls) == 2 and calls[0] != calls[1]
    assert (calls[0] / merged).read_bytes() == original
    assert (calls[1] / merged).read_bytes() == (graph / merged).read_bytes()
    saved = json.loads((graph / "build.json").read_bytes())
    assert saved["state"] == "finished" and saved["directory"] == str(calls[1])


def test_status_is_read_only_even_without_locks(directory: Path, session_python: Path) -> None:
    empty = {"schema_version": 1, "cut": None, "build": None}
    assert json.loads(_cli(session_python, "status", directory).stdout) == empty
    assert not directory.parent.exists()
    directory.mkdir(parents=True)
    assert json.loads(_cli(session_python, "status", directory).stdout) == empty
    assert not list(directory.iterdir())

    damaged = {"status.json": b'{"ok":', "build.json": b'{"format":1,"state":"unknown"}'}
    for name, contents in damaged.items():
        (directory / name).write_bytes(contents)
    report = json.loads(_cli(session_python, "status", directory).stdout)
    assert report == json.loads(_cli(session_python, "status", directory).stdout)
    for command, name in (("cut", "status.json"), ("build", "build.json")):
        entry = report[command]
        assert entry["state"] == "failed" and entry["error"]
        assert entry["file"] == str(directory / name)
    assert {p.name: p.read_bytes() for p in directory.iterdir()} == damaged


def test_status_ignores_records_from_the_previous_hook(
    directory: Path, transcript: Path, session_python: Path
) -> None:
    """An update must not trigger failure notices or allow a build of the old cut."""
    directory.mkdir(parents=True)
    common = {"updated": "2026-01-01T00:00:00+00:00", "error": None, "reported": None}
    old_cut = {
        **common,
        "session_id": SESSION,
        "event": "SessionEnd",
        "ok": True,
        "seconds": 0.1,
        "fingerprint": [transcript.stat().st_size, transcript.stat().st_mtime_ns],
        "cutter": "previous",
        "units": UNIT_COUNTS,
        "damaged": 0,
        "salvaged": 0,
    }
    old_build = {
        **common,
        "directory": str(directory / "runs" / "old"),
        "state": "finished",
        "exit_code": 0,
    }
    path = directory / "status.json"
    path.write_text(json.dumps(old_cut), encoding="utf-8")
    (directory / "build.json").write_text(json.dumps(old_build), encoding="utf-8")
    report = json.loads(_cli(session_python, "status", directory).stdout)
    assert report == {"schema_version": 1, "cut": None, "build": None}
    failed = _cli(session_python, "build", directory, "--backend", "hive", code=1)
    assert "Run cut first" in failed.stderr
    _cli(session_python, "cut", transcript, "--session", SESSION, "--out", directory)
    saved = json.loads(path.read_bytes())
    assert saved["format"] == 1 and saved["ok"] and saved["units"] == UNIT_COUNTS


def test_status_distinguishes_unknown_format_from_non_object(directory: Path) -> None:
    directory.mkdir(parents=True)
    (directory / "status.json").write_bytes(b'{"format":2}')
    (directory / "build.json").write_bytes(b"[]")
    report = session.status(directory)
    assert report.cut is None
    assert report.build and report.build.state == "failed"


def test_unreadable_state_and_unusable_directory(directory: Path, session_python: Path) -> None:
    (directory / "build.json").mkdir(parents=True)
    report = json.loads(_cli(session_python, "status", directory).stdout)
    assert report["cut"] is None and report["build"]["state"] == "failed"
    invalid = directory / "file"
    invalid.touch()
    _cli(session_python, "status", invalid, code=1)
    _cli(session_python, "cut", invalid, "--session", SESSION, "--out", invalid, code=1)
    _cli(session_python, "build", invalid, "--backend", "hive", code=1)


@pytest.mark.parametrize("bad_id", ["", "..", "../x", "a/b", "-x", "é", "x\n"])
def test_invalid_session_changes_nothing(
    directory: Path, transcript: Path, session_python: Path, bad_id: str
) -> None:
    _cli(session_python, "cut", transcript, f"--session={bad_id}", "--out", directory, code=2)
    assert not directory.parent.exists()


@pytest.mark.parametrize("backend", ["claude", "codex", "other"])
def test_invalid_build_options(directory: Path, session_python: Path, backend: str) -> None:
    failed = _cli(session_python, "build", directory, "--backend", backend, code=2)
    assert backend in failed.stderr
    if backend != "other":
        assert "--model" in failed.stderr
    assert not directory.parent.exists()


def test_commands_reuse_cut_and_default_to_hive_model(
    tmp_path: Path,
    directory: Path,
    transcript: Path,
    session_python: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Let the CLI select the run and record a successful shell exit without model calls."""
    bash = tmp_path / "bash"
    bash.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    bash.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=os.pathsep)
    args = ("cut", transcript, "--session", SESSION, "--out", directory)
    os.umask(0o022)
    _cli(session_python, *args)
    path = directory / "status.json"
    saved = path.read_bytes()
    assert not {"reported", "event"} & json.loads(saved).keys()
    _cli(session_python, *args)
    _cli(session_python, "build", directory, "--backend", "hive")
    assert path.read_bytes() == saved
    [run] = (directory / "runs").iterdir()
    assert replay.parse_run(run).model == "deployment/local-model"
    report = json.loads(_cli(session_python, "status", directory).stdout)
    assert report["schema_version"] == 1
    for command, filename in (("cut", "status.json"), ("build", "build.json")):
        state = directory / filename
        assert report[command] == {
            "state": "finished",
            "error": None,
            "updated": json.loads(state.read_bytes())["updated"],
            "file": str(state),
            "cli_version": None,
            "units": UNIT_COUNTS if command == "cut" else None,
            "damaged": 0 if command == "cut" else None,
            "salvaged": 0 if command == "cut" else None,
        }
    if sys.platform != "win32":
        _assert_private(directory.parent)


@pytest.mark.parametrize("reason", ["missing", "failed", "different", "damaged"])
def test_build_requires_latest_successful_cut(
    directory: Path, transcript: Path, session_python: Path, reason: str
) -> None:
    path = directory / "status.json"
    if reason != "missing":
        _cut(directory, transcript)
        if reason == "failed":
            _append_record(transcript, 4, "x", {"type": "future-type"})
            assert session.cut(transcript, SESSION, directory)
        elif reason == "different":
            saved = json.loads(path.read_bytes())
            saved["cutter"] = saved["cutter"][:12] + "different"
            path.write_text(json.dumps(saved), encoding="utf-8")
        else:
            path.write_bytes(b"bad")
    else:
        directory.mkdir(parents=True)
    before = path.read_bytes() if path.exists() else None
    failed = _cli(session_python, "build", directory, "--backend", "hive", code=1)
    assert (path.read_bytes() if path.exists() else None) == before
    assert not (directory / "runs").exists()
    entry = json.loads(_cli(session_python, "status", directory).stdout)["build"]
    assert entry["state"] == "failed" and entry["error"] == failed.stderr.strip()
    assert entry["file"] == str(directory / "build.json")
    if reason == "different":
        assert "cutter" in entry["error"]


def test_interrupted_build_is_stable_without_a_lock(
    graph: Path, transcript: Path, session_python: Path
) -> None:
    _cut(graph, transcript)
    with (
        patch.object(subprocess, "run", side_effect=KeyboardInterrupt),
        pytest.raises(KeyboardInterrupt),
    ):
        session.build(graph, "hive", "model")
    saved = (graph / "build.json").read_bytes()
    assert json.loads(saved)["state"] == "running"
    (graph / ".build-lock").unlink()
    interrupted = json.loads(_cli(session_python, "status", graph).stdout)["build"]
    assert interrupted["state"] == "interrupted" and "interrupted" in interrupted["error"]
    assert "run.log" in interrupted["error"]
    assert not (graph / ".build-lock").exists()
    _append_record(transcript, 4, "x", {"type": "future-type"})
    assert session.cut(transcript, SESSION, graph)
    assert (graph / "build.json").read_bytes() == saved
    assert json.loads(_cli(session_python, "status", graph).stdout)["build"] == interrupted


def test_build_lock_overrides_earlier_result(graph: Path, transcript: Path) -> None:
    """A new build may hold the lock before it replaces an earlier record."""
    _run(graph, transcript)
    with session._session_lock(graph / ".build-lock"):
        active = session.status(graph)
        assert active.build and active.build.state == "running" and active.build.error is None
        assert active.cut and active.cut.state == "finished"


def test_failed_build_stops_before_extraction(
    graph: Path, transcript: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("BUILD_EXIT", "17")
    _cut(graph, transcript)
    for _ in range(2):
        error = session.build(graph, "hive", "model")
        saved = json.loads((graph / "build.json").read_bytes())
        assert saved["state"] == "failed" and "code 17" in saved["error"]
        log = Path(saved["directory"]) / "run.log"
        assert "intent_aligner.extract" not in log.read_text(encoding="utf-8")
        assert error == saved["error"] and error and str(log) in error and "17" in error
    monkeypatch.setenv("BUILD_EXIT", "0")
    assert _run(graph, transcript, "model") == log.parent


def test_manual_build_checks_the_installed_cutter_before_loading_results(
    graph: Path, transcript: Path, session_python: Path, tmp_path: Path
) -> None:
    """Run the actual digest check, with both later commands replaced by a recorder."""
    run = _run(graph, transcript)
    stub = tmp_path / "py dir's" / "python"
    stub.write_text(
        "#!/bin/sh\n"
        'if [ "$3" = intent_aligner.cutter ]; then\n'
        f'  exec {shlex.quote(str(session_python))} "$@"\n'
        "fi\n"
        'echo "$3"\n',
        encoding="utf-8",
    )
    script = run / "run.sh"
    args = ["bash", str(script)]
    ok = subprocess.run(args, check=True, text=True, capture_output=True, timeout=5)
    assert ok.stdout.splitlines() == ["intent_aligner.compress", "intent_aligner.extract"]
    text = script.read_text(encoding="utf-8")
    guard = f"cutter {run.name[-12:]}"
    head, tail = text.rsplit(guard, 1)
    for changed, ran in (
        (text.replace(guard, "cutter mismatch"), []),
        # The package can be updated while compression runs.
        (f"{head}cutter mismatch{tail}", ["intent_aligner.compress"]),
    ):
        script.write_text(changed, encoding="utf-8")
        failed = subprocess.run(args, check=False, text=True, capture_output=True, timeout=5)
        assert failed.returncode and failed.stdout.splitlines() == ran
        assert (
            failed.stderr.strip()
            == "The installed cutter does not match this run. Start a new build."
        )


def test_missing_outputs_are_cut_again(directory: Path, transcript: Path) -> None:
    """The cache record alone does not prove that a user kept the files."""
    assert session.cut(transcript, SESSION, directory) is None
    for name in (f"claude-{SESSION}.jsonl", "units.jsonl"):
        (directory / name).unlink()
        assert session.cut(transcript, SESSION, directory) is None
        assert (directory / name).exists()


def test_status_survives_a_narrow_output_encoding(
    transcript: Path, session_python: Path, tmp_path: Path
) -> None:
    """Windows encodes piped output in the ANSI code page."""
    directory = tmp_path / "会话"
    assert session.cut(transcript, SESSION, directory) is None
    code = (
        "import io, sys; sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='cp1252');"
        "from intent_aligner.__main__ import main; sys.exit(main())"
    )
    result = subprocess.run(
        [str(session_python), "-I", "-c", code, "status", str(directory)],
        check=True,
        capture_output=True,
        timeout=20,
    )
    cut = json.loads(result.stdout)["cut"]
    assert cut["file"] == str(directory / "status.json")
    assert cut["units"] == UNIT_COUNTS and (cut["damaged"], cut["salvaged"]) == (0, 0)


def test_build_does_not_create_the_session(directory: Path, session_python: Path) -> None:
    failed = _cli(session_python, "build", directory, "--backend", "hive", code=1)
    assert failed.stderr and not directory.exists()
