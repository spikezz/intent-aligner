"""Process one session and publish command results for independent clients.

Cuts and snapshots share a short critical section. Graph builds serialize separately
so a new transcript can be cut and snapshotted while a previous build runs.
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager, suppress
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import BinaryIO, Literal, Self

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from intent_aligner.cutter import cutter_digest
from intent_aligner.jsonl import Record, read_jsonl

SESSION_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
type _Fingerprint = tuple[int, int, int, int]


def _now() -> datetime:
    return datetime.now(UTC).replace(microsecond=0)


def _error_text(error: Exception) -> str:
    first = str(error).splitlines()
    return f"{type(error).__name__}: {first[0] if first else ''}"


class _Record(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    format: Literal[2] = 2
    updated: AwareDatetime
    error: str | None = None

    @classmethod
    def read(cls, path: Path) -> Self | None:
        """Only records in the current format describe runs of these commands."""
        try:
            data = path.read_bytes()
        except FileNotFoundError:
            return None
        record = json.loads(data)
        if isinstance(record, dict) and record.get("format") != 2:
            return None
        return cls.model_validate_json(data)

    def write(self, path: Path) -> None:
        """Publish atomically even while another command reads the session."""
        temporary = path.with_suffix(".tmp")
        temporary.write_text(self.model_dump_json(indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)


class _CutStatus(_Record):
    session_id: str = Field(pattern=f"^{SESSION_ID.pattern}$")
    ok: bool
    output: str | None = Field(default=None, pattern=r"^[a-z0-9_]+$")
    cli_version: str | None = None
    fingerprint: _Fingerprint | None = None
    cutter: str | None = None
    units: dict[str, int] | None = None
    damaged: int | None = None
    salvaged: int | None = None

    @model_validator(mode="after")
    def _check_result(self) -> Self:
        if self.ok and (
            self.error or not self.output or not self.cutter or self.fingerprint is None
        ):
            raise ValueError("Incomplete cut result")
        return self

    @property
    def state(self) -> Literal["finished", "failed", "running"]:
        if self.ok:
            return "finished"
        return "failed" if self.error else "running"


class _BuildStatus(_Record):
    directory: Path | None
    state: Literal["running", "finished", "failed"]

    @model_validator(mode="after")
    def _check_result(self) -> Self:
        if (self.state == "failed") != bool(self.error):
            raise ValueError("Inconsistent build result")
        return self


class CommandStatus(BaseModel):
    """The public view of one command, with the lock resolving unfinished records."""

    model_config = ConfigDict(frozen=True)

    state: Literal["running", "finished", "failed", "interrupted"]
    error: str | None = None
    updated: datetime | None = None
    file: Path
    output: Path | None = None
    cli_version: str | None = None
    units: dict[str, int] | None = None
    damaged: int | None = None
    salvaged: int | None = None


class SessionStatus(BaseModel):
    """Versioned output of status, including commands that have yet to run."""

    model_config = ConfigDict(frozen=True)

    schema_version: Literal[1] = 1
    cut: CommandStatus | None
    build: CommandStatus | None


@contextmanager
def _lock(handle: BinaryIO, *, wait: bool = True) -> Iterator[bool]:
    """A read-only probe never waits or creates a lock file."""
    if sys.platform == "win32":
        import msvcrt

        handle.seek(0)
        # LK_LOCK gives up after ten attempts, but a build can take hours.
        while True:
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                break
            except OSError as error:
                if error.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                    raise
                if not wait:
                    yield False
                    return
                time.sleep(0.1)
        try:
            yield True
        finally:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        try:
            fcntl.flock(handle, fcntl.LOCK_EX if wait else fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            if wait:
                raise
            yield False
            return
        # The last descriptor releases flock, including one inherited by bash.
        yield True


@contextmanager
def _session_lock(path: Path) -> Iterator[BinaryIO]:
    with path.open("a+b") as handle, _lock(handle):
        yield handle


def _command_status(
    path: Path, record: type[_CutStatus] | type[_BuildStatus], lock: Path
) -> CommandStatus | None:
    with ExitStack() as probe:
        try:
            handle = probe.enter_context(lock.open("rb"))
        except FileNotFoundError:
            pass
        else:
            if not probe.enter_context(_lock(handle, wait=False)):
                # The record can still describe the run before the one that holds the lock.
                return CommandStatus(state="running", file=path)
        try:
            saved = record.read(path)
        except (OSError, ValueError, RecursionError):
            return CommandStatus(
                state="failed", file=path, error=f"Invalid or unreadable {path.name}."
            )
        if saved is None:
            return None
        output = None
        if isinstance(saved, _CutStatus) and saved.output:
            output = path.parent.absolute() / "cuts" / saved.output
        error = saved.error
        if saved.state == "running":
            error = f"The run that started at {saved.updated.isoformat()} was interrupted."
            if isinstance(saved, _BuildStatus) and saved.directory:
                error += f" See {saved.directory / 'run.log'}."
        return CommandStatus(
            state="interrupted" if saved.state == "running" else saved.state,
            error=error,
            file=path,
            output=output,
            updated=saved.updated,
            **saved.model_dump(include={"cli_version", "units", "damaged", "salvaged"}),
        )


def status(directory: Path) -> SessionStatus:
    """Inspect both commands without changing the directory."""
    return SessionStatus(
        cut=_command_status(directory / "status.json", _CutStatus, directory / ".lock"),
        build=_command_status(directory / "build.json", _BuildStatus, directory / ".build-lock"),
    )


def _cli_version(transcript: Path) -> str | None:
    """Use the last recorded version because sessions can span CLI upgrades."""
    version = None
    try:
        for item in read_jsonl(transcript):
            if isinstance(item, Record) and isinstance(item.data.get("version"), str):
                version = item.data["version"]
    except (OSError, ValueError, RecursionError):
        return version
    return version


def _complete_tail(transcript: Path, size: int) -> bool:
    """Check only the prefix that the two merge passes will read, even during an append."""
    with transcript.open("rb") as stream:
        span = min(size, 8192)
        while True:
            stream.seek(size - span)
            data = stream.read(span)
            if data.endswith(b"\n"):
                return True
            start = data.rfind(b"\n") + 1
            if start or span == size:
                break
            span = min(size, span * 2)
    try:
        json.loads(data[start:])
    except ValueError:
        return False
    return True


def _fingerprint(transcript: Path) -> _Fingerprint:
    stat = transcript.stat()
    return stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino


def _wait_for_tail(transcript: Path, current: _Fingerprint) -> _Fingerprint:
    """Give a writer two seconds before salvaging a torn last line."""
    deadline = time.monotonic() + 2
    checked = None
    while True:
        size = current[0]
        if current != checked and size and _complete_tail(transcript, size):
            return current
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return current
        checked = current
        time.sleep(min(0.05, remaining))
        current = _fingerprint(transcript)


def cut(transcript: Path, session: str, directory: Path) -> str | None:
    """Refuse inputs in the session directory before creating even the lock file."""
    location = Path(os.path.normpath(transcript.absolute()))
    parents = {
        *(transcript.parent.resolve() / transcript.name).parents,
        *transcript.resolve().parents,
    }
    # Text alone misses other names of the directory, as on a case-insensitive file system.
    if location.is_relative_to(os.path.normpath(directory.absolute())) or (
        directory.exists() and any(p.exists() and p.samefile(directory) for p in parents)
    ):
        return "The transcript must be outside the session directory."
    directory.mkdir(parents=True, exist_ok=True)
    with _session_lock(directory / ".lock"):
        return _cut(directory, transcript, session)


def _remove_cut(output: Path) -> None:
    with suppress(OSError):
        if not output.is_dir(follow_symlinks=False):
            return
        for path in output.iterdir():
            if path.name == "units.jsonl" or path.match("claude-*.jsonl"):
                with suppress(OSError):
                    if path.is_file(follow_symlinks=False):
                        path.unlink()
        output.rmdir()


def _prune(committed: Path) -> None:
    with suppress(OSError):
        if not committed.is_dir(follow_symlinks=False):
            return
        for output in committed.parent.iterdir():
            if output != committed:
                _remove_cut(output)


def _cut(directory: Path, transcript: Path, session: str) -> str | None:
    path = directory / "status.json"
    try:
        # A read error leaves open which pair is committed, so it must end the cut here.
        previous = _CutStatus.read(path)
    except (ValueError, RecursionError):
        previous = None
    cuts = directory / "cuts"
    last = previous.output if previous else None
    cached = cuts / last if last else None
    filename = f"claude-{session}.jsonl"
    output = None
    try:
        if cuts.is_symlink():
            raise ValueError("The cuts directory cannot be a symbolic link.")
        cutter = cutter_digest()
        current = _fingerprint(transcript)
        if (
            previous
            and previous.ok
            and previous.session_id == session
            and previous.cutter == cutter
            and previous.fingerprint == current
            and cached is not None
            and cached.is_dir(follow_symlinks=False)
            and (cached / filename).is_file(follow_symlinks=False)
            and (cached / "units.jsonl").is_file(follow_symlinks=False)
        ):
            _prune(cached)
            return None

        _CutStatus(session_id=session, ok=False, updated=_now(), output=last).write(path)
        if cached:
            # Killed cuts would otherwise pile up until one succeeds.
            _prune(cached)
        cuts.mkdir(exist_ok=True)
        # mkdtemp shortens ".." in its result as text, which is wrong after a symlink.
        output = cuts / Path(tempfile.mkdtemp(dir=cuts)).name
        merged = output / filename
        fingerprint = _wait_for_tail(transcript, current)
        # Cached cuts and status queries avoid loading the Claude schema.
        from intent_aligner import claude
        from intent_aligner.claude_schema import conversation_payload
        from intent_aligner.merge import Source, merge
        from intent_aligner.units import conversation_units

        # A resumed session can append between the two passes of merge().
        source = Source(
            session_id=session,
            path=transcript,
            label=transcript.name,
            reader=partial(read_jsonl, byte_limit=fingerprint[0]),
        )
        result = merge([source], merged, claude.copy_key, conversation_payload)
        counts: Counter[str] = Counter()
        with (output / "units.jsonl").open("w", encoding="utf-8") as out:
            for item in conversation_units(merged):
                counts[item.kind] += 1
                out.write(item.model_dump_json() + "\n")
        # After a power failure, the status must not name files whose data was lost.
        for written in (merged, output / "units.jsonl"):
            with written.open("rb+") as stream:
                os.fsync(stream.fileno())
        _CutStatus(
            session_id=session,
            updated=_now(),
            ok=True,
            output=output.name,
            fingerprint=fingerprint,
            cutter=cutter,
            units=dict(counts),
            damaged=len(result.damage),
            salvaged=result.salvaged,
        ).write(path)
    except Exception as error:
        # On a full disk, the status fits only after these files are gone.
        if output is not None:
            _remove_cut(output)
        failure = _CutStatus(
            session_id=session,
            updated=_now(),
            ok=False,
            output=last,
            error=_error_text(error),
            cli_version=_cli_version(transcript),
        )
        failure.write(path)
        return failure.error
    _prune(output)
    return None


def _snapshot(directory: Path, backend: str, model: str) -> Path:
    """Keep the lock until the copy is safe from pruning by the next cut."""
    try:
        latest = _CutStatus.read(directory / "status.json")
    except (ValueError, RecursionError) as error:
        raise ValueError("The cut record is invalid. Run cut again.") from error
    if latest is None or not latest.ok or not latest.output:
        raise ValueError("A successful cut is required. Run cut first.")
    cutter = cutter_digest()
    if latest.cutter != cutter:
        raise ValueError("The installed cutter has changed. Run cut again.")
    output = directory / "cuts" / latest.output
    merged = output / f"claude-{latest.session_id}.jsonl"
    if (
        output.parent.is_symlink()
        or not output.is_dir(follow_symlinks=False)
        or not merged.is_file(follow_symlinks=False)
    ):
        raise ValueError("The merged transcript is missing. Run cut again.")
    prefix = f"{backend}\0{model}\0".encode()
    with merged.open("rb") as stream:
        digest = hashlib.file_digest(stream, lambda: hashlib.sha256(prefix)).hexdigest()[:12]
    name = re.sub(r"[^A-Za-z0-9._-]", "_", model)
    # Another cutter must never resume these digests, segments or intents.
    run = directory / "runs" / f"{backend}-{name}-{digest}-{cutter[:12]}"
    run.mkdir(parents=True, exist_ok=True)
    # A previous build of these same bytes may still be reading its copy.
    temporary = directory / "snapshot.partial"
    shutil.copyfile(merged, temporary)
    temporary.replace(run / merged.name)
    return run / merged.name


def _run_script(snapshot: Path, backend: str, model: str) -> str:
    """Replay reads the cd and extract arguments to locate the run's files."""
    merged = snapshot.name
    run = snapshot.parent
    # An update can replace the package while compression runs for hours.
    guard = f'"$PY" -I -m intent_aligner.cutter {run.name[-12:]}\n'
    common = f"--backend {shlex.quote(backend)} --model {shlex.quote(model)}"
    return (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "umask 077\n"
        f"cd {shlex.quote(str(run))}\n"
        f"export INTENT_ALIGNER_LLM_HOME={shlex.quote(str(run / 'llm-home'))}\n"
        f"PY={shlex.quote(sys.executable)}\n"
        f'{guard}"$PY" -I -m intent_aligner.compress {merged} {common} --out digests.jsonl\n'
        f'{guard}"$PY" -I -m intent_aligner.extract {merged} --digests digests.jsonl '
        f"--segments segments.jsonl {common} --out extract\n"
    )


def _build(
    directory: Path, snapshot: Path, backend: str, model: str, lock: BinaryIO
) -> _BuildStatus:
    run = snapshot.parent
    _BuildStatus(directory=run, state="running", updated=_now()).write(directory / "build.json")
    script = _run_script(snapshot, backend, model)
    (run / "run.sh").write_text(script, encoding="utf-8")
    log_path = run / "run.log"
    with log_path.open("ab") as log:
        result = subprocess.run(
            ["bash", "run.sh"],
            cwd=run,
            # Bash can outlive a killed parent and must still exclude the next build.
            pass_fds=(lock.fileno(),) if os.name == "posix" else (),
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
    if result.returncode:
        return _BuildStatus(
            directory=run,
            updated=_now(),
            state="failed",
            error=f"Graph build exited with code {result.returncode} ({log_path}).",
        )
    return _BuildStatus(directory=run, updated=_now(), state="finished")


def build(directory: Path, backend: str, model: str) -> str | None:
    """Snapshot the latest successful cut before waiting for a previous graph build."""
    snapshot = None
    try:
        with _session_lock(directory / ".lock"):
            snapshot = _snapshot(directory, backend, model)
    except (OSError, ValueError) as error:
        result = _BuildStatus(
            directory=None, state="failed", updated=_now(), error=_error_text(error)
        )
    # Waiting for a build under the session lock would also stall the next cut.
    with _session_lock(directory / ".build-lock") as lock:
        if snapshot is not None:
            try:
                result = _build(directory, snapshot, backend, model, lock)
            except (OSError, ValueError) as error:
                result = _BuildStatus(
                    directory=snapshot.parent,
                    state="failed",
                    updated=_now(),
                    error=_error_text(error),
                )
        result.write(directory / "build.json")
    return result.error
