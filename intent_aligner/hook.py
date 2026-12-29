"""Claude Code starts an isolated, detached worker on Stop and SessionEnd.

Workers take turns merging and cutting the main transcript. SessionEnd can also
snapshot it for a graph build under a separate lock. Stop reports new failures
without waiting for either lock.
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
import time
from collections import Counter
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from functools import partial
from itertools import count
from pathlib import Path
from typing import BinaryIO, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from intent_aligner.jsonl import Record, read_jsonl

CHILD_ENV = "INTENT_ALIGNER_HOOK_CHILD"
EVENTS = ("Stop", "SessionEnd")
BACKENDS = ("claude", "codex", "hive")
SESSION_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


def option(name: str, env: Mapping[str, str]) -> str:
    """Prefer a configured plugin option over the plain environment variable."""
    return env.get(f"CLAUDE_PLUGIN_OPTION_{name}") or env.get(name) or ""


def state_root(env: Mapping[str, str]) -> Path:
    """Resolve relative state paths before the worker changes directory."""
    configured = option("INTENT_ALIGNER_STATE", env)
    if configured:
        return Path(configured).expanduser().absolute()
    return Path.home() / ".claude" / "state" / "intent-aligner"


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _error_text(error: Exception) -> str:
    first = str(error).splitlines()
    return f"{type(error).__name__}: {first[0] if first else ''}"


class _Request(BaseModel):
    model_config = ConfigDict(frozen=True)

    session_id: str
    transcript_path: Path
    hook_event_name: str


def _request(payload: object) -> _Request | None:
    if not isinstance(payload, dict):
        raise ValueError("Expected a JSON object as the hook payload")
    event = payload.get("hook_event_name")
    if not isinstance(event, str) or not event:
        raise ValueError("Expected a hook payload with hook_event_name")
    if event not in EVENTS:
        return None
    session = payload.get("session_id")
    if not isinstance(session, str) or not SESSION_ID.fullmatch(session):
        raise ValueError(f"session id {session!r} is not a safe directory name")
    path = payload.get("transcript_path")
    if not isinstance(path, str) or not path or "\0" in path:
        raise ValueError("payload has no transcript_path")
    return _Request(
        session_id=session,
        transcript_path=Path(path).expanduser().absolute(),
        hook_event_name=event,
    )


class _Status(BaseModel):
    model_config = ConfigDict(frozen=True)

    updated: str = Field(default_factory=_now)
    error: str | None = None
    reported: str | None = None
    cli_version: str | None = Field(default=None, exclude_if=lambda value: value is None)

    @classmethod
    def read(cls, path: Path) -> Self | None:
        """A missing or invalid record cannot establish a cache hit or acknowledgement."""
        try:
            return cls.model_validate_json(path.read_bytes())
        except (FileNotFoundError, ValidationError):
            return None

    def write(self, path: Path, previous: _Status | None = None) -> None:
        """Carry the acknowledgement across retries of the same error only."""
        status = self
        if previous and self.error and self.error == previous.reported:
            status = self.model_copy(update={"reported": self.error})
        # A concurrent cut removes *.partial, even while a build is publishing its status.
        temporary = path.with_suffix(".tmp")
        temporary.write_text(status.model_dump_json(indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)


class _CutStatus(_Status):
    session_id: str
    event: str
    ok: bool
    seconds: float = 0
    fingerprint: tuple[int, int] | None = None
    cutter: str | None = None
    units: dict[str, int] | None = None
    damaged: int = 0
    salvaged: int = 0


class _BuildStatus(_Status):
    directory: Path | None
    state: Literal["running", "finished", "failed"]
    exit_code: int | None = None


@contextmanager
def _session_lock(path: Path, *, wait: bool = True) -> Iterator[BinaryIO | None]:
    """Yield the locked handle, or None if a nonblocking attempt finds it busy."""
    with path.open("a+b") as handle:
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
                        yield None
                        return
                    time.sleep(0.1)
            try:
                yield handle
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            try:
                fcntl.flock(handle, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
            except BlockingIOError:
                if wait:
                    raise
                yield None
                return
            # Closing the last descriptor releases flock, including one inherited by bash.
            yield handle


def _report(path: Path, status: _Status | None) -> str | None:
    if status is None:
        if not path.exists():
            return None
        invalid = path.with_name(path.name + ".invalid")
        path.replace(invalid)
        return f"intent-aligner: Invalid {path.name} saved at {invalid}."
    if not status.error or status.error == status.reported:
        return None
    version = f" (Claude Code {status.cli_version})" if status.cli_version else ""
    status.model_copy(update={"reported": status.error}).write(path)
    return f"intent-aligner{version}: {status.error} See {path}."


def _failures(directory: Path) -> Iterator[str]:
    with _session_lock(directory / ".lock", wait=False) as acquired:
        if not acquired:
            return
        path = directory / "status.json"
        if message := _report(path, _CutStatus.read(path)):
            yield message
        with _session_lock(directory / ".build-lock", wait=False) as available:
            if available:
                path = directory / "build.json"
                if message := _report(path, _BuildStatus.read(path)):
                    yield message


def _start_worker(directory: Path, request: _Request) -> None:
    # On a full disk a log can still grow within its last block. Only a new file fails here,
    # where the user sees the error, as the worker's files would.
    probe = directory / "probe.tmp"
    probe.write_bytes(b"x")
    probe.unlink(missing_ok=True)
    with (directory / "worker.log").open("ab") as log:
        process = subprocess.Popen(
            [sys.executable, "-I", "-m", "intent_aligner.hook", "--work"],
            cwd=directory,
            start_new_session=True,
            stdin=subprocess.PIPE,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        assert process.stdin is not None
        with process.stdin:
            process.stdin.write(request.model_dump_json().encode())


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


def _cutter_digest() -> str:
    """Include the installed schema and code, independent of the installation path."""
    package = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for path in sorted(package.rglob("*")):
        if path.suffix in {".py", ".yaml", ".yml"} and path.is_file():
            digest.update(path.relative_to(package).as_posix().encode() + b"\0")
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _same_cutter(run: Path, cutter: str) -> bool:
    marker = run / "cutter.sha256"
    return marker.is_file() and marker.read_bytes() == cutter.encode("ascii")


def check_build_cutter() -> None:
    """A manual run.sh can start long after the worker selected the directory."""
    if os.environ.get(CHILD_ENV) and not _same_cutter(Path.cwd(), _cutter_digest()):
        raise ValueError(
            "The installed cutter does not match this run. Start a new build at SessionEnd."
        )


def _new_fingerprint(
    transcript: Path, previous: _CutStatus | None, cutter: str
) -> tuple[int, int] | None:
    """Skip a cached cut. Give a writer two seconds before salvaging a torn last line."""
    deadline = time.monotonic() + 2
    checked = None
    while True:
        stat = transcript.stat()
        current = stat.st_size, stat.st_mtime_ns
        if (
            previous
            and previous.ok
            and previous.cutter == cutter
            and previous.fingerprint == current
        ):
            return None
        if current != checked and stat.st_size and _complete_tail(transcript, stat.st_size):
            return current
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return current
        checked = current
        time.sleep(min(0.05, remaining))


def _cut(directory: Path, request: _Request) -> str | None:
    """Return the cutter used for the snapshot while the session lock is held."""
    path = directory / "status.json"
    previous = _CutStatus.read(path)
    transcript = request.transcript_path
    session = request.session_id
    event = request.hook_event_name
    started = time.monotonic()
    merged = directory / f"claude-{session}.jsonl"
    units = directory / "units.jsonl"
    merged_partial = merged.with_suffix(".jsonl.partial")
    units_partial = units.with_suffix(".jsonl.partial")
    try:
        for stale in directory.glob("*.partial"):
            stale.unlink()
        cutter = _cutter_digest()
        fingerprint = _new_fingerprint(transcript, previous, cutter)
        if fingerprint is None:
            return cutter

        stamp = _now()
        _CutStatus(
            session_id=session,
            event=event,
            ok=False,
            updated=stamp,
            error=f"The run that started at {stamp} did not finish.",
        ).write(path)
        # Loading the Claude schema and cutter must not delay the foreground hook.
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
        result = merge([source], merged_partial, claude.copy_key, conversation_payload)
        counts: Counter[str] = Counter()
        with units_partial.open("w", encoding="utf-8") as out:
            for item in conversation_units(merged_partial):
                counts[item.kind] += 1
                out.write(item.model_dump_json() + "\n")
        merged_partial.replace(merged)
        units_partial.replace(units)
        status = _CutStatus(
            session_id=session,
            event=event,
            ok=True,
            fingerprint=fingerprint,
            cutter=cutter,
            units=dict(counts),
            damaged=len(result.damage),
            salvaged=result.salvaged,
            seconds=round(time.monotonic() - started, 3),
        )
    except Exception as error:  # Surface any cutter failure at the next Stop.
        status = _CutStatus(
            session_id=session,
            event=event,
            ok=False,
            error=_error_text(error),
            cli_version=_cli_version(transcript),
            seconds=round(time.monotonic() - started, 3),
        )
    status.write(path, previous)
    merged_partial.unlink(missing_ok=True)
    units_partial.unlink(missing_ok=True)
    return status.cutter


def _snapshot(directory: Path, session: str, backend: str, model: str, cutter: str) -> Path:
    """Hash and copy under the same session lock before another cut can replace the source."""
    merged = directory / f"claude-{session}.jsonl"
    prefix = f"{backend}\0{model}\0".encode()
    with merged.open("rb") as stream:
        digest = hashlib.file_digest(stream, lambda: hashlib.sha256(prefix)).hexdigest()[:12]
    name = re.sub(r"[^A-Za-z0-9._-]", "_", model)
    base = directory / "runs" / f"{backend}-{name}-{digest}"
    # Keep the original run name for the first cutter. A different cutter must
    # never resume its digests, segments or extraction, even during a build.
    for version in count():
        run = base if not version else base.with_name(f"{base.name}-{version}")
        if not run.exists():
            run.mkdir(parents=True)
            (run / "cutter.sha256").write_text(cutter, encoding="ascii")
            break
        if _same_cutter(run, cutter):
            break
    # A previous build of these same bytes may still be reading its copy.
    temporary = directory / "snapshot.partial"
    shutil.copyfile(merged, temporary)
    temporary.replace(run / merged.name)
    return run


def _run_script(run: Path, session: str, backend: str, model: str) -> str:
    """Replay reads the cd and extract arguments to locate the run's files."""
    merged = f"claude-{session}.jsonl"
    common = f"--backend {shlex.quote(backend)} --model {shlex.quote(model)}"
    return (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "umask 077\n"
        f"cd {shlex.quote(str(run))}\n"
        f"export {CHILD_ENV}=1\n"
        f"PY={shlex.quote(sys.executable)}\n"
        f'"$PY" -I -m intent_aligner.compress {merged} {common} --out digests.jsonl\n'
        f'"$PY" -I -m intent_aligner.extract {merged} --digests digests.jsonl '
        f"--segments segments.jsonl {common} --out extract\n"
    )


def _build(
    directory: Path, run: Path, request: _Request, backend: str, model: str, lock: BinaryIO
) -> _BuildStatus:
    stamp = _now()
    _BuildStatus(
        directory=run,
        state="running",
        updated=stamp,
        error=f"The worker of the build that started at {stamp} was interrupted. See run.log in {run}.",
    ).write(directory / "build.json")
    script = _run_script(run, request.session_id, backend, model)
    (run / "run.sh").write_text(script, encoding="utf-8")
    log_path = run / "run.log"
    with log_path.open("ab") as log:
        result = subprocess.run(
            ["bash", "run.sh"],
            cwd=run,
            env={**os.environ, CHILD_ENV: "1"},
            # Bash can outlive a killed worker and must still exclude the next build.
            pass_fds=(lock.fileno(),) if os.name == "posix" else (),
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
    if result.returncode:
        return _BuildStatus(
            directory=run,
            state="failed",
            exit_code=result.returncode,
            error=f"Graph build exited with code {result.returncode} ({log_path}).",
        )
    return _BuildStatus(directory=run, state="finished", exit_code=0)


def _work(directory: Path, request: _Request) -> None:
    with _session_lock(directory / ".lock"):
        cutter = _cut(directory, request)
        if not cutter or request.hook_event_name != "SessionEnd":
            return
        backend = option("INTENT_ALIGNER_BACKEND", os.environ)
        if not backend:
            return
        model = option("INTENT_ALIGNER_MODEL", os.environ)
        run = None
        try:
            if backend not in BACKENDS:
                raise ValueError(
                    f"Invalid backend {backend!r}. Choose one of {', '.join(BACKENDS)}."
                )
            if not model:
                if backend != "hive":
                    raise ValueError(f"Set INTENT_ALIGNER_MODEL for {backend}.")
                model = "deployment/local-model"
            run = _snapshot(directory, request.session_id, backend, model, cutter)
        except (OSError, ValueError) as error:
            status = _BuildStatus(directory=None, state="failed", error=_error_text(error))

    with _session_lock(directory / ".build-lock") as lock:
        assert lock is not None
        path = directory / "build.json"
        previous = _BuildStatus.read(path)
        if run is not None:
            try:
                status = _build(directory, run, request, backend, model, lock)
            except (OSError, ValueError) as error:
                status = _BuildStatus(directory=run, state="failed", error=_error_text(error))
        status.write(path, previous)


def main() -> int:
    """Show front-end errors in Claude Code without blocking the turn."""
    os.umask(0o077)
    if os.environ.get(CHILD_ENV):
        return 0
    messages: list[str] = []
    try:
        request = _request(json.load(sys.stdin.buffer))
        if request is None:
            return 0
        if sys.argv[1:] == ["--work"]:
            _work(Path.cwd(), request)
        else:
            directory = state_root(os.environ) / request.session_id
            directory.mkdir(parents=True, exist_ok=True)
            if sys.platform != "win32":
                # Older plugin versions created sessions with the caller's umask.
                directory.chmod(0o700)
            if request.hook_event_name == "Stop":
                try:
                    messages.extend(_failures(directory))
                except Exception as error:  # Reporting failures must never prevent capture.
                    messages.append(f"intent-aligner: {_error_text(error)}")
            _start_worker(directory, request)
    except Exception as error:  # A hook failure must never stop Claude Code.
        messages.append(f"intent-aligner: {_error_text(error)}")
    if messages:
        print(json.dumps({"systemMessage": "\n".join(messages)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
