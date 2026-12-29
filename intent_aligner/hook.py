"""Claude Code hook: keep an intent-aligner corpus of every session, locally and automatically.

Claude Code runs this module on Stop, SubagentStop and SessionEnd (see hooks/hooks.json)
and passes a JSON payload on standard input with `session_id`, `transcript_path` and
`hook_event_name`. For each event the hook:

1. merges the session transcript into `<state>/<session>/claude-<session>.jsonl` with
   intent_aligner.merge (the same merge the corpus build uses, so every record carries
   its `_merge` provenance), and
2. cuts it into processing units with intent_aligner.units, written to `units.jsonl`.

Both steps are offline and deterministic: no model call, no network, no telemetry.
The result is the input of steps 4 and 5 in the README.

On SessionEnd only, and only when the user has chosen a backend (plugin option or
environment variable INTENT_ALIGNER_BACKEND, plus INTENT_ALIGNER_MODEL), the hook also
writes `run/run.sh` with the README's compress and extract commands and starts it as a
detached process. That run builds the intent graph under `run/extract/` and can be opened
with `python -m intent_aligner.replay <state>/<session>/run`. Whether it leaves the
machine depends on the backend: `hive` talks to a local gateway, `claude` and `codex`
call their vendors through their own CLIs. Without a backend nothing is started.

The hook never stops the agent: it prints nothing on standard output, always exits 0,
and records failures in `status.json` next to the results instead (with the Claude Code
version found in the transcript, which is what a bug report about a new record type
needs). Two hooks of one session take turns on a lock, so one may wait for the other;
Claude Code's hook timeout (hooks/hooks.json) caps the run time either way.

What it does not do: it does not read sidecar subagent transcripts or fork relatives
(intent_aligner.corpus does that for a curated corpus), and it does not retry a failed
graph build; rerunning `run/run.sh` resumes where it stopped.

Usage (normally invoked by Claude Code, not by hand):
    echo '{"session_id": "...", "transcript_path": "...", "hook_event_name": "Stop"}' \\
        | python -m intent_aligner.hook
"""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from intent_aligner import claude
from intent_aligner.jsonl import Record, read_jsonl
from intent_aligner.merge import Source, merge
from intent_aligner.units import conversation_units

#: Set in the environment of the graph build it starts, so that Claude Code sessions
#: opened by that build (backend `claude`) do not run the hook again.
CHILD_ENV = "INTENT_ALIGNER_HOOK_CHILD"
#: Events the hook acts on; any other event is ignored.
EVENTS = ("Stop", "SubagentStop", "SessionEnd")
BACKENDS = ("claude", "codex", "hive")
#: A session id becomes a directory and a file name, so it may not climb out of the state root.
SESSION_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


def option(name: str, env: Mapping[str, str]) -> str:
    """A plugin option: Claude Code exports it as CLAUDE_PLUGIN_OPTION_<name>; a plain
    environment variable of the same name is the fallback for use without the plugin."""
    return env.get(f"CLAUDE_PLUGIN_OPTION_{name}") or env.get(name) or ""


def state_root(env: Mapping[str, str]) -> Path:
    """Where per-session results go: INTENT_ALIGNER_STATE, else ~/.claude/state/intent-aligner."""
    configured = option("INTENT_ALIGNER_STATE", env)
    if configured:
        # Absolute, because run/run.sh is started with another working directory.
        return Path(configured).expanduser().absolute()
    return claude.CLAUDE_PROJECTS.parent / "state" / "intent-aligner"


def handle(payload: Mapping[str, Any], env: Mapping[str, str]) -> dict[str, Any] | None:
    """Act on one hook payload; return the status written, or None when nothing was done.

    Raises nothing for a bad transcript: the error goes into status.json. Raises only
    for a payload whose session id is missing or unsafe as a path, which `main` swallows.
    """
    if env.get(CHILD_ENV) or payload.get("hook_event_name") not in EVENTS:
        return None
    session = payload.get("session_id")
    if not isinstance(session, str) or not SESSION_ID.fullmatch(session):
        raise ValueError(f"session id {session!r} is not a safe directory name")
    directory = state_root(env) / session
    directory.mkdir(parents=True, exist_ok=True)
    event = str(payload["hook_event_name"])
    path = payload.get("transcript_path")
    if not isinstance(path, str) or not path:
        # Recorded, so a payload change in a newer Claude Code shows up in status.json.
        return _finish(
            directory, session, event, time.monotonic(), error="payload has no transcript_path"
        )
    transcript = Path(path).expanduser()
    # Stop and SubagentStop can fire together for one session. One lock per session, from
    # the cache check to the last status write, keeps their merged file, units and status
    # from one run each instead of a mix that status.json would then mark as fresh.
    with _session_lock(directory):
        status = refresh(session, transcript, directory, event)
        if payload["hook_event_name"] == "SessionEnd" and status["ok"]:
            status["graph_build"] = start_graph_build(directory, session, env)
            _write_status(directory, status)
    return status


@contextmanager
def _session_lock(directory: Path) -> Iterator[None]:
    """Hold an exclusive lock on `<directory>/.lock` while the block runs.

    POSIX uses flock and waits; Windows uses msvcrt.locking, which gives up after about
    ten seconds with OSError, so the hook then records nothing and `main` exits 0. The
    operating system drops the lock when the process dies, so a killed hook leaves no
    stale lock behind.
    """
    with (directory / ".lock").open("a+b") as handle:
        if sys.platform == "win32":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def refresh(session: str, transcript: Path, directory: Path, event: str) -> dict[str, Any]:
    """Merge and cut `transcript` into `directory`; skip the work if it has not changed.

    The fingerprint is the transcript's size and mtime, so a Stop after a turn that wrote
    nothing costs one stat call. The status (also written to status.json) says what
    happened: `ok`, `units` per kind, or `error` with the Claude Code version.
    """
    started = time.monotonic()
    previous = _read_status(directory)
    try:
        stat = transcript.stat()
    except OSError as error:
        return _finish(directory, session, event, started, error=f"transcript unreadable: {error}")
    fingerprint = [stat.st_size, stat.st_mtime_ns]
    if previous.get("ok") and previous.get("fingerprint") == fingerprint:
        cached = {**previous, "event": event}
        cached.pop("graph_build", None)
        _write_status(directory, cached)
        return cached

    merged = directory / f"claude-{session}.jsonl"
    units_file = directory / "units.jsonl"
    # Both files are written under names private to this process and swapped in, so a
    # reader never sees half a file. `handle` holds the session lock around all of this.
    merged_partial = _partial(merged)
    units_partial = _partial(units_file)
    try:
        merge(
            [Source(session_id=session, path=transcript, label=transcript.name)],
            merged_partial,
            claude.copy_key,
        )
        counts: Counter[str] = Counter()
        with units_partial.open("w", encoding="utf-8") as out:
            # The cutter picks the platform from the name's "claude-" prefix, which this keeps.
            for item in conversation_units(merged_partial):
                counts[item.kind] += 1
                out.write(item.model_dump_json() + "\n")
        merged_partial.replace(merged)
        units_partial.replace(units_file)
    except Exception as error:  # a damaged or newer transcript must not stop the agent
        merged_partial.unlink(missing_ok=True)
        units_partial.unlink(missing_ok=True)
        return _finish(
            directory,
            session,
            event,
            started,
            error=f"{type(error).__name__}: {str(error).splitlines()[0] if str(error) else ''}",
            cli_version=_cli_version(transcript),
        )
    return _finish(directory, session, event, started, fingerprint=fingerprint, units=dict(counts))


def _partial(path: Path) -> Path:
    """A sibling of `path` that only this process writes; it keeps the name's prefix."""
    return path.with_name(f"{path.name}.{os.getpid()}.partial")


def start_graph_build(directory: Path, session: str, env: Mapping[str, str]) -> str:
    """Write run/run.sh and start it detached when a backend is configured.

    Returns what happened, for status.json: "off" (no backend), "invalid backend ...",
    or "started pid N". The script is the README's steps 4 and 5; replay reads it back.
    A second SessionEnd (a resumed session ending again) starts a second script, which
    exits at once while the first holds run/lock; after the first has finished it resumes
    from the results on disk and calls a model only for what is new.
    """
    backend = option("INTENT_ALIGNER_BACKEND", env)
    if not backend:
        return "off"
    if backend not in BACKENDS:
        return f"invalid backend {backend!r}; use one of {', '.join(BACKENDS)}"
    model = option("INTENT_ALIGNER_MODEL", env) or "deployment/local-model"
    run = directory / "run"
    run.mkdir(exist_ok=True)
    script = run / "run.sh"
    # Swapped in, not rewritten: a build still running keeps reading the script it started.
    partial = _partial(script)
    partial.write_text(_run_script(directory, session, backend, model), encoding="utf-8")
    partial.replace(script)
    child_env = {**env, CHILD_ENV: "1"}
    with (run / "run.log").open("a", encoding="utf-8") as log:
        process = subprocess.Popen(
            ["bash", str(script)],
            cwd=directory,
            env=child_env,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    return f"started pid {process.pid}"


def _run_script(directory: Path, session: str, backend: str, model: str) -> str:
    """The README's compress and extract commands for this session, paths relative to it.

    One build runs per session. A SessionEnd that arrives while one runs (a resumed
    session) rewrites this script with its settings and leaves run/again; the running
    build, when done, runs the current script once more, so the newer transcript and
    settings are built instead of skipped. Each pass copies the merged transcript first,
    because the hook replaces it on every Stop and both steps must read the same bytes.
    """
    q = shlex.quote
    merged = f"claude-{session}.jsonl"
    snapshot = f"run/{merged}"  # keeps the "claude-" prefix the cutter reads
    common = f"--backend {q(backend)} --model {q(model)}"
    return (
        "#!/usr/bin/env bash\n"
        "# Written by intent_aligner.hook; rerun to resume an interrupted build.\n"
        "set -euo pipefail\n"
        f"cd {q(str(directory))}\n"
        "# One build per session at a time; delete run/lock if a killed build left it.\n"
        "touch run/again\n"
        "if ! mkdir run/lock 2>/dev/null; then\n"
        '  echo "a build is already running; it will run again for the newer transcript"\n'
        "  exit 0\n"
        "fi\n"
        "trap 'rmdir run/lock' EXIT\n"
        "rm -f run/again\n"
        f"cp {q(merged)} {q(snapshot)}\n"
        f"PY={q(sys.executable)}\n"
        f'"$PY" -m intent_aligner.compress {q(snapshot)} {common} --out run/digests.jsonl\n'
        f'"$PY" -m intent_aligner.extract {q(snapshot)} --digests run/digests.jsonl '
        f"--segments run/segments.jsonl {common} --out run/extract\n"
        "rmdir run/lock\n"
        "trap - EXIT\n"
        "# A SessionEnd during this build asked for another pass with the current script.\n"
        'if [ -e run/again ]; then exec bash "$0"; fi\n'
    )


def _cli_version(transcript: Path) -> str | None:
    """The `version` field of the last record that has one: the Claude Code that wrote it."""
    version = None
    try:
        for item in read_jsonl(transcript):
            if isinstance(item, Record) and isinstance(item.data.get("version"), str):
                version = item.data["version"]
    except Exception:
        return version
    return version


def _finish(
    directory: Path, session: str, event: str, started: float, **fields: Any
) -> dict[str, Any]:
    status: dict[str, Any] = {
        "session_id": session,
        "event": event,
        "ok": "error" not in fields,
        "updated": datetime.now(UTC).isoformat(timespec="seconds"),
        "seconds": round(time.monotonic() - started, 3),
        **fields,
    }
    _write_status(directory, status)
    return status


def _read_status(directory: Path) -> dict[str, Any]:
    try:
        data = json.loads((directory / "status.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_status(directory: Path, status: Mapping[str, Any]) -> None:
    partial = _partial(directory / "status.json")
    partial.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    partial.replace(directory / "status.json")


def main() -> int:
    """Entry point for the hook command. Fail-open: always 0, never any stdout."""
    try:
        raw = sys.stdin.read()
        payload = json.loads(raw) if raw.strip() else {}
        if isinstance(payload, dict):
            handle(payload, os.environ)
    except Exception as error:  # never block Claude Code
        print(f"intent-aligner hook: {type(error).__name__}: {error}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
