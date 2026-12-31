"""Claude Code client for the Intent Aligner session commands.

Stop checks for new failures before detaching. Both events leave transcript
processing and optional model calls to a worker in the session directory.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import NamedTuple

CHILD_ENV = "INTENT_ALIGNER_HOOK_CHILD"
BUILD_OPTIONS_ERROR = "build-options.txt"
EVENTS = ("Stop", "SessionEnd")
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


def _error_text(error: Exception) -> str:
    first = str(error).splitlines()
    return f"{type(error).__name__}: {first[0] if first else ''}"


class _Request(NamedTuple):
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


def _start_worker(directory: Path, request: _Request) -> None:
    # On a full disk a log can still grow within its last block. Only a new file fails here,
    # where the user sees the error, as the worker's files would.
    probe = directory / "probe.tmp"
    probe.write_bytes(b"x")
    probe.unlink(missing_ok=True)
    with (directory / "worker.log").open("ab") as log:
        process = subprocess.Popen(
            [sys.executable, "-I", str(Path(__file__).resolve()), "--work"],
            cwd=directory,
            start_new_session=True,
            stdin=subprocess.PIPE,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        assert process.stdin is not None
        with process.stdin:
            process.stdin.write(json.dumps(request._asdict(), default=str).encode())


def _notices(path: Path) -> dict[str, str]:
    try:
        data = json.loads(path.read_bytes())
    except (FileNotFoundError, ValueError, RecursionError):
        return {}
    if isinstance(data, dict) and all(isinstance(value, str) for value in data.values()):
        return data
    return {}


def _last_line(output: bytes) -> str:
    """A traceback and an argparse error both end with the reason."""
    return "".join(output.decode(errors="replace").strip().splitlines()[-1:])


def _failures(directory: Path) -> list[str]:
    result = subprocess.run(
        [sys.executable, "-I", "-m", "intent_aligner", "status", str(directory)],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=5,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(f"code {result.returncode}. {_last_line(result.stderr)}")
    report = json.loads(result.stdout)
    version = report.get("schema_version")
    if type(version) is not int or version != 1:
        raise ValueError(f"Unsupported status schema_version {version!r}.")

    path = directory / "notices.json"
    previous = _notices(path)
    notices = previous.copy()
    messages = []
    for command in ("cut", "build"):
        entry = report[command]
        if entry and entry["state"] == "running":
            continue
        options = directory / BUILD_OPTIONS_ERROR
        if command == "build" and options.exists():
            entry = {
                "state": "failed",
                "error": options.read_text(encoding="utf-8"),
                "file": options,
            }
        if not entry or entry["state"] == "finished":
            notices.pop(command, None)
            continue
        error = entry["error"]
        if entry["state"] in ("failed", "interrupted") and notices.get(command) != error:
            notices[command] = error
            cli = entry.get("cli_version")
            label = f" (Claude Code {cli})" if cli else ""
            messages.append(f"intent-aligner{label}: {error} See {entry['file']}.")
    if notices != previous:
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(notices) + "\n", encoding="utf-8")
        temporary.replace(path)
    return messages


def _work(directory: Path, request: _Request) -> None:
    core = [sys.executable, "-I", "-m", "intent_aligner"]
    env = {**os.environ, CHILD_ENV: "1"}
    cut = subprocess.run(
        [
            *core,
            "cut",
            str(request.transcript_path),
            "--session",
            request.session_id,
            "--out",
            str(directory),
        ],
        env=env,
        check=False,
    )
    if cut.returncode or request.hook_event_name != "SessionEnd":
        return
    options = directory / BUILD_OPTIONS_ERROR
    # A build that is killed must not leave an outdated options error in front of its own.
    options.unlink(missing_ok=True)
    backend = option("INTENT_ALIGNER_BACKEND", os.environ)
    if backend:
        args = [*core, "build", str(directory), "--backend", backend]
        if model := option("INTENT_ALIGNER_MODEL", os.environ):
            args.extend(["--model", model])
        result = subprocess.run(args, env=env, stderr=subprocess.PIPE, check=False)
        if result.stderr:
            sys.stderr.buffer.write(result.stderr)
        # Argument errors leave no command state for the next Stop to inspect.
        if result.returncode == 2:
            message = "Check INTENT_ALIGNER_BACKEND and INTENT_ALIGNER_MODEL. " + _last_line(
                result.stderr
            )
            temporary = options.with_suffix(".tmp")
            temporary.write_text(message, encoding="utf-8")
            temporary.replace(options)


def main() -> int:
    """Show front-end errors in Claude Code without blocking the turn."""
    os.umask(0o077)
    if CHILD_ENV in os.environ:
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
            if request.hook_event_name == "Stop":
                try:
                    messages.extend(_failures(directory))
                except Exception as error:  # Reporting failures must never prevent capture.
                    messages.append(f"intent-aligner: status check failed. {_error_text(error)}")
            _start_worker(directory, request)
    except Exception as error:  # A hook failure must never stop Claude Code.
        messages.append(f"intent-aligner: {_error_text(error)}")
    if messages:
        print(json.dumps({"systemMessage": "\n".join(messages)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
