"""Exercise the interactive terminal and print entry points in a fresh synthetic project."""

from __future__ import annotations

import fcntl
import json
import os
import pty
import re
import signal
import struct
import subprocess
import termios
import threading
import time
from contextlib import suppress
from pathlib import Path

import attrs

from cli_tracking.config import Step, claude_home
from cli_tracking.transcripts import rows
from intent_aligner.jsonl import Record

MODEL = "haiku"
TURN_TIMEOUT_S = 180.0
ESC = "\x1b"
ENTER = "\r"
DOWN = "\x1b[B"

EXPECT_TIMEOUT_S = 20.0
HOOK_TEXT = "The probe hook ran."

STEPS = (
    Step(name="plain", keys="Reply with the single word: ready." + ENTER, expect=HOOK_TEXT),
    Step(name="read", keys="Read notes.txt and tell me its first line." + ENTER),
    Step(name="mention", keys="What number is in @data.txt ? Answer with the number only." + ENTER),
    Step(name="image", keys="Read pixel.png and say what color it is." + ENTER),
    Step(
        name="background",
        keys="Use Bash with run_in_background to run `sleep 5; echo done`, then say started."
        + ENTER,
    ),
    Step(name="todo", keys="Make a todo list with two items: alpha and beta. Then stop." + ENTER),
    # A prompt typed while a turn runs is queued and arrives as a queued_command attachment.
    Step(
        name="queue-busy",
        keys="Run `sleep 8` with Bash, then say ok." + ENTER,
        wait="none",
        pause=3.0,
    ),
    Step(name="queued", expect="queued_command", keys="After that, say queued." + ENTER),
    Step(name="interrupt-start", keys="Run `sleep 60` with Bash." + ENTER, wait="none", pause=6.0),
    Step(name="interrupt", expect="[Request interrupted by user", keys=ESC, wait="none", pause=3.0),
    Step(name="after-interrupt", keys="Say resumed." + ENTER),
    # touch is outside the allowed tools, so the CLI asks; Escape rejects the call.
    Step(
        name="reject-start",
        keys="Run `touch made.txt` with Bash." + ENTER,
        wait="none",
        pause=15.0,
    ),
    Step(name="reject", expect="user-rejected", keys=ESC, wait="none", pause=3.0),
    Step(name="after-reject", keys="Say fine." + ENTER),
    Step(
        name="goal", expect="goal_status", keys="/goal Reply with the word complete once." + ENTER
    ),
    Step(name="skill", keys="/probe" + ENTER),
    Step(name="plan", keys="/plan" + ENTER, wait="none", pause=3),
    Step(
        name="plan-turn", keys="In plan mode, list the files here without making changes." + ENTER
    ),
)
COMPACT = Step(name="compact", keys="/compact" + ENTER, wait="compact")
EXIT = Step(name="exit", keys="/exit" + ENTER, wait="none", pause=5)

# Set by the Claude Code session that starts the probe. A CLI that inherits them records itself
# as nested (nestedSession, derived-from) and leaves `origin` off typed prompts, so the probe
# sessions would not look like the sessions people write.
PARENT_SESSION_VARS = (
    "AI_AGENT",
    "CLAUDECODE",
    "CLAUDE_CODE_CHILD_NOTES_DIR",
    "CLAUDE_CODE_CHILD_SESSION",
    "CLAUDE_CODE_ENTRYPOINT",
    "CLAUDE_CODE_EXECPATH",
    "CLAUDE_CODE_MESSAGING_SOCKET",
    "CLAUDE_CODE_MESSAGING_TOKEN",
    "CLAUDE_CODE_SESSION_ATTENDED",
    "CLAUDE_CODE_SESSION_ID",
    "CLAUDE_EFFORT",
    "CLAUDE_PID",
)


def _own_env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if k not in PARENT_SESSION_VARS} | {
        "DISABLE_AUTOUPDATER": "1"
    }


ALLOWED_TOOLS = "Read,Write,Edit,Bash(sleep:*),Bash(echo:*),Bash(ls:*),Bash(cat:*),TaskCreate,TaskUpdate,TodoWrite"


def project_dir(workdir: Path) -> Path:
    """Locate the CLI transcript store for an absolute synthetic project path."""
    return claude_home() / "projects" / re.sub(r"[^a-zA-Z0-9]", "-", str(workdir.resolve()))


def _prepare(workdir: Path) -> None:
    workdir.mkdir(parents=True)
    commands = workdir / ".claude/commands"
    commands.mkdir(parents=True)
    (workdir / "CLAUDE.md").write_text("Use concise answers in this project.\n")
    hook = {"type": "command", "command": f"echo '{HOOK_TEXT}'"}
    (commands.parent / "settings.json").write_text(
        json.dumps({"hooks": {"UserPromptSubmit": [{"hooks": [hook]}]}})
    )
    (commands / "probe.md").write_text("Reply with the single word skill.\n")
    (workdir / "notes.txt").write_text("probe line one\nprobe line two\n")
    (workdir / "data.txt").write_text("42\n")
    # A 1x1 red PNG.
    (workdir / "pixel.png").write_bytes(
        bytes.fromhex(
            "89504e470d0a1a0a0000000d4948445200000001000000010802000000907753de"
            "0000000c4944415408d763f8cfc000000301010018dd8db00000000049454e44ae426082"
        )
    )


def _asks_for_trust(output: bytes) -> bool:
    """The CLI may draw the gaps between words as cursor moves instead of spaces."""
    return b"Trustthisfolder?" in re.sub(rb"\x1b\[[0-9;?]*[@-~]|\s", b"", output)


def _drain(fd: int, log: Path) -> None:
    trusted = False
    tail = b""
    with log.open("ab") as out:
        while True:
            try:
                chunk = os.read(fd, 65536)
            except OSError:
                return  # The child closed the terminal.
            if not chunk:
                return
            out.write(chunk)
            out.flush()
            # The first run in a new folder asks whether to trust it, with "No, exit"
            # preselected; the folder is ours, so move down to "Yes" and confirm.
            # The list wraps around, so a second Down after a redraw would select "No" again.
            tail = tail[-512:] + chunk
            if not trusted and _asks_for_trust(tail):
                trusted = True
                # Keys sent right after the dialog draws, or 0.5 s apart, leave the CLI
                # exiting untrusted; 2 s before and between them works (2.1.357).
                _pause(2)
                os.write(fd, DOWN.encode())
                _pause(2)
                os.write(fd, ENTER.encode())


def _type(fd: int, keys: str) -> None:
    # Ink reads a fast burst as a paste, which swallows Enter; type the text, then Enter.
    text, enter = (keys[:-1], keys[-1]) if keys.endswith(ENTER) and keys != ENTER else (keys, "")
    os.write(fd, text.encode())
    if enter:
        _pause(0.5)
        os.write(fd, enter.encode())


_pause = time.sleep


def _arguments(binary: Path) -> list[str]:
    return [
        str(binary),
        "--model",
        MODEL,
        "--setting-sources",
        "project,local",
        "--permission-mode",
        "manual",
        "--strict-mcp-config",
    ]


def _offsets(project: Path) -> dict[Path, int]:
    offsets = {}
    for path in project.glob("*.jsonl"):
        with suppress(FileNotFoundError):
            offsets[path] = path.stat().st_size
    return offsets


def _observed(project: Path, offsets: dict[Path, int], expect: str) -> bool:
    for path in project.glob("*.jsonl"):
        with suppress(FileNotFoundError), path.open("rb") as stream:
            stream.seek(offsets.get(path, 0))
            for line in stream:
                try:
                    record = json.loads(line)
                except (ValueError, UnicodeDecodeError):
                    continue
                if isinstance(record, dict) and expect in json.dumps(record, ensure_ascii=False):
                    return True
    return False


@attrs.frozen
class Probe:
    """Fresh session files, incomplete steps, and any fatal entrypoint failures."""

    sessions: tuple[Path, ...]
    failed_steps: tuple[str, ...]
    failures: tuple[str, ...]
    error: subprocess.SubprocessError | None = attrs.field(default=None, repr=False)


def _ends(session: Path, wait: str) -> int:
    count = 0
    for line in rows(session):
        if not isinstance(line, Record):
            continue
        data = line.data
        subtype = "compact_boundary" if wait == "compact" else "turn_duration"
        if data.get("type") == "system" and data.get("subtype") == subtype:
            count += 1
        # The print entrypoint can finish without writing interactive timing metadata.
        message = data.get("message")
        if (
            wait == "print"
            and data.get("type") == "assistant"
            and isinstance(message, dict)
            and not data.get("isApiErrorMessage")
            and message.get("model") != "<synthetic>"
            and message.get("stop_reason") in ("end_turn", "stop_sequence", "max_tokens")
        ):
            count += 1
    return count


def _interactive(
    args: list[str], workdir: Path, project: Path, steps: tuple[Step, ...]
) -> list[str]:
    pid, fd = pty.fork()
    if pid == 0:
        try:
            os.chdir(workdir)
            os.execve(
                args[0],
                [*args, "--allowedTools", ALLOWED_TOOLS],
                _own_env() | {"TERM": "xterm-256color"},
            )
        finally:
            os._exit(127)
    reaped = False

    def exited() -> bool:
        nonlocal reaped
        if not reaped:
            reaped = bool(os.waitpid(pid, os.WNOHANG)[0])
        return reaped

    def progress(step: Step) -> int:
        return sum(_ends(path, step.wait) for path in project.glob("*.jsonl"))

    failed: list[str] = []
    drain = threading.Thread(target=_drain, args=(fd, workdir / "probe-terminal.log"), daemon=True)
    try:
        fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", 50, 160, 0, 0))
        drain.start()
        _pause(15)  # Startup, the trust dialog (4 s) and MCP connections.
        for index, step in enumerate(steps):
            if exited():
                failed.extend(rest.name for rest in steps[index:])
                break
            offsets = _offsets(project) if step.expect else {}
            before = progress(step) if step.wait != "none" else 0
            try:
                _type(fd, step.keys)
            except OSError:
                failed.extend(rest.name for rest in steps[index:])
                break
            _pause(step.pause)
            if step.expect:
                deadline = time.monotonic() + EXPECT_TIMEOUT_S
                while not _observed(project, offsets, step.expect):
                    if exited() or time.monotonic() >= deadline:
                        failed.append(step.name)
                        break
                    _pause(0.5)
            if step.wait != "none":
                deadline = time.monotonic() + TURN_TIMEOUT_S
                while progress(step) <= before:
                    if exited() or time.monotonic() >= deadline:
                        failed.append(step.name)
                        break
                    _pause(1)
        deadline = time.monotonic() + 15
        while not exited() and time.monotonic() < deadline:
            _pause(1)
        if not exited():
            failed.append("exit")
    finally:
        if not exited():
            os.kill(pid, signal.SIGTERM)
            deadline = time.monotonic() + 3
            while not exited() and time.monotonic() < deadline:
                _pause(0.1)
            if not exited():
                os.kill(pid, signal.SIGKILL)
                os.waitpid(pid, 0)
        if drain.ident is not None:
            drain.join(timeout=5)
        os.close(fd)
    return list(dict.fromkeys(failed))


def probe(binary: Path, workdir: Path, extra: tuple[Step, ...]) -> Probe:
    """Drive both entrypoints and ensure each wrote a finished turn."""
    project = project_dir(workdir)
    if project.exists():
        raise FileExistsError("probe requires a fresh transcript directory")
    _prepare(workdir)
    args = _arguments(binary)
    failures: list[str] = []
    error = None
    failed = _interactive(args, workdir, project, (*STEPS, *extra, COMPACT, EXIT))
    interactive = set(project.glob("*.jsonl"))
    if not interactive or not all(_ends(p, "turn") for p in interactive):
        failures.append("No finished interactive turn")
    try:
        subprocess.run(
            [*args, "-p", "Reply with the single word: printed."],
            cwd=workdir,
            env=_own_env(),
            check=True,
            capture_output=True,
            timeout=TURN_TIMEOUT_S,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        error = exc
        failures.append("Print command failed")
    printed = set(project.glob("*.jsonl")) - interactive
    if not printed or not all(_ends(p, "print") for p in printed):
        failures.append("No finished print turn")
    sessions = tuple(sorted(interactive | printed))
    return Probe(sessions, tuple(failed), tuple(failures), error)
