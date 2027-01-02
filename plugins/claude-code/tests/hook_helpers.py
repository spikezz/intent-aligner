"""Synthetic Claude Code input and hook commands for both test environments."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path

import pytest

SESSION = "demo-session"
VERSION = "2.1.358"


def write_transcript(directory: Path, unknown: str | None = None) -> Path:
    path = directory / "transcript.jsonl"
    common = {"sessionId": SESSION, "version": VERSION}
    user = {
        **common,
        "type": "user",
        "timestamp": "2026-01-01T00:00:01Z",
        "uuid": "u1",
        "origin": {"kind": "human"},
        "message": {"role": "user", "content": "Rename the config file"},
    }
    with path.open("w", encoding="utf-8") as stream:
        stream.write(json.dumps(user) + "\n")
        if unknown:
            extra = {**common, "type": unknown, "timestamp": "2026-01-01T00:00:02Z", "uuid": "x1"}
            stream.write(json.dumps(extra) + "\n")
    return path


def payload(path: Path, event: str = "Stop") -> dict[str, str]:
    return {"session_id": SESSION, "transcript_path": str(path), "hook_event_name": event}


def write_hostile_modules(directory: Path, marker: Path) -> None:
    """Make an import from the untrusted directory leave evidence."""
    (directory / "intent_aligner").mkdir(parents=True)
    code = f"open({str(marker)!r}, 'w').close()\n"
    (directory / "json.py").write_text(code, encoding="utf-8")
    (directory / "intent_aligner/__init__.py").write_text(code, encoding="utf-8")


def command(plugin: Path, event: str) -> str:
    hooks = json.loads((plugin / "hooks/hooks.json").read_bytes())["hooks"]
    assert set(hooks) == {"Stop", "SessionEnd"}
    [group] = hooks[event]
    [action] = group["hooks"]
    assert action["type"] == "command"
    if event == "Stop":
        assert action["timeout"] == 60
    return str(action["command"])


def has_units(directory: Path) -> bool:
    return any(directory.glob("cuts/*/units.jsonl"))


def wait_for(complete: Callable[[], bool], timeout: float = 10) -> None:
    deadline = time.monotonic() + timeout
    while not complete():
        if time.monotonic() >= deadline:
            pytest.fail(f"Timed out after {timeout} seconds")
        time.sleep(0.02)
