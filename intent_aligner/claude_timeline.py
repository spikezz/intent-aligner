"""Session-local lookahead for Claude transcripts and their slices."""

from __future__ import annotations

import re
from bisect import bisect_right
from collections import defaultdict
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import attrs

from intent_aligner.claude_relay import deliveries
from intent_aligner.claude_schema import unclassified
from intent_aligner.jsonl import DamagedLine, read_jsonl
from intent_aligner.merge import missing_record
from intent_aligner.units import INTERRUPT_MARKERS

type Row = dict[str, Any]
EPOCH = datetime.fromtimestamp(0, UTC)


def record_key(record: Row, line: int, session: str) -> str:
    """Identify a row without a UUID by its original session and physical line."""
    if "uuid" in record:
        return str(record["uuid"])
    provenance = record.get("_merge", {})
    return f"{record['type']}:{provenance.get('session', session)}:{provenance.get('line', line)}"


def _normalized(text: str) -> str:
    peer = re.search(
        r"<(?:cross-session-message|agent-message)\b[^>]*>(.*?)</(?:cross-session-message|agent-message)>",
        text,
        re.S,
    )
    return " ".join((peer[1] if peer else text).split())


def _texts(content: str | list[Row]) -> Iterator[str]:
    if isinstance(content, str):
        yield content
    else:
        for block in content:
            if block.get("type") == "text":
                yield block["text"]


def local_command(text: str) -> str | None:
    """Recover a command name and arguments from CLI markup."""
    name = re.search(r"<command-name>(.*?)</command-name>", text, re.S)
    if not name:
        return None
    args = re.search(r"<command-args>(.*?)</command-args>", text, re.S)
    return f"{name[1]} {args[1] if args else ''}".rstrip()


@attrs.frozen
class Queued:
    """One enqueue, including empty slots needed for positional removals."""

    line: int
    text: str


@attrs.define
class Timeline:
    """Decisions which depend on later records in a single session."""

    first_stamp: str = ""
    last_stamp: str = ""
    file_pattern: re.Pattern[str] | None = None
    _files: set[str] = attrs.Factory(set)
    feedback: list[str] = attrs.Factory(list)
    system_text: list[str] = attrs.Factory(list)
    queued_next: set[int] = attrs.Factory(set)
    skipped: set[int] = attrs.Factory(set)
    repeated_stops: set[int] = attrs.Factory(set)
    repeated_ids: set[str] = attrs.Factory(set)
    commands: dict[int, str] = attrs.Factory(dict)
    queue: dict[int, list[tuple[str, bool]]] = attrs.Factory(dict)
    _operations: list[tuple[int, str, str]] = attrs.Factory(list)
    _delivered: dict[str, list[int]] = attrs.Factory(dict)
    _previous_user: int | None = None
    _stopped: bool = False
    _unknown: tuple[int, str] | None = None
    _attachments: dict[str, list[int]] = attrs.Factory(dict)

    def _seen(self, text: str, line: int, *, attachment: bool = False) -> None:
        # A delivery can combine separate enqueues. Keep the sender in each matching key.
        keys = {_normalized(text)}
        if text.lstrip().startswith("<channel "):
            keys.update(_normalized(part.raw) for part in deliveries(text))
        for key in keys:
            self._delivered.setdefault(key, []).append(line)
            if attachment:
                self._attachments.setdefault(key, []).append(line)
        if text.startswith(("<command-name>", "<command-message>")) and (
            command := local_command(text)
        ):
            self._delivered.setdefault(_normalized(command), []).append(line)
        if text.startswith("<bash-input>"):
            command = "! " + text.removeprefix("<bash-input>").partition("</bash-input>")[0]
            self._delivered.setdefault(_normalized(command), []).append(line)
        if text.lstrip().startswith("Stop hook feedback"):
            self.feedback.append(text)

    def _next_delivery(self, q: Queued, line: int, op: str) -> int:
        index = self._attachments if op == "remove" else self._delivered
        lines = index.get(_normalized(q.text), [])
        pos = bisect_right(lines, line)
        return lines[pos] if pos < len(lines) else 2**63

    def _queue_exits(self) -> Iterator[tuple[int, Queued, bool]]:
        pending: list[Queued] = []
        for line, op, text in self._operations:
            if op == "enqueue":
                pending.append(Queued(line, text))
            elif op == "popAll" and not text:
                for q in pending:
                    yield line, q, False
                pending.clear()
            elif op in ("dequeue", "remove", "popAll"):
                if not pending:
                    continue
                # A stale draft can precede a later submission that was actually delivered.
                # Prefer explicit text, then the next matching delivery, then FIFO.
                index = next((i for i, q in enumerate(pending) if text and q.text == text), 0)
                if op in ("dequeue", "remove") and not text and len(pending) > 1:
                    index = min(
                        range(len(pending)), key=lambda i: self._next_delivery(pending[i], line, op)
                    )
                    if op == "dequeue" and index:
                        for stale in pending[:index]:
                            yield stale.line, stale, False
                        del pending[:index]
                        index = 0
                yield line, pending.pop(index), op == "remove"
            else:
                raise ValueError(f"Unknown queue operation {op!r} at line {line}.")
        for q in pending:
            yield q.line, q, False

    def visit(self, row: Row, line: int) -> None:
        """Index deliveries and their duplicates without retaining full transcripts."""
        if not self.first_stamp and row.get("timestamp"):
            self.first_stamp = row["timestamp"]
        kind = row["type"]
        if kind == "queue-operation":
            self._operations.append((line, row["operation"], row.get("content") or ""))
        elif kind == "attachment":
            a = row["attachment"]
            if a["type"] == "file":
                self._files.add(a["filename"])
            elif a["type"] == "queued_command":
                for text in _texts(a["prompt"]):
                    self._seen(text, line, attachment=True)
            elif a["type"] == "goal_status":
                self._seen("/goal " + a["condition"], line)
        elif kind == "user":
            if self._previous_user is not None and row.get("promptSource") == "queued":
                self.queued_next.add(self._previous_user)
            for text in _texts(row["message"]["content"]):
                if self._stopped and text in INTERRUPT_MARKERS:
                    self.repeated_stops.add(line)
                self._seen(text, line)
            self._previous_user = line
            self._stopped = row.get("toolCallEnded") == "stopped_during_run"
        elif kind == "last-prompt":
            prompt = row.get("lastPrompt") or ""
            if prompt.startswith("! "):
                self.commands[line] = prompt
        elif kind == "system":
            text = row.get("content") or ""
            if row["subtype"] not in ("away_summary", "turn_duration"):
                self.system_text.extend(s for s in (text, row.get("apiRefusalExplanation")) if s)
            if row["subtype"] == "local_command":
                self._seen(text, line)
            if row["subtype"] == "informational":
                if text.startswith("Unknown command:"):
                    self.commands[line] = text.partition(":")[2].strip()
                    self._unknown = line, self.commands[line]
                elif text.startswith("Args from unknown skill:"):
                    args = text.partition(":")[2].strip()
                    if self._unknown and self._unknown[0] == line - 1:
                        prev, name = self._unknown
                        self.commands[prev] = f"{name} {args}"
                        self.skipped.add(line)
                    else:
                        self.commands[line] = args
                if line in self.commands:
                    self._seen(self.commands[line], line)

    def finish(self) -> None:
        """Resolve drafts and shell lines after all possible deliveries are known."""
        if self._files:
            paths = map(re.escape, sorted(self._files, key=len, reverse=True))
            self.file_pattern = re.compile("(?:" + "|".join(paths) + r")(?![\w./-])")
        seen_shell: set[str] = set()
        for line, text in list(self.commands.items()):
            key = _normalized(text)
            if text.startswith("! "):
                if key in self._delivered or key in seen_shell:
                    del self.commands[line]
                seen_shell.add(key)
        for line, q, removed in self._queue_exits():
            key = _normalized(q.text)
            if not key or (key in self._delivered and self._delivered[key][-1] > q.line):
                continue
            for part in deliveries(q.text):
                lines = self._delivered.get(_normalized(part.raw))
                if not lines or lines[-1] <= q.line:
                    self.queue.setdefault(line, []).append((part.raw, removed))


def scan(path: Path, byte_limit: int) -> dict[str, Timeline]:
    """Fail on all unknown shapes and fields together, before emitting any items."""
    sessions = defaultdict[str, Timeline](Timeline)
    missing: dict[str, None] = {}
    seen: set[tuple[str, str]] = set()
    for entry in read_jsonl(path, byte_limit=byte_limit):
        if isinstance(entry, DamagedLine):
            continue
        row = entry.data
        provenance = row.get("_merge")
        source_session = path.stem
        if (
            isinstance(provenance, dict)
            and {"session", "file", "line", "salvaged"} <= provenance.keys()
        ):
            source_session = provenance["session"]
            del row["_merge"]
            if "missing" in provenance and row.keys() == {"timestamp", "uuid"}:
                continue
        if not isinstance(row.get("type"), str):
            missing[f"line {entry.line} has no record type"] = None
        unknown = unclassified(row)
        if unknown:
            missing.update(dict.fromkeys(unknown))
            continue
        if "madeBy" in row and row["madeBy"] != "model":
            raise ValueError(f"{path}:{entry.line} unexpected madeBy, check the author.")
        session = row.get("sessionId", source_session)
        timeline = sessions[session]
        if "uuid" in row:
            key = (session, row["uuid"])
            if key in seen:
                timeline.repeated_ids.add(row["uuid"])
            seen.add(key)
        timeline.visit(row, entry.line)
    if missing:
        raise ValueError(
            f"{path} has unclassified Claude data: {', '.join(missing)}. See docs/public/cli-tracking.md."
        )
    for session in sessions.values():
        session.finish()
    return sessions


def timeline_rows(
    path: Path, sessions: dict[str, Timeline], byte_limit: int, offset: int = 0
) -> Iterator[tuple[int, Row, Timeline]]:
    """Supply stable provenance for undated state rows, damage and slices."""
    session = next(iter(sessions), path.stem)
    timeline = sessions[session]
    stamp = timeline.last_stamp or timeline.first_stamp or EPOCH.isoformat()
    for entry in read_jsonl(path, byte_limit=byte_limit):
        line = entry.line + offset
        if isinstance(entry, DamagedLine):
            row = missing_record(
                attrs.evolve(entry, line=line), session, path.name, datetime.fromisoformat(stamp)
            )
        else:
            row = entry.data
        provenance = row.get("_merge", {})
        session = row.get("sessionId", provenance.get("session", path.stem))
        timeline = sessions[session]
        if "timestamp" in row:
            timeline.last_stamp = row["timestamp"]
            stamp = row["timestamp"]
        else:
            row["timestamp"] = timeline.last_stamp or timeline.first_stamp or EPOCH.isoformat()
        row["sessionId"] = session
        row["uuid"] = record_key(row, line, session)
        yield line, row, timeline
