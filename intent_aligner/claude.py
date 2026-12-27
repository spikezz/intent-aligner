"""Claude Code session discovery and fork grouping."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import attrs

from intent_aligner.claude_schema import unclassified
from intent_aligner.jsonl import DamagedLine, Record, read_jsonl


def aside_records(path: Path) -> Iterator[Record | DamagedLine]:
    """Keep the last side question and its reply, excluding the copied conversation."""
    exchange: list[Record] = []
    damage: list[DamagedLine] = []
    errors: list[str] = []
    for row in read_jsonl(path):
        if isinstance(row, DamagedLine):
            damage.append(row)
            continue
        record = row.data
        if unknown := unclassified(record):
            errors.extend(f"{path}:{row.line + 1} {problem}" for problem in unknown)
            continue
        content = record.get("message", {}).get("content")
        if (
            record.get("type") == "user"
            and not record.get("isMeta")
            and not record.get("isCompactSummary")
        ):
            if isinstance(content, list):
                if not content or any(
                    block["type"] not in ("text", "image", "document") for block in content
                ):
                    continue
                content = "\n".join(block["text"] for block in content if block["type"] == "text")
            question = re.sub(
                r"^<system-reminder[^>]*>.*?</system-reminder>\s*",
                "",
                content,
                count=1,
                flags=re.DOTALL,
            )
            if not question:
                continue
            message = {**record["message"], "content": question}
            exchange = [
                attrs.evolve(row, data={**record, "message": message, "isSidechain": False})
            ]
        elif exchange and record.get("type") == "assistant":
            blocks = [b for b in content if b["type"] in ("text", "thinking")]
            if blocks:
                message = {**record["message"], "content": blocks}
                exchange.append(attrs.evolve(row, data={**record, "message": message}))
    if errors:
        raise ValueError("\n".join(errors))
    selected: list[DamagedLine | Record] = [*damage, *exchange]
    yield from sorted(selected, key=lambda item: item.line)


CLAUDE_PROJECTS = Path.home() / ".claude" / "projects"


@attrs.frozen(slots=True, auto_attribs=True, kw_only=True)
class ClaudeSession:
    """A transcript plus its optional sidecar directory (subagents/, tool-results/)."""

    session_id: str
    transcript: Path
    sidecar_dir: Path | None


def session_at(transcript: Path) -> ClaudeSession:
    """Describe the session stored in `transcript`."""
    sidecar = transcript.with_suffix("")
    return ClaudeSession(
        session_id=transcript.stem,
        transcript=transcript,
        sidecar_dir=sidecar if sidecar.is_dir() else None,
    )


def find_session(prefix: str, projects: Path) -> ClaudeSession:
    """Resolve a session id prefix across all project directories."""
    matches = sorted(projects.glob(f"*/{prefix}*.jsonl"))
    if len(matches) != 1:
        raise ValueError(
            f"Claude session prefix {prefix!r} matched {len(matches)} transcripts under "
            f"{projects}: {[str(m) for m in matches]}. Use a longer prefix in sessions.yaml."
        )
    return session_at(matches[0])


def group_forks(seeds: Iterable[ClaudeSession], projects: Path) -> list[list[ClaudeSession]]:
    """A fork can start at any message retained from its parent."""
    selected = list(seeds)
    if not selected:
        return []
    known = {path.stem: session_at(path) for path in sorted(projects.glob("*/*.jsonl"))}
    known.update({s.session_id: s for s in selected})
    parent_of = {sid: sid for sid in known}
    first: dict[str, list[str]] = {}
    for sid, session in known.items():
        for item in read_jsonl(session.transcript):
            if (
                isinstance(item, Record)
                and item.data.get("type") in ("user", "assistant")
                and "uuid" in item.data
            ):
                first.setdefault(item.data["uuid"], []).append(sid)
                break
    for sid, session in known.items():
        for item in read_jsonl(session.transcript):
            if isinstance(item, Record) and item.data.get("type") in ("user", "assistant"):
                for child in first.get(item.data.get("uuid", ""), ()):
                    _union(parent_of, sid, child)
    groups: dict[str, list[ClaudeSession]] = {_root(parent_of, s.session_id): [] for s in selected}
    for sid, session in known.items():
        root = _root(parent_of, sid)
        if root in groups:
            groups[root].append(session)
    return [sorted(g, key=lambda s: _first_timestamp(s.transcript)) for g in groups.values()]


def copy_key(record: dict[str, Any]) -> str | None:
    """Identity of a record that a fork may have copied from its parent.

    Copies keep the uuid but differ in bookkeeping (sessionKind, zeroed usage), so
    uuid is the identity. Uuid-less session-state rows (ai-title, mode, ...) recur
    legitimately in every session and are never treated as copies; only verbatim
    file-history snapshots are.
    """
    if "uuid" in record:
        return f"uuid:{record['uuid']}"
    if record.get("type") == "file-history-snapshot":
        rest = {k: v for k, v in record.items() if k != "sessionId"}
        digest = hashlib.sha256(json.dumps(rest, sort_keys=True).encode()).hexdigest()
        return f"snapshot:{digest}"
    return None


def _first_timestamp(transcript: Path) -> str:
    for item in read_jsonl(transcript):
        if isinstance(item, Record) and (
            stamp := item.data.get("timestamp") or item.data.get("attachment", {}).get("timestamp")
        ):
            return str(stamp)
    raise ValueError(f"No timestamped record in {transcript}.")


def _root(parent_of: dict[str, str], sid: str) -> str:
    while parent_of[sid] != sid:
        sid = parent_of[sid]
    return sid


def _union(parent_of: dict[str, str], a: str, b: str) -> None:
    parent_of[_root(parent_of, a)] = _root(parent_of, b)
