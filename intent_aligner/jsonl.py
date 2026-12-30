"""Tolerant JSONL reading for agent transcripts that contain torn writes."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

import attrs

_HEAD_CHARS = 300


@attrs.frozen(slots=True, auto_attribs=True, kw_only=True)
class Record:
    """A parsed line; `salvaged` marks a record recovered from behind a torn write."""

    line: int
    data: dict[str, Any]
    salvaged: bool


@attrs.frozen(slots=True, auto_attribs=True, kw_only=True)
class DamagedLine:
    """Leading characters of a line from which no record could be recovered."""

    line: int
    chars: int
    head: str
    kind: str

    @property
    def notice(self) -> str:
        """Describe the loss without exposing the fragment or the salvaged successor."""
        detail = f" ({self.kind})" if self.kind else ""
        return f"A record{detail} is missing here due to damage on line {self.line + 1}."


def _damage(line: int, fragment: str) -> DamagedLine:
    match = re.search(r'"type"\s*:\s*"([\w-]+)"', fragment)
    kind = match[1] if match else ""
    if kind == "message" or not kind:
        role = re.search(r'"role"\s*:\s*"(user|assistant)"', fragment)
        if role:
            kind = role[1]
    return DamagedLine(line=line, chars=len(fragment), head=fragment[:_HEAD_CHARS], kind=kind)


def checkpoint_lines(path: Path, *, snapshot: bool = False) -> Iterator[bytes]:
    """Read physical JSON lines. A replay may see an unfinished write at EOF."""
    with path.open("rb") as stream:
        for line in stream:
            if snapshot and not line.endswith(b"\n"):
                try:
                    json.loads(line)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    return
            yield line


def journal_objects(path: Path) -> Iterator[dict[str, Any]]:
    """Recover a completed event appended immediately after an interrupted write."""
    for n, line in enumerate(checkpoint_lines(path, snapshot=True)):
        try:
            data = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError):
            text = line.decode("utf-8", errors="replace").strip()
            try:
                first, end = json.JSONDecoder().raw_decode(text)
                second = _loads(text[end:]) if isinstance(first, dict) else None
            except ValueError:
                second = None
            if second is not None:
                yield first
                yield second
                continue
            records = _salvage(n, text)
            recovered = next((r for r in records if isinstance(r, Record)), None)
            if recovered is None:
                raise
            data = recovered.data
        yield data


def read_jsonl(path: Path, *, byte_limit: int | None = None) -> Iterator[Record | DamagedLine]:
    """Yield one item per non-empty line (0-based line numbers).

    When the disk fills up, both CLIs leave a truncated record and append the next
    record to the same line (incident 2026-10-21). The trailing complete record is
    salvaged; the truncated prefix is reported as a DamagedLine before it.
    A byte limit gives multiple passes the same view of an append-only session.
    """
    with path.open("rb") as f:
        for line_no, raw in enumerate(f):
            if byte_limit is not None:
                if byte_limit <= 0:
                    return
                raw = raw[:byte_limit]
                byte_limit -= len(raw)
            raw = raw.rstrip(b"\r\n")
            if not raw:
                continue
            clean = raw.lstrip(b"\0")
            try:
                yield Record(
                    line=line_no, data=_loads(clean.decode("utf-8")), salvaged=clean != raw
                )
            except ValueError:  # covers UnicodeDecodeError and JSONDecodeError
                yield from _salvage(line_no, (clean or raw).decode("utf-8", errors="replace"))


def _loads(text: str) -> dict[str, Any]:
    # strict=False: Codex writes raw control characters inside strings.
    obj = json.loads(text, strict=False)
    if not isinstance(obj, dict):
        raise ValueError(f"expected a JSON object, got {type(obj).__name__}")
    # JSON object keys are always strings.
    return cast(dict[str, Any], obj)


def _salvage(line_no: int, text: str) -> Iterator[Record | DamagedLine]:
    start = text.find('{"', 1)
    while start != -1:
        try:
            data = _loads(text[start:])
        except ValueError:
            start = text.find('{"', start + 1)
            continue
        yield _damage(line_no, text[:start])
        yield Record(line=line_no, data=data, salvaged=True)
        return
    yield _damage(line_no, text)
