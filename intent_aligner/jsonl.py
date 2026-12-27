"""Tolerant JSONL reading for agent transcripts that contain torn writes."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import attrs

_HEAD_CHARS = 300


@attrs.frozen(slots=True, auto_attribs=True, kw_only=True)
class Record:
    """A parsed line; `salvaged` marks a record recovered from behind a torn write."""

    line: int
    data: dict[str, Any]
    salvaged: bool
    part: int = 0


@attrs.frozen(slots=True, auto_attribs=True, kw_only=True)
class DamagedLine:
    """Leading characters of a line from which no record could be recovered."""

    line: int
    chars: int
    head: str
    kind: str
    part: int = 0

    @property
    def notice(self) -> str:
        """Describe the loss without exposing the fragment or the salvaged successor."""
        detail = f" ({self.kind})" if self.kind else ""
        return f"A record{detail} is missing here due to damage on line {self.line + 1}."


# A torn string must consume the remainder once, including escaped quotes.
_TOKEN = re.compile(r'"(?:[^"\\]++|\\.)*+"?|[{}\[\]]', re.S)
_VALUE = re.compile(r'\s*:\s*"([\w-]+)"')


def _damage(line: int, fragment: str) -> DamagedLine:
    fragment = _BAD_BYTE.sub("\ufffd", fragment)
    kind = role = ""
    depth = 0
    for token in _TOKEN.finditer(fragment):
        if token[0] in ("{", "["):
            depth += 1
        elif token[0] in ("}", "]"):
            depth -= 1
        elif token[0] in ('"type"', '"role"'):
            match = _VALUE.match(fragment, token.end())
            if match and token[0] == '"type"' and depth == 1:
                kind = match[1]
            if match and token[0] == '"role"' and depth <= 2 and match[1] in ("user", "assistant"):
                role = match[1]
    if role and kind in ("", "message"):
        kind = role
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
            recovered = [r.data for r in _objects(n, text) if isinstance(r, Record)]
            if not recovered:
                raise
            yield from recovered
            continue
        yield data


def read_jsonl(path: Path, *, byte_limit: int | None = None) -> Iterator[Record | DamagedLine]:
    """Yield every complete object in physical line order, with zero-based positions.

    Both CLIs can append a record after an interrupted write. Report the damaged
    prefix before the recovered record so the gap stays in chronological order.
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
                text = (clean or raw).decode("utf-8").strip()
                invalid = False
            except UnicodeDecodeError:
                text = (clean or raw).decode("utf-8", errors="surrogateescape").strip()
                invalid = True
            yield from _objects(line_no, text, clean != raw, invalid)


def _objects(
    line: int, text: str, salvaged: bool = False, invalid: bool = False
) -> Iterator[Record | DamagedLine]:
    start = part = 0
    while start < len(text):
        try:
            data, end = _DECODER.raw_decode(text, start)
            if not isinstance(data, dict) or (invalid and _BAD_BYTE.search(text, start, end)):
                raise ValueError("Expected a complete UTF-8 object")
        except ValueError:
            yield from _salvage(line, text[start:], part)
            return
        yield Record(line=line, part=part, data=data, salvaged=salvaged or part > 0)
        part += 1
        start = end
        while start < len(text) and text[start].isspace():
            start += 1


_DECODER = json.JSONDecoder(strict=False)
_BAD_BYTE = re.compile(r"[\udc80-\udcff]")


_OPEN = re.compile(r'\{\s*["}]')


def _salvage(line: int, text: str, part: int) -> Iterator[Record | DamagedLine]:
    """Only a contiguous suffix can distinguish complete records from nested fragments."""
    recovered: list[dict[str, Any]] = []
    end = start = 0
    for match in _OPEN.finditer(text, 1):
        offset = match.start()
        if offset < end:
            continue
        if recovered and text[end:offset].strip():
            recovered.clear()
        try:
            data, stop = _DECODER.raw_decode(text, offset)
        except ValueError:
            continue
        if _BAD_BYTE.search(text, offset, stop):
            continue
        if not recovered:
            start = offset
        recovered.append(data)
        end = stop
    if not recovered or text[end:].strip():
        yield _damage(line, text)
        return
    yield _damage(line, text[:start])
    for index, obj in enumerate(recovered, part):
        yield Record(line=line, part=index, data=obj, salvaged=True)
