"""Merge the files of one conversation into a single time-ordered JSONL."""

from __future__ import annotations

import hashlib
import heapq
import json
from collections.abc import Callable, Iterator, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import attrs

from intent_aligner.jsonl import DamagedLine, Record, read_jsonl

type Payload = Callable[[dict[str, Any]], dict[str, Any]]
CopyKey = Callable[[dict[str, Any]], str | None]


@attrs.frozen(slots=True, auto_attribs=True, kw_only=True)
class Source:
    """One input file; `label` is the provenance path written into merged records."""

    session_id: str
    path: Path
    label: str
    reader: Callable[[Path], Iterator[Record | DamagedLine]] = read_jsonl


@attrs.frozen(slots=True, auto_attribs=True, kw_only=True)
class SourceDamage:
    """A damaged line, tagged with the provenance label of its file."""

    label: str
    damaged: DamagedLine


@attrs.frozen(slots=True, auto_attribs=True, kw_only=True)
class MergeResult:
    """`records` counts written lines, including placeholders for lost records."""

    records: int
    copies_dropped: int
    salvaged: int
    damage: tuple[SourceDamage, ...]


def merge(
    sources: Sequence[Source], out: Path, copy_key: CopyKey | None, payload: Payload | None
) -> MergeResult:
    """Write all records of `sources` to `out`, ordered by timestamp.

    Originals are selected in source order before timestamp sorting because clocks
    can step backwards across a fork.
    """
    originals: dict[str, tuple[bytes, str]] = {}
    copies: set[tuple[int, int, int]] = set()
    if copy_key:
        if payload is None:
            raise ValueError("A copy key requires a payload comparison.")
        for index, source in enumerate(sources):
            for item in source.reader(source.path):
                if isinstance(item, Record) and (key := copy_key(item.data)) is not None:
                    where = f"{source.path}:{item.line + 1}" + (
                        f".{item.part}" if item.part else ""
                    )
                    if duplicate(originals, key, item.data, where, payload):
                        copies.add((index, item.line, item.part))
    damage: list[SourceDamage] = []
    records = copies_dropped = salvaged = 0

    streams = [_keyed(i, s, damage) for i, s in enumerate(sources)]
    with out.open("w", encoding="utf-8") as f:
        for stamp, index, record in heapq.merge(*streams, key=lambda item: (item[0], item[1])):
            source = sources[index]
            if isinstance(record, DamagedLine):
                marker = missing_record(record, source.session_id, source.label, stamp)
                f.write(json.dumps(marker) + "\n")
                records += 1
                continue
            if (index, record.line, record.part) in copies:
                copies_dropped += 1
                continue
            provenance = {
                "session": source.session_id,
                "file": source.label,
                "line": record.line,
                "salvaged": record.salvaged,
            }
            if record.part:
                provenance["part"] = record.part
            f.write(json.dumps({**record.data, "_merge": provenance}, ensure_ascii=False))
            f.write("\n")
            records += 1
            salvaged += record.salvaged

    return MergeResult(
        records=records, copies_dropped=copies_dropped, salvaged=salvaged, damage=tuple(damage)
    )


def missing_record(damage: DamagedLine, session: str, file: str, stamp: datetime) -> dict[str, Any]:
    """Give a missing source line a stable identity independent of its merged position."""
    return {
        "uuid": f"missing:{session}:{Path(file).stem}:{damage.line}",
        "timestamp": stamp.isoformat(),
        "_merge": {
            "session": session,
            "file": file,
            "line": damage.line,
            "salvaged": False,
            "missing": damage.notice,
        },
    }


def duplicate(
    originals: dict[str, tuple[bytes, str]],
    key: str,
    row: dict[str, Any],
    where: str,
    payload: Payload,
) -> bool:
    """Compare canonical JSON so that booleans and numbers remain distinct."""
    first = originals.get(key)
    try:
        data = payload(row)
    except (ValueError, KeyError) as error:
        locations = f"{where} and {first[1]}" if first else where
        raise ValueError(f"{locations} {error}") from error
    digest = hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).digest()
    if not first:
        originals[key] = digest, where
        return False
    if first[0] != digest:
        raise ValueError(f"{where} and {first[1]} have conflicting content for {key}.")
    return True


def _keyed(
    index: int, source: Source, damage: list[SourceDamage]
) -> Iterator[tuple[datetime, int, Record | DamagedLine]]:
    """Attach a monotonic sort key to each record of one file.

    The key is the running maximum timestamp, because heapq.merge needs sorted
    inputs and transcripts occasionally step back in time. Untimestamped rows
    (session-state lines) take the key of the next timestamped record so that a
    child's header rows do not jump ahead of its parent's history.
    """
    current: datetime | None = None
    waiting: list[Record | DamagedLine] = []
    for item in source.reader(source.path):
        if isinstance(item, DamagedLine):
            damage.append(SourceDamage(label=source.label, damaged=item))
        stamp = (
            (item.data.get("timestamp") or item.data.get("attachment", {}).get("timestamp"))
            if isinstance(item, Record)
            else None
        )
        if not isinstance(stamp, str):
            if current is None:
                waiting.append(item)
            else:
                yield current, index, item
            continue
        parsed = datetime.fromisoformat(stamp)
        current = parsed if current is None else max(current, parsed)
        for held in waiting:
            yield current, index, held
        waiting.clear()
        yield current, index, item
    if waiting and not any(isinstance(row, DamagedLine) for row in waiting):
        raise ValueError(f"{source.path} has no timestamped record; cannot place it in time.")
    for held in waiting:
        yield datetime.fromtimestamp(0, UTC), index, held
