"""Parts of a session too long for one graph: each part starts with new topics and the rules already registered.

A part is a slice of the merged file in its own directory, under the merged file's
name so that the platform prefix still picks the cutter, beside part.json, which says
which corpus lines it holds and which part came before. The corpus is never written;
a slice of a slice still names lines of the corpus file. A slice cut where the context
filled starts with the records the window of its first unit reaches back to: they are
context for the window and not units of the part.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from intent_aligner.claude_timeline import record_key
from intent_aligner.jsonl import Record, read_jsonl
from intent_aligner.store import Graph, StandingStore, load_standing
from intent_aligner.units import Item, Speech, codex_rows

PART_FILE = "part.json"
INITIAL_STANDING = "standing-start.yaml"


class Part(BaseModel):
    """Where a part's slice comes from; `previous` is the part whose standing rules this one inherits.

    `first_unit` is the record the part's units start at, None when they start at the first line.
    """

    model_config = ConfigDict(frozen=True)

    source: str
    first_line: int
    last_line: int
    first_unit: str | None
    previous: str | None
    cut: str


def part_of(merged: Path) -> Part | None:
    """The part `merged` is the slice of, None for a corpus file."""
    path = merged.parent / PART_FILE
    return Part.model_validate_json(path.read_text(encoding="utf-8")) if path.exists() else None


def initial_standing(merged: Path) -> StandingStore:
    """A later part must retain its starting registry even after it writes its own output."""
    part = part_of(merged)
    if part is None or part.previous is None:
        return StandingStore(graph=Graph(), spans=[])
    path = merged.parent / INITIAL_STANDING
    if not path.is_file():
        raise ValueError(f"{path} missing. Recut the session in a fresh output directory.")
    return load_standing(path)


def unit_start(merged: Path, items: Sequence[Item]) -> int:
    """The index of the part's first unit among `items`, the items of `merged`.

    Raises ValueError when that unit is not a speech: a part starts where a round starts.
    """
    part = part_of(merged)
    if part is None or part.first_unit is None:
        return 0
    start = next(
        (
            i
            for i, item in enumerate(items)
            if isinstance(item, Speech) and item.source.uuid == part.first_unit
        ),
        None,
    )
    if start is None:
        raise ValueError(
            f"The part {merged.parent} starts at {part.first_unit}, "
            "but a part must start where a round starts, at a speech; cut it again."
        )
    return start


def record_line(merged: Path, uuid: str) -> int:
    """Only Claude keys carry block suffixes. Codex IDs belong to the event or response."""
    if merged.name.startswith("codex-"):
        for line, item in codex_rows(merged):
            if item.source.uuid == uuid:
                return line
    else:
        record = re.sub(r"#(?:rule|push|speech|thinking)-\d+$", "", uuid)
        part = part_of(merged)
        offset = part.first_line - 1 if part else 0
        for entry in read_jsonl(merged):
            if not isinstance(entry, Record):
                if record.startswith("missing:") and record.endswith(
                    f":{merged.stem}:{offset + entry.line}"
                ):
                    return entry.line
                continue
            session = entry.data.get("sessionId", merged.stem)
            if record_key(entry.data, entry.line + offset, session) == record:
                return entry.line
    raise ValueError(f"No record {uuid} in {merged}; the items were read from another file.")


def write_part(
    merged: Path,
    begin: int,
    end: int | None,
    first_unit: str | None,
    directory: Path,
    previous: Path | None,
    cut: str,
    *,
    standing: Path | None = None,
) -> Path:
    """Copy lines [begin, end) of `merged` (0-based, None for the end) into `directory`.

    Returns the slice's path. A directory already holding the same part is kept, so a
    rerun cut at the same place goes on with it; one holding another part raises ValueError.
    """
    with merged.open("rb") as stream:
        lines = list(stream)
    stop = len(lines) if end is None else end
    parent = part_of(merged)
    offset = parent.first_line - 1 if parent else 0
    part = Part(
        source=parent.source if parent else str(merged.resolve()),
        first_line=offset + begin + 1,
        last_line=offset + stop,
        first_unit=first_unit,
        previous=str(previous) if previous else None,
        cut=cut,
    )
    slice_path = directory / merged.name
    existing = directory / PART_FILE
    if previous is not None and standing is None:
        raise ValueError("A continuation needs the standing store at the cut.")
    if existing.exists():
        if Part.model_validate_json(existing.read_text(encoding="utf-8")) != part:
            raise ValueError(f"{directory} already holds another part; choose another directory.")
        if standing is not None and initial_standing(slice_path) != load_standing(standing):
            raise ValueError(f"{directory} has different standing rules. Use a fresh directory.")
        return slice_path
    directory.mkdir(parents=True, exist_ok=True)
    if standing is not None:
        (directory / INITIAL_STANDING).write_bytes(standing.read_bytes())
    slice_path.write_bytes(b"".join(lines[begin:stop]))
    existing.write_text(part.model_dump_json(indent=1) + "\n", encoding="utf-8")
    return slice_path


def next_part_dir(directory: Path) -> Path:
    """The directory of the part cut off the end of `directory`'s part: part-1 -> part-1.1 -> part-1.2."""
    stem, dot, number = directory.name.rpartition(".")
    if dot and number.isdigit():
        return directory.with_name(f"{stem}.{int(number) + 1}")
    return directory.with_name(f"{directory.name}.1")
