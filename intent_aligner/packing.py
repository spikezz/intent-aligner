"""Replay chunks are independent so the browser can unpack them while reading the file."""

from __future__ import annotations

import base64
import json
import zlib
from collections import defaultdict
from collections.abc import Iterable
from itertools import batched, count
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from intent_aligner.replay import Attempt, Page

CALL_BLOCK = 64
LINE_CHUNK = 4096
type Kind = Literal["index", "lines", "details"]
type Chunk = tuple[Kind, str]

_COLUMNS = (
    "stage",
    "ask",
    "subject",
    "committed_before",
    "aggregate",
    "question",
    "review_round",
    "attempt",
    "verdict",
    "started",
    "ended",
    "origin",
    "tokens",
    "thinking_budget",
    "thinking_capped",
    "superseded",
    "graph_size",
    "expansion_round",
    "problem_count",
)


def _chunk(kind: Kind, data: object) -> Chunk:
    raw = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode()
    compressed = zlib.compress(raw, level=6, wbits=-15)
    return kind, base64.b64encode(compressed).decode("ascii")


def _operations(
    ids: list[int], sequence: list[int], latest: dict[tuple[int, int], int]
) -> list[int]:
    """Negative starts refer to finished lines in this block, even across prompt boundaries."""
    at = len(sequence)
    sequence.extend(ids)
    end = len(sequence)
    ops: list[int] = []
    while at < end:
        source = latest.get((sequence[at], sequence[at + 1])) if at + 1 < end else None
        if source is not None:
            limit = min(end - at, at - source)
            # A retry often repeats thousands of lines all the way to the end of the header.
            length = 2
            while length < limit:
                stop = min(length * 2, limit)
                if sequence[source + length : source + stop] != sequence[at + length : at + stop]:
                    while sequence[source + length] == sequence[at + length]:
                        length += 1
                    break
                length = stop
            ops.extend((-source - 1, length))
        else:
            length = 1
            while at + length < end and sequence[at + length] == sequence[at] + length:
                length += 1
            ops.extend((sequence[at], length))
        # A pair becomes eligible only once both of its lines have been emitted.
        for i in range(max(0, at - 1), at + length - 1):
            latest[sequence[i], sequence[i + 1]] = i
        at += length
    return ops


def pack(page: Page, *, calls: Iterable[Attempt] | None = None) -> list[Chunk]:
    """Allow a single pass over generated calls whose raw prompts would exceed available RAM."""
    columns: dict[str, list[object]] = {key: [] for key in _COLUMNS}
    dictionary: defaultdict[str, int] = defaultdict(count().__next__)
    details: list[Chunk] = []
    for block in batched(page.calls if calls is None else calls, CALL_BLOCK, strict=False):
        sequence: list[int] = []
        latest: dict[tuple[int, int], int] = {}
        rows = []
        previous = ""
        ids: list[int] = []
        for call in block:
            row = call.model_dump(mode="json", exclude={"prompt"})
            for key, column in columns.items():
                column.append(row.pop(key))
            if call.prompt != previous:
                previous = call.prompt
                ids = [dictionary[line] for line in previous.splitlines(keepends=True)]
            row["prompt"] = _operations(ids, sequence, latest)
            rows.append(row)
        details.append(_chunk("details", rows))
    index = page.model_dump(mode="json", exclude={"calls"})
    index.update(calls=columns, block_size=CALL_BLOCK, line_chunk_size=LINE_CHUNK)
    return [
        _chunk("index", index),
        *(_chunk("lines", lines) for lines in batched(dictionary, LINE_CHUNK, strict=False)),
        *details,
    ]
