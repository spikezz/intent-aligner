"""Stable inputs for local and sandboxed checks of changing project stores."""

from __future__ import annotations

import json
import tempfile
from collections.abc import Iterable, Iterator
from contextlib import contextmanager, suppress
from itertools import groupby
from pathlib import Path
from typing import Any

from intent_aligner.jsonl import DamagedLine, Record, read_jsonl


def resolve(obj: dict[str, Any], field: str) -> Iterator[tuple[tuple[str, ...], Any]]:
    """Yield each concrete key path and value matching a schema field."""
    key, _, tail = field.partition(".")
    for child in obj if key == "*" else (key,):
        if child not in obj:
            continue
        value = obj[child]
        if not tail:
            yield (child,), value
        elif isinstance(value, dict):
            for path, leaf in resolve(value, tail):
                yield (child, *path), leaf


def rows(path: Path) -> Iterator[Record | DamagedLine]:
    """The CLI can prune a session between discovery and open."""
    with suppress(FileNotFoundError):
        yield from read_jsonl(path)


def record_lines(path: Path) -> Iterator[tuple[int, list[Record]]]:
    """Keep adjacent objects together when changing a single recovered record."""
    records = (r for r in rows(path) if isinstance(r, Record))
    for line, group in groupby(records, key=lambda row: row.line):
        yield line, list(group)


def encode_line(records: list[Record]) -> bytes:
    """Preserve the other objects on the physical line."""
    return b"".join(json.dumps(r.data, separators=(",", ":")).encode() for r in records) + b"\n"


@contextmanager
def visible(
    paths: Iterable[Path], hidden: dict[Path, frozenset[int]]
) -> Iterator[tuple[Path, ...]]:
    """Withhold only the affected rows so other changes in the same file can proceed."""
    with tempfile.TemporaryDirectory() as directory:
        result = []
        for index, path in enumerate(paths):
            if not path.is_file() or path.is_symlink():
                continue
            if path not in hidden:
                result.append(path)
                continue
            copy = Path(directory) / str(index) / path.name
            copy.parent.mkdir()
            with suppress(FileNotFoundError), path.open("rb") as source, copy.open("wb") as target:
                for line, raw in enumerate(source):
                    target.write(b"\n" if line in hidden[path] else raw)
                result.append(copy)
        yield tuple(result)
