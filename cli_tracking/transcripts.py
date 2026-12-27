"""Stable inputs for local and sandboxed checks of changing project stores."""

from __future__ import annotations

import tempfile
from collections.abc import Iterable, Iterator
from contextlib import contextmanager, suppress
from pathlib import Path

from intent_aligner.jsonl import DamagedLine, Record, read_jsonl


def rows(path: Path) -> Iterator[Record | DamagedLine]:
    """The CLI can prune a session between discovery and open."""
    with suppress(FileNotFoundError):
        yield from read_jsonl(path)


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
