"""Check capture and repetition claims against complete Claude transcripts."""

from __future__ import annotations

import argparse
import tempfile
from collections import defaultdict
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from itertools import groupby
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

import attrs
from pydantic import BaseModel, ConfigDict

from cli_tracking.client import Client, Cut
from cli_tracking.transcripts import encode_line, record_lines, resolve, rows
from intent_aligner.claude_schema import SCHEMA, objects
from intent_aligner.jsonl import Record

type LeafPath = tuple[str | int, ...]
type Outcome = Literal["proven", "not proven", "not testable", "no occurrence"]
_ATTEMPTS = 4


class Findings(BaseModel):
    """Only field names and outcomes leave the comparison process."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    captured: dict[str, Outcome]
    repeats: dict[str, Outcome]
    free_text: tuple[str, ...]
    absent: frozenset[str]


def _leaves(value: Any) -> Iterator[tuple[LeafPath, str | float | int]]:
    if isinstance(value, dict | list):
        entries = value.items() if isinstance(value, dict) else enumerate(value)
        for key, child in entries:
            for path, leaf in _leaves(child):
                yield (key, *path), leaf
    elif isinstance(value, str | float | int):
        yield (), value


def _change(value: Any, path: LeafPath, marker: str, choice: str | None = None) -> Any:
    if path:
        copy = value.copy()
        key = path[0]
        copy[key] = _change(value[key], path[1:], marker, choice)
        return copy
    if choice is not None:
        return choice
    if isinstance(value, str):
        return value + " " + marker
    if isinstance(value, bool):
        return not value
    return value + 1


def _free_text(value: object) -> bool:
    return isinstance(value, str) and any(
        c.isspace() or (c.isalpha() and not c.isascii()) for c in value
    )


@attrs.frozen
class _Occurrence:
    path: Path
    line: int
    part: int
    position: int
    key: str
    leaf: LeafPath
    rank: int
    choices: tuple[str, ...] | None


@attrs.define
class _Samples:
    """Keep distinct object keys, treating list positions as interchangeable."""

    text: bool = False
    hits: list[_Occurrence] = attrs.Factory(list)

    def offer(self, hit: _Occurrence, text: bool) -> None:
        if self.text and not text:
            return
        if text and not self.text:
            self.hits.clear()
            self.text = True
        self.hits.append(hit)
        # Repeated deliveries often contribute an item only on their first appearance.
        self.hits.sort(key=lambda hit: hit.rank)
        del self.hits[_ATTEMPTS:]


@attrs.define
class _Evidence:
    captured: set[str]
    repeats: set[str]
    bookkeeping: set[str]
    client: Client
    seen: set[str] = attrs.Factory(set)
    free: set[str] = attrs.Factory(set)
    repeated: dict[str, Outcome] = attrs.Factory(dict)

    def _values(
        self, path: Path, shapes: set[str], wanted: dict[str, set[str]]
    ) -> Iterator[tuple[str, Record, int, tuple[str, ...], Any]]:
        for row in rows(path):
            if not isinstance(row, Record):
                continue
            for index, (shape, obj) in enumerate(objects(row.data)):
                if shape in shapes:
                    self.seen.add(shape)
                for key in wanted.get(shape, ()):
                    for concrete, raw in resolve(obj, key):
                        name = f"{shape}.{key}"
                        self.seen.add(name)
                        yield name, row, index, concrete, raw

    def sample(
        self, paths: Iterable[Path], shapes: set[str]
    ) -> dict[str, dict[LeafPath, _Samples]]:
        wanted: dict[str, set[str]] = defaultdict(set)
        for name in self.captured | self.repeats | self.bookkeeping:
            shape, key = name.split(".", 1)
            wanted[shape].add(key)
        samples: dict[str, dict[LeafPath, _Samples]] = defaultdict(dict)
        if not wanted and not shapes:
            return samples
        for path in paths:
            counts: dict[tuple[str, LeafPath, bool], int] = defaultdict(int)
            texts: tuple[str, ...] | None = None
            for name, row, index, concrete, raw in self._values(path, shapes, wanted):
                for leaf, value in _leaves(raw):
                    text = _free_text(value)
                    if name in self.captured:
                        # Only the path below the matched field distinguishes wildcard children.
                        route = tuple(0 if isinstance(k, int) else k for k in leaf)
                        slot = (name, route, text)
                        if counts[slot] < _ATTEMPTS:
                            shape, key = name.split(".", 1)
                            field = SCHEMA.root[shape].fields.get(".".join([key, *map(str, leaf)]))
                            rule = field.values if field else None
                            hit = _Occurrence(
                                path,
                                row.line,
                                row.part,
                                index,
                                concrete[0],
                                concrete[1:] + leaf,
                                counts[slot],
                                tuple(v for v in rule if v != value)
                                if isinstance(rule, list)
                                else None,
                            )
                            samples[name].setdefault(route, _Samples()).offer(hit, text)
                            counts[slot] += 1
                    elif text and isinstance(value, str):
                        if name in self.bookkeeping:
                            self.free.add(name)
                            break
                        if texts is None:
                            result = self.client.cut(path)
                            if result.failure:
                                if path.exists() and self.repeated.get(name) != "not proven":
                                    self.repeated[name] = "not testable"
                                continue
                            texts = tuple(" ".join(t.split()) for t in result.texts)
                        words = " ".join(value.split())
                        if words:
                            self.repeated.setdefault(name, "proven")
                            if not any(words in t for t in texts):
                                self.repeated[name] = "not proven"
        return samples


def _session(
    client: Client, path: Path, hits: list[_Occurrence], scratch: Path, require_marker: bool
) -> Outcome:
    # Freeze the file across comparisons. Both cuts need the same basename for generated IDs.
    copy = scratch / path.name
    with path.open("rb") as source:
        lines = list(source)
    with copy.open("wb") as stream:
        stream.writelines(lines)
    baseline = client.cut(copy)
    if baseline.failure:
        return "not testable"
    outcome: Outcome = "not testable"

    wanted = {h.line for h in hits}
    records = {}
    for line, group in record_lines(copy):
        if line in wanted:
            records[line] = group
            if len(records) == len(wanted):
                break

    def cut(row: Record) -> Cut:
        original = lines[row.line]
        lines[row.line] = encode_line(records[row.line])
        with copy.open("wb") as stream:
            stream.writelines(lines)
        lines[row.line] = original
        return client.cut(copy)

    for hit in hits:
        group = records.get(hit.line, [])
        if hit.part >= len(group):
            continue
        row = group[hit.part]
        _, obj = list(objects(row.data))[hit.position]
        original = obj[hit.key]
        marker = f"[capture-{uuid4().hex}]"
        for raw in (False, True):
            if raw:
                if "rendered" not in row.data or (obj is row.data and hit.key == "rendered"):
                    break
                rendered = row.data.pop("rendered")
            # Reserializing a salvaged record drops the torn prefix. Match that on both sides.
            before = cut(row) if raw or row.salvaged or len(group) > 1 else baseline
            if not before.failure:
                for choice in hit.choices if hit.choices is not None else (None,):
                    changed = _change(original, hit.leaf, marker, choice)
                    if changed == original:
                        continue
                    obj[hit.key] = changed
                    after = cut(row)
                    obj[hit.key] = original
                    if after.failure:
                        continue
                    outcome = "not proven"
                    if before.digest != after.digest and (
                        not require_marker
                        or any((choice or marker) in text for text in after.texts)
                    ):
                        return "proven"
            if raw:
                row.data["rendered"] = rendered
    return outcome


def _proves(client: Client, groups: list[_Samples]) -> Outcome:
    text = any(group.text for group in groups)
    outcomes: set[Outcome] = set()
    for group in groups:
        if text and not group.text:
            continue
        attempts: set[Outcome] = set()
        for path, hits in groupby(group.hits, key=lambda hit: hit.path):
            try:
                with tempfile.TemporaryDirectory() as directory:
                    result = _session(client, path, list(hits), Path(directory), text)
            except FileNotFoundError:
                if path.exists():
                    raise
                continue
            if result == "proven":
                if not text:
                    return result
                attempts = {result}
                break
            attempts.add(result)
        outcomes.update(attempts or {"no occurrence"})
    for status in ("not proven", "not testable", "no occurrence"):
        if status in outcomes:
            return status
    return "proven"


def check(
    probes: Iterable[Path],
    local: Iterable[Path],
    captured: set[str],
    bookkeeping: set[str],
    repeats: frozenset[str] = frozenset(),
    shapes: frozenset[str] = frozenset(),
    *,
    client: Client | None = None,
) -> Findings:
    """Require every free-text path, including paths found only in later sessions."""
    with (
        nullcontext(client) if client else Client() as cutters,
        ThreadPoolExecutor(max_workers=cutters.size) as pool,
    ):
        evidence = _Evidence(captured, set(repeats), bookkeeping, cutters)
        samples = evidence.sample(probes, set(shapes))
        for name, routes in evidence.sample(local, set(shapes)).items():
            for route, bucket in routes.items():
                first = samples[name].get(route)
                if first is None or (bucket.text and not first.text):
                    samples[name][route] = bucket
                elif first.text == bucket.text:
                    first.hits.extend(bucket.hits)
        outcomes: dict[str, Outcome] = {
            name: "not testable" if name in evidence.seen else "no occurrence" for name in captured
        }
        results = pool.map(lambda routes: _proves(cutters, list(routes.values())), samples.values())
        outcomes.update(zip(samples, results, strict=True))
    return Findings(
        captured=outcomes,
        repeats={n: evidence.repeated.get(n, "no occurrence") for n in repeats},
        free_text=tuple(sorted(evidence.free)),
        absent=(shapes | bookkeeping) - evidence.seen,
    )


def by_size(paths: Iterable[Path]) -> list[Path]:
    """Favor inexpensive sessions when more than one has a usable occurrence."""
    sizes = {}
    for path in paths:
        try:
            sizes[path] = path.stat().st_size
        except FileNotFoundError:
            continue
    return sorted(sizes, key=sizes.__getitem__)


def main() -> None:
    """Print evidence for every captured field in the installed schema."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+", metavar="PATH")
    paths: list[Path] = parser.parse_args().paths
    fields = {
        f"{shape}.{key}"
        for shape, definition in SCHEMA.root.items()
        for key, field in definition.fields.items()
        if field.handling == "captured"
    }
    findings = check((), by_size(paths), fields, set())
    for name, outcome in sorted(findings.captured.items()):
        print(f"{name}: {outcome}")


if __name__ == "__main__":
    main()
