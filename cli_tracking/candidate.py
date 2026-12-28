"""Recheck the candidate cutter with read-only inputs inside the offline sandbox."""

from __future__ import annotations

import sys
import tempfile
from collections.abc import Iterator
from contextlib import suppress
from pathlib import Path
from typing import Any, Literal, Self
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, model_validator

from cli_tracking.captured import Findings, by_size, check
from cli_tracking.client import Client, Failure
from cli_tracking.cuts import cut_errors
from cli_tracking.transcripts import encode_line, record_lines, resolve, visible
from intent_aligner.claude_schema import SCHEMA, nested_objects, objects
from intent_aligner.jsonl import Record


class Request(BaseModel):
    """Names are relative to the read-only projects mount."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    probes: tuple[Path, ...]
    local: tuple[Path, ...]
    sizes: dict[Path, int]
    started_ns: int
    hidden: dict[Path, frozenset[int]]
    captured: frozenset[str]
    repeats: frozenset[str]
    bookkeeping: frozenset[str]
    shapes: frozenset[str]

    @model_validator(mode="after")
    def relative(self) -> Self:
        """Keep all transcript lookups under projects."""
        paths = set(self.probes) | set(self.local)
        if (
            self.sizes.keys() != paths
            or not self.hidden.keys() <= paths
            or any(size < 0 for size in self.sizes.values())
        ):
            raise ValueError("invalid project inventory")
        for path in paths:
            if path.is_absolute() or ".." in path.parts or path.suffix != ".jsonl":
                raise ValueError("invalid project path")
        return self


type Kind = Literal["field", "nested", "value", "type"]


class Control(BaseModel):
    """Identify a failed control without exporting the mutation or error text."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    kind: Kind
    shape: str


class Result(BaseModel):
    """Only filtered errors and field outcomes may cross this boundary."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    errors: tuple[str, ...]
    control: Control | None = None
    findings: Findings | None


_ENUMS = {
    shape: [key for key, field in spec.fields.items() if isinstance(field.values, list)]
    for shape, spec in SCHEMA.root.items()
}


def _trials(
    shape: str, obj: dict[str, Any], token: str, seen: set[str]
) -> Iterator[tuple[Kind, dict[str, Any], str, str]]:
    if shape not in seen:
        seen.add(shape)
        yield "field", obj, token, f"{shape}.{token}: unknown field"
    category = shape.partition(":")[0]
    if category in ("record", "attachment", "system", "block") and category not in seen:
        seen.add(category)
        key = "subtype" if category == "system" else "type"
        yield "type", obj, key, f"{shape.rpartition(':')[0]}:{token}: unknown shape"
    for prefix, parent in nested_objects(shape, obj):
        name = f"{shape}.{prefix}"
        if name not in seen:
            seen.add(name)
            yield "nested", parent, token, f"{name}.{token}: unknown field"
    for field in _ENUMS.get(shape, ()):
        name = f"{shape}.{field}"
        if name in seen:
            continue
        for path, _ in resolve(obj, field):
            seen.add(name)
            target = obj
            for part in path[:-1]:
                target = target[part]
            # The schema deliberately omits offending values from its messages.
            yield "value", target, path[-1], f"{name}: outside enumeration"
            break


def _detected(error: Failure, expected: str) -> bool:
    return (
        error.kind == "ValueError"
        and "unclassified" in error.message.lower()
        and expected in error.message
    )


def _mutations(
    path: Path, seen: set[str], token: str
) -> Iterator[tuple[Control, str, Record, list[Record]]]:
    for _, group in record_lines(path):
        for row in group:
            if "type" not in row.data:
                continue
            for shape, obj in objects(row.data):
                for kind, parent, key, expected in _trials(shape, obj, token, seen):
                    original = parent.get(key)
                    parent[key] = token
                    yield Control(kind=kind, shape=shape), expected, row, group
                    if key == token:
                        del parent[key]
                    else:
                        parent[key] = original


def _unknown(client: Client, paths: tuple[Path, ...]) -> Control | None:
    seen: set[str] = set()
    token = "unknown_" + uuid4().hex
    with tempfile.TemporaryDirectory() as directory:
        for path in paths:
            target = Path(directory) / path.name
            with suppress(FileNotFoundError):
                for control, expected, row, group in _mutations(path, seen, token):
                    target.write_bytes(encode_line([row]))
                    error = client.cut(target).failure
                    if error and not _detected(error, expected):
                        # A single record can lack a preceding tool call or delivery.
                        with path.open("rb") as source, target.open("wb") as stream:
                            for line, raw in enumerate(source):
                                stream.write(encode_line(group) if line == row.line else raw)
                        error = client.cut(target).failure
                    if not error or not _detected(error, expected):
                        return control
    return None


def verify(request: Request, directory: Path) -> Result:
    """Check all baseline cuts and controls before accepting any proof."""
    probes = [directory / p for p in request.probes]
    local = [directory / p for p in request.local]
    hidden = {directory / p: lines for p, lines in request.hidden.items()}
    sizes = {directory / p: size for p, size in request.sizes.items()}
    with (
        visible(probes, hidden, sizes, request.started_ns) as first,
        visible(local, hidden, sizes, request.started_ns) as rest,
        Client() as client,
    ):
        paths = (*first, *rest)
        errors = cut_errors(paths, client=client)
        if errors:
            return Result(errors=tuple(e.public for e in errors), findings=None)
        if control := _unknown(client, paths):
            return Result(errors=(), control=control, findings=None)
        findings = check(
            first,
            by_size(rest),
            set(request.captured),
            set(request.bookkeeping),
            request.repeats,
            request.shapes,
            client=client,
        )
        return Result(errors=(), findings=findings)


if __name__ == "__main__":
    request = Request.model_validate_json(sys.stdin.buffer.read())
    print(verify(request, Path(sys.argv[1])).model_dump_json())
