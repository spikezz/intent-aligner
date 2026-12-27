"""Recheck the candidate cutter with read-only inputs inside the offline sandbox."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Self
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, model_validator

from cli_tracking.captured import Findings, by_size, check
from cli_tracking.cuts import Diagnostic, cut_errors
from cli_tracking.transcripts import encode_line, record_lines, resolve, visible
from intent_aligner.claude_schema import SCHEMA, objects
from intent_aligner.jsonl import Record
from intent_aligner.units import claude_units


class Request(BaseModel):
    """Names are relative to the read-only projects mount."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    probes: tuple[Path, ...]
    local: tuple[Path, ...]
    hidden: dict[Path, frozenset[int]]
    captured: frozenset[str]
    repeats: frozenset[str]
    bookkeeping: frozenset[str]
    shapes: frozenset[str]

    @model_validator(mode="after")
    def relative(self) -> Self:
        """Keep all transcript lookups under projects."""
        for path in (*self.probes, *self.local, *self.hidden):
            if path.is_absolute() or ".." in path.parts or path.suffix != ".jsonl":
                raise ValueError("invalid project path")
        return self


class Result(BaseModel):
    """Only filtered errors and field outcomes may cross this boundary."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    errors: tuple[Diagnostic, ...]
    strict: bool
    findings: Findings | None


def _break_enumeration(row: Record, token: str) -> str | None:
    for shape, obj in objects(row.data):
        definition = SCHEMA.root.get(shape)
        if definition is None:
            continue
        for key, field in definition.fields.items():
            if not isinstance(field.values, list):
                continue
            for path, _ in resolve(obj, key):
                parent = obj
                for part in path[:-1]:
                    parent = parent[part]
                parent[path[-1]] = token
                return f"{shape}.{key}: outside enumeration"
    return None


def _unknown(path: Path) -> bool | None:
    token = "unknown_" + uuid4().hex
    checked_names = False
    with path.open("rb") as source:
        lines = list(source)
    with tempfile.TemporaryDirectory() as directory:
        target = Path(directory) / path.name

        def rejected(expected: str) -> bool:
            with target.open("wb") as stream:
                stream.writelines(lines)
            try:
                list(claude_units(target))
            except ValueError as exc:
                return "unclassified" in str(exc).lower() and expected in str(exc)
            except Exception:
                return False
            return False

        for index, group in record_lines(path):
            for row in group:
                if "type" not in row.data:
                    continue
                if not checked_names:
                    lines.append(b"\n" + json.dumps({"type": token}).encode() + b"\n")
                    if not rejected(f"record:{token}: unknown shape"):
                        return False
                    lines.pop()
                    original = lines[index]
                    row.data[token] = True
                    lines[index] = encode_line(group)
                    if not rejected(f".{token}: unknown field"):
                        return False
                    del row.data[token]
                    lines[index] = original
                    checked_names = True
                if expected := _break_enumeration(row, token):
                    lines[index] = encode_line(group)
                    return rejected(expected)
    return None


def verify(request: Request, directory: Path) -> Result:
    """Check baseline cuts and unknown types, fields and enumeration values before accepting any proof."""
    probes = [directory / p for p in request.probes]
    local = [directory / p for p in request.local]
    hidden = {directory / p: lines for p, lines in request.hidden.items()}
    with visible(probes, hidden) as first, visible(local, hidden) as rest:
        paths = first + rest
        errors = cut_errors(paths)
        if errors:
            return Result(errors=tuple(e.public for e in errors), strict=True, findings=None)
        for path in paths:
            try:
                strict = _unknown(path)
            except FileNotFoundError:
                continue
            if strict is False:
                return Result(errors=(), strict=False, findings=None)
            if strict:
                break
        findings = check(
            first,
            by_size(rest),
            set(request.captured),
            set(request.bookkeeping),
            request.repeats,
            request.shapes,
        )
        return Result(errors=(), strict=True, findings=findings)


if __name__ == "__main__":
    request = Request.model_validate_json(sys.stdin.buffer.read())
    print(verify(request, Path(sys.argv[1])).model_dump_json())
