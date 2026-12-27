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
from cli_tracking.transcripts import rows, visible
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


def _unknown(path: Path) -> bool | None:
    row = next(
        (entry for entry in rows(path) if isinstance(entry, Record) and "type" in entry.data), None
    )
    if row is None:
        return None
    with path.open("rb") as source:
        lines = list(source)
    with tempfile.TemporaryDirectory() as directory:
        for index in range(2):
            token = "unknown_" + uuid4().hex
            target = Path(directory) / f"check-{index}.jsonl"
            with target.open("wb") as stream:
                if index == 0:
                    stream.writelines(lines)
                    stream.write(b"\n" + json.dumps({"type": token}).encode() + b"\n")
                else:
                    lines[row.line] = json.dumps({**row.data, token: True}).encode() + b"\n"
                    stream.writelines(lines)
            try:
                list(claude_units(target))
            except ValueError as exc:
                if "unclassified" not in str(exc).lower() or token not in str(exc):
                    return False
            except Exception:
                return False
            else:
                return False
    return True


def verify(request: Request, directory: Path) -> Result:
    """Check baseline cuts and both unknown-data controls before accepting any proof."""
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
