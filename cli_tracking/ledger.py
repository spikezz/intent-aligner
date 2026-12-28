"""Incremental, additive inventory of Claude Code transcript formats."""

from __future__ import annotations

import getpass
import json
import re
import socket
from collections.abc import Iterable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import attrs
from pydantic import BaseModel, ConfigDict, Field

from cli_tracking.config import Version, write_atomic
from cli_tracking.transcripts import resolve, rows
from intent_aligner.claude_schema import (
    SCHEMA,
    Classification,
    Schema,
    Shape,
    Structural,
    _violation,
    nested_objects,
    objects,
    unclassified,
)
from intent_aligner.jsonl import DamagedLine

type Shapes = dict[str, set[str]]
_VERSION = re.compile(r"[0-9]+\.[0-9]+\.[0-9]+")
PUBLIC_VALUE = re.compile(r"[a-z][a-z0-9_-]{0,39}")


_EMAIL = re.compile(r"[\w.%+-]+@[\w.-]+\.[a-zA-Z]{2,}")
_UUID = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", re.I)
_FIELD = re.compile(r"[a-zA-Z_][a-zA-Z_0-9-]*")


def probe_sample(value: object) -> str:
    """Scrub machine identifiers before truncating a synthetic sample."""
    text = json.dumps(value, ensure_ascii=False)
    text = _EMAIL.sub("<email>", text)
    text = _UUID.sub("<uuid>", text)
    labels = {
        str(Path.home()): "<home>",
        getpass.getuser(): "<login>",
        socket.gethostname(): "<host>",
    }
    # A host name can include the login. Replace the longest matches in one pass.
    identifiers = sorted(filter(None, labels), key=len, reverse=True)
    pattern = "|".join(re.escape(s) for s in identifiers)
    text = re.sub(pattern, lambda match: labels[match[0]], text)
    return text[:500]


def version_key(version: str) -> tuple[int, ...]:
    """Compare releases numerically and reject non-release directory names."""
    if not _VERSION.fullmatch(version):
        raise ValueError("expected a numeric CLI release")
    return tuple(map(int, version.split(".")))


def public_shape(name: str) -> bool:
    """Check the entire discriminator, even if it contains additional colons."""
    return name == "reportPointer" or bool(
        PUBLIC_VALUE.fullmatch(name.split(":", 2 if name.startswith("block:") else 1)[-1])
    )


def _public_name(name: str) -> bool:
    shape, *path = name.split(".")
    return public_shape(shape) and all(key == "*" or _FIELD.fullmatch(key) for key in path)


def declaration(schema: Schema, name: str) -> Shape | Classification | None:
    """Lookup a shape or its complete field path without evaluating a value rule."""
    shape, _, field = name.partition(".")
    definition = schema.root.get(shape)
    return definition.fields.get(field) if definition and field else definition


def _extend(target: Shapes, additions: Shapes) -> None:
    for name, fields in additions.items():
        target.setdefault(name, set()).update(fields)


def _describe(shape: str, field: str, value: object, synthetic: bool) -> dict[str, object]:
    result: dict[str, object] = {"type": type(value).__name__}
    if isinstance(value, str | list | dict):
        result["length"] = len(value)
    if (
        isinstance(value, str)
        and (
            synthetic
            or field in ("type", "subtype")
            or (
                isinstance(spec := declaration(SCHEMA, f"{shape}.{field}"), Classification)
                and isinstance(spec.values, list)
            )
        )
        and not field.lower().endswith("id")
        and PUBLIC_VALUE.fullmatch(value)
    ):
        result["value"] = value
    return result


def _fields(shape: str, obj: dict[str, Any]) -> Iterator[tuple[str, Any]]:
    yield "", obj
    yield from obj.items()
    for prefix, parent in nested_objects(shape, obj):
        for key, value in parent.items():
            yield f"{prefix}.{key}", value


def _example(
    entries: list[tuple[str, dict[str, Any]]], name: str, reason: str, synthetic: bool
) -> str:
    shape, _, key = name.partition(".")
    matches = [obj for kind, obj in entries if kind == shape]
    if not key:
        return _sample_value(shape, "", matches[0], synthetic, reason == "unknown shape")
    values = [value for obj in matches for _, value in resolve(obj, key)]
    value = values[0]
    # The parser names the field, but repeated blocks and wildcard paths can have several values.
    if len(values) > 1 and isinstance(field := declaration(SCHEMA, name), Classification):
        value = next((v for v in values if _violation(v, field.values) == reason), value)
    return _sample_value(shape, key, value, synthetic, reason == "unknown field")


def _sample_value(shape: str, key: str, value: Any, synthetic: bool, raw: bool) -> str:
    if synthetic and raw:
        return probe_sample(value)
    description = (
        _describe(shape, key, value, synthetic)
        if key
        else {k: _describe(shape, k, v, synthetic) for k, v in value.items()}
    )
    return probe_sample(description) if synthetic else json.dumps(description)[:500]


@attrs.define
class Observation:
    """One scan. Only safe samples cross the boundary to a report."""

    versions: dict[str, Shapes] = attrs.Factory(dict)
    samples: dict[str, dict[str, str]] = attrs.Factory(dict)
    classified: dict[str, str] = attrs.Factory(dict)
    local_types: dict[str, Shapes] = attrs.Factory(dict)
    files: int = 0
    records: int = 0
    unreadable: int = 0
    private_names: set[str] = attrs.Factory(set)
    manual: set[str] = attrs.Factory(set)
    unresolved: set[Path] = attrs.Factory(set)
    hidden: dict[Path, frozenset[int]] = attrs.Factory(dict)
    earliest: dict[str, str] = attrs.Factory(dict)

    def scan(
        self,
        paths: Iterable[Path],
        *,
        synthetic: bool = False,
        sizes: dict[Path, int] | None = None,
    ) -> None:
        """Assign unversioned records to the preceding release or the first later one."""
        for path in paths:
            self.files += 1
            pending: Shapes = {}
            current = pending
            pending_types: Shapes = {}
            types = pending_types
            hidden: set[int] = set()
            for line in rows(path, sizes[path] if sizes is not None else None):
                if isinstance(line, DamagedLine):
                    self.unreadable += 1
                    continue
                self.records += 1
                version = line.data.get("version")
                if isinstance(version, str) and _VERSION.fullmatch(version):
                    current = self.versions.setdefault(version, {})
                    if not synthetic:
                        types = self.local_types.setdefault(version, {})
                        if pending_types:
                            _extend(types, pending_types)
                            pending_types.clear()
                    if pending:
                        _extend(current, pending)
                        pending.clear()
                if not self._sample(path, line.data, current, None if synthetic else types):
                    hidden.add(line.line)
            if hidden:
                self.hidden[path] = frozenset(hidden)
            if pending_types:
                _extend(self.local_types.setdefault("unknown", {}), pending_types)

    def _sample(
        self, path: Path, record: dict[str, Any], current: Shapes, types: Shapes | None
    ) -> bool:
        """Check each record once, even when every key appeared earlier."""
        issues = unclassified(record)
        problems = [problem.rsplit(": ", 1) for problem in issues]
        entries = list(objects(record))
        private = set()
        for shape, obj in entries:
            if not public_shape(shape):
                private.add(shape)
            else:
                private.update(f"{shape}.{key}" for key in obj if not _FIELD.fullmatch(key))
                for prefix, parent in nested_objects(shape, obj):
                    private.update(
                        f"{shape}.{prefix}.{key}" for key in parent if not _FIELD.fullmatch(key)
                    )
        if not private:
            private.update(name for name, _ in problems if not _public_name(name))
        if private:
            self.private_names.update(private)
            return False

        if manual := {issue for issue in issues if isinstance(issue, Structural)}:
            self.manual.update(manual)
            return False
        if problems:
            self.unresolved.add(path)
        synthetic = types is None
        for name, reason in problems:
            samples = self.samples.setdefault(name, {})
            self.classified.pop(name, None)
            if reason not in samples:
                samples[reason] = _example(entries, name, reason, synthetic)

        # A parent object from the probe can also contain the offending value.
        raw = all(why in ("unknown field", "unknown shape") for _, why in problems)
        for shape, obj in entries:
            fields = current.setdefault(shape, set())
            for key, value in _fields(shape, obj):
                name = shape
                if key:
                    fields.add(key)
                    name = f"{shape}.{key}"
                if name in self.samples:
                    if types is not None:
                        types.setdefault(name, set()).add(type(value).__name__)
                elif name not in self.classified:
                    self.classified[name] = _sample_value(shape, key, value, synthetic, raw)
        return True

    def missing(self, schema: Schema) -> list[str]:
        """Check candidate names only. Candidate cuts enforce values and structure."""
        return sorted(name for name in self.samples if declaration(schema, name) is None)


class Scan(BaseModel):
    """Counts for one invocation, including damaged lines and torn prefixes."""

    model_config = ConfigDict(frozen=True)

    time: datetime
    latest: Version
    files: int
    records: int
    unreadable: int
    new_versions: int
    new_shapes: int
    new_fields: int


class Ledger(BaseModel):
    """Only release numbers, shape names, field names and counts are retained."""

    model_config = ConfigDict(frozen=True)

    versions: dict[Version, dict[str, list[str]]] = Field(default_factory=dict)
    scans: tuple[Scan, ...] = ()

    @classmethod
    def load(cls, data: Path) -> Ledger:
        """Read the previous snapshot, failing on corruption."""
        path = data / "session-schema.json"
        return cls.model_validate_json(path.read_bytes()) if path.exists() else cls()

    def update(self, data: Path, observation: Observation, latest: str) -> Ledger:
        """Union new observations into the ledger and regenerate the Markdown."""
        versions = {
            v: {s: set(f) for s, f in shapes.items()} for v, shapes in self.versions.items()
        }
        known: Shapes = {}
        for shapes in versions.values():
            _extend(known, shapes)
        additions: Shapes = {}
        for version, shapes in observation.versions.items():
            _extend(versions.setdefault(version, {}), shapes)
            _extend(additions, shapes)
        for name, fields in known.items():
            observation.classified.pop(name, None)
            for field in fields:
                observation.classified.pop(f"{name}.{field}", None)
        for version in sorted(versions, key=version_key):
            for shape, keys in versions[version].items():
                observation.earliest.setdefault(shape, version)
                for key in keys:
                    observation.earliest.setdefault(f"{shape}.{key}", version)
        scan = Scan(
            time=datetime.now(UTC),
            latest=latest,
            files=observation.files,
            records=observation.records,
            unreadable=observation.unreadable,
            new_versions=len(versions.keys() - self.versions.keys()),
            new_shapes=len(additions.keys() - known.keys()),
            new_fields=sum(
                len(fields - known.get(shape, set())) for shape, fields in additions.items()
            ),
        )
        updated = Ledger(
            versions={
                v: {s: sorted(fields) for s, fields in sorted(versions[v].items())}
                for v in sorted(versions, key=version_key)
            },
            scans=(*self.scans, scan),
        )
        write_atomic(data / "session-schema.json", updated.model_dump_json(indent=2) + "\n")
        write_atomic(data / "session-schema.md", updated.markdown())
        return updated

    def markdown(self) -> str:
        """Show first observations and absences relative to the preceding release."""
        lines = [
            "# Claude Code session history",
            "",
            "An absent shape may simply come from a feature that was never exercised.",
            "",
        ]
        seen: Shapes = {}
        previous: set[str] = set()
        for version, shapes in self.versions.items():
            lines.extend([f"## {version}", ""])
            for name, fields in shapes.items():
                if name not in seen:
                    lines.append(f"- First shape `{name}` with {', '.join(fields)}")
                else:
                    lines.extend(
                        f"- First field `{name}.{f}`" for f in fields if f not in seen[name]
                    )
                seen.setdefault(name, set()).update(fields)
            lines.extend(f"- Not observed `{name}`" for name in sorted(previous - shapes.keys()))
            previous = set(shapes)
            lines.append("")
        lines.extend(
            [
                "## Scans",
                "",
                "| UTC | Latest | Files | Records | Unreadable | New versions | New shapes | New fields |",
                "|---|---|---|---|---|---|---|---|",
            ]
        )
        lines.extend(
            f"| {s.time.isoformat()} | {s.latest} | {s.files} | {s.records} | {s.unreadable} | "
            f"{s.new_versions} | {s.new_shapes} | {s.new_fields} |"
            for s in self.scans
        )
        return "\n".join(lines) + "\n"
