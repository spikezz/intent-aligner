"""The classified vocabulary of Claude Code transcript objects."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, RootModel, StringConstraints

type Owner = Literal["user", "ai", "system", "none"]
type Handling = Literal["captured", "repeats", "bookkeeping"]
type Version = Annotated[str, Field(pattern=r"^[0-9]+\.[0-9]+\.[0-9]+$")]
type Explanation = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class Classification(BaseModel):
    """Where a field comes from and how the cutter accounts for it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    since: Version
    owner: Owner
    handling: Handling
    note: Explanation


class Shape(BaseModel):
    """One type of record or nested transcript object."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    what: Explanation
    since: Version
    owner: Owner
    fields: dict[str, Classification]


class Schema(RootModel[dict[str, Shape]]):
    """Classifications indexed by shape name."""

    model_config = ConfigDict(frozen=True)

    @classmethod
    def load(cls, path: Path) -> Schema:
        """Validate a complete classification file."""
        return cls.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))

    def missing(self, shape: str, fields: set[str]) -> list[str]:
        """Include every field even when the shape itself is new."""
        known = self.root.get(shape)
        names = [shape] if known is None else []
        extra = fields if known is None else fields - known.fields.keys()
        return names + [f"{shape}.{key}" for key in sorted(extra)]


SCHEMA = Schema.load(Path(__file__).with_suffix(".yaml"))


def objects(record: dict[str, Any]) -> Iterator[tuple[str, dict[str, Any]]]:
    """Visit each object at a classified level, including repeated content blocks."""
    kind = record.get("type")
    yield f"record:{kind}", record
    message = record.get("message")
    if kind in ("user", "assistant") and isinstance(message, dict):
        yield f"message:{kind}", message
        content = message.get("content")
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict):
                    yield f"block:{kind}:{block.get('type')}", block
    attachment = record.get("attachment")
    if kind == "attachment" and isinstance(attachment, dict):
        yield f"attachment:{attachment.get('type')}", attachment
    if kind == "system":
        yield f"system:{record.get('subtype')}", record


def unclassified(record: dict[str, Any]) -> list[str]:
    """Return all distinct unknown shapes and fields in visit order."""
    names = (name for shape, obj in objects(record) for name in SCHEMA.missing(shape, set(obj)))
    return list(dict.fromkeys(names))
