"""The classified vocabulary of Claude Code transcript objects."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, RootModel, StringConstraints, model_validator

type Owner = Literal["user", "ai", "system", "none"]
type Handling = Literal["captured", "repeats", "bookkeeping"]
type Version = Annotated[str, Field(pattern=r"^[0-9]+\.[0-9]+\.[0-9]+$")]
type Explanation = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class _UniqueLoader(yaml.SafeLoader):
    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[Any, Any]:
        mapping = super().construct_mapping(node, deep)
        if len(mapping) != len(node.value):
            raise ValueError(f"Duplicate YAML key in mapping at line {node.start_mark.line + 1}.")
        return mapping


type Values = Literal["text", "empty", "boolean", "integer"] | list[str]


class Classification(BaseModel):
    """Where a field comes from and how the cutter accounts for it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    since: Version
    owner: Owner
    handling: Handling
    note: Explanation
    values: Values | None = None

    @model_validator(mode="after")
    def check_text(self) -> Classification:
        """Free-text exemptions are only meaningful for non-conversation fields."""
        if self.values == "text" and self.handling != "bookkeeping":
            raise ValueError("Only bookkeeping can declare free text.")
        return self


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
        return cls.model_validate(yaml.load(path.read_text(encoding="utf-8"), Loader=_UniqueLoader))


SCHEMA = Schema.load(Path(__file__).with_suffix(".yaml"))
_SPACE = re.compile(r"\s")
_PROVENANCE = {"session", "file", "line", "salvaged"}
_NESTED = {
    name: [(key, key.split("."), field) for key, field in shape.fields.items() if "." in key]
    for name, shape in SCHEMA.root.items()
}


def _blocks(owner: str, content: Any) -> Iterator[tuple[str, dict[str, Any]]]:
    if isinstance(content, list):
        for block in content:
            if not isinstance(block, dict):
                yield f"block:{owner}:invalid", {}
                continue
            kind = block.get("type")
            yield f"block:{owner}:{kind}", block
            if kind == "tool_result":
                yield from _blocks("tool_result", block.get("content"))


def _text_authors(obj: dict[str, Any]) -> Iterator[tuple[str, dict[str, Any]]]:
    spans = obj.get("textAuthors")
    if isinstance(spans, list):
        for span in spans:
            if isinstance(span, dict):
                yield "textAuthor", span


def objects(record: dict[str, Any]) -> Iterator[tuple[str, dict[str, Any]]]:
    """Visit schema levels in parent-first order, including nested typed content."""
    kind = record.get("type")
    yield f"record:{kind}", record
    message = record.get("message")
    if kind in ("user", "assistant") and isinstance(message, dict):
        yield f"message:{kind}", message
        yield from _blocks(kind, message.get("content"))
    attachment = record.get("attachment")
    if kind == "attachment" and isinstance(attachment, dict):
        yield f"attachment:{attachment.get('type')}", attachment
        if attachment.get("type") == "queued_command":
            yield from _text_authors(attachment)
            yield from _blocks("queued", attachment.get("prompt"))
            if isinstance(attachment.get("reportPointer"), dict):
                yield "reportPointer", attachment["reportPointer"]
    if kind == "declined-call" and isinstance(record.get("call"), dict):
        yield "declined:call", record["call"]
    if kind == "assistant" and isinstance(record.get("declinedCalls"), list):
        for call in record["declinedCalls"]:
            if isinstance(call, dict):
                yield "declined:call", call
    if kind == "user":
        yield from _text_authors(record)
        if isinstance(record.get("reportPointer"), dict):
            yield "reportPointer", record["reportPointer"]
    if kind == "system":
        yield f"system:{record.get('subtype')}", record


def _spaced(value: Any) -> bool:
    if isinstance(value, str):
        return _SPACE.search(value) is not None
    if isinstance(value, dict):
        return any(_SPACE.search(k) or _spaced(v) for k, v in value.items())
    return isinstance(value, list) and any(map(_spaced, value))


def _violation(value: Any, rule: Values | None) -> str:
    if rule is None:
        return "unexpected whitespace in bookkeeping" if _spaced(value) else ""
    if isinstance(rule, list):
        return "" if value in rule else "outside enumeration"
    if rule == "boolean" and type(value) is not bool:
        return "expected boolean"
    if rule == "integer" and type(value) is not int:
        return "expected integer"
    if rule == "empty" and value not in (None, "", [], {}):
        return "expected empty"
    return ""


class Structural(str):
    """The record violates a structural invariant that YAML cannot repair."""


_REQUIRED = {
    "origin.kind",
    "forwardedIntent.source",
    "permissionDecision.decision",
    "permissionDecision.source",
    "thinkingMetadata.maxThinkingTokens",
    "artifacts.*.threads",
}


def _parents() -> dict[str, dict[str, set[str]]]:
    parents: dict[str, dict[str, set[str]]] = {}
    for shape, nested in _NESTED.items():
        fields = parents.setdefault(shape, {})
        for _, path, _ in nested:
            for index in range(1, len(path)):
                fields.setdefault(".".join(path[:index]), set()).add(path[index])
    return parents


_PARENTS = _parents()


def nested_objects(shape: str, obj: dict[str, Any]) -> Iterator[tuple[str, dict[str, Any]]]:
    """Visit closed mappings by schema path, hiding the identities of wildcard entries."""
    for prefix, keys in _PARENTS.get(shape, {}).items():
        if "*" in keys:
            continue
        parents = [obj]
        for part in prefix.split("."):
            parents = [
                value
                for parent in parents
                for value in (parent.values() if part == "*" else (parent.get(part),))
                if isinstance(value, dict)
            ]
        for parent in parents:
            yield prefix, parent


def _nested(value: Any, path: list[str], key: str, field: Classification) -> str:
    if not path:
        if field.values is None and field.handling != "bookkeeping":
            return ""
        return _violation(value, field.values)
    if not isinstance(value, dict):
        return "expected object"
    name, *tail = path
    if name == "*":
        for child in value.values():
            if problem := _nested(child, tail, key, field):
                return problem
        return ""
    if name not in value:
        return "missing field" if key in _REQUIRED else ""
    return _nested(value[name], tail, key, field)


def unclassified(record: dict[str, Any]) -> list[str]:
    """Report all violations without quoting potentially private values."""
    errors: list[str] = []
    if "_merge" in record:
        provenance = record["_merge"]
        if (
            not isinstance(provenance, dict)
            or provenance.keys() - {"missing", "part"} != _PROVENANCE
            or (
                "part" in provenance
                and (
                    type(provenance["part"]) is not int
                    or provenance["part"] <= 0
                    or provenance.get("salvaged") is not True
                )
            )
            or (
                "missing" in provenance
                and (
                    record.keys() != {"timestamp", "uuid", "_merge"}
                    or "part" in provenance
                    or not isinstance(provenance["missing"], str)
                    or not provenance["missing"]
                    or provenance.get("salvaged") is not False
                )
            )
            or not isinstance(provenance["session"], str)
            or not isinstance(provenance["file"], str)
            or type(provenance["line"]) is not int
            or type(provenance["salvaged"]) is not bool
        ):
            errors.append(Structural("record._merge: invalid provenance"))
        else:
            record = record.copy()
            del record["_merge"]
            if "missing" in provenance and record.keys() == {"timestamp", "uuid"}:
                return []
    kind = record.get("type")
    if kind in ("user", "assistant") and not isinstance(record.get("message"), dict):
        errors.append(Structural(f"record:{kind}.message: expected object"))
    if kind == "attachment" and not isinstance(record.get("attachment"), dict):
        errors.append(Structural("record:attachment.attachment: expected object"))
    if kind == "declined-call" and not isinstance(record.get("call"), dict):
        errors.append(Structural("record:declined-call.call: expected object"))
    if kind == "assistant" and "declinedCalls" in record:
        calls = record["declinedCalls"]
        if not isinstance(calls, list) or not all(isinstance(c, dict) for c in calls):
            errors.append(
                Structural("record:assistant.declinedCalls: expected a list of proposals")
            )
    if "toolLimits" in record:
        limits = record["toolLimits"]
        if (
            not isinstance(limits, dict)
            or limits.keys() != {"tools"}
            or not isinstance(limits["tools"], list)
            or not all(isinstance(tool, str) for tool in limits["tools"])
        ):
            errors.append(Structural(f"record:{kind}.toolLimits: expected a tool allow-list"))
    for shape, obj in objects(record):
        if "textAuthors" in obj:
            spans = obj["textAuthors"]
            if not isinstance(spans, list) or not all(isinstance(s, dict) for s in spans):
                errors.append(Structural(f"{shape}.textAuthors: expected a list of spans"))
        if shape == "textAuthor" and not {"author", "block", "from", "to"} <= obj.keys():
            errors.append(Structural("textAuthor: expected author, block, from and to"))
        if shape == "attachment:environment" and not isinstance(obj.get("snapshot"), dict):
            errors.append(Structural(f"{shape}.snapshot: expected object"))
        if shape == "attachment:queued_command":
            origin = obj.get("origin")
            forwarded = obj.get("forwardedIntent")
            if isinstance(origin, dict) and origin.get("kind") == "unclassified":
                if (
                    not isinstance(forwarded, dict)
                    or forwarded.keys() != {"lineage", "source"}
                    or not isinstance(forwarded["lineage"], str)
                    or not forwarded["lineage"].strip()
                ):
                    errors.append(
                        Structural(f"{shape}.forwardedIntent: expected lineage and source")
                    )
            elif "forwardedIntent" in obj:
                errors.append(Structural(f"{shape}.forwardedIntent: inconsistent origin"))
        if "reportPointer" in obj and not isinstance(obj["reportPointer"], dict):
            errors.append(Structural(f"{shape}.reportPointer: expected object"))
        if shape == "declined:call" and not {"id", "name", "input", "message"} <= obj.keys():
            errors.append(Structural("declined:call: expected a proposal and response"))
        known = SCHEMA.root.get(shape)
        if known is None:
            errors.append(f"{shape}: unknown shape")
        for key, value in obj.items():
            field = known.fields.get(key) if known else None
            if not field or "." in key:
                errors.append(f"{shape}.{key}: unknown field")
            elif (field.handling == "bookkeeping" or field.values is not None) and (
                why := _violation(value, field.values)
            ):
                errors.append(f"{shape}.{key}: {why}")
        for prefix, parent in nested_objects(shape, obj):
            for key in parent.keys() - _PARENTS[shape][prefix]:
                errors.append(f"{shape}.{prefix}.{key}: unknown field")
        for key, path, spec in _NESTED.get(shape, ()):
            if path[0] not in obj or (path[0] == "origin" and obj[path[0]] is None):
                continue
            if why := _nested(obj, path, key, spec):
                message = f"{shape}.{key}: {why}"
                if why in ("expected object", "missing field"):
                    if key in _REQUIRED:
                        errors.append(Structural(message))
                else:
                    errors.append(message)
    return errors


EDIT_FIELDS = {
    "Edit": {"filepath", "oldstring", "newstring", "replaceall"},
    "Write": {"filepath", "content"},
    "NotebookEdit": {"notebookpath", "cellid", "cellnumber", "newsource", "celltype", "editmode"},
}


def question_notes(result: dict[str, Any]) -> dict[str, str]:
    """Only annotations entered by the user contribute to the conversation."""
    return {
        question: annotation["notes"]
        for question, annotation in (result.get("annotations") or {}).items()
        if isinstance(annotation, dict) and annotation.get("notes") is not None
    }


def conversation_payload(record: dict[str, Any]) -> dict[str, Any]:
    """Strip file identity and classified bookkeeping without changing the source row."""
    if problems := unclassified(record):
        raise ValueError(", ".join(problems))
    reduced: dict[int, dict[str, Any]] = {}
    for shape, obj in reversed(list(objects(record))):
        fields = SCHEMA.root[shape].fields
        payload = {}
        for key, value in obj.items():
            if (
                key in ("_merge", "sessionId", "forkedFrom")
                or fields[key].handling == "bookkeeping"
            ):
                continue
            if key == "toolUseResult":
                if not isinstance(value, dict):
                    continue
                if not value.get("userModified"):
                    decisions = {
                        k: v
                        for k, v in value.items()
                        if k in ("answers", "plan", "interrupted")
                        or k.replace("_", "").lower() in EDIT_FIELDS["Edit"]
                    }
                    if notes := question_notes(value):
                        decisions["notes"] = notes
                    if not decisions:
                        continue
                    value = decisions
            elif isinstance(value, list):
                value = [reduced.get(id(v), v) for v in value]
            else:
                value = reduced.get(id(value), value)
            for _, path, spec in _NESTED[shape]:
                if path[0] == key and spec.handling == "bookkeeping" and isinstance(value, dict):
                    value = {k: v for k, v in value.items() if k != path[1]}
            payload[key] = value
        reduced[id(obj)] = payload
    return reduced[id(record)]


def same_json(a: Any, b: Any) -> bool:
    """JSON serialization distinguishes boolean and numeric argument values."""
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
