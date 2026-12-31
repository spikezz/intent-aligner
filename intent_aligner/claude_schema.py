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


def bash_edit_diff(record: dict[str, Any]) -> dict[str, Any] | None:
    """Failed commands and subagents place the diff outside toolUseResult."""
    result = record.get("toolUseResult")
    if record.get("bashEditDiff") is None and isinstance(result, dict):
        return result.get("bashEditDiff")
    return record.get("bashEditDiff")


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
    if kind in ("user", "system") and isinstance(diff := bash_edit_diff(record), dict):
        yield "bashEditDiff", diff
        files = diff.get("files")
        for file in files if isinstance(files, list) else ():
            if isinstance(file, dict):
                yield "bashEditDiff:file", file
                hunks = file.get("hunks")
                for hunk in hunks if isinstance(hunks, list) else ():
                    if isinstance(hunk, dict):
                        yield "bashEditDiff:hunk", hunk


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
    "blockingError.blockingError",
    "hookFeedback.event",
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
            # Each tool defines its own result keys. Only the diff inside it is closed.
            if path[0] == "toolUseResult":
                continue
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
        if value is None and key in ("changedLines.added", "changedLines.removed"):
            return ""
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


def _list_of(value: object, item_type: type) -> bool:
    return isinstance(value, list) and all(isinstance(item, item_type) for item in value)


_JOINED_NOTICES: dict[str, tuple[type, ...]] = {
    "joinedNoticeLengths": (int,),
    "joinedNoticeOwn": (bool, type(None)),
    "joinedNoticeRunIds": (str, type(None)),
}


def _joined_notice_errors(obj: dict[str, Any]) -> Iterator[str]:
    present = {key: obj[key] for key in _JOINED_NOTICES if key in obj}
    if not present:
        return
    malformed = False
    for key, value in present.items():
        # bool is a subclass of int, so compare exact types.
        if not isinstance(value, list) or any(type(v) not in _JOINED_NOTICES[key] for v in value):
            malformed = True
            yield f"record:user.{key}: unexpected list or element type"
        elif key == "joinedNoticeLengths" and any(v < 0 for v in value):
            yield f"record:user.{key}: negative length"
    if not malformed and len({len(value) for value in present.values()}) > 1:
        yield "record:user.joinedNotice*: lists differ in length"
    origin = obj.get("origin")
    if not isinstance(origin, dict) or origin.get("kind") != "task-notification":
        # Notices joined to someone's words would be attributed to that person.
        yield "record:user.joinedNotice*: message is not a task notification"


def _structural_errors(shape: str, obj: dict[str, Any]) -> Iterator[str]:
    if "hookKinds" in obj and not _list_of(obj["hookKinds"], str):
        yield f"{shape}.hookKinds: expected a list of strings"
    if shape == "record:user":
        yield from _joined_notice_errors(obj)
        if not isinstance(obj.get("hookTextLead", ""), str):
            yield "record:user.hookTextLead: expected string"
        feedback = obj.get("hookFeedback")
        if isinstance(feedback, dict) and not isinstance(feedback.get("event", ""), str):
            yield "record:user.hookFeedback.event: expected string"
        decision = obj.get("permissionDecision")
        if isinstance(decision, dict) and (framing := decision.get("hookFraming")) is not None:
            if not isinstance(framing, dict):
                yield "record:user.permissionDecision.hookFraming: expected object"
            elif not isinstance(framing.get("lead", ""), str):
                yield "record:user.permissionDecision.hookFraming.lead: expected string"
        if (executed := obj.get("executedInput")) is not None:
            if not isinstance(executed, dict):
                yield "record:user.executedInput: expected object"
            elif not _list_of(executed.get("sources", []), str):
                yield "record:user.executedInput.sources: expected a list of strings"
        result = obj.get("toolUseResult")
        if isinstance(result, dict) and (inner := result.get("bashEditDiff")) is not None:
            if not isinstance(inner, dict):
                yield "record:user.toolUseResult.bashEditDiff: expected object"
            elif (outer := obj.get("bashEditDiff")) is not None and not same_json(outer, inner):
                yield "record:user.bashEditDiff: conflicts with toolUseResult.bashEditDiff"
    elif shape == "attachment:hook_blocking_error":
        if not isinstance(obj.get("command", ""), str):
            yield f"{shape}.command: expected string"
        error = obj.get("blockingError")
        if isinstance(error, dict):
            for key in ("blockingError", "command"):
                if key in error and not isinstance(error[key], str):
                    yield f"{shape}.blockingError.{key}: expected string"
    elif shape == "attachment:hook_additional_context":
        if not _list_of(obj.get("content"), str):
            yield f"{shape}.content: expected a list of strings"
    elif shape == "attachment:memory_location_notice":
        if not _list_of(obj.get("lines", []), str):
            yield f"{shape}.lines: expected a list of strings"
        if not isinstance(obj.get("reason", ""), str):
            yield f"{shape}.reason: expected string"
    elif shape == "attachment:mcp_instructions_delta":
        if not _list_of(obj.get("addedBlocks", []), str):
            yield f"{shape}.addedBlocks: expected a list of strings"
        rules = obj.get("addedServerInstructions", [])
        if not (
            isinstance(rules, str)
            or _list_of(rules, str)
            or (
                isinstance(rules, dict)
                and all(isinstance(k, str) and isinstance(v, str) for k, v in rules.items())
            )
        ):
            yield f"{shape}.addedServerInstructions: expected text, a list of strings or server names mapped to text"
    elif shape == "system:stop_hook_summary":
        for key in ("hookErrors", "hookAdditionalContext"):
            if obj.get(key) is not None and not _list_of(obj[key], str):
                yield f"{shape}.{key}: expected a list of strings"
    elif shape == "system:subagent_file_changes":
        if obj.get("content") is not None and not isinstance(obj["content"], str):
            yield f"{shape}.content: expected string or null"
    elif shape == "bashEditDiff":
        for key in ("changedFiles", "createdFiles", "deletedFiles"):
            if obj.get(key) is not None and not _list_of(obj[key], str):
                yield f"{shape}.{key}: expected a list of paths"
        if obj.get("changedLines") is not None and not isinstance(obj["changedLines"], dict):
            yield f"{shape}.changedLines: expected object"
        if obj.get("files") is not None and not _list_of(obj["files"], dict):
            yield f"{shape}.files: expected a list of objects"
    elif shape == "bashEditDiff:file":
        if not isinstance(obj.get("filePath"), str):
            yield f"{shape}.filePath: expected string"
        if obj.get("hunks") is not None and not _list_of(obj["hunks"], dict):
            yield f"{shape}.hunks: expected a list of objects"
    elif shape == "bashEditDiff:hunk":
        for key in ("oldStart", "oldLines", "newStart", "newLines"):
            if key not in obj:
                yield f"{shape}.{key}: missing field"
        if not _list_of(obj.get("lines"), str):
            yield f"{shape}.lines: expected a list of strings"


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
    if (diff := record.get("bashEditDiff")) is not None and not isinstance(diff, dict):
        errors.append(Structural(f"record:{kind}.bashEditDiff: expected object"))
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
        errors.extend(map(Structural, _structural_errors(shape, obj)))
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
            elif shape == "bashEditDiff" and key == "moreFiles" and value is None:
                continue
            elif (field.handling == "bookkeeping" or field.values is not None) and (
                why := _violation(value, field.values)
            ):
                errors.append(f"{shape}.{key}: {why}")
        for prefix, parent in nested_objects(shape, obj):
            for key in parent.keys() - _PARENTS[shape][prefix]:
                errors.append(f"{shape}.{prefix}.{key}: unknown field")
        for key, path, spec in _NESTED.get(shape, ()):
            if path[0] not in obj or (
                path[0] in ("origin", "hookFeedback", "blockingError") and obj[path[0]] is None
            ):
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
            if value is None and (
                shape.startswith("bashEditDiff")
                or key
                in ("hookFeedback", "executedInput", "blockingError", "bashEditDiff", "mcpMeta")
            ):
                continue
            if (
                key in ("_merge", "sessionId", "forkedFrom")
                or fields[key].handling == "bookkeeping"
            ):
                continue
            if key == "toolUseResult":
                if not isinstance(value, dict):
                    continue
                # Forks can repeat the same diff at either level. Compare it once.
                if "bashEditDiff" in value:
                    if obj.get("bashEditDiff") is None and value["bashEditDiff"] is not None:
                        payload["bashEditDiff"] = reduced[id(value["bashEditDiff"])]
                    value = {k: v for k, v in value.items() if k != "bashEditDiff"}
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
            elif key == "permissionDecision" and value.get("hookFraming") is None:
                value = {k: v for k, v in value.items() if k != "hookFraming"}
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
