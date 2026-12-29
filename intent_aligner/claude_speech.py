"""Classify Claude input once for both delivery accounting and emission."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from intent_aligner.claude_relay import bridge, channels
from intent_aligner.units import _SYSTEM_REMINDER, INTERRUPT_MARKERS, Relay, strip_system_reminders

type Row = dict[str, Any]
UTTERANCES = frozenset({"speech", "command", "shell", "goal"})
type Kind = Literal[
    "speech",
    "command",
    "shell",
    "goal",
    "interrupt",
    "reminder",
    "image_source",
    "peer",
    "task_notification",
    "scheduled",
    "skill",
    "shell_output",
    "meta",
    "summary",
    "tool_result",
]


class Part(BaseModel):
    """The original block boundaries protect quoted markup and preserve attribution."""

    model_config = ConfigDict(frozen=True)
    kind: Kind
    body: str
    raw: str
    relay: Relay | None = None
    images: tuple[str, ...] = ()
    queued: bool = False
    block: Row | None = None


_IMAGE = re.compile(r"\[Image: source: (.+)\]")
_COMMAND = re.compile(r"<command-(name|message|args)>")
_LOCAL_OUT = re.compile(r"<local-command-(stdout|stderr)>(.*?)</local-command-\1>", re.S)
_LEADING = re.compile(r"<[\w-]+[\s>]")
_CHANNEL = re.compile(r"<channel\s")
_IDE = ("<ide_opened_file>", "<ide_selection>", "<pasted_content>", "<pasted_content ")


def text_of(content: str | list[Row]) -> str:
    """Tool output includes references and binary placeholders in block order."""
    if isinstance(content, str):
        return content
    words = []
    for block in content:
        kind = block["type"]
        if kind == "text":
            words.append(block["text"])
        elif kind in ("image", "document"):
            words.append(f"[{kind}]")
        elif kind == "tool_reference":
            words.append(f"[tool reference: {block['tool_name']}]")
        else:
            raise ValueError("Unexpected content block in rendered text.")
    return "\n".join(words)


LINE_NUMBER = re.compile(r"(?m)^[ \t]*\d+(?:→|\t)")
_REMINDER_TAG = re.compile(r"</?system-reminder[^>]*>")


def rendered_text(record: dict[str, Any]) -> str:
    raw = "\n".join(text_of(block["content"]) for block in record.get("rendered") or [])
    if raw and record["attachment"]["type"] == "file":
        # Numbered lines are file contents, even when they contain literal reminder tags.
        return "\n".join(
            line if LINE_NUMBER.match(line) else _REMINDER_TAG.sub("", line)
            for line in raw.split("\n")
        ).strip()
    return _REMINDER_TAG.sub("", raw).strip()


def _command(raw: str, queued: bool) -> list[Part]:
    elements: dict[str, str] = {}
    end = 0
    while tag := _COMMAND.match(raw, end):
        kind = tag[1]
        close = f"</command-{kind}>"
        pos = raw.rfind(close, tag.end()) if kind == "args" else raw.find(close, tag.end())
        if pos < 0 or kind in elements:
            raise ValueError("Ambiguous command elements.")
        elements[kind] = raw[tag.end() : pos]
        end = pos + len(close)
        while end < len(raw) and raw[end].isspace():
            end += 1
    name = elements.get("name")
    if not name:
        raise ValueError("Missing command name.")
    args = elements.get("args", "")
    result = []
    if name == "/goal":
        if args.strip():
            result.append(Part(kind="goal", body=args, raw=raw[:end].rstrip(), queued=queued))
    else:
        result.append(
            Part(
                kind="command",
                body=name + (" " + args if args else ""),
                raw=raw[:end],
                queued=queued,
            )
        )
    if end < len(raw):
        result.extend(_plain(raw[end:], queued, True))
    return result


def _plain(raw: str, queued: bool, literal: bool) -> list[Part]:
    result = []
    original = raw
    if literal or queued:
        # A quoted example in the middle of a sentence belongs to its author.
        end = len(raw)
        for block in reversed(list(_SYSTEM_REMINDER.finditer(raw))):
            if raw[block.end() : end].strip():
                break
            result.append(Part(kind="reminder", body=block[0], raw=block[0]))
            end = block.start()
        if result:
            result.reverse()
            raw = raw[:end].rstrip()
    elif blocks := _SYSTEM_REMINDER.findall(raw):
        result.append(Part(kind="reminder", body="\n".join(blocks), raw=raw))
        raw = strip_system_reminders(raw)
    if not raw:
        return result
    kind: Kind = "speech"
    if not literal:
        if raw in INTERRUPT_MARKERS:
            kind = "interrupt"
        elif raw.startswith("<task-notification>") and "</task-notification>" in raw:
            kind = "task_notification"
        elif any(
            raw.startswith(f"<{tag}>") and f"</{tag}>" in raw
            for tag in ("bash-stdout", "bash-stderr")
        ):
            kind = "shell_output"
        elif _LEADING.match(raw) and not raw.startswith(_IDE):
            raise ValueError("Claude input starts with an unknown tag.")
    result.append(Part(kind=kind, body=raw, raw=original, queued=queued))
    return result


def _typed(raw: str, queued: bool, human: bool, channel: bool) -> list[Part]:
    result = []
    while match := _SYSTEM_REMINDER.match(raw.lstrip()):
        result.append(Part(kind="reminder", body=match[0], raw=match[0]))
        raw = match.string[match.end() :].lstrip()
    if raw:
        try:
            result.extend(_markup(raw, queued, human, channel))
        except ValueError:
            if channel or not (human or queued):
                raise
            result.extend(_plain(raw, queued, True))
    return result


def _markup(raw: str, queued: bool, human: bool, channel: bool) -> list[Part]:
    if not human:
        if pair := bridge(raw):
            body, relay = pair
            return [Part(kind="speech", raw=raw, body=body, relay=relay, queued=queued)]
        if _CHANNEL.match(raw.lstrip()):
            result = []
            for original, body, transport, images in channels(raw, typed=queued and not channel):
                if transport:
                    result.append(
                        Part(
                            kind="speech",
                            raw=original,
                            body=body,
                            relay=transport,
                            images=images,
                            queued=queued,
                        )
                    )
                else:
                    result.extend(_plain(original, queued, channel))
            return result
    if channel:
        return [Part(kind="speech", body=raw, raw=raw, queued=queued)]
    if _COMMAND.match(raw.lstrip()):
        return _command(raw.lstrip(), queued)
    if raw.startswith("<bash-input>"):
        command, end, tail = raw.rpartition("</bash-input>")
        if not end:
            raise ValueError("Unclosed bash input.")
        return [
            Part(kind="shell", body=command + end, raw=command + end, queued=queued),
            *_plain(tail.lstrip(), queued, True),
        ]
    if raw.startswith("/goal ") and raw[6:].strip():
        return [Part(kind="goal", body=raw[6:], raw=raw, queued=queued)]
    if not human and (output := _LOCAL_OUT.match(raw)):
        return [
            Part(kind="shell_output", raw=output[0], body=output[2]),
            *_typed(raw[output.end() :].lstrip(), queued, False, False),
        ]
    return _plain(raw, queued, human)


def _run(row: Row, content: str | list[Row], queued: bool) -> list[Part]:
    origin = (row.get("origin") or {}).get("kind")
    coordinator = origin == "coordinator"
    human = origin == "human" or (coordinator and row.get("promptSource") == "typed")
    if not human and origin != "channel":
        kind: Kind | None = None
        if coordinator:
            # Context also travels in the user role. Look for an actual submission or relay.
            body = strip_system_reminders(text_of(content)).lstrip()
            if not (
                _CHANNEL.match(body)
                or body.startswith(("<bridge_context>", "/goal "))
                or _COMMAND.match(body)
                or (queued and not row.get("isMeta"))
            ):
                kind = "meta"
        elif origin == "peer":
            kind = "peer"
        elif origin == "task-notification":
            kind = "task_notification"
        elif origin == "auto-continuation":
            kind = "scheduled"
        elif origin is not None:
            # Only records without an explicit origin can rely on legacy attribution flags.
            raise ValueError("Unknown origin.kind.")
        elif row.get("commandMode") == "task-notification":
            kind = "task_notification"
        elif any(row.get(k) for k in ("scheduledTaskId", "scheduledFireId", "wakeupSource")):
            kind = "scheduled"
        elif row.get("isMeta"):
            kind = "skill" if row.get("sourceToolUseID") or row.get("invokedSkill") else "meta"
        elif row.get("isSidechain"):
            if not row.get("agentId"):
                raise ValueError("Cannot attribute a subagent prompt without its agent id.")
            kind = "peer"
        if kind:
            if (
                kind == "meta"
                and isinstance(content, list)
                and all(b["type"] in ("image", "document") for b in content)
            ):
                return []
            text = text_of(content)
            if kind == "meta" and row.get("interruptedByCancel") and text in INTERRUPT_MARKERS:
                kind = "interrupt"
            if (
                kind == "meta"
                and text
                and all(_IMAGE.fullmatch(line) for line in text.splitlines())
            ):
                return [
                    Part(
                        kind="image_source", raw=text, body=text, images=tuple(_IMAGE.findall(text))
                    )
                ]
            return [Part(kind=kind, raw=text, body=text)]
    texts = (
        [content]
        if isinstance(content, str)
        else [b["text"] for b in content if b["type"] == "text"]
    )
    if not texts:
        texts = [text_of(content)]
    result: list[Part] = []
    buffered: list[str] = []

    def flush() -> None:
        if buffered:
            result.extend(_typed("\n".join(buffered), queued, human, origin == "channel"))
            buffered.clear()

    for block in texts:
        if _COMMAND.match(block.lstrip()) or (
            not human and block.lstrip().startswith("<bridge_context>")
        ):
            flush()
            result.extend(_typed(block, queued, human, origin == "channel"))
        else:
            buffered.append(block)
    flush()
    if coordinator:
        relay = Relay(via="coordinator", sender=None, envelope="")
        result = [
            p.model_copy(update={"relay": relay}) if p.kind in UTTERANCES and not p.relay else p
            for p in result
        ]
    return result


def _with_report(row: Row, pieces: list[Part]) -> list[Part]:
    note = (row.get("reportPointer") or {}).get("note")
    if note and not any(note in p.raw for p in pieces):
        pieces.append(Part(kind="task_notification", body=note, raw=note))
    return pieces


def _queued(record: Row, a: Row) -> list[Part]:
    origin = (a.get("origin") or {}).get("kind")
    if origin not in ("unclassified", "coordinator"):
        return _run(a, a["prompt"], True)
    prompt = text_of(a["prompt"])
    if origin == "unclassified":
        source = (a.get("forwardedIntent") or {}).get("source")
        if source == "typed":
            relay = Relay(via="coordinator", sender=None, envelope="")
            return [Part(kind="speech", body=prompt, raw=prompt, relay=relay, queued=True)]
        if source != "unattributed":
            raise ValueError("Invalid forwardedIntent.source.")
    elif not (a.get("isMeta") and a.get("reminderId")):
        raise ValueError("Unknown coordinator delivery.")
    text = rendered_text(record)
    if not text:
        raise ValueError("Missing rendered coordinator context.")
    return [Part(kind="meta", body=text, raw=prompt)]


def _inline_images(a: Row, pieces: list[Part]) -> None:
    """Keep channel images on their own messages and attach remaining paths once."""
    paths = a.get("inlinedImagePaths", [])
    if not isinstance(paths, list) or not all(isinstance(path, str) for path in paths):
        raise ValueError("Expected queued_command.inlinedImagePaths to be a list of paths.")
    if not paths:
        return
    assigned = {path for piece in pieces for path in piece.images}
    extra = tuple(path for path in dict.fromkeys(paths) if path not in assigned)
    if not extra:
        return
    for index, piece in enumerate(pieces):
        if piece.kind in UTTERANCES:
            pieces[index] = piece.model_copy(update={"images": (*piece.images, *extra)})
            return
    if not pieces:
        pieces.append(Part(kind="speech", body="", raw="", images=extra, queued=True))
    else:
        text = "\n".join(f"[Image: source: {path}]" for path in extra)
        pieces.append(Part(kind="meta", body=text, raw=text))


def parts(record: Row) -> list[Part]:
    """Only non-result runs in a mixed record are implicitly queued."""
    kind = record["type"]
    if kind == "attachment":
        a = record["attachment"]
        if a["type"] == "queued_command":
            pieces = _queued(record, a)
            _inline_images(a, pieces)
            return _with_report(a, pieces)
        if a["type"] == "goal_status":
            return [Part(kind="goal", body=a["condition"], raw=a["condition"])]
    if kind == "system" and record["subtype"] == "local_command":
        return _typed(record["content"], False, False, False)
    if kind == "queue-operation":
        raw = record.get("content") or ""
        if re.fullmatch(r"<(cross-session-message|agent-message)\b[^>]*>.*</\1>", raw, re.S):
            return [Part(kind="peer", body=raw, raw=raw)]
        pieces = _typed(raw, True, False, False)
        if pieces and pieces[-1].kind == "task_notification":
            return [Part(kind="task_notification", body=raw, raw=raw)]
        return pieces
    if kind != "user":
        return []
    content = record["message"]["content"]
    if record.get("isCompactSummary"):
        text = text_of(content)
        return [Part(kind="summary", body=text, raw=text)]
    if isinstance(content, str) or not any(b["type"] == "tool_result" for b in content):
        pieces = _run(record, content, record.get("promptSource") == "queued")
        if record.get("interruptedByCancel") and not any(p.kind == "interrupt" for p in pieces):
            # Keep accompanying words separate from the user's action.
            pieces.insert(0, Part(kind="interrupt", body=INTERRUPT_MARKERS[0], raw=""))
    else:
        pieces = _result_runs(record, content)
    return _with_report(record, pieces)


def _result_runs(record: Row, content: list[Row]) -> list[Part]:
    data = record.get("toolUseResult")
    if sum(b["type"] == "tool_result" for b in content) > 1 and (
        any(
            record.get(k)
            for k in (
                "permissionDecision",
                "toolDenialKind",
                "toolDenialByPerson",
                "interruptedByCancel",
                "interruptedBySendNow",
                "toolCallEnded",
                "userFeedback",
            )
        )
        or (
            isinstance(data, dict)
            and any(
                data.get(k)
                for k in ("answers", "annotations", "userModified", "interrupted", "plan")
            )
        )
    ):
        raise ValueError("Ambiguous decision across multiple tool results.")
    result = []
    start = 0
    for i, block in enumerate(content):
        if block["type"] == "tool_result":
            if start < i:
                result.extend(_run(record, content[start:i], True))
            text = text_of(block.get("content") or "")
            result.append(Part(kind="tool_result", body=text, raw=text, block=block))
            start = i + 1
    if start < len(content):
        result.extend(_run(record, content[start:], True))
    return result
