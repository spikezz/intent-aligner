"""Classify Claude input once for both delivery accounting and emission."""

from __future__ import annotations

import re
from typing import Any, Literal

import attrs
from pydantic import BaseModel, ConfigDict

from intent_aligner.claude_relay import bridge, channels
from intent_aligner.claude_schema import question_notes
from intent_aligner.units import INTERRUPT_MARKERS, Relay, split_reminders

type Row = dict[str, Any]
UTTERANCES = frozenset({"speech", "command", "shell", "goal"})
AUTHORS = {"app": "the app", "other": "someone else"}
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
    "host",
    "app",
    "other",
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
    text_only: str | None = None
    relay: Relay | None = None
    images: tuple[str, ...] = ()
    queued: bool = False
    block: Row | None = None


_IMAGE = re.compile(r"\[Image: source: (.+)\]")
_COMMAND = re.compile(r"<command-(name|message|args)>")
_LOCAL_OUT = re.compile(r"<local-command-(stdout|stderr)>(.*?)</local-command-\1>", re.S)
MACHINE_MESSAGE = re.compile(
    r"<(task-notification|cross-session-message|agent-message)\b[^>]*>.*</\1>", re.S
)
_LEADING = re.compile(r"<[\w-]+[\s>]")
_CHANNEL = re.compile(r"<channel\s")
_IDE = ("<ide_opened_file>", "<ide_selection>", "<pasted_content>", "<pasted_content ")
_WRAPPER = re.compile(
    r"<(?:system-reminder\b|command-|bash-(?:input|stdout|stderr)>|bridge_context>|"
    r"channel\s|local-command-|task-notification>)"
)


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


def _reminders(text: str, spans: list[slice]) -> list[Part]:
    return [Part(kind="reminder", body=text[span], raw=text[span]) for span in spans]


def _plain(raw: str, queued: bool, literal: bool) -> list[Part]:
    original = raw
    leading, raw, trailing = split_reminders(original)
    result = _reminders(original, leading + trailing)
    if not raw:
        return result
    kind: Kind = "speech"
    if not literal:
        if raw in INTERRUPT_MARKERS:
            kind = "interrupt"
        elif (
            raw.startswith("<task-notification>")
            and "</task-notification>" in raw
            # Words after a quoted notification in the queue are the user's.
            and (not queued or MACHINE_MESSAGE.fullmatch(raw))
        ):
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
    leading, _, _ = split_reminders(raw)
    result = _reminders(raw, leading)
    if leading:
        # A bridge owns its entire payload, including any final reminder.
        raw = raw[leading[-1].stop :].lstrip()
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
        return _plain(raw, queued, True)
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
    if raw.startswith("/goal "):
        _, command, trailing = split_reminders(raw)
        if command[6:].strip():
            return [
                *_reminders(raw, trailing),
                Part(kind="goal", body=command[6:], raw=command, queued=queued),
            ]
    if not human and (output := _LOCAL_OUT.match(raw)):
        return [
            Part(kind="shell_output", raw=output[0], body=output[2]),
            *_typed(raw[output.end() :].lstrip(), queued, False, False),
        ]
    return _plain(raw, queued, human)


type _Spans = dict[int, list[tuple[int, int, Literal["app", "other", "pressed"]]]]


def _read_spans(
    blocks: list[Row], spans: dict[int, list[Row]], encoding: str, width: int
) -> _Spans | None:
    """Decode consecutive slices so both endpoints must fall on character boundaries."""
    reading: _Spans = {}
    for index, labels in spans.items():
        data = blocks[index]["text"].encode(encoding)
        reading[index] = []
        cursor = position = 0
        for label in labels:
            start, end = width * label["from"], width * label["to"]
            if end > len(data):
                return None
            try:
                left = position + len(data[cursor:start].decode(encoding))
                position = left + len(data[start:end].decode(encoding))
            except UnicodeDecodeError:
                return None
            reading[index].append((left, position, label["author"]))
            cursor = end
    return reading


def _whole(text: str, start: int, end: int) -> bool:
    return not text[:start].strip() and not text[end:].strip()


def _author_spans(blocks: list[Row], labels: list[Row]) -> _Spans:
    """Resolve the unit across all text blocks before splitting at tool results."""
    spans: dict[int, list[Row]] = {}
    for label in sorted(labels, key=lambda span: (span["block"], span["from"])):
        index = label["block"]
        if not 0 <= index < len(blocks) or blocks[index]["type"] != "text":
            raise ValueError(f"textAuthors block {index} does not identify a text block.")
        text = blocks[index]["text"]
        if _WRAPPER.match(text.lstrip()) or text in INTERRUPT_MARKERS:
            continue
        if not 0 <= label["from"] < label["to"]:
            raise ValueError(f"textAuthors span out of range in block {index}.")
        group = spans.setdefault(index, [])
        if group and group[-1]["to"] > label["from"]:
            raise ValueError(f"textAuthors spans overlap in block {index}.")
        group.append(label)

    utf8 = _read_spans(blocks, spans, "utf-8", 1)
    utf16 = _read_spans(blocks, spans, "utf-16-le", 2)
    if utf8 is None:
        if utf16 is None:
            raise ValueError(
                "No common textAuthors offset unit. Spans out of range or split a character."
            )
        return utf16
    if utf16 is None or utf8 == utf16:
        return utf8

    prefer_bytes = prefer_units = differs = False
    for index in spans:
        text = blocks[index]["text"]
        for (a, b, author), (c, d, _) in zip(utf8[index], utf16[index], strict=True):
            if text[a:b] != text[c:d]:
                differs |= author != "pressed"
                prefer_bytes |= _whole(text, a, b)
                prefer_units |= _whole(text, c, d)
    if differs and prefer_bytes == prefer_units:
        raise ValueError("The textAuthors span is ambiguous between UTF-8 and UTF-16.")
    return utf16 if prefer_units else utf8


def _tool_result(block: Row) -> Part:
    text = text_of(block.get("content") or "")
    return Part(kind="tool_result", body=text, raw=text, block=block)


# Older results have no denial fields. Only these openings distinguish a user refusal
# from a built-in safety check.
REJECTION_PREFIXES = (
    "The user doesn't want to proceed with this tool use",
    "The user doesn't want to take this action right now",
    "User denied this tool use.",
)


def _answers(answers: dict[str, str], notes: dict[str, str]) -> str:
    parts = []
    for question in answers | notes:
        body = f"问题：{question}\n回答：{answers.get(question, '')}"
        if question in notes:
            body += f"\n备注：{notes[question]}"
        parts.append(body)
    return "\n\n".join(parts)


_CLARIFY = "The user wants to clarify"
_CLARIFICATION = re.compile(r'(?m)^- "([^\n]*)"\r?\n[ \t]*Answer:[ \t]*(.*?)(?=\r?\n- "|\Z)', re.S)


def _rejection(text: str, answers: dict[str, str]) -> tuple[str, str, bool]:
    """Separate the refusal template, user words and an explicit request to clarify."""
    intro, marker, rest = text.partition("the user said:")
    if not marker:
        return text, "", False
    words, note, tail = rest.partition(
        "\n\nNote: The user's next message may contain a correction or preference"
    )
    if words.strip().startswith(_CLARIFY):

        def extract(match: re.Match[str]) -> str:
            question, answer = match.groups()
            if (
                not answer.strip()
                or answer.strip() == "(No answer provided)"
                or answers.get(question, answer) != answer
            ):
                return match[0]
            answers[question] = answer
            return match[0][: match.start(2) - match.start()]

        return intro + marker + _CLARIFICATION.sub(extract, words) + note + tail, "", True
    return intro + marker + note + tail, words.strip(), False


def tool_messages(
    answers: dict[str, str],
    notes: dict[str, str],
    feedback: str,
    *,
    rejection_words: str | None = None,
) -> tuple[str, ...]:
    """Collect the user's words once across the result, answers and feedback."""
    if (
        feedback in answers.values()
        or feedback in notes.values()
        or (
            feedback.startswith(_CLARIFY)
            and (rejection_words is not None or not _CLARIFICATION.search(feedback))
        )
    ):
        feedback = ""
    bodies = dict.fromkeys((rejection_words, _answers(answers, notes), feedback))
    return tuple(body for body in bodies if body)


@attrs.frozen
class ToolDecision:
    """A possible signal and its user messages before matching parallel results."""

    signal: Literal["interrupt", "rejection"]
    text: str
    messages: tuple[str, ...]
    personal: bool = False
    running: bool = False
    continues_turn: bool = False


def tool_decision(
    row: Row, part: Part, tool: str | None, *, queued_next: bool
) -> ToolDecision | None:
    """Classify a result using the permission source and the user's actual words."""
    assert part.block is not None
    text = part.body
    result = row.get("toolUseResult")
    data = result if isinstance(result, dict) else {}
    denial = row.get("toolDenialKind")
    ended = row.get("toolCallEnded")
    running = ended == "stopped_during_run"
    permission = row.get("permissionDecision") or {}
    decision = permission.get("decision")
    feedback = row.get("userFeedback") or ""
    if (
        row.get("interruptedByCancel")
        or row.get("interruptedBySendNow")
        or denial == "cancelled"
        or (denial == "interrupted" and text.startswith("Claude in Chrome tool call aborted"))
        or (not denial and decision == "cancelled")
        or running
        or (
            not denial
            and tool == "Bash"
            and data.get("interrupted")
            and "Command was aborted before completion" in text
            and queued_next
        )
    ):
        messages = tool_messages(data.get("answers") or {}, question_notes(data), feedback)
        return ToolDecision("interrupt", text, messages, running=running)

    by_person = row.get("toolDenialByPerson")
    source = permission.get("source")
    prompt_aborted = decision == "reject" and source == "user_abort"
    personal = by_person is True or (
        decision == "reject" and source in ("user_reject", "user_temporary")
    )
    automatic = decision == "reject" and source in ("config", "hook", "classifier")
    template = text.startswith(REJECTION_PREFIXES)
    legacy = not denial and not permission and part.block.get("is_error") and template
    rejected = (
        personal
        or prompt_aborted
        or (by_person is None and not automatic and (denial == "user-rejected" or legacy))
    )
    if not rejected:
        return None

    answers = dict(data.get("answers") or {})
    if template:
        body, words, clarification = _rejection(text, answers)
    else:
        body, words, clarification = text, "", text.startswith(_CLARIFY)
    messages = tool_messages(answers, question_notes(data), feedback, rejection_words=words)
    continues_turn = bool(messages) or clarification or feedback.startswith(_CLARIFY)
    personal = personal or continues_turn
    # A previous accept still allows a batch stop to close a waiting call as user-rejected.
    if (
        ended == "stopped_before_run"
        and denial == "user-rejected"
        and decision != "reject"
        and not personal
    ):
        return ToolDecision("interrupt", text, messages)
    return ToolDecision(
        "rejection", body, messages, personal=personal, continues_turn=continues_turn
    )


def has_hook_feedback(row: Row) -> bool:
    """Hook kinds alone describe the run without establishing authorship."""
    return bool(
        row.get("hookText") or row.get("hookTextLead", "").strip() or row.get("hookFeedback")
    )


def hook_denial_lead(row: Row) -> str:
    """The harness can leave a separator around its introduction to a denial."""
    framing = (row.get("permissionDecision") or {}).get("hookFraming") or {}
    return str(framing.get("lead", "")).strip()


def _run(row: Row, content: str | list[Row], queued: bool) -> list[Part]:
    blocks = [{"type": "text", "text": content}] if isinstance(content, str) else content
    results = [i for i, block in enumerate(blocks) if block["type"] == "tool_result"]
    if len(results) > 1:
        _check_decisions(row)
    if results and len(results) == len(blocks):
        return [_tool_result(block) for block in blocks]

    origin = (row.get("origin") or {}).get("kind")
    coordinator = origin == "coordinator"
    human = origin == "human" or (coordinator and row.get("promptSource") == "typed")
    kind: Kind | None = None
    if not human and origin != "channel":
        if coordinator:
            # Context also travels in the user role. Look for an actual submission or relay.
            _, body, _ = split_reminders(text_of(content))
            body = body.lstrip()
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
        elif has_hook_feedback(row):
            kind = "meta"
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
        elif (
            row.get("hostSaysNotTyped")
            or row.get("appContinue")
            or (row.get("textNotTyped") and not row.get("mayNotBeTyped"))
        ):
            kind = "host"

    spans: _Spans = {}
    if kind is None and origin != "channel" and row.get("textAuthors"):
        spans = _author_spans(blocks, row["textAuthors"])
    pieces: list[Part] = []
    start = 0
    for end in [*results, len(blocks)]:
        if start < end or not results:
            run = blocks[start:end]
            stopped = kind == "host" or (kind == "meta" and row.get("interruptedByCancel"))
            if kind and not (stopped and text_of(run) in INTERRUPT_MARKERS):
                lead = row.get("hookTextLead", "").strip() if kind == "meta" else None
                pieces.extend(_non_speech(kind, run, lead))
            else:
                pieces.extend(
                    _speech(run, start, spans, queued or bool(results), human, origin == "channel")
                )
        if end < len(blocks):
            pieces.append(_tool_result(blocks[end]))
            start = end + 1
    if coordinator:
        relay = Relay(via="coordinator", sender=None, envelope="")
        pieces = [
            p.model_copy(update={"relay": relay}) if p.kind in UTTERANCES and not p.relay else p
            for p in pieces
        ]
    return pieces


def _non_speech(kind: Kind, blocks: list[Row], lead: str | None) -> list[Part]:
    if kind == "meta" and all(b["type"] in ("image", "document") for b in blocks):
        return []
    text = text_of(blocks)
    if kind == "meta" and text and all(_IMAGE.fullmatch(line) for line in text.splitlines()):
        return [Part(kind="image_source", raw=text, body=text, images=tuple(_IMAGE.findall(text)))]
    body = text
    if lead and not lead.startswith("Stop hook feedback") and text.lstrip().startswith(lead):
        body = text.lstrip().removeprefix(lead).lstrip()
    # Only real attachments add placeholders. A literal "[image]" is part of the words.
    text_only = None
    if any(b["type"] in ("image", "document") for b in blocks):
        text_only = text_of([b for b in blocks if b["type"] not in ("image", "document")])
    return [Part(kind=kind, raw=text, body=body, text_only=text_only)]


def _speech(
    blocks: list[Row], start: int, spans: _Spans, queued: bool, human: bool, channel: bool
) -> list[Part]:
    texts = [(i, b["text"]) for i, b in enumerate(blocks, start) if b["type"] == "text"]
    if not texts:
        return _typed(text_of(blocks), queued, human, channel)
    attributed = bool(spans) and any(
        author != "pressed" for i, _ in texts for _, _, author in spans.get(i, ())
    )
    result: list[Part] = []
    buffered: list[str] = []
    after_speech: list[Part] = []
    trim_start = trim_end = False

    def flush() -> None:
        nonlocal trim_start, trim_end
        text = "\n".join(buffered)
        if trim_start:
            text = text.lstrip()
        if trim_end:
            text = text.rstrip()
        trim_start = trim_end = False
        if buffered and (text.strip() or not attributed):
            result.extend(_typed(text, queued, human, channel))
        buffered.clear()
        result.extend(after_speech)
        after_speech.clear()

    for index, block in texts:
        leading, middle, trailing = split_reminders(block)
        if leading and (not middle or (not attributed and not buffered)):
            notes = after_speech if attributed and buffered else result
            notes.extend(_reminders(block, leading))
            if not middle:
                trim_start |= not any(word.strip() for word in buffered)
                trim_end = True
                continue
            block = block[leading[-1].stop :].lstrip()
        if _COMMAND.match(block.lstrip()) or (
            not human and block.lstrip().startswith("<bridge_context>")
        ):
            flush()
            result.extend(_typed(block, queued, human, channel))
            continue
        if block.strip():
            trim_end = False
        if index not in spans:
            buffered.append(block)
            continue

        end = len(middle)
        cursor = 0
        kept = marked = ""
        for left, right, author in spans[index]:
            if author == "pressed" or left >= end or not block[left:end].strip():
                continue
            right = min(right, end)
            body = block[left:right]
            kept += block[cursor:left]
            marked += f"{block[cursor:left]}[text by {AUTHORS[author]}]"
            notes = after_speech if "".join([*buffered, kept]).strip() else result
            notes.append(Part(kind=author, body=body, raw=body))
            cursor = right
        if (kept + block[cursor:end]).strip():
            buffered.append(marked + block[cursor:])
        else:
            notes = after_speech if "".join(buffered).strip() else result
            notes.extend(_reminders(block, trailing))

    images = [b for b in blocks if b["type"] != "text"]
    if images and not "".join(buffered).strip() and not any(p.kind in UTTERANCES for p in result):
        buffered[:] = [text_of(images)]
    flush()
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
    if all(piece.kind == "reminder" for piece in pieces):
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
        if element := MACHINE_MESSAGE.fullmatch(split_reminders(raw)[1]):
            sender: Kind = "task_notification" if element[1] == "task-notification" else "peer"
            return [Part(kind=sender, body=raw, raw=raw)]
        return _typed(raw, True, False, False)
    if kind != "user":
        return []
    content = record["message"]["content"]
    if record.get("isCompactSummary"):
        text = text_of(content)
        return [Part(kind="summary", body=text, raw=text)]
    pieces = _run(record, content, record.get("promptSource") == "queued")
    if record.get("interruptedByCancel") and not any(
        p.kind in ("interrupt", "tool_result") for p in pieces
    ):
        # Keep accompanying words separate from the user's action.
        pieces.insert(0, Part(kind="interrupt", body=INTERRUPT_MARKERS[0], raw=""))
    return _with_report(record, pieces)


def _check_decisions(record: Row) -> None:
    data = record.get("toolUseResult")
    if any(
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
    ) or (
        isinstance(data, dict)
        and any(
            data.get(k) for k in ("answers", "annotations", "userModified", "interrupted", "plan")
        )
    ):
        raise ValueError("Ambiguous decision across multiple tool results.")
