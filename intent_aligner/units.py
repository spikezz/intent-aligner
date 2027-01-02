"""Cut a merged Claude or Codex conversation into processing units, in timeline order.

The unit kinds and processing order are described in docs/public/architecture.md.
Segmentation walks a pointer through user messages, AI text and sections of
standing system rules. Only user and AI speech open conversation rounds.

Usage: python -m intent_aligner.units MERGED.jsonl --out UNITS.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
from bisect import bisect_right
from collections import Counter
from collections.abc import Iterator, Sequence
from datetime import UTC, datetime
from itertools import chain, takewhile
from pathlib import Path
from typing import Annotated, Any, Literal

import attrs
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, TypeAdapter

from intent_aligner.jsonl import DamagedLine, Record, read_jsonl
from intent_aligner.merge import missing_record
from intent_aligner.seeds import BERLIN

THINKING_SEPARATOR = "\n\n"


class Source(BaseModel):
    """The session, optionally suffixed record UUID, Berlin-local time and Claude input metadata."""

    model_config = ConfigDict(frozen=True)

    session: str
    uuid: str
    timestamp: datetime
    own_note: bool | None = Field(default=None, exclude_if=lambda value: value is None)
    accepted_suggestion: bool | None = Field(default=None, exclude_if=lambda value: value is None)
    tool_call_ended: str | None = Field(default=None, exclude_if=lambda value: value is None)
    joined_notice_lengths: tuple[StrictInt, ...] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    joined_notice_own: tuple[StrictBool | None, ...] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    joined_notice_run_ids: tuple[str | None, ...] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


class Relay(BaseModel):
    """Transport metadata kept out of the sender's words and evidence offsets."""

    model_config = ConfigDict(frozen=True)

    via: str
    sender: str | None
    envelope: str


class UserMessage(BaseModel):
    """A message the user typed; `queued` ones were typed while the AI was working."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["user_message"] = "user_message"
    source: Source
    body: str
    queued: bool
    delivered: bool = True
    images: tuple[str, ...]
    relay: Relay | None = None

    @property
    def speaker(self) -> Literal["user"]:
        """Who said it, in the terms of a graph node's `actor`."""
        return "user"


class UserSignal(BaseModel):
    """An interrupt, permission decision or correction to a tool proposal."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["user_signal"] = "user_signal"
    source: Source
    signal: Literal["interrupt", "rejection", "approval", "correction"]
    text: str
    tool_use_id: str | None
    interrupted_by_cancel: bool = Field(default=False, exclude_if=lambda value: not value)


class ToolCall(BaseModel):
    """One tool_use block; `text` is the rendering the extractor sees."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["tool_call"] = "tool_call"
    source: Source
    tool_use_id: str
    name: str
    input: dict[str, Any]
    text: str
    message_id: str | None = None


PushedOrigin = Literal["task_notification", "system"]


class Observation(BaseModel):
    """What the environment reported; `tool_use_id` is set for tool results."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["observation"] = "observation"
    source: Source
    origin: Literal["tool_result"] | PushedOrigin
    text: str
    tool_use_id: str | None
    is_error: bool

    @property
    def is_system_message(self) -> bool:
        return self.tool_use_id is None

    @property
    def digest_key(self) -> str:
        """The tool call id for a result, or the item key for a push."""
        if self.is_system_message:
            return self.source.uuid
        assert self.tool_use_id is not None
        return self.tool_use_id


class AIThinking(BaseModel):
    """Readable context for the next action, outside the speech and intent passes."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["ai_thinking"] = "ai_thinking"
    source: Source
    text: str
    message_id: str | None = None

    @property
    def digest_key(self) -> str:
        """The item key distinguishes multiple thinking blocks in one message."""
        return self.source.uuid


class AIText(BaseModel):
    """What the AI said to the user."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["ai_text"] = "ai_text"
    source: Source
    text: str

    @property
    def speaker(self) -> Literal["ai"]:
        """Who said it, in the terms of a graph node's `actor`."""
        return "ai"

    @property
    def body(self) -> str:
        """The text under the name a user message's has, so speech is handled one way."""
        return self.text

    @property
    def images(self) -> tuple[str, ...]:
        """Always empty: only user messages carry images."""
        return ()


class SystemRules(BaseModel):
    """One verbatim section of standing rules supplied by the harness."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["system_rules"] = "system_rules"
    source: Source
    name: str
    heading: str
    body: str

    @property
    def speaker(self) -> Literal["system"]:
        """The actor that issued these rules."""
        return "system"

    @property
    def images(self) -> tuple[()]:
        """Rule attachments carry no images."""
        return ()


Actor = Literal["user", "ai", "system"]
Speech = UserMessage | AIText
Segmentable = Speech | SystemRules
SPEAKER_NAMES = {"user": "用户", "ai": "AI", "system": "系统"}


def speaker_label(message: Segmentable) -> str:
    """Show the sender and delivery status without changing evidence offsets."""
    label = SPEAKER_NAMES[message.speaker]
    if isinstance(message, UserMessage) and message.relay:
        relay = message.relay
        channel = relay.via.rsplit(":", 1)[-1] if relay.via.startswith("plugin:") else relay.via
        label += f"，经 {channel} 转达"
        if relay.sender:
            label += f"，发送者 {relay.sender}"
    if isinstance(message, UserMessage) and not message.delivered:
        label += "已输入，AI 未收到"
    return label


Item = Annotated[
    Segmentable | AIThinking | UserSignal | ToolCall | Observation,
    Field(discriminator="kind"),
]
ITEM_ADAPTER: TypeAdapter[Item] = TypeAdapter(Item)


def _answers_same_message(
    items: Sequence[Item], index: int, result: Observation, action: ToolCall
) -> bool:
    """A result carries the tool use ID but omits the assistant message ID."""
    if result.is_system_message or action.message_id is None:
        return False
    for pos in range(index - 1, -1, -1):
        item = items[pos]
        if item.source.session != action.source.session:
            break
        if isinstance(item, ToolCall) and item.tool_use_id == result.tool_use_id:
            return item.message_id == action.message_id
    return False


def thinking_before(items: Sequence[Item], index: int) -> list[int]:
    """Parallel calls can occupy separate records of one Claude message."""
    action = items[index]
    if not isinstance(action, ToolCall | AIText):
        return []
    found = []
    for pos in range(index - 1, -1, -1):
        previous = items[pos]
        if previous.source.session != action.source.session:
            break
        if isinstance(previous, AIThinking):
            found.append(pos)
            continue
        if not isinstance(action, ToolCall):
            break
        if isinstance(previous, Observation) and _answers_same_message(
            items, pos, previous, action
        ):
            continue
        if not isinstance(previous, ToolCall) or (previous.message_id or previous.source.uuid) != (
            action.message_id or action.source.uuid
        ):
            break
    return found[::-1]


INTERRUPT_MARKERS = (
    "[Request interrupted by user]",
    "[Request interrupted by user for tool use]",
)
_REMINDER_TAG = re.compile(r"<system-reminder(?:\s[^<>]*)?>|</system-reminder>")


def split_reminders(text: str) -> tuple[list[slice], str, list[slice]]:
    """Return reminder spans in the original text and the words between them.

    Only whitespace next to an extracted reminder goes with it. A quoted
    opening tag in the middle must not claim the closing tag of a later note.

    Examples:
        >>> note = "<system-reminder>context</system-reminder>"
        >>> split_reminders("fix it" + note)[1]
        'fix it'
        >>> split_reminders(note + "\\nhi")[1]
        'hi'
        >>> split_reminders("a" + note + "\\n\\nb")[1]
        'a<system-reminder>context</system-reminder>\\n\\nb'
        >>> split_reminders("  typed as is  ")[1]
        '  typed as is  '
    """
    if "<system-reminder" not in text:
        return [], text, []
    tags = list(_REMINDER_TAG.finditer(text))
    partner: dict[int, int] = {}
    unclosed: list[int] = []
    for i, tag in enumerate(tags):
        if not tag[0].startswith("</"):
            unclosed.append(i)
        elif unclosed:
            partner[i] = unclosed.pop()
            partner[partner[i]] = i

    leading: list[slice] = []
    trailing: list[slice] = []
    start, end = 0, len(text)
    first, last = 0, len(tags) - 1

    def at_start() -> bool:
        return (
            first <= last
            and not tags[first][0].startswith("</")
            and not text[start : tags[first].start()].strip()
        )

    def take_leading(close: int) -> None:
        nonlocal first, start
        opening = tags[first].start()
        first, start = close + 1, tags[close].end()
        leading.append(slice(opening, start))

    while at_start() and first in partner:
        take_leading(partner[first])
    unbalanced = at_start()
    while last > first and last in partner and tags[last][0].startswith("</"):
        opening = tags[partner[last]].start()
        if text[tags[last].end() : end].strip():
            break
        # A real leading note can mention the tag in a sentence. A note after typed
        # words begins on its own line.
        if unbalanced and not text[:opening].rstrip(" \t").endswith(("\n", "</system-reminder>")):
            break
        trailing.append(slice(opening, tags[last].end()))
        last, end = partner[last] - 1, opening
    trailing.reverse()
    if unbalanced and not trailing:
        close = next((i for i in range(first, last + 1) if tags[i][0].startswith("</")), None)
        if close is not None:
            take_leading(close)

    middle = text[start:end]
    if leading:
        middle = middle.lstrip()
    if trailing:
        middle = middle.rstrip()
    return leading, middle, trailing


def render_tool_call(name: str, args: dict[str, Any]) -> str:
    """Render a call as "Name:" plus one "key: value" line per argument, values in full.

    Examples:
        >>> print(render_tool_call("Bash", {"command": "ls", "timeout": 5}))
        Bash:
        command: ls
        timeout: 5
    """
    lines = [f"{name}:"]
    for key, value in args.items():
        text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
        lines.append(f"{key}: {text}")
    return "\n".join(lines)


def claude_units(merged: Path, nudges: Counter[str] | None = None) -> Iterator[Item]:
    """Cut Claude records in timeline order and count repeated nudges by kind."""
    from intent_aligner.claude_cut import cut

    return cut(merged, nudges)


_RULE_LIMIT = 6_000
_FENCE = re.compile(r" {0,3}(`{3,}|~{3,})(.*)")
_ATX = re.compile(r" {0,3}(#{1,6})(?:[ \t]+(.*)|$)")
_SETEXT = re.compile(r" {0,3}(=+|-+)[ \t]*")
_HORIZONTAL_RULE = re.compile(r" {0,3}([*_-])(?:[ \t]*\1){2,}[ \t]*")


def _headings(lines: list[str]) -> Iterator[tuple[int, int, int, str]]:
    """Line ranges, levels and titles of headings outside fenced code."""
    fence = ""
    index = 0
    while index < len(lines):
        start = index
        line = lines[index].rstrip("\r\n")
        index += 1
        marker = _FENCE.fullmatch(line)
        if fence:
            if marker and marker[1].startswith(fence) and not marker[2].strip():
                fence = ""
            continue
        if marker and (marker[1][0] == "~" or "`" not in marker[2]):
            fence = marker[1]
            continue
        atx = _ATX.fullmatch(line)
        if atx:
            title = re.sub(r"(?:^|[ \t]+)#+[ \t]*$", "", atx[2] or "")
            yield start, index, len(atx[1]), title.strip()
        elif (
            index < len(lines)
            and line.strip()
            and not re.match(r"^(?:\s|>|[-+*]\s|\d+[.)]\s)", line)
            and "|" not in line
        ):
            underline = _SETEXT.fullmatch(lines[index].rstrip("\r\n"))
            if underline and not _SETEXT.fullmatch(line) and not _HORIZONTAL_RULE.fullmatch(line):
                index += 1
                yield start, index, 1 if underline[1][0] == "=" else 2, line.strip()


def _has_rule_text(line: str) -> bool:
    return bool(line.strip()) and not _HORIZONTAL_RULE.fullmatch(line.rstrip())


def _rule_chunks(heading: str, prefix: str, content: str, suffix: str) -> Iterator[tuple[str, str]]:
    """Prefer blank lines and keep some body text on both sides of each cut."""
    body = prefix + content + suffix
    start = 0
    if len(body) > _RULE_LIMIT:
        blanks = [m.end() for m in re.finditer(r"(?m)^[ \t]*\r?\n", body)]
        last = len(prefix) + len(content.rstrip()) - 1
        cursor = 0
        while len(body) - cursor > _RULE_LIMIT and cursor < last:
            limit = min(cursor + _RULE_LIMIT, last)
            index = bisect_right(blanks, limit)
            blank = blanks[index - 1] if index else 0
            begin = max(cursor, len(prefix))
            # A hard cut can land directly before a run of separators.
            for end in (blank, limit):
                if end > begin and any(
                    _has_rule_text(line) for line in body[begin:end].splitlines()
                ):
                    yield heading, body[start:end]
                    start = cursor = end
                    break
            else:
                cursor = limit
    yield heading, body[start:]


def rule_sections(text: str) -> Iterator[tuple[str, str]]:
    """Keep structural lines with the next body, or the last body at the end.

    A leaf heading can itself be a directive. Parent headings accompany their
    first child. Only separators and whitespace have no independent meaning.
    """
    lines = text.splitlines(keepends=True)
    path: list[tuple[int, str]] = []
    sections: list[tuple[int, int, int, str]] = []
    start = content = 0

    def finish(stop: int, next_level: int = 0) -> None:
        nonlocal start
        body = [i for i in range(content, stop) if _has_rule_text(lines[i])]
        if not body and path and next_level <= path[-1][0]:
            body = [content - 1]
        if body:
            heading = " / ".join(name for _, name in path)
            sections.append((start, body[0], body[-1] + 1, heading))
            start = stop

    for begin, end, level, title in _headings(lines):
        finish(begin, level)
        while path and path[-1][0] >= level:
            path.pop()
        path.append((level, title))
        content = end
    finish(len(lines))

    for i, (start, first, end, heading) in enumerate(sections):
        stop = sections[i + 1][0] if i + 1 < len(sections) else len(lines)
        yield from _rule_chunks(
            heading,
            "".join(lines[start:first]),
            "".join(lines[first:end]),
            "".join(lines[end:stop]),
        )


# Codex keeps two copies of the conversation: `response_item` records are what the
# model saw, `item_completed` events are what the UI showed. User messages come from
# the UI copy, because the model copy mixes them with injected context (environment,
# goal continuations, skill files, images); everything else comes from the model copy.
_CODEX_STATE_TYPES = frozenset(
    {"session_meta", "turn_context", "world_state", "token_usage_record", "compacted"}
)
_CODEX_STATE_EVENTS = frozenset(
    {"task_complete", "token_count", "thread_settings_applied", "item_completed"}
)
# The UI copies of model-side items and compaction metadata.
_CODEX_SKIPPED_ITEMS = frozenset(
    {
        "AgentMessage",
        "CommandExecution",
        "ContextCompaction",
        "Extension",
        "FileChange",
        "ImageView",
        "McpToolCall",
        "Reasoning",
        "WebSearch",
    }
)
_CODEX_SKIPPED_RESPONSES = frozenset({"additional_tools", "configuration_update"})
_QUESTION_TOOL = "request_user_input_async"
# The question tool returns this at once; the answers arrive later as a user message.
_QUESTION_ACK = '{"accepted":true}'
_QUESTION_REPLY = re.compile(
    r"<send_user_message_question_reply>\n(.*)\n</send_user_message_question_reply>", re.DOTALL
)
_USER_SHELL = "<user_shell_command>"


class _QuestionAnswer(BaseModel):
    """One answer in a Codex question reply; questionItemId is a JSON [tool, call_id, n]."""

    model_config = ConfigDict(frozen=True)

    question: str
    answer: str
    questionItemId: str

    @property
    def call_id(self) -> str:
        """The call_id of the request_user_input_async call this answers."""
        return str(json.loads(self.questionItemId)[1])


_ANSWERS_ADAPTER: TypeAdapter[list[_QuestionAnswer]] = TypeAdapter(list[_QuestionAnswer])


def codex_units(merged: Path) -> Iterator[Item]:
    """Yield the items of a merged Codex conversation in file (= timeline) order.

    A user message is `queued` when the AI already acted in the current turn. The
    answers to request_user_input_async become that call's tool result. A goal set with
    /goal is a user message the first time its objective appears. Status changes are state.
    Raises ValueError on a record shape this cutter does not know.
    """
    for _, item in codex_rows(merged):
        yield item


def codex_rows(merged: Path) -> Iterator[tuple[int, Item]]:
    """Keep record identity in session coordinates and return slice-local positions."""
    from intent_aligner.parts import part_of

    part = part_of(merged)
    offset = part.first_line - 1 if part else 0
    entries = read_jsonl(merged)
    if part and offset:
        # A question acknowledgement in the slice can belong to a call before
        # its window. The same prefix supplies the timestamp of a torn first row.
        prefix = takewhile(lambda row: row.line < offset, read_jsonl(Path(part.source)))
        rows = (attrs.evolve(row, line=row.line + offset) for row in entries)
        entries = chain(prefix, rows)
    for line, item in _codex_items(merged, entries):
        if line >= offset:
            yield line - offset, item


def _codex_items(
    merged: Path, entries: Iterator[Record | DamagedLine]
) -> Iterator[tuple[int, Item]]:
    acted = False
    question_calls: set[str] = set()
    objectives: dict[str, str] = {}
    stamp = datetime.fromtimestamp(0, UTC)
    for entry in entries:
        if isinstance(entry, DamagedLine):
            record = missing_record(entry, merged.stem, merged.name, stamp)
        else:
            record = entry.data
        stamp = datetime.fromisoformat(record["timestamp"])
        if notice := record.get("_merge", {}).get("missing"):
            yield (
                entry.line,
                Observation(
                    source=_codex_source(record, record["uuid"]),
                    origin="system",
                    text=notice,
                    tool_use_id=None,
                    is_error=False,
                ),
            )
            continue
        kind, payload = record["type"], record.get("payload", {})
        where = f"{merged}:{entry.line}"
        if kind in _CODEX_STATE_TYPES:
            continue
        if kind == "event_msg":
            event = payload["type"]
            if event == "task_started":
                acted = False
            elif event == "item_completed" and payload["item"]["type"] == "UserMessage":
                yield entry.line, _codex_user_item(record, payload["item"], acted)
            elif event == "item_completed" and payload["item"]["type"] not in _CODEX_SKIPPED_ITEMS:
                raise ValueError(f"{where} has unknown item type {payload['item']['type']!r}.")
            elif event == "turn_aborted":
                yield entry.line, _codex_interrupt(record, payload, where)
            elif event == "thread_goal_updated":
                goal = payload["goal"]
                if objectives.get(goal["threadId"]) != goal["objective"]:
                    objectives[goal["threadId"]] = goal["objective"]
                    yield entry.line, _codex_goal(record, goal["objective"], acted)
            elif event not in _CODEX_STATE_EVENTS:
                raise ValueError(f"{where} has unknown event type {event!r}; add it to units.py.")
        elif kind == "response_item":
            for item in _codex_response_items(record, payload, question_calls, where):
                acted = acted or isinstance(item, ToolCall | AIText)
                yield entry.line, item
        else:
            raise ValueError(f"{where} has unknown record type {kind!r}; add it to units.py.")


def _codex_source(record: dict[str, Any], uuid: str) -> Source:
    stamp = datetime.fromisoformat(record["timestamp"]).astimezone(BERLIN)
    return Source(session=record["_merge"]["session"], uuid=uuid, timestamp=stamp)


def _codex_user_item(record: dict[str, Any], message: dict[str, Any], acted: bool) -> Item:
    source = _codex_source(record, message["id"])
    texts = [block["text"] for block in message["content"] if block["type"] == "text"]
    if len(texts) != 1:
        raise ValueError(
            f"Expected one text block in user message {message['id']}, got {len(texts)}."
        )
    reply = _QUESTION_REPLY.fullmatch(texts[0])
    if reply is not None:
        answers = _ANSWERS_ADAPTER.validate_json(reply.group(1))
        call_ids = {answer.call_id for answer in answers}
        if len(call_ids) != 1:
            raise ValueError(
                f"Question reply {message['id']} answers {len(call_ids)} calls; expected 1."
            )
        text = "\n\n".join(f"问题：{a.question}\n回答：{a.answer}" for a in answers)
        return Observation(
            source=source,
            origin="tool_result",
            text=text,
            tool_use_id=call_ids.pop(),
            is_error=False,
        )
    images = tuple(block["path"] for block in message["content"] if block["type"] == "local_image")
    return UserMessage(source=source, body=texts[0], queued=acted, images=images)


def _codex_interrupt(record: dict[str, Any], payload: dict[str, Any], where: str) -> UserSignal:
    if payload["reason"] != "interrupted":
        raise ValueError(f"{where} aborts a turn for {payload['reason']!r}; decide what it means.")
    # Codex writes no text for ESC; Claude's marker keeps both platforms' windows alike.
    return UserSignal(
        source=_codex_source(record, payload["turn_id"]),
        signal="interrupt",
        text=INTERRUPT_MARKERS[0],
        tool_use_id=None,
    )


def _codex_goal(record: dict[str, Any], objective: str, acted: bool) -> UserMessage:
    uuid = f"{record['_merge']['session']}:{record['ordinal']}"
    return UserMessage(source=_codex_source(record, uuid), body=objective, queued=acted, images=())


def _codex_response_items(
    record: dict[str, Any], payload: dict[str, Any], question_calls: set[str], where: str
) -> Iterator[Item]:
    response = payload["type"]
    if response in _CODEX_SKIPPED_RESPONSES:
        return
    if response == "reasoning":
        text = THINKING_SEPARATOR.join(
            part["text"]
            for part in payload.get("summary") or ()
            if part.get("type") == "summary_text" and (part.get("text") or "").strip()
        )
        if text:
            uuid = payload.get("id")
            if not uuid:
                origin = record["_merge"]
                position = record.get("ordinal")
                if position is None:
                    position = f"{origin['file']}:{origin['line']}"
                uuid = f"{origin['session']}:{position}"
            yield AIThinking(source=_codex_source(record, uuid), text=text)
        return
    source = _codex_source(record, payload["id"])
    if response == "message":
        yield from _codex_message_items(payload, source)
    elif response in ("custom_tool_call", "function_call"):
        name, args = _codex_call(payload, where)
        if name == _QUESTION_TOOL:
            question_calls.add(payload["call_id"])
        yield ToolCall(
            source=source,
            tool_use_id=payload["call_id"],
            name=name,
            input=args,
            text=render_tool_call(name, args),
        )
    elif response == "web_search_call":
        name, args = "web_search", payload["action"]
        yield ToolCall(
            source=source,
            tool_use_id=payload["id"],
            name=name,
            input=args,
            text=render_tool_call(name, args),
        )
    elif response in ("custom_tool_call_output", "function_call_output"):
        if payload["call_id"] in question_calls and payload["output"] == _QUESTION_ACK:
            return
        yield Observation(
            source=source,
            origin="tool_result",
            text=_codex_output_text(payload["output"]),
            tool_use_id=payload["call_id"],
            is_error=False,
        )
    else:
        raise ValueError(f"{where} has unknown response item {response!r}; add it to units.py.")


def _codex_message_items(payload: dict[str, Any], source: Source) -> Iterator[Item]:
    """Assistant text, and the output of a shell command the user ran with "!".

    Other user-role messages are the model's copy of user messages or injected
    context, and developer messages are injected instructions.
    """
    text = "\n".join(block["text"] for block in payload["content"] if "text" in block)
    if payload["role"] == "assistant":
        yield AIText(source=source, text=text)
    elif payload["role"] == "user" and text.startswith(_USER_SHELL):
        yield Observation(
            source=source, origin="system", text=text, tool_use_id=None, is_error=False
        )


def _codex_call(payload: dict[str, Any], where: str) -> tuple[str, dict[str, Any]]:
    """Name and arguments; a custom call's free-form input becomes the one argument "input"."""
    if payload["type"] == "custom_tool_call":
        return payload["name"], {"input": payload["input"]}
    name = (
        f"{payload['namespace']}.{payload['name']}" if payload.get("namespace") else payload["name"]
    )
    args = json.loads(payload["arguments"])
    if not isinstance(args, dict):
        raise ValueError(f"{where} call {payload['call_id']} has non-object arguments.")
    return name, args


def _codex_output_text(output: str | list[dict[str, Any]]) -> str:
    """Join the text blocks; images become "[image]" (their content is not read)."""
    if isinstance(output, str):
        return output
    parts: list[str] = []
    for block in output:
        if block["type"] == "input_text":
            parts.append(block["text"])
        elif block["type"] == "input_image":
            parts.append("[image]")
        else:
            raise ValueError(
                f"Unknown tool output block type {block['type']!r}; extend _codex_output_text."
            )
    return "\n".join(parts)


def conversation_units(merged: Path, nudges: Counter[str] | None = None) -> Iterator[Item]:
    """The items of a merged conversation, cut by the platform its file name starts with.

    `nudges` counts the repeated Claude nudge attachments skipped on the way; Codex has none.
    """
    if merged.name.startswith("claude-"):
        return claude_units(merged, nudges)
    if merged.name.startswith("codex-"):
        return codex_units(merged)
    raise ValueError(f"{merged.name} names no platform; merged files start with claude- or codex-.")


def main() -> None:
    """CLI entry point: write the items of MERGED as JSONL; print counts per kind and repeated nudge."""
    parser = argparse.ArgumentParser(description="Cut a merged conversation into units.")
    parser.add_argument("merged", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    counts: Counter[str] = Counter()
    nudges: Counter[str] = Counter()
    with args.out.open("w", encoding="utf-8") as out:
        for item in conversation_units(args.merged, nudges):
            counts[item.kind] += 1
            out.write(item.model_dump_json() + "\n")
    for kind, n in counts.most_common():
        print(f"{n:7,}  {kind}")
    for kind, n in nudges.most_common():
        print(f"{n:7,}  repeated {kind}")


if __name__ == "__main__":
    main()
