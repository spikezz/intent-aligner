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
from collections import Counter, defaultdict
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Literal

import attrs
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from intent_aligner.jsonl import DamagedLine, Record, read_jsonl
from intent_aligner.seeds import BERLIN


class Source(BaseModel):
    """The session, item key (record UUID with an optional suffix) and Berlin-local time."""

    model_config = ConfigDict(frozen=True)

    session: str
    uuid: str
    timestamp: datetime


class UserMessage(BaseModel):
    """A message the user typed; `queued` ones were typed while the AI was working."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["user_message"] = "user_message"
    source: Source
    body: str
    queued: bool
    images: tuple[str, ...]

    @property
    def speaker(self) -> Literal["user"]:
        """Who said it, in the terms of a graph node's `actor`."""
        return "user"


class UserSignal(BaseModel):
    """An ESC interrupt, or a rejected tool call (`tool_use_id` names the call)."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["user_signal"] = "user_signal"
    source: Source
    signal: Literal["interrupt", "rejection"]
    text: str
    tool_use_id: str | None


class ToolCall(BaseModel):
    """One tool_use block; `text` is the rendering the extractor sees."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["tool_call"] = "tool_call"
    source: Source
    tool_use_id: str
    name: str
    input: dict[str, Any]
    text: str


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
    def digest_key(self) -> str:
        """The tool call id for a result, or the item key for a push."""
        return self.tool_use_id if self.tool_use_id is not None else self.source.uuid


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

Item = Annotated[
    Segmentable | UserSignal | ToolCall | Observation,
    Field(discriminator="kind"),
]
ITEM_ADAPTER: TypeAdapter[Item] = TypeAdapter(Item)

INTERRUPT_MARKERS = (
    "[Request interrupted by user]",
    "[Request interrupted by user for tool use]",
)
# Claude Code's fixed openings for a tool call the user turned down. The safety-check
# denial ("denied by a built-in Claude Code safety check") is not the user and stays
# an observation.
REJECTION_PREFIXES = (
    "The user doesn't want to proceed with this tool use",
    "The user doesn't want to take this action right now",
)
_IMAGE_SOURCE = "[Image: source: "
# Records with conversation content are handled explicitly; everything else here
# is session state. An unlisted type raises, so a new CLI version is classified
# before its sessions are cut.
_STATE_TYPES = frozenset(
    {
        "last-prompt",
        "mode",
        "permission-mode",
        "atis-latch",
        "ai-title",
        "queue-operation",
        "agent-name",
        "file-history-snapshot",
        "file-history-delta",
        "cost-state",
        "continued-in",
        # Written by newer CLI versions; none carries conversation content.
        # api-request-blob repeats a request already present as user/assistant records.
        "derived-from",
        "custom-title",
        "bridge-session",
        "relocated",
        "tools-used",
        "api-request",
        "api-request-blob",
        "api-request-route",
        "api-request-shape",
        # Account, PR, preview-page, artifact and worktree bookkeeping (CLI 2.1.2xx-2.1.3xx).
        "session-owner",
        "pr-link",
        "frame-link",
        "artifact-autoreact-ledger",
        "artifact-comment-monitor",
        "worktree-state",
        # Partial Bash output and hook runs; the full output arrives as the tool result.
        "progress",
        # CLI 2.1.353: call-started repeats the tool_use input before the call runs;
        # the data-flow records hold event ids and codes only.
        "call-started",
        "data-flow-records",
        "data-flow-incomplete",
    }
)


# Attachments and system subtypes are closed lists like the record types: each value
# is classified (cli-tracking.md, "归类") before its sessions are cut. A setting
# becomes a system observation only when its value changes; an event becomes one in
# place; only the first nudge of each kind is shown; state yields nothing. queued_command and
# opened_file_in_ide relay the user and are handled on their own.
@attrs.frozen(slots=True)
class _RuleFields:
    container: str
    entry_name: str | None
    body: str


_RULE_ATTACHMENTS = {
    "instructions": _RuleFields("files", "path", "content"),
    "nested_memory": _RuleFields("content", None, "content"),
    "output_style_instructions": _RuleFields("style", "name", "prompt"),
    "invoked_skills": _RuleFields("skills", "name", "content"),
}
_SETTING_ATTACHMENTS = frozenset(
    {
        "output_style",
        "environment",
        "date",
        "date_change",
        "session_context",
        "model",
        "auto_mode",
        "auto_mode_exit",
        "auto_mode_rules",
        "plan_mode",
        "plan_mode_exit",
        "plan_mode_reentry",
        "command_permissions",
        "remote_session_change",
        "skill_listing",
        "dynamic_skill",
        "agent_listing_delta",
        "deferred_tools_delta",
        "deferred_tools_record",
        "mcp_instructions_delta",
        "ultrathink_effort",
        "session_cron_carry",
    }
)
_EVENT_ATTACHMENTS = frozenset(
    {
        "file",
        "edited_text_file",
        "compact_file_reference",
        "task_status",
        "goal_status",
        "plan_file_reference",
        "read_truncation_notice",
        "hook_non_blocking_error",
        "hook_cancelled",
        "hook_system_message",
        "hook_additional_context",
        "critical_system_reminder",
    }
)
_NUDGE_ATTACHMENTS = frozenset(
    {
        "total_tokens_reminder",
        "task_reminder",
        "todo_reminder",
        "silent_turn_reminder",
        "batching_reminder_sent",
    }
)
_STATE_ATTACHMENTS = frozenset(
    {
        "prompt_snapshot",
        "thinking_drop",
        "credential_org",
        "bash_output_audience_note",
        "companion_intro",
    }
)
# Settings that switch one thing on and off share a slot, so "on" after "off" counts
# as a change.
_SETTING_SLOTS = {
    "date_change": "date",
    "auto_mode_exit": "auto_mode",
    "plan_mode_exit": "plan_mode",
    "plan_mode_reentry": "plan_mode",
}
_EVENT_SUBTYPES = frozenset(
    {
        "compact_boundary",
        "scheduled_task_fire",
        "model_refusal_fallback",
        "model_refusal_no_fallback",
        "api_error",
    }
)
# stop_hook_summary: what the Stop hook tells the model arrives as a user record.
# away_summary is written for the returning user; the model does not see it.
_STATE_SUBTYPES = frozenset(
    {
        "turn_duration",
        "stop_hook_summary",
        "bridge_status",
        "informational",
        "local_command",
        "away_summary",
    }
)
# The CLI's own wording for a file the user opened in the IDE, as it appears inline
# in VS Code sessions.
_IDE_OPENED_FILE = (
    "<ide_opened_file>The user opened the file {} in the IDE. This may or may not be "
    "related to the current task.</ide_opened_file>"
)
_GOAL_COMMAND = re.compile(
    r"<command-name>/goal</command-name>.*?<command-args>(.*?)</command-args>", re.DOTALL
)
# Stands in for a /goal objective the harness repeats after the user set it.
_GOAL_CITATION = "[the user's /goal]"
# Meta records with no conversation content: the size note after an image Read
# (the tool result already holds the image), the PDF a Read returned (the tool result
# already names the file; like images, its content is not read) and the caveat before
# local commands.
_SKIPPED_META_PREFIXES = ("[Image: original ", "[document]", "<local-command-caveat>")
# Local slash commands (/login, /rate-limit-options) and their output never reach
# the model.
_LOCAL_COMMAND_PREFIXES = ("<command-name>", "<local-command-stdout>")
# Wrappers the CLI and its bridges put around what the user did or said, kept in the
# message as written: a skill command with its arguments (the skill text follows as a
# meta record), a shell command typed after "!", the file opened or the lines selected
# in VS Code, and the chat header the openclaw bridge puts before a relayed message.
_USER_WRAPPER_PREFIXES = (
    "<command-message>",
    "<bash-input>",
    "<ide_opened_file>",
    "<ide_selection>",
    "<bridge_context>",
)
# Output of a shell command the user ran after "!"; the model sees it.
_USER_SHELL_OUTPUT_PREFIX = "<bash-stdout>"
_LEADING_TAG = re.compile(r"<[\w-]+[\s>]")
# Context the CLI injects into user text; the user never typed it.
_SYSTEM_REMINDER = re.compile(r"<system-reminder>.*?</system-reminder>", re.DOTALL)


def strip_system_reminders(text: str) -> str:
    """Remove the <system-reminder> blocks the CLI injects into user text.

    Only the blocks go: the text around them keeps its own line breaks, and the
    ends are trimmed only when a block was removed.

    Examples:
        >>> strip_system_reminders("fix it<system-reminder>be brief</system-reminder>")
        'fix it'
        >>> strip_system_reminders("<system-reminder>a</system-reminder>\\nhi")
        'hi'
        >>> strip_system_reminders("a<system-reminder>x</system-reminder>\\n\\nb")
        'a\\n\\nb'
        >>> strip_system_reminders("  typed as is  ")
        '  typed as is  '
    """
    stripped = _SYSTEM_REMINDER.sub("", text)
    return text if stripped == text else stripped.strip()


def holds_only_reminders(text: str) -> bool:
    """Whether `text` is <system-reminder> blocks and nothing else, so the user typed none of it.

    Examples:
        >>> holds_only_reminders("<system-reminder>ctx</system-reminder>\\n")
        True
        >>> holds_only_reminders("<system-reminder>ctx</system-reminder>hi")
        False
        >>> holds_only_reminders("")
        False
    """
    return bool(text) and not strip_system_reminders(text)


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


@attrs.define(slots=True, kw_only=True)
class _ClaudeState:
    """What earlier records of one Claude session decide about later ones."""

    seen_nudges: set[str] = attrs.Factory(set)
    repeated_nudges: Counter[str] = attrs.Factory(Counter)
    rules: set[tuple[str, str]] = attrs.Factory(set)
    settings: dict[str, str] = attrs.Factory(dict)
    goals: dict[str, re.Pattern[str]] = attrs.Factory(dict)
    opened_files: set[str] = attrs.Factory(set)

    def changed_setting(self, slot: str, text: str) -> bool:
        """Record the value of a setting; whether it differs from the slot's last one."""
        if self.settings.get(slot) == text:
            return False
        self.settings[slot] = text
        return True

    def new_goal(self, objective: str) -> bool:
        """Record a /goal objective; whether this is its first appearance in the file."""
        words = objective.split()
        key = " ".join(words)
        if key in self.goals:
            return False
        # The harness re-flows the objective when it repeats it (a goal check-in puts
        # it on one line), so it is matched across any whitespace.
        self.goals[key] = re.compile(r"\s+".join(map(re.escape, words)))
        return True

    def cite_goals(self, text: str) -> str:
        """`text` with every known /goal objective replaced by a citation."""
        for pattern in self.goals.values():
            text = pattern.sub(_GOAL_CITATION, text)
        return text


def claude_units(merged: Path, nudges: Counter[str] | None = None) -> Iterator[Item]:
    """Yield the items of a merged Claude conversation in file (= timeline) order.

    A user message is held back, together with what the attachments after it yield,
    until another record yields something, so that the image source records
    following it can be attached; the CLI writes attachments between the two.
    The first nudge per session and kind is kept. Each later one increments
    `nudges` for its kind even when its text changes.
    Raises ValueError on a record type or shape this cutter does not know.
    """
    from intent_aligner.parts import part_of

    states = defaultdict[str, _ClaudeState](_ClaudeState)
    # A slice shares its session's digests. Rebuild the cutter state so repeats
    # before the slice do not reappear with keys that have no digest.
    part = part_of(merged)
    if part is not None and part.first_line > 1:
        for earlier in read_jsonl(Path(part.source)):
            if earlier.line >= part.first_line - 1:
                break
            if isinstance(earlier, Record) and _image_sources(earlier.data) is None:
                state = states[earlier.data.get("sessionId", "")]
                for _ in _record_items(earlier.data, f"{part.source}:{earlier.line}", state):
                    pass
        for state in states.values():
            state.repeated_nudges.clear()

    pending: UserMessage | None = None
    held: list[Item] = []
    for entry in read_jsonl(merged):
        if isinstance(entry, DamagedLine):
            raise ValueError(f"{merged}:{entry.line} is damaged; rebuild the merged corpus.")
        record = entry.data
        kind = record.get("type")
        if not isinstance(kind, str):
            # A record without a string type is damage, not a new CLI version.
            raise ValueError(
                f"{merged}:{entry.line} has no record type; rebuild the merged corpus."
            )
        image_paths = _image_sources(record)
        if image_paths is not None:
            if pending is None:
                raise ValueError(
                    f"{merged}:{entry.line} image source record {record['uuid']} follows no "
                    "user message; check its parentUuid chain."
                )
            pending = pending.model_copy(update={"images": (*pending.images, *image_paths)})
            continue
        state = states[record.get("sessionId", "")]
        items = list(_record_items(record, f"{merged}:{entry.line}", state))
        if not items:
            continue
        message_free = not any(isinstance(item, UserMessage) for item in items)
        if pending is not None and kind == "attachment" and message_free:
            held.extend(items)
            continue
        if pending is not None:
            yield pending
            yield from held
            pending, held = None, []
        for item in items:
            if isinstance(item, UserMessage):
                pending = item
            elif pending is not None:
                held.append(item)
            else:
                yield item
    if pending is not None:
        yield pending
        yield from held
    if nudges is not None:
        for state in states.values():
            nudges.update(state.repeated_nudges)


def _source(record: dict[str, Any]) -> Source:
    stamp = datetime.fromisoformat(record["timestamp"]).astimezone(BERLIN)
    return Source(session=record["sessionId"], uuid=record["uuid"], timestamp=stamp)


def _text_of(content: str | list[dict[str, Any]]) -> str:
    """Join the text blocks; images become "[image]" (their content is not read)."""
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for block in content:
        if block["type"] == "text":
            parts.append(block["text"])
        elif block["type"] == "image":
            parts.append("[image]")
        elif block["type"] == "document":
            parts.append("[document]")
        elif block["type"] == "tool_reference":
            parts.append(f"[tool reference: {block['tool_name']}]")
        else:
            raise ValueError(f"Unknown content block type {block['type']!r}; extend _text_of.")
    return "\n".join(parts)


def _message_body(content: str | list[dict[str, Any]]) -> str:
    """The typed text of a message; pasted images sit beside it as image blocks.

    The text already holds an "[Image #N]" marker per pasted image, and segment
    offsets count from the start of this text. VS Code puts the IDE wrapper and the
    typed text in separate blocks; they are joined with a line break. An attached PDF
    is a document block, not read, like an image.
    """
    if isinstance(content, str):
        return content
    for block in content:
        if block["type"] not in ("text", "image", "document"):
            raise ValueError(f"Unknown block type {block['type']!r} in a user message.")
    texts: list[str] = [block["text"] for block in content if block["type"] == "text"]
    if not texts:
        raise ValueError("Expected a text block in a user message, got none.")
    return "\n".join(texts)


def _image_sources(record: dict[str, Any]) -> list[str] | None:
    """Image paths of a "[Image: source: <path>]" meta record, None for any other record."""
    if record.get("type") != "user" or not record.get("isMeta"):
        return None
    text = _text_of(record["message"]["content"])
    if not text.startswith(_IMAGE_SOURCE):
        return None
    return [line.removeprefix(_IMAGE_SOURCE).removesuffix("]") for line in text.splitlines()]


def _record_items(record: dict[str, Any], where: str, state: _ClaudeState) -> Iterator[Item]:
    """The items of one record; the harness's repeats of a /goal objective become a citation."""
    pushes = 0
    for item in _record_items_as_written(record, where, state):
        if isinstance(item, Observation) and item.origin != "tool_result":
            pushes += 1
            source = item.source
            if pushes > 1:
                source = source.model_copy(update={"uuid": f"{source.uuid}#push-{pushes}"})
            item = item.model_copy(update={"source": source, "text": state.cite_goals(item.text)})
        yield item


def _record_items_as_written(
    record: dict[str, Any], where: str, state: _ClaudeState
) -> Iterator[Item]:
    kind = record.get("type")
    if kind in _STATE_TYPES:
        return
    if kind == "attachment":
        yield from _attachment_items(record, where, state)
    elif kind == "system":
        yield from _system_items(record, where, state)
    elif kind == "assistant":
        yield from _assistant_items(record)
    elif kind == "user":
        yield from _user_items(record, where, state)
    else:
        raise ValueError(f"{where} has unknown record type {kind!r}; add it to units.py.")


def _attachment_items(record: dict[str, Any], where: str, state: _ClaudeState) -> Iterator[Item]:
    attachment = record["attachment"]
    kind = attachment["type"]
    if kind == "queued_command":
        yield from _queued_items(record, where, state)
    elif kind == "opened_file_in_ide":
        if attachment["filename"] not in state.opened_files:
            state.opened_files.add(attachment["filename"])
            text = _IDE_OPENED_FILE.format(attachment["filename"])
            yield from _human_items(record, text, queued=False)
    elif kind == "goal_status":
        yield from _goal_status_items(record, state)
    elif kind == "deferred_tools_record" and not attachment["entries"]:
        # Without entries the record only notes tool-input copies or name-only
        # announcements; letting it fill the slot would repeat the full tool list
        # at the next record that carries one.
        return
    elif kind in _RULE_ATTACHMENTS:
        yield from _rule_items(record, attachment, state)
    elif kind in _SETTING_ATTACHMENTS:
        slot, text = _setting(attachment)
        if state.changed_setting(slot, text):
            yield _observation(record, "system", text)
    elif kind in _EVENT_ATTACHMENTS:
        yield _observation(record, "system", _attachment_text(attachment))
    elif kind in _NUDGE_ATTACHMENTS:
        if kind in state.seen_nudges:
            state.repeated_nudges[kind] += 1
        else:
            state.seen_nudges.add(kind)
            yield _observation(record, "system", _attachment_text(attachment))
    elif kind not in _STATE_ATTACHMENTS:
        raise ValueError(
            f"{where} has unknown attachment type {kind!r}; classify it in units.py "
            "(cli-tracking.md, 归类)."
        )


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
        elif index < len(lines) and line.strip() and not line.startswith(("    ", "\t")):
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

    An attachment made solely of headings, separators and whitespace has no body.
    Otherwise the sections concatenate to the original text.
    """
    lines = text.splitlines(keepends=True)
    path: list[tuple[int, str]] = []
    sections: list[tuple[int, int, int, str]] = []
    start = content = 0

    def finish(stop: int) -> None:
        nonlocal start
        body = [i for i in range(content, stop) if _has_rule_text(lines[i])]
        if body:
            heading = " / ".join(name for _, name in path)
            sections.append((start, body[0], body[-1] + 1, heading))
            start = stop

    for begin, end, level, title in _headings(lines):
        finish(begin)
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


def _rule_items(
    record: dict[str, Any], attachment: dict[str, Any], state: _ClaudeState
) -> Iterator[SystemRules]:
    rule = _RULE_ATTACHMENTS[attachment["type"]]
    value = attachment.get(rule.container)
    if not value:
        return
    entries = value if isinstance(value, list) else [value]
    source = _source(record)
    number = 0
    for entry in entries:
        text = entry.get(rule.body)
        if not text:
            continue
        name = entry[rule.entry_name] if rule.entry_name is not None else attachment["path"]
        for heading, body in rule_sections(text):
            # Number before deduplication to keep keys independent of earlier records.
            number += 1
            if (name, body) in state.rules:
                continue
            state.rules.add((name, body))
            key = source.model_copy(update={"uuid": f"{source.uuid}#rule-{number}"})
            yield SystemRules(source=key, name=name, heading=heading, body=body)


def _queued_items(record: dict[str, Any], where: str, state: _ClaudeState) -> Iterator[Item]:
    attachment = record["attachment"]
    prompt = attachment["prompt"]
    text = _text_of(prompt)
    origin = (attachment.get("origin") or {}).get("kind")
    # A Telegram message relayed through a channel plugin is the user's own words.
    if origin in ("human", "channel"):
        yield from _human_items(record, _message_body(prompt), queued=True)
    elif origin == "task-notification" or text.startswith("<task-notification>"):
        yield _observation(record, "task_notification", text)
    elif origin is None:
        yield from _unlabelled_items(record, _message_body(prompt), where, state, queued=True)
    else:
        yield _observation(record, "system", text)


def _goal_status_items(record: dict[str, Any], state: _ClaudeState) -> Iterator[Item]:
    """The Stop hook's verdict on a /goal; the objective is the user's the first time it appears.

    The CLI writes an unmet sentinel when the goal is set, often just before the /goal
    command and alone when the command was queued, so the objective can appear here
    first. The sentinel itself is no verdict.
    """
    status = record["attachment"]
    if state.new_goal(status["condition"]):
        yield from _human_items(record, status["condition"], queued=False)
    if status.get("sentinel") and not status["met"]:
        return
    verdict = {"met": status["met"], "reason": status.get("reason")}
    yield _observation(record, "system", render_tool_call("goal_status", _present(verdict)))


def _setting(attachment: dict[str, Any]) -> tuple[str, str]:
    """The slot a setting fills and the text of its value."""
    kind = attachment["type"]
    if kind == "date_change":
        return "date", render_tool_call("date", {"date": attachment["newDate"]})
    if kind == "dynamic_skill":
        return f"{kind}:{attachment['skillDir']}", _attachment_text(attachment)
    return _SETTING_SLOTS.get(kind, kind), _attachment_text(attachment)


def _attachment_text(attachment: dict[str, Any]) -> str:
    """The attachment as "type:" plus its fields, long text unwrapped so it reads as written."""
    kind = attachment["type"]
    fields = {key: value for key, value in attachment.items() if key != "type"}
    if kind == "session_context":
        fields = {**fields.pop("context"), **fields}
    elif kind == "environment":
        fields = {**fields.pop("snapshot"), **fields}
    elif kind == "file" and fields["content"]["type"] == "text":
        fields["content"] = fields["content"]["file"]["content"]
    elif kind == "deferred_tools_record":
        fields = {"entries": fields["entries"]}
        fields["entries"] = "\n\n".join(
            f"{e['name']}: {e['description']}" for e in fields["entries"]
        )
    elif kind == "mcp_instructions_delta":
        fields["addedBlocks"] = "\n\n".join(fields["addedBlocks"])
    elif kind in ("agent_listing_delta", "deferred_tools_delta"):
        fields["addedLines"] = "\n".join(fields.get("addedLines") or [])
    elif kind == "hook_additional_context":
        fields["content"] = "\n".join(fields["content"])
    return render_tool_call(kind, _present(fields))


def _present(fields: dict[str, Any]) -> dict[str, Any]:
    """The fields that hold a value; False and 0 are values."""
    return {key: value for key, value in fields.items() if value not in (None, "", [], {})}


def _system_items(record: dict[str, Any], where: str, state: _ClaudeState) -> Iterator[Item]:
    subtype = record.get("subtype")
    if subtype == "local_command":
        # Newer CLI versions write a typed slash command as a system record.
        yield from _goal_command_items(record, record["content"], state)
    elif subtype in _STATE_SUBTYPES:
        return
    elif subtype == "api_error":
        # The error's shape differs across CLI versions; the HTTP headers carry nothing.
        error = {key: value for key, value in record["error"].items() if key != "headers"}
        retry = {"retryAttempt": record.get("retryAttempt"), "maxRetries": record.get("maxRetries")}
        yield _observation(record, "system", render_tool_call(subtype, _present(error | retry)))
    elif subtype == "model_refusal_no_fallback":
        yield _observation(
            record, "system", record["content"] or record.get("apiRefusalExplanation") or ""
        )
    elif subtype in _EVENT_SUBTYPES:
        yield _observation(record, "system", record["content"])
    else:
        raise ValueError(
            f"{where} has unknown system subtype {subtype!r}; classify it in units.py "
            "(cli-tracking.md, 归类)."
        )


def _goal_command_items(record: dict[str, Any], raw: str, state: _ClaudeState) -> Iterator[Item]:
    """A /goal command with an objective is the user's message; other local commands are not.

    /goal runs locally, but its objective reaches the model through the Stop hook for
    the rest of the session. It is a message only the first time it appears.
    """
    goal = _GOAL_COMMAND.search(strip_system_reminders(raw))
    if goal is not None and goal.group(1).strip() and state.new_goal(goal.group(1)):
        yield from _human_items(record, raw, queued=False)
    else:
        yield from _reminder_observation(record, raw)


def _assistant_items(record: dict[str, Any]) -> Iterator[Item]:
    # Synthetic records (API errors, usage limits) are the CLI speaking, not the model.
    synthetic = record.get("isApiErrorMessage") or record["message"]["model"] == "<synthetic>"
    for block in record["message"]["content"]:
        if block["type"] in ("thinking", "redacted_thinking"):
            continue
        if block["type"] == "tool_use":
            yield ToolCall(
                source=_source(record),
                tool_use_id=block["id"],
                name=block["name"],
                input=block["input"],
                text=render_tool_call(block["name"], block["input"]),
            )
        elif block["type"] == "fallback":
            switch = {"from": block["from"]["model"], "to": block["to"]["model"]}
            yield _observation(record, "system", render_tool_call("fallback", switch))
        elif block["type"] == "text" and synthetic:
            yield _observation(record, "system", block["text"])
        elif block["type"] == "text":
            yield AIText(source=_source(record), text=block["text"])
        else:
            raise ValueError(f"Unknown assistant block type {block['type']!r} in {record['uuid']}.")


def _user_items(record: dict[str, Any], where: str, state: _ClaudeState) -> Iterator[Item]:
    if record.get("isCompactSummary"):
        return
    content = record["message"]["content"]
    origin = (record.get("origin") or {}).get("kind")
    if origin == "human":
        yield from _human_items(record, _message_body(content), queued=False)
        return
    if isinstance(content, list) and any(b["type"] == "tool_result" for b in content):
        for block in content:
            yield _tool_result_item(record, block)
        return
    raw = _text_of(content)
    # The record is classified without its reminders. An observation keeps them in its
    # text; next to anything else they become a system observation of their own.
    text = strip_system_reminders(raw)
    if record.get("isMeta"):
        if origin == "channel":
            # A Telegram message relayed through a channel plugin is the user's own words.
            yield from _human_items(record, _message_body(content), queued=False)
        elif text.startswith(_SKIPPED_META_PREFIXES):
            yield from _reminder_observation(record, raw)
        else:
            notification = origin == "task-notification"
            yield _observation(record, "task_notification" if notification else "system", raw)
    elif text in INTERRUPT_MARKERS:
        yield from _reminder_observation(record, raw)
        yield UserSignal(source=_source(record), signal="interrupt", text=text, tool_use_id=None)
    elif origin == "task-notification":
        yield _observation(record, "task_notification", raw)
    elif holds_only_reminders(raw):
        yield _observation(record, "system", raw)
    elif origin is None:
        yield from _unlabelled_items(record, _message_body(content), where, state, queued=False)
    else:
        raise ValueError(
            f"{where} user record {record['uuid']} (origin {origin!r}) is neither a "
            f"message, a signal nor an observation: {text[:200]!r}"
        )


def _unlabelled_items(
    record: dict[str, Any], raw: str, where: str, state: _ClaudeState, *, queued: bool
) -> Iterator[Item]:
    """Text without an origin that no record flag explains: the user's, unless wrapped.

    The CLI labels typed text with `origin` only from 2.1.220 on, only in interactive
    sessions, and not when the text starts with "/" (it is tried as a command first);
    -p and VS Code sessions never carry it. Text the CLI writes itself is flagged
    isMeta, isCompactSummary or as a tool result, or is a fixed marker, all handled
    before this. A leading tag outside the known wrappers raises, because it may be a
    new harness wrapper rather than typed text.
    """
    text = strip_system_reminders(raw)
    if text.startswith(_LOCAL_COMMAND_PREFIXES):
        yield from _goal_command_items(record, raw, state)
        return
    if text.startswith(_USER_SHELL_OUTPUT_PREFIX):
        yield _observation(record, "system", raw)
        return
    if record.get("isSidechain"):
        raise ValueError(
            f"{where} user record {record['uuid']} is a subagent prompt the main agent "
            "wrote; cut the main session instead of a subagent transcript."
        )
    if _LEADING_TAG.match(text) and not text.startswith(_USER_WRAPPER_PREFIXES):
        raise ValueError(
            f"{where} user record {record['uuid']} starts with an unknown tag: "
            f"{text[:200]!r}; classify the wrapper in units.py."
        )
    yield from _human_items(record, raw, queued=queued)


def _tool_result_item(record: dict[str, Any], block: dict[str, Any]) -> Item:
    if block["type"] != "tool_result":
        raise ValueError(f"Tool result record {record['uuid']} also holds a {block['type']!r}.")
    text = _text_of(block.get("content") or "")
    if text.startswith(REJECTION_PREFIXES):
        return UserSignal(
            source=_source(record),
            signal="rejection",
            text=text,
            tool_use_id=block["tool_use_id"],
        )
    return Observation(
        source=_source(record),
        origin="tool_result",
        text=text,
        tool_use_id=block["tool_use_id"],
        is_error=bool(block.get("is_error")),
    )


def _observation(record: dict[str, Any], origin: PushedOrigin, text: str) -> Observation:
    return Observation(
        source=_source(record), origin=origin, text=text, tool_use_id=None, is_error=False
    )


def _reminder_observation(record: dict[str, Any], text: str) -> Iterator[Observation]:
    """The <system-reminder> blocks of `text`, verbatim, as one system observation."""
    blocks = _SYSTEM_REMINDER.findall(text)
    if blocks:
        yield _observation(record, "system", "\n".join(blocks))


def _human_items(record: dict[str, Any], typed: str, *, queued: bool) -> Iterator[Item]:
    """What the CLI injected into a typed message, then the message the user typed.

    The CLI wrote the reminders, not the user, so they leave the message body but are
    kept as a system observation.
    """
    yield from _reminder_observation(record, typed)
    if not holds_only_reminders(typed):
        body = strip_system_reminders(typed)
        yield UserMessage(source=_source(record), body=body, queued=queued, images=())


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
# The UI copies of model-side items; ContextCompaction and Reasoning are not content.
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
_CODEX_SKIPPED_RESPONSES = frozenset({"reasoning", "additional_tools", "configuration_update"})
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
    answers to request_user_input_async become that call's tool result, as Claude's
    AskUserQuestion answers are. A goal set with /goal is a user message the first
    time its objective appears; status changes are state.
    Raises ValueError on a record shape this cutter does not know.
    """
    acted = False
    question_calls: set[str] = set()
    objectives: dict[str, str] = {}
    for entry in read_jsonl(merged):
        if isinstance(entry, DamagedLine):
            raise ValueError(f"{merged}:{entry.line} is damaged; rebuild the merged corpus.")
        record = entry.data
        kind, payload = record["type"], record.get("payload", {})
        where = f"{merged}:{entry.line}"
        if kind in _CODEX_STATE_TYPES:
            continue
        if kind == "event_msg":
            event = payload["type"]
            if event == "task_started":
                acted = False
            elif event == "item_completed" and payload["item"]["type"] == "UserMessage":
                yield _codex_user_item(record, payload["item"], acted)
            elif event == "item_completed" and payload["item"]["type"] not in _CODEX_SKIPPED_ITEMS:
                raise ValueError(f"{where} has unknown item type {payload['item']['type']!r}.")
            elif event == "turn_aborted":
                yield _codex_interrupt(record, payload, where)
            elif event == "thread_goal_updated":
                goal = payload["goal"]
                if objectives.get(goal["threadId"]) != goal["objective"]:
                    objectives[goal["threadId"]] = goal["objective"]
                    yield _codex_goal(record, goal["objective"], acted)
            elif event not in _CODEX_STATE_EVENTS:
                raise ValueError(f"{where} has unknown event type {event!r}; add it to units.py.")
        elif kind == "response_item":
            for item in _codex_response_items(record, payload, question_calls, where):
                acted = acted or isinstance(item, ToolCall | AIText)
                yield item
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
