"""Cut Claude Code records with per-session state."""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

import attrs

from intent_aligner.claude_relay import deliveries
from intent_aligner.claude_timeline import Timeline, local_command, scan, timeline_rows
from intent_aligner.seeds import BERLIN
from intent_aligner.units import (
    _SYSTEM_REMINDER,
    INTERRUPT_MARKERS,
    THINKING_SEPARATOR,
    AIText,
    AIThinking,
    Item,
    Observation,
    PushedOrigin,
    Source,
    SystemRules,
    ToolCall,
    UserMessage,
    UserSignal,
    holds_only_reminders,
    render_tool_call,
    rule_sections,
    strip_system_reminders,
)

# Claude Code's fixed openings for a tool call the user turned down. The safety-check
# denial ("denied by a built-in Claude Code safety check") is not the user and stays
# an observation.
REJECTION_PREFIXES = (
    "The user doesn't want to proceed with this tool use",
    "The user doesn't want to take this action right now",
    "User denied this tool use.",
)
_IMAGE_SOURCE = "[Image: source: "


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
_RULE_TEXT = {
    "auto_mode",
    "auto_mode_exit",
    "auto_mode_rules",
    "plan_mode",
    "plan_mode_exit",
    "plan_mode_reentry",
    "remote_session_change",
    "critical_system_reminder",
    "bash_output_audience_note",
    "mcp_instructions_delta",
}
_SETTING_ATTACHMENTS = {
    "output_style",
    "environment",
    "date",
    "date_change",
    "session_context",
    "model",
    "command_permissions",
    "skill_listing",
    "dynamic_skill",
    "agent_listing_delta",
    "deferred_tools_delta",
    "session_cron_carry",
}
_EVENT_ATTACHMENTS = {
    "file",
    "edited_text_file",
    "compact_file_reference",
    "task_status",
    "read_truncation_notice",
    "hook_non_blocking_error",
    "hook_cancelled",
    "hook_system_message",
    "hook_additional_context",
    "ultrathink_effort",
}
_NOT_SENT = {
    "command_permissions",
    "hook_cancelled",
    "hook_non_blocking_error",
    "hook_system_message",
}
_UNSEEN = "[Not seen by the AI] "
_NUDGE_ATTACHMENTS = frozenset(
    {
        "total_tokens_reminder",
        "task_reminder",
        "todo_reminder",
        "silent_turn_reminder",
        "batching_reminder_sent",
        "companion_intro",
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
_LOCAL_COMMAND_PREFIXES = (
    "<command-name>",
    "<command-message>",
    "<local-command-stdout>",
    "<local-command-stderr>",
)
_USER_WRAPPER_PREFIXES = (
    "<bash-input>",
    "<ide_opened_file>",
    "<ide_selection>",
    "<bridge_context>",
    "<channel ",
)
# Output of a shell command the user ran after "!"; the model sees it.
_USER_SHELL_OUTPUT_PREFIX = "<bash-stdout>"
_LEADING_TAG = re.compile(r"<[\w-]+[\s>]")


@attrs.define(slots=True, kw_only=True)
class _ClaudeState:
    """What earlier records of one Claude session decide about later ones."""

    timeline: Timeline
    line: int = 0
    copies: dict[str, dict[str, Any]] = attrs.Factory(dict)
    events: set[str] = attrs.Factory(set)
    definitions: set[str] = attrs.Factory(set)
    names: dict[str, str] = attrs.Factory(dict)
    proposals: dict[str, dict[str, Any]] = attrs.Factory(dict)
    skills: dict[str, str] = attrs.Factory(dict)
    scheduled: dict[str, str] = attrs.Factory(dict)
    paths: dict[str, str] = attrs.Factory(dict)
    seen_nudges: set[str] = attrs.Factory(set)
    repeated_nudges: Counter[str] = attrs.Factory(Counter)
    rules: set[str] = attrs.Factory(set)
    settings: dict[str, str] = attrs.Factory(dict)
    goals: dict[str, re.Pattern[str]] = attrs.Factory(dict)
    opened_files: set[str] = attrs.Factory(set)
    thinking: list[str] = attrs.Factory(list)

    def repeated(self, row: dict[str, Any], where: str) -> bool:
        """Ignore reserialized messages only after comparing their conversation content."""
        uuid = row["uuid"]
        payload: dict[str, Any] = {
            k: v
            for k, v in row.items()
            if k
            not in {
                "_merge",
                "cwd",
                "gitBranch",
                "slug",
                "parentUuid",
                "version",
                "sessionKind",
                "promptId",
                "toolUseResult",
            }
        }
        if "message" in payload:
            payload["message"] = {
                k: v for k, v in row["message"].items() if k not in ("usage", "stop_reason")
            }
        result = row.get("toolUseResult")
        if isinstance(result, dict):
            payload["decisions"] = {
                k: result[k] for k in ("answers", "plan", "interrupted") if k in result
            }
            if notes := _question_notes(result):
                payload["notes"] = notes
            if result.get("userModified"):
                payload["modified"] = result
        if uuid not in self.copies:
            self.copies[uuid] = payload
            return False
        if self.copies[uuid] != payload:
            raise ValueError(f"{where} has conflicting content for repeated UUID {uuid}.")
        return True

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


def cut(merged: Path, nudges: Counter[str] | None = None) -> Iterator[Item]:
    """Restore session state from the prefix and keep lookahead across both slice boundaries."""
    from intent_aligner.parts import part_of

    part = part_of(merged)
    original = Path(part.source) if part else merged
    offset = part.first_line - 1 if part else 0
    size = original.stat().st_size
    timelines = scan(original, size)
    states: dict[str, _ClaudeState] = {}

    def records(path: Path, start: int, stop: int | None = None) -> Iterator[Item]:
        pending: UserMessage | None = None
        held: list[Item] = []
        limit = size if path == original else path.stat().st_size
        for line, record, timeline in timeline_rows(path, timelines, limit, start):
            if stop is not None and line >= stop:
                break
            session = record["sessionId"]
            if session not in states:
                states[session] = _ClaudeState(timeline=timeline)
            state = states[session]
            state.line = line
            if line in timeline.skipped:
                continue
            where = f"{path}:{line}"
            uuid = record["uuid"]
            if uuid in timeline.repeated_ids and state.repeated(record, where):
                continue
            images = _image_sources(record)
            if images is not None:
                if pending is None or pending.source.session != session:
                    raise ValueError(
                        f"{where} image source record {record['uuid']} follows no user message; check its parentUuid chain."
                    )
                pending = pending.model_copy(update={"images": (*pending.images, *images)})
                continue
            items = list(_record_items(record, where, state))
            if not items:
                continue
            # A local /goal acknowledgement can intervene before its pasted image paths.
            kind = record.get("type")
            hold = (
                kind == "attachment"
                or record.get("isMeta")
                or record.get("subtype") == "local_command"
                or (
                    kind == "user"
                    and str(record["message"]["content"]).startswith("<local-command-")
                )
            )
            for item in items:
                if pending and (isinstance(item, UserMessage) or not hold):
                    yield pending
                    yield from held
                    pending, held = None, []
                if isinstance(item, UserMessage):
                    pending = item
                elif pending:
                    held.append(item)
                else:
                    yield item
        if pending:
            yield pending
            yield from held

    if offset:
        for _ in records(original, 0, offset):
            pass
        for state in states.values():
            state.repeated_nudges.clear()
    yield from records(merged, offset)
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
    pushes = speeches = thoughts = 0
    for item in _record_items_as_written(record, where, state):
        if isinstance(item, Observation) and item.origin != "tool_result":
            pushes += 1
            source = item.source
            if pushes > 1:
                source = source.model_copy(update={"uuid": f"{source.uuid}#push-{pushes}"})
            item = item.model_copy(update={"source": source, "text": state.cite_goals(item.text)})
        elif isinstance(item, AIThinking):
            thoughts += 1
            if thoughts > 1:
                key = item.source.model_copy(
                    update={"uuid": f"{item.source.uuid}#thinking-{thoughts}"}
                )
                item = item.model_copy(update={"source": key})
        elif isinstance(item, UserMessage | AIText):
            speeches += 1
            if speeches > 1:
                key = item.source.model_copy(
                    update={"uuid": f"{item.source.uuid}#speech-{speeches}"}
                )
                item = item.model_copy(update={"source": key})
        yield item


def _record_items_as_written(
    record: dict[str, Any], where: str, state: _ClaudeState
) -> Iterator[Item]:
    kind = record.get("type")
    if kind is None and record.get("_merge", {}).get("missing"):
        yield _observation(record, "system", record["_merge"]["missing"])
    elif state.line in state.timeline.commands:
        yield from _human_items(record, state.timeline.commands[state.line], queued=False)
    elif kind == "queue-operation":
        for text, delivered in state.timeline.queue.get(state.line, []):
            if text.startswith("<task-notification>"):
                yield _observation(
                    record, "task_notification", text if delivered else _UNSEEN + text
                )
            else:
                yield from _human_items(record, text, queued=True, delivered=delivered)
    elif kind in ("permission-mode", "custom-title"):
        value = record["permissionMode" if kind == "permission-mode" else "customTitle"]
        if state.changed_setting(kind, value):
            yield _observation(record, "system", f"{_UNSEEN}{kind}: {value}")
    elif kind == "api-request-shape":
        prompts = record["shape"].get("system") or []
        yield from _sections(record, state, [("systemPrompt", b["text"]) for b in prompts])
    elif kind == "attachment":
        yield from _attachment_items(record, where, state)
        _remember_paths(state, record["attachment"], record["uuid"])
        _remember_paths(state, record.get("rendered"), record["uuid"])
    elif kind == "system":
        yield from _system_items(record, state)
    elif kind == "assistant":
        yield from _assistant_items(record, state)
    elif kind == "user":
        yield from _user_items(record, where, state)


def _remember_paths(state: _ClaudeState, data: Any, source: str) -> None:
    pattern = state.timeline.file_pattern
    if pattern is None:
        return
    if isinstance(data, dict):
        for value in data.values():
            _remember_paths(state, value, source)
    elif isinstance(data, list):
        for value in data:
            _remember_paths(state, value, source)
    elif isinstance(data, str):
        for match in pattern.finditer(data):
            # Keep the literal prefix searchable instead of testing a lookbehind at every byte.
            if match.start() and re.match(r"[\w./-]", data[match.start() - 1]):
                continue
            state.paths.setdefault(match[0], source)


def _event(record: dict[str, Any], state: _ClaudeState, text: str) -> Iterator[Observation]:
    if text.strip() and text not in state.events:
        state.events.add(text)
        yield _observation(record, "system", text)


def _attachment_items(record: dict[str, Any], where: str, state: _ClaudeState) -> Iterator[Item]:
    a = record["attachment"]
    kind = a["type"]
    if kind == "queued_command":
        yield from _queued_items(record, where, state)
    elif kind == "opened_file_in_ide":
        if a["filename"] not in state.opened_files:
            state.opened_files.add(a["filename"])
            text = (
                _attachment_body(record)
                if "rendered" in record
                else _IDE_OPENED_FILE.format(a["filename"])
            )
            yield from _human_items(record, text, queued=False)
    elif kind == "goal_status":
        yield from _goal_status_items(record, state)
    elif kind == "deferred_tools_record":
        fresh = []
        for entry in a["entries"]:
            key = json.dumps(entry, sort_keys=True)
            if key not in state.definitions:
                state.definitions.add(key)
                fresh.append(entry)
        if fresh:
            yield _observation(record, "system", _attachment_text({**a, "entries": fresh}))
    elif kind in _RULE_ATTACHMENTS:
        yield from _rule_items(record, a, state)
    elif kind == "prompt_snapshot":
        prompts = a["systemPrompt"]
        entries = [("cliPrefix", a["cliPrefix"])] if a.get("cliPrefix") else []
        entries.extend(
            ("systemPrompt", p) for p in ([prompts] if isinstance(prompts, str) else prompts)
        )
        yield from _sections(record, state, entries)
    elif kind in _RULE_TEXT:
        yield from _sections(record, state, [(kind, _attachment_body(record))])
    elif kind in _SETTING_ATTACHMENTS:
        text = _attachment_body(record)
        if kind == "session_cron_carry":
            wakeup = a.get("wakeup") or {}
            if call := state.scheduled.get(wakeup.get("prompt", "")):
                text = _attachment_body(
                    {
                        **record,
                        "attachment": {
                            **a,
                            "wakeup": {**wakeup, "prompt": f"See tool call {call}."},
                        },
                    }
                )
        slot = "date" if kind == "date_change" else kind
        if kind == "dynamic_skill":
            slot += ":" + a["skillDir"]
        comparison = text
        if kind == "environment":
            snapshot = {
                k: v for k, v in a["snapshot"].items() if k not in ("workingDirectory", "cwd")
            }
            comparison = json.dumps(snapshot, sort_keys=True)
        if state.changed_setting(slot, comparison):
            yield _observation(record, "system", text)
    elif kind in _EVENT_ATTACHMENTS:
        if kind == "file" and (prior := state.paths.get(a["filename"])):
            text = f"File {a['filename']} was previously named in {prior}."
        else:
            text = _attachment_body(record)
        yield from _event(record, state, text)
    elif kind in _NUDGE_ATTACHMENTS:
        if kind in state.seen_nudges:
            state.repeated_nudges[kind] += 1
        else:
            state.seen_nudges.add(kind)
            yield _observation(record, "system", _attachment_body(record))


def _sections(
    record: dict[str, Any], state: _ClaudeState, entries: list[tuple[str, str]]
) -> Iterator[SystemRules]:
    source = _source(record)
    number = 0
    for name, text in entries:
        for heading, body in rule_sections(text):
            number += 1
            if body in state.rules:
                continue
            state.rules.add(body)
            key = source.model_copy(update={"uuid": f"{source.uuid}#rule-{number}"})
            yield SystemRules(source=key, name=name, heading=heading, body=body)


_REMINDER_TAG = re.compile(r"</?system-reminder[^>]*>")


def _rendered(record: dict[str, Any]) -> str:
    return "\n".join(_text_of(block["content"]) for block in record["rendered"])


def _rule_items(record: dict[str, Any], a: dict[str, Any], state: _ClaudeState) -> Iterator[Item]:
    rule = _RULE_ATTACHMENTS[a["type"]]
    value = a.get(rule.container)
    entries = []
    for entry in value if isinstance(value, list) else [value]:
        if entry and (body := entry.get(rule.body)):
            name = entry[rule.entry_name] if rule.entry_name else a["path"]
            entries.append((name, body))
    yield from _sections(record, state, entries)
    if "rendered" in record:
        framing = _rendered(record)
        for _, body in entries:
            if body.strip():
                source = body.strip()
                # Some renderers quote every line of a file as Markdown.
                quoted = "\n".join("> " + line for line in source.splitlines())
                framing = framing.replace(quoted if quoted in framing else source, "\0", 1)
        for part in _REMINDER_TAG.sub("", framing).split("\0"):
            yield from _event(record, state, part.strip())


def _queued_items(record: dict[str, Any], where: str, state: _ClaudeState) -> Iterator[Item]:
    attachment = record["attachment"]
    prompt = attachment["prompt"]
    text = _text_of(prompt)
    origin = (attachment.get("origin") or {}).get("kind")
    # A Telegram message relayed through a channel plugin is the user's own words.
    if origin in (None, "human", "channel") and text.startswith(_LOCAL_COMMAND_PREFIXES):
        yield from _local_items(record, text, state)
    elif origin in ("human", "channel"):
        yield from _human_items(record, _message_body(prompt), queued=True)
    elif origin == "peer":
        yield _peer(record, attachment["origin"], text)
    elif (
        origin == "task-notification"
        or attachment.get("commandMode") == "task-notification"
        or text.startswith("<task-notification>")
    ):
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
    reason = status.get("reason")
    if not status["met"] and reason and any(reason in t for t in state.timeline.feedback):
        return
    verdict = {"met": status["met"], "reason": reason}
    yield from _event(record, state, _UNSEEN + render_tool_call("goal_status", _present(verdict)))


def _attachment_body(record: dict[str, Any]) -> str:
    a = record["attachment"]
    kind = a["type"]
    if "rendered" in record:
        text = _REMINDER_TAG.sub("", _rendered(record)).strip()
    elif kind == "date_change":
        text = render_tool_call("date", {"date": a["newDate"]})
    elif kind in (
        "critical_system_reminder",
        "auto_mode_rules",
        "silent_turn_reminder",
        "batching_reminder_sent",
        "total_tokens_reminder",
    ) and (body := a.get("content") or a.get("text")):
        text = body
    else:
        text = _attachment_text(a)
    return _UNSEEN + text if kind in _NOT_SENT else text


def _attachment_text(attachment: dict[str, Any]) -> str:
    """The attachment as "type:" plus its fields, long text unwrapped so it reads as written."""
    kind = attachment["type"]
    fields = {
        key: value
        for key, value in attachment.items()
        if key not in ("type", "surfacedDefinitions", "digests")
    }
    if kind == "session_context":
        fields = {**fields.pop("context"), **fields}
    elif kind == "environment":
        fields = {**fields.pop("snapshot"), **fields}
    elif (
        kind == "file"
        and isinstance(fields["content"], dict)
        and fields["content"]["type"] == "text"
    ):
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


def _system_items(record: dict[str, Any], state: _ClaudeState) -> Iterator[Item]:
    subtype = record["subtype"]
    if subtype == "local_command":
        yield from _local_items(record, record["content"], state)
    elif subtype == "api_error":
        error = {key: value for key, value in record["error"].items() if key != "headers"}
        retry = {k: record.get(k) for k in ("retryAttempt", "maxRetries", "cause")}
        yield _observation(
            record, "system", _UNSEEN + render_tool_call(subtype, _present(error | retry))
        )
    elif subtype in ("model_refusal_no_fallback", "model_refusal_fallback"):
        text = record.get("content") or ""
        explanation = record.get("apiRefusalExplanation")
        if explanation and explanation not in text:
            text = (text + "\n" + explanation).strip()
        yield from _event(record, state, text)
    elif subtype in ("compact_boundary", "scheduled_task_fire"):
        yield from _event(record, state, record["content"])
    elif subtype in ("informational", "bridge_status"):
        text = record["content"]
        for field in ("upgradeNudge", "url"):
            if record.get(field) and record[field] not in text:
                text += "\n" + record[field]
        yield from _event(record, state, _UNSEEN + text)
    elif subtype == "stop_hook_summary":
        for error in record.get("hookErrors") or []:
            yield from _event(record, state, _UNSEEN + error)
        for context in record.get("hookAdditionalContext") or []:
            yield from _event(record, state, context)


_TERMINAL_ESCAPE = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07]*?(?:\x07|\x1b\\))")
_OUTPUT = re.compile(r"<local-command-(stdout|stderr)>(.*?)</local-command-\1>", re.S)


def _local_items(record: dict[str, Any], raw: str, state: _ClaudeState) -> Iterator[Item]:
    text = strip_system_reminders(raw)
    yield from _reminder_observation(record, raw)
    command = local_command(text)
    if command is not None:
        queued = record["type"] == "attachment" or record.get("promptSource") == "queued"
        if command.partition(" ")[0] == "/goal":
            goal = _GOAL_COMMAND.search(text)
            if goal and goal[1].strip() and state.new_goal(goal[1]):
                yield UserMessage(source=_source(record), body=text, queued=queued, images=())
        else:
            yield UserMessage(source=_source(record), body=command, queued=queued, images=())
    outputs = _OUTPUT.findall(text)
    if not outputs and command is None:
        raise ValueError(f"Unrecognized local command in {record['uuid']}.")
    for _, output in outputs:
        clean = _TERMINAL_ESCAPE.sub("", output).strip()
        if clean:
            yield _observation(record, "system", clean)


def _assistant_items(record: dict[str, Any], state: _ClaudeState) -> Iterator[Item]:
    message = record["message"]
    for block in message["content"]:
        if block["type"] == "thinking":
            text = block.get("thinking") or ""
            if not text.strip():
                continue
            if message.get("model") == "<synthetic>" and text.strip() in THINKING_SEPARATOR.join(
                state.thinking
            ):
                continue
            state.thinking.append(text)
            yield AIThinking(source=_source(record), text=text, message_id=message.get("id"))
        elif block["type"] == "tool_use":
            call_id, name, args = block["id"], block["name"], block["input"]
            state.names[call_id] = name
            if name in ("ScheduleWakeup", "CronCreate") and args.get("prompt"):
                state.scheduled[args["prompt"]] = call_id
            if name in ("Edit", "Write", "NotebookEdit", "ExitPlanMode"):
                state.proposals[call_id] = args
            if name == "Skill" and args.get("skill"):
                state.skills[call_id] = args["skill"]
            _remember_paths(state, args, call_id)
            text = render_tool_call(name, args)
            wire = record.get("wireToolInputs", {}).get(call_id, {})
            original = {k: v for k, v in wire.items() if k not in args or args[k] != v}
            if original:
                _remember_paths(state, original, call_id)
                text += "\n" + render_tool_call("Original arguments", original)
            yield ToolCall(
                source=_source(record),
                tool_use_id=call_id,
                name=name,
                input=args,
                text=text,
                message_id=message.get("id"),
            )
        elif block["type"] == "fallback":
            switch = {"from": block["from"]["model"], "to": block["to"]["model"]}
            yield _observation(record, "system", render_tool_call("fallback", switch))
        elif block["type"] == "text":
            text = block["text"]
            if record.get("isApiErrorMessage") or (
                message["model"] == "<synthetic>" and text == "No response requested."
            ):
                yield _observation(record, "system", text)
            else:
                yield AIText(source=_source(record), text=text)
    explanation = (message.get("stop_details") or {}).get("explanation")
    if explanation and not any(explanation in t for t in state.timeline.system_text):
        yield from _event(record, state, _UNSEEN + explanation)


def _peer(record: dict[str, Any], origin: dict[str, Any], text: str) -> Observation:
    return _observation(
        record, "system", f"Message from {origin.get('name') or 'another Claude session'}:\n{text}"
    )


def _user_items(record: dict[str, Any], where: str, state: _ClaudeState) -> Iterator[Item]:
    if record.get("isCompactSummary"):
        return
    content = record["message"]["content"]
    origin = (record.get("origin") or {}).get("kind")
    queued = record.get("promptSource") == "queued"
    if isinstance(content, list) and any(b["type"] == "tool_result" for b in content):
        for block in content:
            if block["type"] == "tool_result":
                yield from _result_items(record, block, state)
        other = [b for b in content if b["type"] != "tool_result"]
        if other:
            yield from _unlabelled_items(record, _message_body(other), where, state, queued=True)
        return
    raw = _text_of(content)
    text = strip_system_reminders(raw)
    if origin == "peer":
        yield _peer(record, record["origin"], raw)
    elif text.startswith(_LOCAL_COMMAND_PREFIXES):
        yield from _local_items(record, raw, state)
    elif origin in ("human", "channel") or (
        origin is None
        and not record.get("isSidechain")
        and text.startswith(("<bridge_context>", "<channel "))
    ):
        yield from _human_items(record, _message_body(content), queued=queued)
    elif text in INTERRUPT_MARKERS:
        yield from _reminder_observation(record, raw)
        if state.line not in state.timeline.repeated_stops:
            yield UserSignal(
                source=_source(record), signal="interrupt", text=text, tool_use_id=None
            )
    elif origin == "task-notification" or text.startswith("<task-notification>"):
        yield _observation(record, "task_notification", raw)
    elif record.get("isMeta") or record.get("wakeupSource") or record.get("scheduledFireId"):
        if (call := record.get("sourceToolUseID")) or record.get("invokedSkill"):
            name = (
                (record.get("invokedSkill") or {}).get("name")
                or state.skills.get(str(call))
                or str(call)
            )
            yield from _sections(record, state, [(name, raw)])
        elif text in state.scheduled:
            yield from _reminder_observation(record, raw)
            yield _observation(
                record, "system", f"Scheduled prompt from tool call {state.scheduled[text]}."
            )
        elif text.startswith(("[Image: original ", "<local-command-caveat>")) or (
            isinstance(content, list) and all(b["type"] in ("image", "document") for b in content)
        ):
            yield from _reminder_observation(record, raw)
        else:
            yield _observation(record, "system", (_UNSEEN if record.get("isVirtual") else "") + raw)
    elif holds_only_reminders(raw):
        yield _observation(record, "system", raw)
    elif origin is None:
        yield from _unlabelled_items(record, _message_body(content), where, state, queued=queued)
    else:
        raise ValueError(f"{where} user record {record['uuid']} has unknown origin {origin!r}.")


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
    if text.startswith(_USER_SHELL_OUTPUT_PREFIX):
        yield _observation(record, "system", raw)
        return
    if record.get("isSidechain"):
        raise ValueError(
            f"{where} user record {record['uuid']} is a subagent prompt the main agent "
            "wrote; cut the main session instead of a subagent transcript."
        )
    if (tag := _LEADING_TAG.match(text)) and not text.startswith(_USER_WRAPPER_PREFIXES):
        raise ValueError(
            f"{where} user record {record['uuid']} starts with an unknown tag: "
            f"{tag[0]!r}; see docs/public/cli-tracking.md."
        )
    yield from _human_items(record, raw, queued=queued)


def _question_notes(result: dict[str, Any]) -> dict[str, str]:
    return {
        question: annotation["notes"]
        for question, annotation in (result.get("annotations") or {}).items()
        if isinstance(annotation, dict) and annotation.get("notes") is not None
    }


def _answers(answers: dict[str, str], notes: dict[str, str]) -> str:
    parts = []
    for question in answers | notes:
        body = f"问题：{question}\n回答：{answers.get(question, '')}"
        if question in notes:
            body += f"\n备注：{notes[question]}"
        parts.append(body)
    return "\n\n".join(parts)


def _rejection(text: str, notes: dict[str, str]) -> tuple[str, str]:
    intro, marker, rest = text.partition("the user said:")
    if not marker:
        return text, _answers({}, notes)
    words, note, tail = rest.partition("\nNote:")
    if words.strip().startswith("The user wants to clarify"):
        answers = {}
        question = ""
        for line in words.splitlines():
            if line.startswith('- "'):
                question = line[3:].removesuffix('"')
            if line.strip().startswith("Answer:"):
                answer = line.partition(":")[2].strip()
                if answer and answer != "(No answer provided)":
                    answers[question] = answer
        return re.sub(r"(?m)^[ \t]*Answer:.*$", "", text), _answers(answers, notes)
    return intro + marker + note + tail, "\n\n".join(
        filter(None, (words.strip(), _answers({}, notes)))
    )


def _edit_correction(call: str, proposed: dict[str, Any], result: dict[str, Any]) -> str:
    # Claude uses snake_case in tool inputs and both snake_case and camelCase in results.
    arguments = {key.replace("_", "").lower(): key for key in proposed}
    changes = []
    for field, final in result.items():
        key = arguments.get(field.replace("_", "").lower())
        if key is not None and proposed[key] != final:
            changes.append(render_tool_call(field, {"Proposed": proposed[key], "Final": final}))
    if not changes:
        changes.append(render_tool_call("Edit", {"structuredPatch": result.get("structuredPatch")}))
    return "\n".join(
        [f"The user changed the proposal for tool call {call} before approving it.", *changes]
    )


def _result_items(
    record: dict[str, Any], block: dict[str, Any], state: _ClaudeState
) -> Iterator[Item]:
    text = _text_of(block.get("content") or "")
    source = _source(record)
    call = block["tool_use_id"]
    tool = state.names.get(call)
    proposed = state.proposals.pop(call, {})
    result = record.get("toolUseResult")
    data = result if isinstance(result, dict) else {}
    denial = record.get("toolDenialKind")
    if (
        denial == "cancelled"
        or record.get("interruptedBySendNow")
        or record.get("toolCallEnded") == "stopped_during_run"
        or (denial == "interrupted" and text.startswith("Claude in Chrome tool call aborted"))
        or (
            tool == "Bash"
            and data.get("interrupted")
            and "Command was aborted before completion" in text
            and state.line in state.timeline.queued_next
        )
    ):
        yield UserSignal(source=source, signal="interrupt", text=text, tool_use_id=call)
        return
    question = tool in (None, "AskUserQuestion")
    notes = _question_notes(data) if question else {}
    if text.startswith(REJECTION_PREFIXES):
        template, words = _rejection(text, notes)
        yield UserSignal(source=source, signal="rejection", text=template, tool_use_id=call)
        if words:
            yield UserMessage(source=source, body=words, queued=False, images=())
        return
    if denial == "user-rejected":
        raise ValueError(f"Unrecognized rejection for tool call {call}.")
    decision = record.get("permissionDecision") or {}
    approved = decision.get("source") == "user_temporary" and decision.get("decision") == "accept"
    correction = ""
    if tool == "ExitPlanMode" and (approved or text.startswith("User has approved your plan")):
        approved = True
        plan = data.get("plan")
        if plan is not None and proposed.get("plan") is not None and plan != proposed["plan"]:
            correction = (
                f"The user changed the proposed plan for tool call {call}.\nApproved plan:\n{plan}"
            )
        elif plan and proposed.get("plan") is None and plan not in text:
            text += f"\nApproved plan:\n{plan}"
    elif data.get("userModified") and tool in ("Edit", "Write", "NotebookEdit"):
        correction = _edit_correction(call, proposed, data)
    answers = _answers(data.get("answers") or {}, notes) if question else ""
    if correction:
        yield UserSignal(source=source, signal="correction", text=correction, tool_use_id=call)
    elif approved and tool != "AskUserQuestion" and not answers:
        yield UserSignal(
            source=source,
            signal="approval",
            text=f"User approved tool call {call}.",
            tool_use_id=call,
        )
    if answers:
        text = "The user answered in the following message."
    yield Observation(
        source=source,
        origin="tool_result",
        text=text,
        tool_use_id=call,
        is_error=bool(block.get("is_error")),
    )
    if answers:
        yield UserMessage(source=source, body=answers, queued=False, images=())


def _observation(record: dict[str, Any], origin: PushedOrigin, text: str) -> Observation:
    return Observation(
        source=_source(record), origin=origin, text=text, tool_use_id=None, is_error=False
    )


def _reminder_observation(record: dict[str, Any], text: str) -> Iterator[Observation]:
    """The <system-reminder> blocks of `text`, verbatim, as one system observation."""
    blocks = _SYSTEM_REMINDER.findall(text)
    if blocks:
        yield _observation(record, "system", "\n".join(blocks))


def _human_items(
    record: dict[str, Any], typed: str, *, queued: bool, delivered: bool = True
) -> Iterator[Item]:
    """What the CLI injected into a typed message, then the message the user typed.

    The CLI wrote the reminders, not the user, so they leave the message body but are
    kept as a system observation.
    """
    yield from _reminder_observation(record, typed)
    if not holds_only_reminders(typed):
        for part in deliveries(strip_system_reminders(typed)):
            yield UserMessage(
                source=_source(record),
                body=part.body,
                queued=queued,
                delivered=delivered,
                images=part.images,
                relay=part.relay,
            )
