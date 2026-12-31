"""Cut Claude Code records with per-session state."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

import attrs

from intent_aligner.claude_schema import (
    EDIT_FIELDS,
    SCHEMA,
    bash_edit_diff,
    question_notes,
    same_json,
)
from intent_aligner.claude_speech import (
    AUTHORS,
    LINE_NUMBER,
    UTTERANCES,
    Part,
    hook_denial_lead,
    parts,
    rendered_text,
    tool_interrupt,
)
from intent_aligner.claude_timeline import Timeline, hook_wording, scan, timeline_rows
from intent_aligner.seeds import BERLIN
from intent_aligner.units import (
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
    render_tool_call,
    rule_sections,
)

# Claude Code's fixed openings for a tool call the user turned down. The safety-check
# denial ("denied by a built-in Claude Code safety check") is not the user and stays
# an observation.
REJECTION_PREFIXES = (
    "The user doesn't want to proceed with this tool use",
    "The user doesn't want to take this action right now",
    "User denied this tool use.",
)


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
_MODES = {"auto_mode", "auto_mode_exit", "plan_mode", "plan_mode_exit", "plan_mode_reentry"}
_RULE_TEXT = _MODES | {
    "auto_mode_rules",
    "remote_session_change",
    "critical_system_reminder",
    "bash_output_audience_note",
    "mcp_instructions_delta",
}
_SETTING_ATTACHMENTS = {
    "output_style",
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
    "edited_text_file",
    "compact_file_reference",
    "task_status",
    "read_truncation_notice",
    "hook_non_blocking_error",
    "hook_blocking_error",
    "hook_cancelled",
    "hook_success",
    "hook_system_message",
    "hook_additional_context",
    "memory_location_notice",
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
_GOAL_CITATION = "[the user's /goal]"


@attrs.frozen(kw_only=True)
class _Calls:
    """Forks inherit calls whose original record belongs to a different session."""

    reads: dict[str, str] = attrs.Factory(dict)
    files: dict[tuple[str, bytes], str] = attrs.Factory(dict)
    current: dict[str, tuple[str, str]] = attrs.Factory(dict)
    tasks: dict[str, set[tuple[str, str]]] = attrs.Factory(dict)
    plans: set[bytes] = attrs.Factory(set)
    names: dict[str, str] = attrs.Factory(dict)
    proposals: dict[str, dict[str, Any]] = attrs.Factory(dict)
    skills: dict[str, str] = attrs.Factory(dict)
    scheduled: dict[str, str] = attrs.Factory(dict)

    def record_file(self, path: str, body: str, call: str) -> None:
        self.files[path, _digest(body)] = call
        # A partial Read proves its own excerpt but cannot replace the known full file.
        if call in self.reads and path in self.current:
            previous, _ = self.current[path]
            if body != previous and body in previous:
                return
        self.current[path] = body, call

    def capture_file(self, path: str, body: str, source: str) -> str | None:
        """Only the observed body can confirm a prediction from earlier edits."""
        version = path, _digest(body)
        prior = self.files.get(version)
        if path in self.current:
            previous, reference = self.current[path]
            if previous == body:
                prior = reference
        self.files[version] = prior or source
        self.current[path] = body, prior or source
        return prior

    def apply_edit(self, call: str, result: dict[str, Any]) -> None:
        """Use the accepted arguments because the user can change the proposed edit."""
        args = _edit_arguments(self.proposals[call]) | _edit_arguments(result)
        path, old, new = args.get("filepath"), args.get("oldstring"), args.get("newstring")
        if not isinstance(path, str) or path not in self.current:
            return
        body, _ = self.current[path]
        if not isinstance(old, str) or not old or old not in body or not isinstance(new, str):
            self.current.pop(path)
            return
        self.current[path] = body.replace(old, new, -1 if args.get("replaceall") else 1), call

    def schedule(self, prompt: str) -> str | None:
        """A reissued prompt refers to the latest corresponding call."""
        return next(
            (key for key in reversed(self.scheduled) if self.scheduled[key] == prompt), None
        )


@attrs.define(slots=True, kw_only=True)
class _ClaudeState:
    """What earlier records of one Claude session decide about later ones."""

    timeline: Timeline
    line: tuple[int, int] = (0, 0)
    events: set[str] = attrs.Factory(set)
    definitions: set[str] = attrs.Factory(set)
    calls: _Calls
    has_history: bool = False
    file_framings: set[str] = attrs.Factory(set)
    environment_lines: set[str] = attrs.Factory(set)
    task_entries: set[tuple[str, str, str, str]] = attrs.Factory(set)
    seen_nudges: set[tuple[str, tuple[str, ...]]] = attrs.Factory(set)
    task_lines: set[tuple[str, str]] = attrs.Factory(set)
    repeated_nudges: Counter[str] = attrs.Factory(Counter)
    rules: dict[tuple[str, str], str] = attrs.Factory(dict)
    settings: dict[str, str | dict[str, Any]] = attrs.Factory(dict)
    goals: dict[str, re.Pattern[str]] = attrs.Factory(dict)
    opened_files: set[tuple[str, str]] = attrs.Factory(set)
    thinking: list[str] = attrs.Factory(list)

    def changed_setting(self, slot: str, value: str | dict[str, Any]) -> bool:
        """Record the value of a setting; whether it differs from the slot's last one."""
        if slot in self.settings and same_json(self.settings[slot], value):
            return False
        self.settings[slot] = value
        return True

    def cite_goals(self, text: str) -> str:
        """The objective itself may contain the closing delimiter."""
        opening = re.match(r"Goal check-in:\s*«|Stop hook feedback:\s*\[", text)
        if not opening:
            return text
        close = "»" if opening[0].endswith("«") else "]:"
        for goal in sorted(self.goals, key=len, reverse=True):
            match = self.goals[goal].match(text, opening.end())
            if match and text.startswith(close, match.end()):
                return opening[0] + _GOAL_CITATION + text[match.end() :]
        return text


def _digest(text: str) -> bytes:
    return hashlib.sha256(text.encode()).digest()


def cut(merged: Path, nudges: Counter[str] | None = None) -> Iterator[Item]:
    """Restore session state from the prefix and keep lookahead across both slice boundaries."""
    from intent_aligner.parts import part_of

    part = part_of(merged)
    original = Path(part.source) if part else merged
    offset = part.first_line - 1 if part else 0
    size = original.stat().st_size
    timelines = scan(original, size)
    calls = _Calls(proposals={call: {} for t in timelines.values() for call in t.cited_calls})
    states: dict[str, _ClaudeState] = {}

    def records(path: Path, start: int, stop: int | None = None) -> Iterator[Item]:
        limit = size if path == original else path.stat().st_size
        for line, record, timeline in timeline_rows(path, timelines, limit, start):
            if stop is not None and line[0] >= stop:
                break
            session = record["sessionId"]
            if session not in states:
                states[session] = _ClaudeState(timeline=timeline, calls=calls)
            state = states[session]
            state.line = line
            yield from _record_items(record, f"{path}:{line}", state)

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
    return Source(
        session=record["sessionId"],
        uuid=record["uuid"],
        timestamp=stamp,
        own_note=record.get("ownNote"),
        accepted_suggestion=record.get("acceptedSuggestion"),
        tool_call_ended=record.get("toolCallEnded"),
        joined_notice_lengths=record.get("joinedNoticeLengths"),
        joined_notice_own=record.get("joinedNoticeOwn"),
        joined_notice_run_ids=record.get("joinedNoticeRunIds"),
    )


def _record_items(record: dict[str, Any], where: str, state: _ClaudeState) -> Iterator[Item]:
    """Suffixes keep multiple items of one kind independently addressable."""
    pushes = speeches = thoughts = 0
    for item in _record_items_as_written(record, where, state):
        if isinstance(item, Observation) and item.is_system_message:
            pushes += 1
            source = item.source
            if pushes > 1:
                source = source.model_copy(update={"uuid": f"{source.uuid}#push-{pushes}"})
            item = item.model_copy(update={"source": source})
        elif isinstance(item, AIThinking):
            thoughts += 1
            if thoughts > 1:
                key = item.source.model_copy(
                    update={"uuid": f"{item.source.uuid}#thinking-{thoughts}"}
                )
                item = item.model_copy(update={"source": key})
        elif isinstance(item, UserMessage | AIText):
            if (
                isinstance(item, UserMessage)
                and item.delivered
                and not speeches
                and (paths := state.timeline.images.get(record["uuid"]))
            ):
                images = tuple(dict.fromkeys((*item.images, *paths)))
                item = item.model_copy(update={"images": images})
            speeches += 1
            if speeches > 1:
                key = item.source.model_copy(
                    update={"uuid": f"{item.source.uuid}#speech-{speeches}"}
                )
                item = item.model_copy(update={"source": key})
        if isinstance(item, UserMessage | AIText | ToolCall):
            state.has_history = True
        yield item


def _record_items_as_written(
    record: dict[str, Any], where: str, state: _ClaudeState
) -> Iterator[Item]:
    kind = record.get("type")
    for note in state.timeline.prompt_reminders.get(state.line, ()):
        yield _observation(record, "system", note)
    for fields in state.timeline.tool_logs.get(state.line, ()):
        if not fields:
            continue
        if kind == "call-started":
            yield _observation(record, "system", _UNSEEN + render_tool_call(kind, fields))
        else:
            yield from _event(record, state, _UNSEEN + render_tool_call("declined-call", fields))
    if kind is None and record.get("_merge", {}).get("missing"):
        yield _observation(record, "system", record["_merge"]["missing"])
    elif state.line in state.timeline.commands or state.line in state.timeline.command_args:
        if state.line in state.timeline.commands:
            yield UserMessage(
                source=_source(record),
                body=state.timeline.commands[state.line],
                queued=False,
                images=(),
            )
        if "pluginRow" in record:
            details = _details({"pluginRow": record["pluginRow"]}, [record["content"]])
            yield from _event(record, state, details, unseen=True)
    elif kind == "queue-operation":
        for part, delivered in state.timeline.ledger.fallback.get(state.line, []):
            yield from _emit(record, [part], state, delivered)
    elif kind in ("permission-mode", "custom-title"):
        value = record["permissionMode" if kind == "permission-mode" else "customTitle"]
        if state.changed_setting(kind, value):
            yield _observation(record, "system", f"{_UNSEEN}{kind}: {value}")
    elif kind == "api-request-shape":
        prompts = record["shape"].get("system") or []
        yield from _sections(record, state, [("systemPrompt", b["text"]) for b in prompts])
    elif kind == "attachment":
        yield from _attachment_items(record, where, state)
    elif kind == "system":
        yield from _system_items(record, state)
    elif kind == "assistant":
        yield from _assistant_items(record, state)
    elif kind == "user":
        yield from _emit(record, parts(record), state)


def _event(
    record: dict[str, Any], state: _ClaudeState, text: str, *, unseen: bool = False
) -> Iterator[Observation]:
    if text.strip() and text not in state.events:
        state.events.add(text)
        yield _observation(record, "system", _UNSEEN + text if unseen else text)


def _attachment_items(record: dict[str, Any], where: str, state: _ClaudeState) -> Iterator[Item]:
    a = record["attachment"]
    kind = a["type"]
    if kind == "queued_command":
        yield from _emit(record, parts(record), state)
    elif kind == "opened_file_in_ide":
        text = rendered_text(record) or _IDE_OPENED_FILE.format(a["filename"])
        identity = (a["filename"], text)
        if identity not in state.opened_files:
            state.opened_files.add(identity)
            yield UserMessage(source=_source(record), body=text, queued=False, images=())
    elif kind == "goal_status":
        yield from _goal_status_items(record, state)
        yield from _framing(record, state, [a["condition"]])
    elif kind == "plan_file_reference":
        rendered = rendered_text(record)
        plan = rendered or a.get("planContent", "")
        if plan and _digest(plan) not in state.calls.plans:
            yield from _event(
                record,
                state,
                rendered or render_tool_call("plan_file_reference", {"planContent": plan}),
            )
            state.calls.plans.add(_digest(plan))
    elif kind == "deferred_tools_record":
        if rendered := rendered_text(record):
            yield from _event(record, state, rendered)
            return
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
        prompts = a.get("systemPrompt") or []
        entries = [("cliPrefix", a["cliPrefix"])] if a.get("cliPrefix") else []
        entries.extend(
            ("systemPrompt", p) for p in ([prompts] if isinstance(prompts, str) else prompts)
        )
        yield from _rule_sources(record, state, entries)
    elif kind in _RULE_TEXT:
        text = _attachment_body(record)
        entries = [(kind, text)] if text.strip() else []
        if kind == "mcp_instructions_delta":
            entries.extend(_server_instructions(a, text))
        if not entries:
            raise ValueError(f"{where} rule attachment {kind} has no wording.")
        sections = list(_sections(record, state, entries))
        yield from sections
        if kind in _MODES:
            mode = kind.partition("_")[0]
            active = "inactive" if kind.endswith("_exit") else "active"
            if state.changed_setting(mode, active) and not sections:
                keys = [state.rules[key] for key in rule_sections(text)]
                yield _observation(
                    record, "system", f"{mode} mode {active}. See rules {', '.join(keys)}."
                )
    elif kind == "environment":
        if text := _environment(record, state):
            yield _observation(record, "system", text)
    elif kind in _SETTING_ATTACHMENTS:
        slot = "date" if kind == "date_change" else kind
        if kind == "dynamic_skill":
            slot += ":" + a["skillDir"]
        text = _attachment_body(record)
        value = text if kind in ("date", "date_change", "deferred_tools_delta") else _captured(a)
        if state.changed_setting(slot, value):
            if kind == "session_cron_carry":
                prompt = (a.get("wakeup") or {}).get("prompt", "")
                if prompt and (call := state.calls.schedule(prompt)):
                    escaped = json.dumps(prompt, ensure_ascii=False)[1:-1]
                    text = re.sub(
                        r"(?<!\w)(?:" + re.escape(prompt) + "|" + re.escape(escaped) + r")(?!\w)",
                        lambda _: f"See tool call {call}.",
                        text,
                    )
            yield _observation(record, "system", text)
    elif kind == "file":
        yield _observation(record, "system", _file_text(record, state))
    elif kind in _EVENT_ATTACHMENTS:
        if kind == "hook_blocking_error":
            text = _blocking_hook(a, rendered_text(record), state.timeline)
        elif kind == "memory_location_notice":
            text = rendered_text(record) or "\n".join(a.get("lines") or [])
            if (reason := a.get("reason")) and reason not in text:
                text = "\n".join(filter(None, (text, f"reason: {reason}")))
        else:
            text = _attachment_body(record)
        yield from _event(record, state, text)
    elif kind in _NUDGE_ATTACHMENTS and (text := _nudge(record, state)):
        yield _observation(record, "system", text)


def _mask_paths(text: str, paths: set[str | None]) -> str:
    # A short relative path can also occur inside a word in the surrounding prose.
    for path in sorted((p for p in paths if p), key=len, reverse=True):
        text = re.sub(r"(?<!\w)" + re.escape(path) + r"(?!\w)", "\0", text)
    return text


def _environment(record: dict[str, Any], state: _ClaudeState) -> str:
    snapshot = record["attachment"]["snapshot"]
    directories = ("cwd", "workingDirectory")
    changed = state.changed_setting(
        "environment", {k: v for k, v in snapshot.items() if k not in directories}
    )
    text = rendered_text(record)
    if not text:
        return _attachment_text(record["attachment"]) if changed else ""

    # A directory delta names both ends of the move, sometimes in the same line.
    paths = {record.get("cwd"), *(snapshot.get(k) for k in directories)}
    paths.update(
        change.get("from")
        for change in record["attachment"].get("changes") or ()
        if isinstance(change, dict) and change.get("field") in directories
    )
    fresh: dict[str, str] = {}
    for line in text.splitlines():
        key = _mask_paths(line.strip(), paths)
        if key and key not in state.environment_lines:
            fresh.setdefault(key, line)
    if not any(not re.fullmatch(r"#{1,6}(?:\s+.*)?", key) for key in fresh):
        return ""
    state.environment_lines.update(fresh)
    return "\n".join(fresh.values())


def _file_text(record: dict[str, Any], state: _ClaudeState) -> str:
    a = record["attachment"]
    path = a["filename"]
    rendered = rendered_text(record)
    body = _file_body(a.get("content"))
    text = rendered or _attachment_text(a)
    framing = rendered
    if body is None:
        body, framing = text, ""
    elif body and rendered:
        # A header or path can contain the same words as a short file.
        numbered = LINE_NUMBER.search(rendered)
        start = numbered.start() if numbered else 0
        plain = LINE_NUMBER.sub("", rendered[start:])
        before, match, after = plain.partition(body)
        if match:
            framing = (rendered[:start] + before + after).strip()
        else:
            body, framing = text, ""
    key = _mask_paths(framing, {path, a.get("displayPath")})
    key = re.sub(r"\d+", "#", key)
    fresh = key not in state.file_framings
    state.file_framings.add(key)
    if prior := state.calls.capture_file(path, body, record["uuid"]):
        citation = f"File {path} was captured in {prior}."
        return citation + "\n" + framing if fresh and framing else citation
    return text


_TASK_LINE = re.compile(r"^\s*(?:(?:#?\d+[.:)]?|[-*])\s+)?\[[^]\n]*\]\s+(.+)$")


def _record_tasks(calls: _Calls, args: dict[str, Any]) -> None:
    subject = args.get("subject") or args.get("content")
    if isinstance(subject, str):
        details = calls.tasks.setdefault(subject, set())
        for field in ("description", "activeForm"):
            if args.get(field):
                details.add((field, args[field]))
    for field in ("todos", "tasks"):
        entries = args.get(field)
        if isinstance(entries, list):
            for entry in entries:
                if isinstance(entry, dict):
                    _record_tasks(calls, entry)


def _task_reminder(a: dict[str, Any], rendered: str, state: _ClaudeState) -> tuple[str, list[str]]:
    """Only the nudge has counters. Numbers inside a task can identify different work."""
    kind = a["type"]
    fresh = []

    def task(subject: str, line: str) -> None:
        if subject not in state.calls.tasks and (kind, line) not in state.task_lines:
            state.task_lines.add((kind, line))
            fresh.append(line)

    content = a.get("content")
    if not rendered and isinstance(content, list) and content:
        for entry in content:
            if isinstance(entry, dict):
                subject = entry.get("subject") or entry.get("content") or ""
                description = entry.get("description") or ""
                active = entry.get("activeForm") or ""
                details = state.calls.tasks.get(subject)
                if (
                    details is not None
                    and (not description or ("description", description) in details)
                    and (not active or ("activeForm", active) in details)
                ):
                    continue
                key = kind, subject, description, active
                if key not in state.task_entries:
                    state.task_entries.add(key)
                    fresh.append(json.dumps(entry, ensure_ascii=False))
            else:
                task(str(entry), str(entry))
        return "", fresh

    prose: list[str] = []
    heading = ""
    for line in (rendered or _attachment_text(a)).splitlines():
        if match := _TASK_LINE.fullmatch(line):
            # The CLI adds a list heading after a blank line only when tasks exist.
            if len(prose) > 1 and not prose[-2].strip() and prose[-1].endswith(":"):
                heading = prose.pop()
            task(match[1], line)
        else:
            prose.append(line)
    if fresh and heading and (kind, heading) not in state.task_lines:
        state.task_lines.add((kind, heading))
        fresh.insert(0, heading)
    return "\n".join(prose).strip(), fresh


def _nudge(record: dict[str, Any], state: _ClaudeState) -> str:
    a = record["attachment"]
    kind = a["type"]
    fresh: list[str] = []
    if kind in ("task_reminder", "todo_reminder"):
        text, fresh = _task_reminder(a, rendered_text(record), state)
    else:
        text = _attachment_body(record)
    if text:
        nudge = kind, tuple(re.split(r"\d+", text))
        if nudge in state.seen_nudges:
            state.repeated_nudges[kind] += 1
        else:
            state.seen_nudges.add(nudge)
            fresh.insert(0, text)
    elif not fresh:
        state.repeated_nudges[kind] += 1
    return "\n".join(fresh)


def _file_body(content: Any) -> str | None:
    if isinstance(content, str):
        return content
    if isinstance(content, dict) and content.get("type") == "text":
        return str(content["file"]["content"])
    return None


def _captured(a: dict[str, Any]) -> dict[str, Any]:
    fields = SCHEMA.root["attachment:" + a["type"]].fields
    return {
        k: v
        for k, v in a.items()
        if k not in ("type", "timestamp") and fields[k].handling == "captured"
    }


def _sections(
    record: dict[str, Any], state: _ClaudeState, entries: list[tuple[str, str]]
) -> Iterator[SystemRules]:
    source = _source(record)
    number = 0
    for name, text in entries:
        for heading, body in rule_sections(text):
            number += 1
            if (heading, body) in state.rules:
                continue
            key = source.model_copy(update={"uuid": f"{source.uuid}#rule-{number}"})
            state.rules[heading, body] = key.uuid
            yield SystemRules(source=key, name=name, heading=heading, body=body)


def _rule_items(record: dict[str, Any], a: dict[str, Any], state: _ClaudeState) -> Iterator[Item]:
    rule = _RULE_ATTACHMENTS[a["type"]]
    value = a.get(rule.container)
    entries = []
    for entry in value if isinstance(value, list) else [value]:
        if entry and (body := entry.get(rule.body)):
            name = entry[rule.entry_name] if rule.entry_name else a["path"]
            entries.append((name, body))
    yield from _rule_sources(record, state, entries)


def _rule_sources(
    record: dict[str, Any], state: _ClaudeState, entries: list[tuple[str, str]]
) -> Iterator[Item]:
    rendered = rendered_text(record)
    if rendered:
        entries = [
            (name, body)
            for name, body in entries
            if body.strip() in rendered or _quoted(body.strip()) in rendered
        ]
    if not any(text.strip() for _, text in entries):
        kind = record["attachment"]["type"]
        if not rendered:
            raise ValueError(f"Rule attachment {kind} has no wording.")
        if kind == "prompt_snapshot":
            yield from _event(record, state, rendered)
        else:
            yield from _sections(record, state, [(kind, rendered)])
        return
    yield from _sections(record, state, entries)
    yield from _framing(record, state, [body for _, body in entries])


def _quoted(text: str) -> str:
    return "\n".join("> " + line for line in text.splitlines())


def _framing(
    record: dict[str, Any], state: _ClaudeState, emitted: list[str]
) -> Iterator[Observation]:
    if not record.get("rendered"):
        return
    framing = rendered_text(record)
    for body in sorted(emitted, key=len, reverse=True):
        if source := body.strip():
            quoted = _quoted(source)
            if quoted in framing:
                framing = framing.replace(quoted, "\0", 1)
            elif record["attachment"]["type"] == "goal_status":
                pattern = r"\s+".join(map(re.escape, source.split()))
                framing = re.sub(r"(?<!\w)" + pattern + r"(?!\w)", "\0", framing, count=1)
            else:
                framing = framing.replace(source, "\0", 1)
    for part in framing.split("\0"):
        yield from _event(record, state, part.strip())


def _goal_status_items(record: dict[str, Any], state: _ClaudeState) -> Iterator[Item]:
    """The Stop hook's verdict on a /goal; the objective is the user's the first time it appears.

    The CLI writes an unmet sentinel when the goal is set, often just before the /goal
    command and alone when the command was queued, so the objective can appear here
    first. The sentinel itself is no verdict.
    """
    status = record["attachment"]
    yield from _emit(record, parts(record), state)
    if status.get("sentinel") and not status["met"]:
        return
    reason = status.get("reason")
    objective = status["condition"]
    feedback = state.timeline.feedback.get(" ".join(objective.split()), [])
    if (
        not status["met"]
        and reason
        and any(
            reason in t.splitlines()
            or (t.rstrip().endswith(reason) and t.rstrip()[: -len(reason)].rstrip().endswith(":"))
            for t in feedback
        )
    ):
        return
    if rendered_text(record):
        return
    verdict = {"condition": objective, "met": status["met"], "reason": reason}
    yield from _event(record, state, _UNSEEN + render_tool_call("goal_status", _present(verdict)))


def _blocking_hook(a: dict[str, Any], text: str, timeline: Timeline) -> str:
    blocking = a.get("blockingError") or {}
    error = blocking.get("blockingError", "").strip()
    extra = {}
    if error:
        pattern = hook_wording(error)
        if timeline.hook_delivered(pattern, a.get("toolUseID")):
            text = pattern.sub("", text).strip()
        elif not pattern.search(text):
            extra["blockingError"] = error
    command = blocking.get("command", "").strip()
    if (
        command
        and command != a.get("command", "").strip()
        and not hook_wording(command).search(text)
    ):
        extra["blockingError.command"] = command
    if text:
        return "\n".join([text, *(f"{_UNSEEN}{k}: {v}" for k, v in extra.items())])
    fields = _captured(a)
    fields.pop("blockingError", None)
    values = _present(fields | extra)
    return _UNSEEN + render_tool_call(a["type"], values) if values else ""


def _server_instructions(a: dict[str, Any], text: str) -> Iterator[tuple[str, str]]:
    value = a.get("addedServerInstructions", [])
    entries = (
        value.items()
        if isinstance(value, dict)
        else (
            (a["type"], instruction)
            for instruction in ([value] if isinstance(value, str) else value)
        )
    )
    existing = [f"\n{block.strip()}\n" for block in (text, *a.get("addedBlocks", []))]
    for name, instruction in entries:
        stripped = instruction.strip()
        if stripped and not any(f"\n{stripped}\n" in block for block in existing):
            yield name, instruction


def _attachment_body(record: dict[str, Any]) -> str:
    a = record["attachment"]
    kind = a["type"]
    text = rendered_text(record) or _attachment_text(a)
    return _UNSEEN + text if kind in _NOT_SENT else text


def _attachment_text(attachment: dict[str, Any]) -> str:
    kind = attachment["type"]
    fields = _captured(attachment)
    if kind == "date_change":
        return render_tool_call("date", {"date": fields["newDate"]})
    if (kind in _RULE_TEXT or kind in _NUDGE_ATTACHMENTS) and len(fields) == 1:
        body = fields.get("content") or fields.get("text")
        if isinstance(body, str):
            return body
    if kind == "session_context" and "context" in fields:
        fields = {**fields.pop("context"), **fields}
    elif kind == "environment" and "snapshot" in fields:
        fields = {**fields.pop("snapshot"), **fields}
    elif (
        kind == "file"
        and isinstance(fields.get("content"), dict)
        and fields["content"].get("type") == "text"
    ):
        fields["content"] = fields["content"]["file"]["content"]
    elif kind == "deferred_tools_record":
        fields = {"entries": fields["entries"]}
        fields["entries"] = "\n\n".join(
            f"{e['name']}: {e['description']}" for e in fields["entries"]
        )
    elif kind == "mcp_instructions_delta":
        fields.pop("addedServerInstructions", None)
        fields["addedBlocks"] = "\n\n".join(fields.get("addedBlocks", []))
    elif kind in ("agent_listing_delta", "deferred_tools_delta"):
        fields["addedLines"] = "\n".join(fields.get("addedLines") or [])
    elif kind == "hook_additional_context":
        fields["content"] = "\n".join(fields["content"])
    elif kind == "hook_success":
        content = fields.get("content")
        stdout = fields.get("stdout")
        if isinstance(content, str) and stdout in (content, content + "\n", content + "\r\n"):
            del fields["stdout"]
    values = _present(fields)
    if not values and kind in _RULE_TEXT and kind not in _MODES:
        return ""
    return render_tool_call(kind, values)


def _present(fields: dict[str, Any]) -> dict[str, Any]:
    """The fields that hold a value; False and 0 are values."""
    return {key: value for key, value in fields.items() if value not in (None, "", [], {})}


def _hook_details(record: dict[str, Any], pieces: list[Part]) -> str:
    """Hook labels can occur inside sentences or repeat the event name."""
    labels = {}
    if feedback := record.get("hookFeedback"):
        labels[feedback["event"].strip()] = "hookFeedback.event"
    for index, kind in enumerate(record.get("hookKinds", ())):
        labels.setdefault(kind.strip(), f"hookKinds[{index}]")
    return "\n".join(
        f"{name}: {label}"
        for label, name in labels.items()
        if label and not any(label in p.body for p in pieces)
    )


def _details(fields: dict[str, Any], originals: list[str]) -> str:
    """Keep structured details in order, omitting exact copies of displayed wording."""
    seen = set(originals)
    for text in originals:
        seen.update(text.splitlines())

    def lines(name: str, value: Any) -> Iterator[str]:
        if isinstance(value, dict):
            for key, child in value.items():
                yield from lines(f"{name}.{key}", child)
        elif isinstance(value, list):
            for index, child in enumerate(value):
                yield from lines(f"{name}[{index}]", child)
        elif isinstance(value, str):
            if value and value not in seen:
                yield f"{name}: {value}"
        elif value is not None:
            yield f"{name}: {json.dumps(value)}"

    return "\n".join(line for name, value in fields.items() for line in lines(name, value))


def _render_diff(diff: dict[str, Any], command: str = "") -> str:
    paths = dict.fromkeys(diff.get("changedFiles") or [], "")
    paths.update(dict.fromkeys(diff.get("createdFiles") or [], " (created)"))
    paths.update(dict.fromkeys(diff.get("deletedFiles") or [], " (deleted)"))
    lines = []
    for file in diff.get("files") or ():
        path = file["filePath"]
        status = paths.pop(path, "")
        if file.get("created"):
            status = " (created)"
        elif file.get("deleted"):
            status = " (deleted)"
        lines.append(path + status)
        hunks = file.get("hunks") or []
        cited = False
        if command:
            added = "\n".join(
                line[1:] for hunk in hunks for line in hunk["lines"] if line.startswith("+")
            )
            if added.strip() and f"\n{added}\n" in f"\n{command}\n":
                cited = True
                lines.append("(added lines as in the command)")
        for hunk in hunks:
            lines.append(
                f"@@ -{hunk['oldStart']},{hunk['oldLines']} +{hunk['newStart']},{hunk['newLines']} @@"
            )
            lines.extend(line for line in hunk["lines"] if not (cited and line.startswith("+")))
    lines.extend(path + status for path, status in paths.items())
    if more := diff.get("moreFiles"):
        lines.append(f"{more} more files")
    if diff.get("unavailable"):
        lines.append("diff unavailable")
    for name in ("shared", "skipped", "screened"):
        value = diff.get(name)
        if value is not False and value not in (None, "", [], {}):
            text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
            lines.append(f"{name}: {text}")
    return "\n".join(lines)


def _shows_json(result: Part, value: Any) -> bool:
    assert result.block is not None
    content = result.block.get("content")
    texts = (
        [block["text"] for block in content if block["type"] == "text"]
        if isinstance(content, list)
        else [result.body]
    )
    if same_json(value, {"result": texts}):
        return True
    parsed = []
    for text in texts:
        try:
            item = json.loads(text)
        except json.JSONDecodeError:
            continue
        if same_json(item, value):
            return True
        parsed.append(item)
    if len(parsed) == len(texts) and same_json(value, {"result": parsed}):
        return True
    if len(texts) > 1:
        try:
            return same_json(json.loads(result.body), value)
        except json.JSONDecodeError:
            return False
    return False


def _changed_arguments(values: dict[str, Any], proposed: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in values.items()
        if key not in proposed or not same_json(proposed[key], value)
    }


def _result_details(
    record: dict[str, Any],
    results: list[Part],
    proposed: dict[str, Any],
    shown_plan: str | None = None,
) -> str:
    fields: dict[str, Any] = {
        key: record[key]
        for key in (
            "mcpCallNotReadOnly",
            "toolResultFileRefusal",
            "toolResultParts",
            "mcpMeta",
        )
        if key in record
    }
    diff = bash_edit_diff(record)
    lead = hook_denial_lead(record)
    executed = record.get("executedInput")
    if not fields and not diff and not lead and not executed:
        return ""

    if len(results) == 1 and "toolResultParts" in fields:
        block = results[0].block
        assert block is not None
        content = block.get("content")
        if isinstance(content, list) and same_json(content, fields["toolResultParts"]):
            del fields["toolResultParts"]
    meta = fields.get("mcpMeta")
    if (
        isinstance(meta, dict)
        and "structuredContent" in meta
        and any(_shows_json(result, meta["structuredContent"]) for result in results)
    ):
        fields["mcpMeta"] = {k: v for k, v in meta.items() if k != "structuredContent"}
    if lead and not any(lead in p.body for p in results):
        fields["permissionDecision.hookFraming.lead"] = lead
    details = [_details(fields, [p.body for p in results])]
    if executed:
        changes = _changed_arguments(executed, proposed)
        if shown_plan and changes.get("plan") == shown_plan:
            del changes["plan"]
        if changes:
            details.append(render_tool_call("Input that ran", changes))
    if diff:
        details.append(_render_diff(diff, proposed.get("command", "")))
    return "\n".join(filter(None, details))


def _system_items(record: dict[str, Any], state: _ClaudeState) -> Iterator[Item]:
    subtype = record["subtype"]
    if subtype == "local_command":
        yield from _emit(record, parts(record), state)
    elif subtype == "api_error":
        error = {key: value for key, value in record["error"].items() if key != "headers"}
        retry = {k: record.get(k) for k in ("retryAttempt", "maxRetries", "cause")}
        yield _observation(
            record, "system", _UNSEEN + render_tool_call(subtype, _present(error | retry))
        )
    elif subtype in ("model_refusal_no_fallback", "model_refusal_fallback"):
        text = record.get("content") or ""
        explanation = record.get("apiRefusalExplanation")
        if explanation and explanation not in text.splitlines() and explanation != text:
            text = (text + "\n" + explanation).strip()
        yield from _event(record, state, text)
    elif subtype in ("compact_boundary", "scheduled_task_fire"):
        text = record["content"]
        prompt = record.get("prompt")
        if prompt and not state.calls.schedule(prompt) and prompt not in text.splitlines():
            text += "\n" + prompt
        yield _observation(record, "system", text)
    elif subtype == "away_summary" and not state.has_history:
        yield from _event(record, state, record["content"], unseen=True)
    elif subtype == "subagent_file_changes":
        changes = _render_diff(record.get("bashEditDiff") or {})
        text = "\n".join(filter(None, (record.get("content"), changes)))
        if text.strip():
            yield _observation(record, "system", _UNSEEN + text)
    elif subtype in ("informational", "bridge_status"):
        text = record.get("content") or ""
        for field in ("upgradeNudge", "url"):
            if record.get(field) and record[field] not in text:
                text += "\n" + record[field]
        if "pluginRow" in record:
            details = _details({"pluginRow": record["pluginRow"]}, [text])
            text = "\n".join(filter(None, (text, details)))
        yield from _event(record, state, _UNSEEN + text)
    elif subtype == "stop_hook_summary":
        for error in record.get("hookErrors") or []:
            error = error.strip()
            if (
                error
                and error not in state.timeline.blocking_errors
                and not state.timeline.hook_delivered(hook_wording(error), record.get("toolUseID"))
            ):
                yield from _event(record, state, _UNSEEN + error)
        for context in record.get("hookAdditionalContext") or []:
            yield from _event(record, state, context)


_TERMINAL_ESCAPE = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07]*?(?:\x07|\x1b\\))")


def _assistant_items(record: dict[str, Any], state: _ClaudeState) -> Iterator[Item]:
    message = record["message"]
    unmatched = record.get("wireToolInputs", {}).keys() - {
        b["id"] for b in message["content"] if b["type"] == "tool_use"
    }
    if unmatched:
        raise ValueError("wireToolInputs has no matching tool call in the record.")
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
            state.calls.names[call_id] = name
            if name in ("ScheduleWakeup", "CronCreate") and args.get("prompt"):
                state.calls.scheduled[call_id] = args["prompt"]
            if (
                name in ("Edit", "Write", "NotebookEdit", "ExitPlanMode")
                or call_id in state.calls.proposals
            ):
                state.calls.proposals[call_id] = args
            if name == "Skill" and args.get("skill"):
                state.calls.skills[call_id] = args["skill"]
            if name in ("TaskCreate", "TaskUpdate", "TodoWrite"):
                _record_tasks(state.calls, args)
            if name == "Read" and args.get("file_path"):
                state.calls.reads[call_id] = args["file_path"]
            if name == "Write" and "content" in args and args.get("file_path"):
                state.calls.record_file(args["file_path"], args["content"], call_id)
                state.calls.plans.add(_digest(args["content"]))
            if name == "ExitPlanMode" and args.get("plan"):
                state.calls.plans.add(_digest(args["plan"]))
            text = render_tool_call(name, args)
            wire = record.get("wireToolInputs", {}).get(call_id, {})
            original = _changed_arguments(wire, args)
            if original:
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
    request = record.get("requestId", "")
    if explanation and (request, "" if request else explanation) not in state.timeline.refusals:
        yield _observation(record, "system", _UNSEEN + explanation)


def _emit(
    record: dict[str, Any], pieces: list[Part], state: _ClaudeState, delivered: bool = True
) -> Iterator[Item]:
    source = _source(record)
    results = [p for p in pieces if p.kind == "tool_result"]
    hook = _hook_details(record, pieces)
    if (lead := record.get("hookTextLead", "").strip()) and not any(lead in p.body for p in pieces):
        yield from _event(record, state, lead)
    for index, part in enumerate(pieces):
        text = part.body
        kind = part.kind
        if kind == "tool_result":
            yield from _result_items(record, part, state, single=len(results) == 1)
        elif kind in UTTERANCES:
            if kind == "goal":
                if (state.line, index) in state.timeline.goal_echoes:
                    continue
                if delivered and text not in state.goals:
                    pattern = r"\s+".join(map(re.escape, text.split()))
                    state.goals[text] = re.compile(r"\s*" + pattern + r"\s*")
                text = part.raw
                # The first status supplies the words, the matching command supplies delivery details.
                part = state.timeline.goal_deliveries.get(state.line, part)
            yield UserMessage(
                source=source,
                body=text,
                queued=part.queued
                or (kind == "goal" and state.line in state.timeline.ledger.matched),
                delivered=delivered,
                images=part.images,
                relay=part.relay,
            )
        elif kind == "summary" and not state.has_history:
            yield from _event(record, state, text)
        elif kind == "interrupt":
            if state.line not in state.timeline.repeated_stops:
                yield UserSignal(
                    source=source,
                    signal="interrupt",
                    text=text,
                    tool_use_id=None,
                    interrupted_by_cancel=state.line in state.timeline.cancelled,
                )
        elif kind == "peer":
            origin = record.get("attachment", record).get("origin") or {}
            yield _observation(
                record,
                "system",
                f"Message from {origin.get('name') or 'another Claude session'}:\n{text}",
            )
        elif kind == "host":
            yield _observation(
                record,
                "system",
                f"Message from the host application, not typed by a person:\n{text}",
            )
        elif kind in AUTHORS:
            yield _observation(
                record, "system", f"Text in the user's message written by {AUTHORS[kind]}:\n{text}"
            )
        elif kind == "task_notification":
            yield _observation(record, "task_notification", text if delivered else _UNSEEN + text)
        elif kind == "skill":
            call = str(record.get("sourceToolUseID"))
            name = (
                (record.get("invokedSkill") or {}).get("name")
                or state.calls.skills.get(call)
                or call
            )
            yield from _sections(record, state, [(name, text)])
        elif kind == "shell_output":
            clean = _TERMINAL_ESCAPE.sub("", text).strip()
            if clean:
                yield _observation(record, "system", clean)
        elif kind in ("reminder", "scheduled", "meta"):
            if kind == "meta":
                text = state.cite_goals(text)
                if hook:
                    text = "\n".join(filter(None, (text, hook)))
                    hook = ""
                elif not text and part.raw != part.body:
                    continue
            if kind == "meta" and re.fullmatch(
                r"\[Image: original [^\n]+\]|<local-command-caveat>[^<]*</local-command-caveat>",
                text,
            ):
                yield from _event(record, state, text)
                continue
            if kind != "reminder" and (scheduled := state.calls.schedule(text)):
                text = f"Scheduled prompt from tool call {scheduled}."
            yield _observation(
                record, "system", (_UNSEEN if record.get("isVirtual") else "") + text
            )
    if len(results) != 1 and (details := _result_details(record, results, {})):
        yield _observation(record, "system", details)
    if hook:
        yield _observation(record, "system", hook)
    if source.joined_notice_run_ids:
        # Keep readable run labels separate from the sender's words.
        labels = {
            f"joinedNoticeRunIds[{index}]": value
            for index, value in enumerate(source.joined_notice_run_ids)
            if value and any(c.isspace() or (c.isalpha() and not c.isascii()) for c in value)
        }
        if details := _details(labels, [p.body for p in pieces]):
            yield _observation(record, "system", details)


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


def _rejection(text: str, answers: dict[str, str]) -> tuple[str, str]:
    intro, marker, rest = text.partition("the user said:")
    if not marker:
        return text, ""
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

        return intro + marker + _CLARIFICATION.sub(extract, words) + note + tail, ""
    return intro + marker + note + tail, words.strip()


def _edit_arguments(values: dict[str, Any]) -> dict[str, Any]:
    return {k.replace("_", "").lower(): v for k, v in values.items()}


def _edit_correction(call: str, tool: str, proposed: dict[str, Any], result: dict[str, Any]) -> str:
    arguments = _edit_arguments(proposed)
    changes = []
    for field, final in result.items():
        name = field.replace("_", "").lower()
        if name not in EDIT_FIELDS[tool]:
            continue
        initial = arguments.get(name, False if name == "replaceall" else None)
        if name not in arguments and (final is False or final is None):
            continue
        if not same_json(initial, final):
            changes.append(render_tool_call(field, {"Proposed": initial, "Final": final}))
    if not changes:
        if not result.get("structuredPatch"):
            raise ValueError(f"No change or patch for user-modified call {call}.")
        changes.append(render_tool_call("Edit", {"structuredPatch": result["structuredPatch"]}))
    return "\n".join(
        [f"The user changed the proposal for tool call {call} before approving it.", *changes]
    )


def _answer_echo(text: str, answers: dict[str, str], notes: dict[str, str]) -> bool:
    if not answers or notes.keys() - answers.keys():
        return False
    pairs = ", ".join(
        f'"{q}"="{a}"' + (f" user notes: {notes[q]}" if q in notes else "")
        for q, a in answers.items()
    )
    return (
        text
        == f"User has answered your questions: {pairs}. You can now continue with the user's answers in mind."
    )


def _result_items(
    record: dict[str, Any], part: Part, state: _ClaudeState, *, single: bool
) -> Iterator[Item]:
    block = part.block
    assert block is not None
    text = part.body
    source = _source(record)
    call = block["tool_use_id"]
    tool = state.calls.names.get(call)
    proposed = state.calls.proposals.get(call, {})
    result = record.get("toolUseResult")
    data = result if isinstance(result, dict) else {}
    if tool == "Read" and call in state.calls.reads and not block.get("is_error"):
        body = LINE_NUMBER.sub("", text)
        state.calls.record_file(state.calls.reads[call], body, call)
    answers = dict(data.get("answers") or {})
    notes = question_notes(data)
    feedback = record.get("userFeedback") or ""
    denial = record.get("toolDenialKind")
    decision = record.get("permissionDecision") or {}
    accepted = decision.get("decision") == "accept"
    approved = accepted and decision.get("source") in ("user_temporary", "user_permanent")
    error = bool(block.get("is_error"))
    cancelled = state.line in state.timeline.cancelled
    interrupt = (
        cancelled
        or tool_interrupt(record, text)
        or (
            not denial
            and tool == "Bash"
            and data.get("interrupted")
            and "Command was aborted before completion" in text
            and state.line in state.timeline.queued_next
        )
    )
    by_person = record.get("toolDenialByPerson")
    automatic_rejection = decision.get("decision") == "reject" and decision.get("source") in (
        "config",
        "hook",
        "classifier",
    )
    rejected = (
        by_person is True
        or (denial == "user-rejected" and not automatic_rejection)
        or (
            not denial
            and by_person is None
            and (
                (
                    decision.get("decision") == "reject"
                    and decision.get("source") in ("user_abort", "user_reject", "user_temporary")
                )
                or (not decision and error and text.startswith(REJECTION_PREFIXES))
            )
        )
    )
    words = ""
    correction = ""
    if interrupt:
        yield UserSignal(
            source=source,
            signal="interrupt",
            text=text,
            tool_use_id=call,
            interrupted_by_cancel=cancelled,
        )
    elif rejected:
        template, words = (
            _rejection(text, answers)
            if error and text.startswith(REJECTION_PREFIXES)
            else (text, "")
        )
        yield UserSignal(source=source, signal="rejection", text=template, tool_use_id=call)
    else:
        if tool == "Edit" and not error and not denial and decision.get("decision") != "reject":
            state.calls.apply_edit(call, data)
        if tool == "ExitPlanMode" and (
            approved
            or (not decision and not denial and text.startswith("User has approved your plan"))
        ):
            approved = True
            plan = data.get("plan")
            if plan:
                state.calls.plans.add(_digest(plan))
            if plan is not None and proposed.get("plan") is not None and plan != proposed["plan"]:
                correction = f"The user changed the proposed plan for tool call {call}.\nApproved plan:\n{plan}"
            elif plan and proposed.get("plan") is None and plan not in text:
                text += f"\nApproved plan:\n{plan}"
        elif data.get("userModified"):
            if not tool or tool not in EDIT_FIELDS:
                raise ValueError(f"Unknown proposal for user-modified call {call}.")
            correction = _edit_correction(call, tool, proposed, data)
        if correction:
            yield UserSignal(source=source, signal="correction", text=correction, tool_use_id=call)
        elif approved and not denial and tool != "AskUserQuestion" and not answers and not notes:
            yield UserSignal(
                source=source,
                signal="approval",
                text=f"User approved tool call {call}.",
                tool_use_id=call,
            )
    details = ""
    if single:
        plan = data.get("plan") if tool == "ExitPlanMode" else None
        shown = plan if plan and (plan in text or plan in correction) else None
        details = _result_details(record, [part], proposed, shown)
    if interrupt or rejected:
        # A decision replaces the result. Keep tool details separate from the user's words.
        if details:
            yield _observation(record, "system", details)
    else:
        output = (
            "The user answered in the following message."
            if _answer_echo(text, answers, notes)
            else text
        )
        if details:
            output = "\n".join(filter(None, (output, details)))
        yield Observation(
            source=source, origin="tool_result", text=output, tool_use_id=call, is_error=error
        )
    if (
        feedback in answers.values()
        or feedback in notes.values()
        or (feedback.startswith(_CLARIFY) and (rejected or not _CLARIFICATION.search(feedback)))
    ):
        feedback = ""
    for body in dict.fromkeys((words, _answers(answers, notes), feedback)):
        if body:
            yield UserMessage(source=source, body=body, queued=False, images=())


def _observation(record: dict[str, Any], origin: PushedOrigin, text: str) -> Observation:
    return Observation(
        source=_source(record), origin=origin, text=text, tool_use_id=None, is_error=False
    )
