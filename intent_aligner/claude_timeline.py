"""Session-local lookahead for Claude transcripts and their slices."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import attrs

from intent_aligner.claude_queue import (
    SYSTEM_DELIVERIES,
    Ledger,
    Position,
    canonical,
    emitted_reminders,
)
from intent_aligner.claude_schema import (
    bash_edit_diff,
    conversation_payload,
    same_json,
    unclassified,
)
from intent_aligner.claude_speech import (
    AUTHORS,
    UTTERANCES,
    Part,
    ToolDecision,
    has_hook_feedback,
    hook_denial_lead,
    parts,
    tool_decision,
)
from intent_aligner.jsonl import DamagedLine, Record, read_jsonl
from intent_aligner.merge import duplicate, missing_record
from intent_aligner.units import split_reminders

type Row = dict[str, Any]
type _Result = tuple[Position, str]
EPOCH = datetime.fromtimestamp(0, UTC)


def record_key(record: Row, line: int, session: str, part: int = 0) -> str:
    """Identify a row without a UUID by its original session and physical line."""
    if "uuid" in record:
        return str(record["uuid"])
    provenance = record.get("_merge", {})
    part = provenance.get("part", part)
    suffix = f":{part}" if part else ""
    return f"{record['type']}:{provenance.get('session', session)}:{provenance.get('line', line)}{suffix}"


def hook_wording(error: str) -> re.Pattern[str]:
    """A hook may follow a label on a line, including in a multiline denial."""
    return re.compile(
        r"(?:^|(?<=: ))[ \t]*" + re.escape(error.strip()) + r"[ \t]*\r?$", re.MULTILINE
    )


@attrs.frozen(kw_only=True)
class _ToolHistory:
    """Execution and denial logs can precede their exchange, including across forks."""

    calls: dict[str, Row] = attrs.Factory(dict)
    messages: dict[str, str] = attrs.Factory(dict)
    results: dict[str, bytes] = attrs.Factory(dict)

    def batch(self, result: _Result) -> str | _Result:
        """Without an API message ID there is no evidence linking separate results."""
        _, call = result
        return self.messages.get(call, result)

    def unmatched(self, log: Row) -> Row:
        """A missing proposal and a missing response require independent evidence."""
        key = log["id"]
        call = self.calls.get(key)
        matches = same_json if "message" in log else _logged_input_matches
        fields: Row = {}
        if (
            not call
            or log["name"] not in ("", call["name"])
            or not matches(log["input"], call["input"])
        ):
            fields.update(name=log["name"], input=log["input"])
        if (
            "message" in log
            and self.results.get(key) != hashlib.sha256(log["message"].encode()).digest()
        ):
            fields["message"] = log["message"]
        return fields


@attrs.define
class Timeline:
    """Decisions which depend on later records in a single session."""

    first_stamp: str = ""
    last_stamp: str = ""
    feedback: dict[str, list[str]] = attrs.Factory(dict)
    hook_feedback: set[str] = attrs.Factory(set)
    error_results: dict[str, str] = attrs.Factory(dict)
    blocking_errors: set[str] = attrs.Factory(set)
    cited_calls: set[str] = attrs.Factory(set)
    _current_goal: str = ""
    _goal_sources: dict[str, str] = attrs.Factory(dict)
    _pending_goals: dict[str, tuple[Position, int]] = attrs.Factory(dict)
    goal_deliveries: dict[Position, Part] = attrs.Factory(dict)
    goal_echoes: set[tuple[Position, int]] = attrs.Factory(set)
    refusals: set[tuple[str, str]] = attrs.Factory(set)
    # A closed sibling can carry an earlier approval. None keeps it out of approval handling.
    tool_signals: dict[_Result, ToolDecision | None] = attrs.Factory(dict)
    _pending_results: tuple[Position, Row, list[Part]] | None = None
    _last_result: _Result | None = None
    _markers: dict[Position, _Result] = attrs.Factory(dict)
    skipped: set[Position] = attrs.Factory(set)
    repeated_stops: set[Position] = attrs.Factory(set)
    cancelled: set[Position] = attrs.Factory(set)
    commands: dict[Position, str] = attrs.Factory(dict)
    command_args: set[Position] = attrs.Factory(set)
    tool_logs: dict[Position, list[Row]] = attrs.Factory(dict)
    ledger: Ledger = attrs.Factory(Ledger)
    _unknown: Position | None = None
    images: dict[str, list[str]] = attrs.Factory(dict)
    _parents: dict[str, str] = attrs.Factory(dict)
    _utterances: set[str] = attrs.Factory(set)
    _sources: list[tuple[Position, str, tuple[str, ...]]] = attrs.Factory(list)
    words: set[str] = attrs.Factory(set)
    reminders: Counter[str] = attrs.Factory(Counter)
    prompt_reminders: dict[Position, list[str]] = attrs.Factory(dict)

    def hook_delivered(self, pattern: re.Pattern[str], call: str | None) -> bool:
        """Only the tool identified by the hook can explain a matching denial."""
        if call and pattern.search(self.error_results.get(call, "")):
            return True
        return any(pattern.search(body) for body in self.hook_feedback)

    def visit(self, row: Row, line: Position, tools: _ToolHistory) -> None:
        """Index deliveries and their duplicates without retaining full transcripts."""
        if not self.first_stamp:
            self.first_stamp = row.get("timestamp") or row.get("attachment", {}).get(
                "timestamp", ""
            )
        previous = self._unknown
        self._unknown = None
        kind = row["type"]
        if kind == "call-started":
            self.tool_logs[line] = [
                {"id": row["toolUseId"], "name": row.get("name", ""), "input": row["input"]}
            ]
        elif kind == "declined-call":
            self.tool_logs[line] = [row["call"]]
        elif kind == "assistant":
            self._last_result = None
            for block in row["message"]["content"]:
                if block["type"] == "tool_use":
                    tools.calls[block["id"]] = block
                    if message := row["message"].get("id"):
                        tools.messages[block["id"]] = message
            if row.get("declinedCalls"):
                self.tool_logs[line] = row["declinedCalls"]
        elif kind == "queue-operation":
            self.ledger.operation(line, row)
        elif kind == "attachment":
            attachment = row["attachment"]
            if attachment["type"] == "hook_blocking_error" and (
                error := attachment.get("blockingError")
            ):
                self.blocking_errors.add(error["blockingError"].strip())
            if "uuid" in row and row.get("parentUuid"):
                self._parents[row["uuid"]] = row["parentUuid"]
        elif kind == "system":
            text = row.get("content") or ""
            if row["subtype"] in ("model_refusal_fallback", "model_refusal_no_fallback") and (
                text or row.get("apiRefusalExplanation")
            ):
                request = row.get("requestId", "")
                for value in (text, row.get("apiRefusalExplanation")):
                    if value:
                        self.refusals.add((request, "" if request else value))
            if row["subtype"] == "informational":
                if text.startswith("Unknown command:"):
                    self.commands[line] = text.partition(":")[2].strip()
                    self._unknown = line
                elif text.startswith("Args from unknown skill:"):
                    args = text.partition(":")[2].strip()
                    if previous is not None:
                        self.commands[previous] += " " + args
                        if "pluginRow" in row:
                            self.command_args.add(line)
                        else:
                            self.skipped.add(line)
                    else:
                        self.commands[line] = args

        if kind in ("attachment", "user", "system"):
            pieces = parts(row)
            if pieces and all(p.kind == "reminder" for p in pieces):
                text = "\n".join(p.raw for p in pieces)
                self.ledger.delivery(
                    line, Part(kind="reminder", raw=text, body=text), row.get("attachment", {})
                )
            else:
                for piece in pieces:
                    if piece.kind in ("reminder", "host"):
                        self.ledger.reminders.setdefault(line, Counter()).update(
                            emitted_reminders(piece)
                        )
            if kind == "user":
                self._classify_results(tools, queued_next=row.get("promptSource") == "queued")
                self._link_interrupt(row, line, pieces)
                if (
                    row.get("parentUuid")
                    and "uuid" in row
                    and pieces
                    and all(p.kind in ("meta", "shell_output", "reminder") for p in pieces)
                ):
                    self._parents[row["uuid"]] = row["parentUuid"]
            needs_unmarked = any(p.kind == "host" or p.kind in AUTHORS for p in pieces)
            full_goal = self._index_unmarked_prompt(row, line) if needs_unmarked else ""
            for index, part in enumerate(pieces):
                if part.kind == "tool_result":
                    assert part.block is not None
                    call = part.block["tool_use_id"]
                    tools.results[call] = hashlib.sha256(part.body.encode()).digest()
                    if part.block.get("is_error"):
                        self.error_results[call] = (
                            part.body.lstrip().removeprefix(hook_denial_lead(row)).strip()
                        )
                    if row.get("executedInput") or bash_edit_diff(row):
                        self.cited_calls.add(call)
                if part.kind == "goal":
                    if not part.body.strip():
                        raise ValueError("Blank goal condition.")
                    goal = " ".join(part.body.split())
                    self._current_goal = full_goal or goal
                    status = kind == "attachment" and row["attachment"]["type"] == "goal_status"
                    if (status and goal in self._goal_sources) or (
                        not status and goal in self._pending_goals
                    ):
                        if not status:
                            source, _ = self._pending_goals.pop(goal)
                            if part.queued or part.images or part.relay:
                                self.goal_deliveries[source] = part
                        self.goal_echoes.add((line, index))
                        if "uuid" in row:
                            self._parents[row["uuid"]] = self._goal_sources[goal]
                        continue
                    if status:
                        self._pending_goals[goal] = (line, index)
                    self._goal_sources[goal] = row.get("uuid", "")
                if part.kind in UTTERANCES or part.kind in SYSTEM_DELIVERIES:
                    if not needs_unmarked:
                        self.ledger.delivery(line, part, row.get("attachment", {}))
                    if part.kind in UTTERANCES:
                        self.words.update((canonical(part), part.body, part.raw))
                        if "uuid" in row:
                            self._utterances.add(row["uuid"])
                if part.kind == "image_source":
                    self._sources.append((line, row.get("parentUuid", ""), part.images))
                if part.kind == "meta":
                    stop = part.body.lstrip().startswith("Stop hook feedback")
                    if stop:
                        self.feedback.setdefault(self._current_goal, []).append(part.body)
                    if stop or has_hook_feedback(row):
                        self.hook_feedback.add(part.body.strip())

    def _classify_results(self, tools: _ToolHistory, *, queued_next: bool) -> None:
        """A Bash abort needs the next user record to establish who stopped it."""
        if self._pending_results is None:
            return
        line, row, results = self._pending_results
        self._pending_results = None
        for part in results:
            assert part.block is not None
            call = part.block["tool_use_id"]
            name = tools.calls.get(call, {}).get("name")
            if decision := tool_decision(row, part, name, queued_next=queued_next):
                self.tool_signals[line, call] = decision

    def _link_interrupt(self, row: Row, line: Position, pieces: list[Part]) -> None:
        """A marker can share a result record or follow the last result of a batch."""
        previous = self._last_result
        self._last_result = None
        results = [p for p in pieces if p.kind == "tool_result"]
        if results:
            self._pending_results = line, row, results
            last = results[-1].block
            assert last is not None
            self._last_result = line, last["tool_use_id"]
        result = self._last_result or previous
        # A flag alongside new words has no raw marker to match against an earlier stop.
        if result is not None and any(p.kind == "interrupt" and p.raw for p in pieces):
            self._markers[line] = result
            self._last_result = None
        if row.get("interruptedByCancel"):
            self.cancelled.add(line)

    def _resolve_stops(self, tools: _ToolHistory) -> None:
        """Choose the call that ended each batch, keeping independent refusals."""
        batches: dict[str | _Result, dict[_Result, ToolDecision]] = defaultdict(dict)
        for key, decision in self.tool_signals.items():
            assert decision is not None
            batches[tools.batch(key)][key] = decision

        owners: dict[str | _Result, _Result] = {}
        for batch, decisions in batches.items():
            endings = [key for key, decision in decisions.items() if not decision.continues_turn]
            if not endings:
                continue
            # max preserves record order among equally strong candidates.
            owner = max(
                endings,
                key=lambda k: (
                    decisions[k].running,
                    decisions[k].signal == "interrupt",
                    decisions[k].personal,
                ),
            )
            owners[batch] = owner
            for key, decision in decisions.items():
                if key != owner and not decision.personal:
                    self.tool_signals[key] = None
                    if key[0] in self.cancelled:
                        self.cancelled.add(owner[0])

        for line, result in self._markers.items():
            batch = tools.batch(result)
            if batch in owners:
                self.repeated_stops.add(line)
                if line in self.cancelled:
                    self.cancelled.add(owners[batch][0])

    def _index_unmarked_prompt(self, row: Row, line: Position) -> str:
        """Queue, last-prompt and goal rows repeat the full text without attribution.

        Returns the full goal condition, which later feedback names.
        """
        goal = ""
        prompt = row.get("attachment", row).copy()
        for field in (
            "hostSaysNotTyped",
            "appContinue",
            "textNotTyped",
            "mayNotBeTyped",
            "mayBeFromLink",
            "textAuthors",
        ):
            prompt.pop(field, None)
        if "attachment" in row:
            prompt = {**row, "attachment": prompt}
        else:
            prompt["promptSource"] = "queued"
        for part in parts(prompt):
            if part.kind not in UTTERANCES and part.kind != "task_notification":
                continue
            self.words.update((canonical(part), part.body, part.raw))
            if part.kind == "goal":
                goal = self._current_goal = " ".join(part.body.split())
                if goal in self._pending_goals:
                    status = self._pending_goals.pop(goal)
                    self.goal_echoes.add(status)
                    self.ledger.withdraw(status[0])
                self._goal_sources.setdefault(goal, row.get("uuid", ""))
            self.ledger.delivery(line, part, row.get("attachment", {}))
        return goal

    def finish(self, tools: _ToolHistory) -> None:
        """Resolve links only within the original session, including slice prefixes."""
        self._classify_results(tools, queued_next=False)
        self._resolve_stops(tools)
        for position, logs in self.tool_logs.items():
            self.tool_logs[position] = [tools.unmatched(log) for log in logs]
        for line, parent, images in self._sources:
            visited: set[str] = set()
            while parent not in self._utterances:
                if parent not in self._parents or parent in visited:
                    raise ValueError(
                        f"Image source at {line} follows no user message in its parentUuid chain."
                    )
                visited.add(parent)
                parent = self._parents[parent]
            self.images.setdefault(parent, []).extend(images)
        for line, text in self.commands.items():
            self.ledger.delivery(line, Part(kind="command", body=text, raw=text), {})
            self.words.add(text)
        for counts in self.ledger.reminders.values():
            self.reminders.update(counts)
        self.ledger.resolve()
        for fallback in self.ledger.fallback.values():
            for piece, _ in fallback:
                if piece.kind in UTTERANCES:
                    self.words.update((canonical(piece), piece.body, piece.raw))
                else:
                    self.reminders.update(emitted_reminders(piece))


def _resolve_prompts(
    sessions: dict[str, Timeline], prompts: list[tuple[Timeline, Position, str]]
) -> None:
    """A merged fork can refer to words kept only in the parent session."""
    if not prompts:
        return
    words: set[str] = set()
    clipped: set[str] = set()
    reminders: Counter[str] = Counter()

    def remember(key: str, text: str) -> None:
        words.add(key)
        # Only long messages can produce the CLI's ellipsis-marked prompt preview.
        if len(text.encode("utf-16-le")) >= 400:
            clipped.add(key)

    for timeline in sessions.values():
        # The CLI joins the lines of a cached prompt.
        for note, count in timeline.reminders.items():
            reminders[_prompt_key(note)] += count
        for text in timeline.words:
            # Command arguments keep a quoted reminder, a cached copy cannot tell it apart.
            for known in (text, split_reminders(text)[1]):
                remember(_prompt_key(known), known)
    for timeline, line, prompt in prompts:
        if _prompt_key(prompt) in words:
            continue
        opening = max(prompt.rfind("<system-reminder"), prompt.rfind("<", -len("<system-reminder")))
        # The CLI cuts after 200 characters and trims. The preview can end inside a known
        # reminder, which then has no closing tag.
        if (
            opening >= 0
            and prompt.endswith("…")
            and len(prompt.encode("utf-16-le")) > 2 * 190
            and any(note.startswith(_prompt_key(prompt[opening:-1])) for note in reminders)
        ):
            prompt = prompt[:opening]
        leading, middle, trailing = split_reminders(prompt)
        occurrences: Counter[str] = Counter()
        for span in leading + trailing:
            note = _prompt_key(prompt[span])
            occurrences[note] += 1
            if occurrences[note] > reminders[note]:
                timeline.prompt_reminders.setdefault(line, []).append(prompt[span])
                reminders[note] += 1
        key = _prompt_key(middle)
        if not key or key in words:
            continue
        if len(key) > 1 and key.endswith("…") and any(w.startswith(key[:-1]) for w in clipped):
            continue
        timeline.commands[line] = middle
        remember(key, middle)


def _prompt_key(text: str) -> str:
    text = re.sub(r"^<(ide_selection|ide_opened_file)>.*?</\1>", "", text, flags=re.S)
    return re.sub(r"\s+|\[Image #\d+\]|</?(?:command-|pasted_content)[^>]*>", "", text)


def scan(path: Path, byte_limit: int) -> dict[str, Timeline]:
    """Fail on all unknown shapes and fields together, before emitting any items."""
    sessions = defaultdict[str, Timeline](Timeline)
    tools = _ToolHistory()
    prompts: list[tuple[Timeline, Position, str]] = []
    forwarded: set[tuple[str, bytes]] = set()
    missing: dict[str, None] = {}
    seen: dict[str, tuple[bytes, str]] = {}
    for entry in read_jsonl(path, byte_limit=byte_limit):
        if isinstance(entry, DamagedLine):
            continue
        row = entry.data
        where = f"{path}:{entry.line + 1}" + (f".{entry.part}" if entry.part else "")
        provenance = row.get("_merge", {})
        if not isinstance(row.get("type"), str) and not (
            isinstance(provenance, dict) and "missing" in provenance
        ):
            missing[f"{where} has no record type"] = None
        copied = False
        if "uuid" in row and "type" in row:
            try:
                copied = duplicate(seen, row["uuid"], row, where, conversation_payload)
            except ValueError as error:
                missing[str(error)] = None
                continue
        else:
            if problems := unclassified(row):
                missing.update(dict.fromkeys(f"{where} {problem}" for problem in problems))
                continue
            if "missing" in provenance:
                continue
        session = row.get("sessionId", provenance.get("session", path.stem))
        timeline = sessions[session]
        position = entry.line, entry.part
        attachment = row.get("attachment", {})
        if intent := attachment.get("forwardedIntent"):
            prompt = json.dumps(
                [attachment["prompt"], attachment.get("inlinedImagePaths", [])],
                sort_keys=True,
                ensure_ascii=False,
            )
            identity = intent["lineage"], hashlib.sha256(prompt.encode()).digest()
            copied = copied or identity in forwarded
            forwarded.add(identity)
        if copied:
            timeline.skipped.add(position)
            continue
        if row["type"] == "last-prompt" and row.get("lastPrompt"):
            prompts.append((timeline, position, row["lastPrompt"]))
        try:
            timeline.visit(row, position, tools)
        except ValueError as error:
            missing[f"{where} record:{row['type']}: {error}"] = None
    if missing:
        raise ValueError(
            f"{path} has unclassified Claude data: {', '.join(missing)}. See docs/public/architecture.md."
        )
    for timeline in sessions.values():
        timeline.finish(tools)
    _resolve_prompts(sessions, prompts)
    return sessions


def _logged_input_matches(logged: Row, actual: Row) -> bool:
    # The execution log can omit default options and shorten string arguments.
    for key in logged.keys() | actual.keys():
        if key not in logged or key not in actual:
            value = logged[key] if key in logged else actual[key]
            if value is not None and value is not False:
                return False
            continue
        value, argument = logged[key], actual[key]
        if isinstance(value, str) and isinstance(argument, str) and value in argument:
            continue
        if not same_json(value, argument):
            return False
    return True


def timeline_rows(
    path: Path, sessions: dict[str, Timeline], byte_limit: int, offset: int = 0
) -> Iterator[tuple[Position, Row, Timeline]]:
    """Supply stable provenance for undated state rows, damage and slices."""
    session = next(iter(sessions), path.stem)
    timeline = sessions[session]
    stamp = timeline.last_stamp or timeline.first_stamp or EPOCH.isoformat()
    for entry in read_jsonl(path, byte_limit=byte_limit):
        line = entry.line + offset
        if isinstance(entry, DamagedLine):
            row = missing_record(
                attrs.evolve(entry, line=line), session, path.name, datetime.fromisoformat(stamp)
            )
        else:
            row = entry.data
        provenance = row.get("_merge", {})
        session = row.get("sessionId", provenance.get("session", path.stem))
        timeline = sessions[session]
        position = (line, entry.part if isinstance(entry, Record) else -1)
        if position in timeline.skipped:
            continue
        if "timestamp" not in row and (nested := row.get("attachment", {}).get("timestamp")):
            row["timestamp"] = nested
        if "timestamp" in row:
            timeline.last_stamp = row["timestamp"]
            stamp = row["timestamp"]
        else:
            row["timestamp"] = timeline.last_stamp or timeline.first_stamp or EPOCH.isoformat()
        row["sessionId"] = session
        row["uuid"] = record_key(row, line, session, entry.part)
        yield position, row, timeline
