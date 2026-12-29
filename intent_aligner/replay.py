"""Replay a pipeline run as one self-contained HTML page, from its records and its calls' transcripts.

Usage: python -m intent_aligner.replay RUN_DIR [--out PAGE.html] [--watch S | --serve [PORT]]

RUN_DIR holds a run.sh naming the conversation, model, digests and extraction
outputs. Rule sections have segmentation jobs within the current round. Pushed
observations have their own digest jobs and graph nodes. Each call appears with
its request and reply from the transcript named in the run's calls.jsonl.
"""

from __future__ import annotations

import argparse
import ast
import importlib
import inspect
import json
import re
import shlex
import signal
import tempfile
import time
from bisect import bisect_right
from collections import defaultdict
from collections.abc import Iterable, Iterator, Sequence
from contextlib import suppress
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path
from typing import Any, Literal, cast, get_args

import attrs
import jsonschema
from pydantic import BaseModel, ConfigDict, Field, computed_field

from intent_aligner import compress, expand, extract, llm, segment, settle, window
from intent_aligner.corpus import TOOL_ROOT
from intent_aligner.evidence import Address, locate_quote
from intent_aligner.extract import fold_saved, render_unit
from intent_aligner.jsonl import checkpoint_lines, journal_objects
from intent_aligner.llm import (
    CALLS_FILE,
    HIVE_CAPPED_MARGIN,
    TRUNCATED_FEEDBACK,
    CallRecord,
    CallStarted,
    producer_identity,
    qwen_tokens,
)
from intent_aligner.packing import Chunk, pack
from intent_aligner.parts import PART_FILE, Part, initial_standing, next_part_dir, unit_start
from intent_aligner.saved_run import (
    CUT_FILE,
    Assignment,
    SavedRunMismatch,
    TextSegment,
    Unit,
    _Step,
    block_stop,
    load_assignments,
    load_compressions,
    load_segments,
    paired,
    require_complete,
    walk_so_far,
)
from intent_aligner.segment import Segment
from intent_aligner.store import Graph, IntentNode, Stores, completed
from intent_aligner.units import (
    Actor,
    AIThinking,
    Item,
    Observation,
    Segmentable,
    Speech,
    SystemRules,
    ToolCall,
    UserMessage,
    UserSignal,
    conversation_units,
    speaker_label,
    thinking_before,
)
from intent_aligner.window import Digests, load_digests, round_entry

TEMPLATE = Path(__file__).with_name("replay.html")
# Inlined so the page works offline.
GRAPH_LIBRARIES = [
    *(Path(__file__).with_name("vendor") / name for name in ("cytoscape.min.js", "dagre.min.js")),
    Path(__file__).with_name("graph_layout.js"),
    Path(__file__).with_name("undo.js"),
]
REPLAY_LIBRARIES = [*GRAPH_LIBRARIES, Path(__file__).with_name("packed_page.js")]

# The first stage of segmentation; its prompt is segmentation's and so is its subject.
SEGMENTING = frozenset({"segment", "rule_segment", "expand_SEG"})
# The letter each extract ask goes by in review_reason ("call T gave no valid answer ...").
LETTERS = {
    "topic": "T",
    "signal": "A",
    "registry": "B",
    "rule_registry": "B",
    "aggregate": "G",
    "tool_intent": "L",
    "relation": "C",
    "step_relation": "C",
    "standing": "S",
    "outcome": "D",
    "outcome_summary": "D",
    "outcome_update": "D",
}


@attrs.frozen(slots=True, auto_attribs=True, kw_only=True)
class Run:
    """What run.sh says: the conversation, the model and the files the commands wrote."""

    directory: Path
    merged: Path
    backend: str
    model: str
    digests: Path
    segments: Path
    extract: Path
    window_rounds: int


def parse_run(directory: Path) -> Run:
    """Read run.sh: its variables, then the arguments of its intent_aligner.extract command.

    A part has no run.sh: the process that cut it runs it with the previous part's
    options, its own slice, segments and extract, and the session's digests.
    """
    script = directory / "run.sh"
    part_file = directory / PART_FILE
    if not script.exists() and part_file.exists():
        part = Part.model_validate_json(part_file.read_text(encoding="utf-8"))
        assert part.previous is not None, f"{part_file} is a part without a previous part"
        return attrs.evolve(
            parse_run(Path(part.previous)),
            directory=directory,
            merged=directory / Path(part.source).name,
            segments=directory / "segments.jsonl",
            extract=directory / "extract",
        )
    if not script.exists():
        raise ValueError(f"{script} not found; a replay reads the run's commands from its run.sh.")
    variables: dict[str, str] = {}
    base = TOOL_ROOT
    commands: dict[str, dict[str, str]] = {}
    for raw in script.read_text(encoding="utf-8").replace("\\\n", " ").splitlines():
        line = re.sub(r"\$\{?(\w+)\}?", lambda m: variables.get(m.group(1), m.group(0)), raw)
        assignment = re.fullmatch(r"\s*(\w+)=(.*)", line)
        if assignment:
            variables[assignment.group(1)] = " ".join(shlex.split(assignment.group(2)))
        elif line.strip().startswith("cd "):
            base = Path(shlex.split(line)[1])
        module = re.search(r"-m intent_aligner\.(\w+)\s+(.*?)\s*(?:>|\|\||$)", line)
        if module:
            commands[module.group(1)] = _options(shlex.split(module.group(2)))
    if "extract" not in commands:
        raise ValueError(f"{script} does not run intent_aligner.extract.")
    options = commands["extract"]
    return Run(
        directory=directory,
        merged=base / options[""],
        backend=options["--backend"],
        model=options["--model"],
        digests=base / options["--digests"],
        segments=base / options["--segments"],
        extract=base / options["--out"],
        window_rounds=int(options.get("--window-rounds", window.DEFAULT_WINDOW_ROUNDS)),
    )


def _options(tokens: Sequence[str]) -> dict[str, str]:
    """`--flag value` pairs; the positional argument is under ""."""
    options: dict[str, str] = {}
    rest = list(tokens)
    while rest:
        token = rest.pop(0)
        if token.startswith("--"):
            options[token] = rest.pop(0) if rest and not rest[0].startswith("--") else ""
        else:
            options[""] = token
    return options


@attrs.frozen(slots=True, auto_attribs=True, kw_only=True)
class Exchange:
    """One transcript: the request as sent and the reply as received.

    `request` is the transcript's request line without the texts shown on their own
    (system, prompt, schema, and a hive body's messages). `ended` is the file's mtime:
    the backend writes the transcript's last line when the reply arrives, and nothing
    touches it afterwards.
    """

    path: Path
    request: dict[str, Any]
    model: str
    system: str
    prompt: str
    schema: dict[str, Any] | None
    reply: str | None
    reasoning: str | None
    usage: dict[str, Any]
    finish: str
    ended: datetime


def read_exchange(path: Path) -> Exchange | None:
    """A Codex/Hive request log or a native Claude one-shot transcript with a prompt snapshot."""
    # cast: transcripts are written by intent_aligner.llm, one JSON object per line.
    lines = [
        cast(dict[str, Any], json.loads(line)) for line in checkpoint_lines(path, snapshot=True)
    ]
    request = lines[0] if lines else {}
    if request.get("type") != "request":
        return _claude_exchange(path, lines)
    reply: str | None = None
    reasoning: str | None = None
    summaries: list[str] = []
    usage: dict[str, Any] = {}
    finish = "no reply"
    for line in lines[1:]:
        kind = line.get("type")
        if kind == "item.completed" and line["item"]["type"] == "agent_message":
            reply, finish = str(line["item"]["text"]), "stop"
        elif kind == "item.completed" and line["item"]["type"] == "reasoning":
            summaries.append(str(line["item"]["text"]))
        elif kind == "turn.completed":
            usage = line["usage"]
        elif kind == "response" and line["status"] != 200:
            finish = f"HTTP {line['status']}"
        elif kind == "response":
            choice = line["body"]["choices"][0]
            # A hive stream can end without a finish reason (5a1f0c1a, 2026-11-23).
            reply = choice["message"]["content"]
            finish = choice["finish_reason"] or "no finish reason"
            reasoning = choice["message"].get("reasoning_content")
            usage = line["body"].get("usage", {})
    return Exchange(
        path=path,
        request=_request_settings(request),
        model=request["model"],
        # A hive body carries the system prompt the model read, schema included (llm.hive_request_body).
        system=request["body"]["messages"][0]["content"]
        if "body" in request
        else request["system_prompt"],
        prompt=request["prompt"],
        schema=request.get("json_schema"),
        reply=reply,
        reasoning="\n\n".join(summaries) if summaries else reasoning,
        usage=usage,
        finish=finish,
        ended=datetime.fromtimestamp(path.stat().st_mtime, UTC),
    )


def _claude_exchange(path: Path, lines: list[dict[str, Any]]) -> Exchange | None:
    """Claude splits one API message into block records with the same usage and message ID.

    The prompt snapshot records the supplied system prompt and StructuredOutput schema;
    tool-result user messages are not new prompts. Empty or redacted thinking has no
    readable summary to recover. Signatures are never used as thinking text.
    """
    prompt: str | None = None
    system: str | None = None
    schema: dict[str, Any] | None = None
    settings: dict[str, Any] = {"backend": "claude"}
    texts: list[str] = []
    summaries: list[str] = []
    structured: dict[str, Any] | None = None
    messages: dict[str, dict[str, Any]] = {}
    finish = "no reply"
    for line in lines:
        if line.get("isSidechain"):
            continue
        snapshot = line.get("attachment", {})
        if snapshot.get("type") == "prompt_snapshot":
            system = "\n\n".join(snapshot["systemPrompt"])
            for tool in snapshot.get("tools", []):
                if tool.get("name") == "StructuredOutput":
                    schema = tool["schema"]["input_schema"]
        kind = line.get("type")
        message = line.get("message", {})
        content = message.get("content", [])
        if kind == "user" and prompt is None:
            if isinstance(content, str):
                prompt = content
            else:
                parts = [block["text"] for block in content if block["type"] == "text"]
                if parts:
                    prompt = "\n\n".join(parts)
        if kind != "assistant":
            continue
        settings["model"] = line.get("requestedModel", message["model"])
        if "effort" in line:
            settings["effort"] = line["effort"]
        if "usage" in message:
            messages[message["id"]] = message["usage"]
        if message.get("stop_reason"):
            finish = message["stop_reason"]
        for block in content:
            if block["type"] == "thinking" and block.get("thinking"):
                summaries.append(block["thinking"])
            elif block["type"] == "text":
                texts.append(block["text"])
            elif block["type"] == "tool_use" and block["name"] == "StructuredOutput":
                structured = block["input"]
    if prompt is None or system is None or "model" not in settings:
        return None
    usage: dict[str, Any] = {}
    for counts in messages.values():
        for key, value in counts.items():
            if isinstance(value, int):
                usage[key] = usage.get(key, 0) + value
    # Claude transcripts write "output_tokens_details": null when the API sent no split.
    if messages and all(
        "thinking_tokens" in (m.get("output_tokens_details") or {}) for m in messages.values()
    ):
        usage["output_tokens_details"] = {
            "thinking_tokens": sum(
                m["output_tokens_details"]["thinking_tokens"] for m in messages.values()
            )
        }
    if finish == "end_turn" or (finish == "tool_use" and structured is not None):
        finish = "stop"
    elif finish == "max_tokens":
        finish = "length"
    reply = "\n\n".join(texts) if texts else None
    if structured is not None:
        reply = json.dumps(structured, ensure_ascii=False)
    return Exchange(
        path=path,
        request=settings,
        model=settings["model"],
        system=system,
        prompt=prompt,
        schema=schema,
        reply=reply,
        reasoning="\n\n".join(summaries) if summaries else None,
        usage=usage,
        finish=finish,
        ended=datetime.fromtimestamp(path.stat().st_mtime, UTC),
    )


def _request_settings(request: dict[str, Any]) -> dict[str, Any]:
    shown = {"system_prompt", "prompt", "json_schema", "type"}
    settings = {key: value for key, value in request.items() if key not in shown}
    if isinstance(settings.get("body"), dict):
        body = {key: value for key, value in settings["body"].items() if key != "messages"}
        body["messages"] = "[system, user]：内容见 system 和提示词"
        settings["body"] = body
    return settings


@attrs.frozen(slots=True, auto_attribs=True, kw_only=True)
class Conversation:
    """The run's conversation and what the run wrote about it.

    Only the committed prefix of the reached steps has assignments.
    """

    items: Sequence[Item]
    start: int
    digests: Digests
    compressions: list[window.ToolCompression]
    segments: dict[str, list[Segment]]
    assignments: list[Assignment]
    steps: list[_Step]
    assigned: list[tuple[_Step, Assignment]]
    window_rounds: int

    @classmethod
    def load(cls, run: Run) -> Conversation:
        """Everything the run wrote so far."""
        items = list(conversation_units(run.merged))
        assignments = load_assignments(run.extract / "assignments.jsonl", snapshot=True)
        segments = load_segments(run.segments, snapshot=True)
        digests = load_digests(run.digests, snapshot=True) if run.digests.exists() else Digests()
        start = unit_start(run.merged, items)
        steps = walk_so_far(items, segments, digests, start)
        return cls(
            items=items,
            start=start,
            digests=digests,
            segments=segments,
            compressions=load_compressions(run.extract / "tool_compressions.jsonl", snapshot=True),
            assignments=assignments,
            steps=steps,
            assigned=paired(steps, assignments),
            window_rounds=run.window_rounds,
        )

    def empty_stores(self, run: Run) -> Stores:
        """All folds must resolve evidence against the same snapshot."""
        return Stores(
            merged_file=str(run.merged),
            items=self.items,
            standing=initial_standing(run.merged),
            digests=self.digests,
            compressions=self.compressions,
        )


@attrs.frozen(slots=True, auto_attribs=True, kw_only=True)
class Call:
    """One endpoint call placed in the run.

    `subject` is the job it served: "tool:<id>", "push:<uuid>", "thinking:<uuid>",
    "message:<uuid>:<start>" or "unit:<position>". `started` is known only from calls.jsonl.
    `origin` is the run directory that made the call when it is another run's: results
    copied from there come with their calls.jsonl lines.
    """

    stage: str
    ask: str
    subject: str
    started: datetime | None
    exchange: Exchange
    error: str | None
    origin: str | None = None
    lifecycle: str | None = None
    turn: llm.CallTurn | None = None
    decision: str | None = None
    failure: str | None = None

    @property
    def at(self) -> datetime:
        """When the call began, or when it ended if that is all the transcript says."""
        return self.started or self.exchange.ended


def _stage(ask: str) -> str:
    """Stage from the log record: a run's system prompts may be older than this code's."""
    ask = ask.removeprefix("review_")
    if ask in ("call", "result"):
        return "L1"
    if ask in SEGMENTING:
        return "SEG"
    return "LOOP"


def journal_calls(path: Path) -> list[tuple[CallStarted | None, CallRecord | None]]:
    """Pair each start and finish by id even when workers finish out of order."""
    events: dict[str, tuple[CallStarted | None, CallRecord | None]] = {}
    for data in journal_objects(path):
        key = data["call_id"]
        if data.get("event") == "started":
            events[key] = CallStarted.model_validate(data), None
        else:
            events[key] = events.get(key, (None, None))[0], CallRecord.model_validate(data)
    return list(events.values())


def logged_calls(run: Run) -> list[Call]:
    """The calls named by the run's calls.jsonl files.

    A run that reads another run's segments.jsonl gets that run's segment calls with it,
    from the extract/calls.jsonl next to the file; digests come with their own directory's
    calls.jsonl the same way.
    """
    logs = list(dict.fromkeys([run.digests.parent / CALLS_FILE, run.extract / CALLS_FILE]))
    segments_log = run.segments.parent / "extract" / CALLS_FILE
    reused_segments = segments_log not in logs and segments_log.exists()
    if not any(path.exists() for path in logs):
        return []
    origins = _origins(run)
    calls = []
    for path in [*logs, segments_log] if reused_segments else logs:
        if not path.exists():
            continue
        owner = path.parent.parent if path.parent.name == "extract" else path.parent
        foreign = None if owner == run.directory else str(owner)
        for begin, end in journal_calls(path):
            record = end or begin
            assert record is not None
            if (
                path == segments_log
                and reused_segments
                and not record.subject.startswith("message:")
            ):
                continue
            # A hive call names its transcript at the start, and the request is already in it.
            transcript = (end.transcript if end else None) or (begin.transcript if begin else None)
            exchange = (
                read_exchange(Path(transcript))
                if transcript and Path(transcript).is_file()
                else None
            )
            state = None
            if end is None:
                assert begin is not None
                state = (
                    "running"
                    if begin.producer and producer_identity(begin.pid) == begin.producer
                    else "interrupted"
                )
            elif end.error is None and (exchange is None or exchange.reply is None):
                state = "unavailable"
            if exchange is None:
                exchange = Exchange(
                    path=Path(transcript) if transcript else path,
                    request={},
                    model=begin.model if begin else run.model,
                    system="",
                    prompt="",
                    schema=None,
                    reply=None,
                    reasoning=None,
                    usage={},
                    finish=state or "failed",
                    ended=end.ended if end else record.started,
                )
            elif state is not None:
                exchange = attrs.evolve(exchange, finish=state)
            subject = record.subject
            calls.append(
                Call(
                    stage="SEG" if subject.startswith("message:") else _stage(record.ask),
                    ask=record.ask,
                    subject=subject,
                    started=record.started,
                    exchange=exchange,
                    error=end.error if end else None,
                    lifecycle=state,
                    turn=record.turn,
                    decision=end.decision if end else None,
                    failure=end.failure if end else None,
                    origin=foreign or origins.get(transcript or ""),
                )
            )
    return calls


def _origins(run: Run) -> dict[str, str]:
    """Transcript -> the other run directory whose calls.jsonl logged it first."""
    logs = [
        path
        for directory in run.directory.parent.iterdir()
        if directory.is_dir() and directory != run.directory
        for path in (directory / CALLS_FILE, directory / "extract" / CALLS_FILE)
        if path.exists()
    ]
    origins: dict[str, str] = {}
    for path in sorted(logs, key=lambda p: p.stat().st_mtime, reverse=True):
        directory = str(path.parent.parent if path.parent.name == "extract" else path.parent)
        for record in journal_objects(path):
            transcript = record.get("transcript")
            if transcript is not None:
                origins[transcript] = directory
    return origins


def _extends(prompt: str, base: str) -> bool:
    """Whether `prompt` is `base` with retry feedback appended (always after a blank line)."""
    return len(prompt) > len(base) and prompt.startswith(base + "\n\n")


class TokenUse(BaseModel):
    """Token usage; Claude answer includes all non-thinking output, including tool JSON."""

    model_config = ConfigDict(frozen=True)

    prompt: int
    thinking: int
    answer: int


class Attempt(BaseModel):
    """One call as the page shows it, judged among the calls of its question.

    `committed_before` counts assignments on the timeline before this job.
    `aggregate` names the tool aggregate being judged by an outcome call.
    A question groups the answer, its checks and all retries. Only a changed answer
    replaces the accepted reply. Attempts restart at one within each round.
    The page slices the endpoint's exact prompt with JavaScript string offsets, so
    header bounds and the trailing feedback length both count UTF-16 code units.
    `window_seen` are the opening uuids of the earlier rounds the prompt's window really
    holds, oldest first, or None for a prompt without a window; `window_limit` is how
    many it could have held, the run's window size or the rounds that exist if fewer.
    `origin` is the other run directory that made the call (see Call). `tokens` is
    None when the reply carries no usage; `thinking_budget` is the cap its request set,
    None for a backend without one. `thinking_capped` judges the thinking against that
    cap the way llm.LLMReply does. `answer_conforms` says whether the reply parses as JSON and
    satisfies the call's schema, apart from the rules checked after parsing; None without a
    reply. `superseded` marks a replaced attempt or a question restarted from scratch.
    All attempts with usage count toward token statistics.
    """

    model_config = ConfigDict(frozen=True)

    stage: str
    ask: str
    subject: str
    committed_before: int
    aggregate: str | None
    question: int
    review_round: int | None
    problems: list[str]
    attempt: int
    verdict: str
    reason: str
    started: datetime | None
    ended: datetime
    transcript: str
    request: dict[str, Any]
    prompt: str
    header_range: tuple[int, int] | None = None
    request_overrides: dict[str, Any] = Field(default_factory=dict)
    feedback_length: int
    window_seen: list[str] | None
    window_limit: int
    reply: str | None
    reasoning: str | None
    usage: dict[str, Any]
    finish: str
    origin: str | None
    tokens: TokenUse | None
    thinking_budget: int | None
    thinking_capped: bool
    answer_conforms: bool | None
    superseded: bool
    graph_size: int | None
    expansion_round: int | None
    problem_count: int


def _lifecycle_reason(state: str) -> str:
    return {
        "running": "请求已发出，等待端点回答",
        "interrupted": "请求已发出，写入进程已经停止",
        "unavailable": "调用已结束，缺少回答记录，无法核对端点返回的内容。",
    }[state]


def _round_verdicts(question: Sequence[Call], rerun: bool) -> list[tuple[str, str]]:
    """Use the parser's decisions, including equal revisions and final failed reviews."""
    verdicts: list[tuple[str, str]] = []
    accepted = None
    for i, call in enumerate(question):
        if call.lifecycle:
            verdicts.append((call.lifecycle, _lifecycle_reason(call.lifecycle)))
        elif rerun and call.decision in ("answer", "revised", "confirmed"):
            verdicts.append(("failed", "后来同一个问题又从头问了一次，这次的回答没有被保留。"))
        elif call.decision == "rejected":
            verdicts.append(("rejected", call.failure or ""))
        elif call.decision == "confirmed":
            verdicts.append(("confirmed", ""))
        elif call.decision in ("answer", "revised"):
            if call.decision == "revised" and accepted is not None:
                verdicts[accepted] = ("revised", "后来被修改")
            accepted = i
            verdicts.append(("accepted", ""))
        else:
            verdicts.append(("failed", call.error or "没有记录校验结果"))
    return verdicts


def _verdicts(
    question: Sequence[Call], rerun: bool, conversation: Conversation, first_id: str | None
) -> list[tuple[str, str]]:
    """Older journals have no turn numbers and record rejections through the next prompt."""
    if question[0].turn is not None:
        return _round_verdicts(question, rerun)
    base = question[0].exchange.prompt
    verdicts = []
    for previous, later in pairwise(question):
        if previous.lifecycle:
            verdicts.append((previous.lifecycle, _lifecycle_reason(previous.lifecycle)))
        elif previous.error and (not _capped(previous) or later.exchange.prompt == base):
            # Runs from before capped answers were kept asked a capped call again unchanged.
            verdicts.append(("failed", previous.error))
        else:
            verdicts.append(("rejected", later.exchange.prompt[len(base) :].strip()))
    last = question[-1]
    gave_up = _gave_up(last, conversation, base, first_id)
    if last.lifecycle:
        verdicts.append((last.lifecycle, _lifecycle_reason(last.lifecycle)))
    elif last.error is not None and not _capped(last):
        verdicts.append(("failed", last.error))
    elif rerun:
        verdicts.append(("failed", "后来同一个问题又从头问了一次，这次的回答没有被保留。"))
    elif gave_up is not None:
        verdicts.append(("rejected", gave_up))
    else:
        verdicts.append(("accepted", ""))
    return verdicts


def _expansion_gave_up(
    call: Call, conversation: Conversation, base: str | None = None
) -> str | None:
    """The capped review that says this expansion round never got a valid answer.

    expand.expand files it among the capped reviews of the unit, or of the segment the
    call was placing, not as the review reason, because the task goes on without it.
    """
    number = _expansion_round(call.exchange.prompt if base is None else base)
    if number is None:
        return None
    if call.stage == "SEG":
        uuid, offset = call.subject.removeprefix("message:").rsplit(":", 1)
        segments = conversation.segments.get(uuid, [])
        reviews = [r for s in segments if str(s.start) == offset for r in s.capped_reviews]
    else:
        position = int(call.subject.split(":")[1])
        if position >= len(conversation.assignments):
            return None
        reviews = conversation.assignments[position].capped_reviews
    letter = call.ask.removeprefix("expand_")
    gave_up = f"call {letter} expansion round {number} gave no valid answer"
    return next((r for r in reviews if r.startswith(gave_up)), None)


def _question_key(call: Call, header: _Header) -> tuple[str, str, str]:
    """The same task survives a window cut. Batches, chunks and aggregates are distinct."""
    ask, prompt = call.ask, call.exchange.prompt
    # Older journals record each expansion round as a separate question.
    if ask in ("round", "result") or (call.turn is None and ask.startswith("expand_")):
        return ask, call.subject, prompt
    role = "SEG" if ask == "segment" else LETTERS.get(ask, ask.removeprefix("expand_"))
    return role, call.subject, header.part


def _abandoned(questions: Sequence[list[Call]], keys: Sequence[tuple[str, str, str]]) -> set[int]:
    """An expansion and the answer following it belong to one run of a question."""
    latest: dict[tuple[str, str, str], list[int]] = {}
    abandoned: set[int] = set()
    for i, key in enumerate(keys):
        stages = latest.setdefault(key, [])
        if stages:
            previous = questions[stages[-1]][0]
            current = questions[i][0]
            follows_expansion = previous.ask.startswith("expand_") and not current.ask.startswith(
                "expand_"
            )
            if not follows_expansion:
                abandoned.update(stages)
                stages.clear()
        stages.append(i)
    return abandoned


def judge(calls: Sequence[Call], conversation: Conversation) -> list[Attempt]:
    """Number the attempts of each question and give every call its verdict."""
    ordered = sorted(calls, key=lambda c: (c.at, c.exchange.ended))
    questions: list[list[Call]] = []
    open_question: dict[tuple[str, str], list[Call]] = {}
    turns: dict[str, list[Call]] = {}
    for call in ordered:
        if call.turn is not None:
            if call.turn.question not in turns:
                turns[call.turn.question] = []
                questions.append(turns[call.turn.question])
            turns[call.turn.question].append(call)
            continue
        job = (call.ask, call.subject)
        question = open_question.get(job)
        if question and (
            _extends(call.exchange.prompt, question[0].exchange.prompt)
            or (
                call.exchange.prompt == question[-1].exchange.prompt
                and (question[-1].error or "").startswith("The thinking reached")
            )
        ):
            question.append(call)
        else:
            question = [call]
            questions.append(question)
            open_question[job] = question
    headers = [_header(q[0]) for q in questions]
    keys = [_question_key(q[0], h) for q, h in zip(questions, headers, strict=True)]
    abandoned = _abandoned(questions, keys)
    verdicts = [
        _verdicts(question, n in abandoned, conversation, headers[n].first_id)
        for n, question in enumerate(questions)
    ]
    # The pipeline can keep an earlier capped answer even if the final attempt was invalid.
    reviews = [review for a in conversation.assignments for review in a.capped_reviews]
    reviews.extend(
        r for group in conversation.segments.values() for part in group for r in part.capped_reviews
    )
    reviews.extend(
        d.review_reason
        for digests in (
            conversation.digests.calls,
            conversation.digests.results,
            conversation.digests.pushed,
            conversation.digests.thinking,
        )
        for d in digests.values()
        if d.review_reason
    )
    kept = {
        path
        for review in reviews
        for path in re.findall(r"capped answer is kept, see (.*?\.jsonl)(?=; |$)", review)
    }
    for question, outcomes in zip(questions, verdicts, strict=True):
        if question[0].turn is not None:
            continue
        retained = {i for i, call in enumerate(question) if str(call.exchange.path) in kept}
        if retained:
            for i, call in enumerate(question):
                if i in retained and call.exchange.reply is not None:
                    outcomes[i] = ("accepted", "流水线采用了这次达到思考上限的回答，已登记供复核。")
                elif outcomes[i][0] == "accepted":
                    outcomes[i] = ("rejected", "流水线采用了先前达到思考上限的回答。")
    answered = {
        key
        for key, outcomes in zip(keys, verdicts, strict=True)
        if any(v == "accepted" for v, _ in outcomes)
    }
    defaults = {c.ask: c.exchange for c in calls}
    windows = _WindowIndex.from_items(conversation.items)
    # Segmentation precedes assignment at the same offset. A live call can be
    # one step beyond the last record, including when its segment is still pending.
    positions = {f"unit:{n}": n for n in range(len(conversation.assigned))}
    for n, (step, record) in enumerate(conversation.assigned):
        if isinstance(step.unit, TextSegment):
            positions[f"message:{record.unit.uuid}:{step.unit.segment.start}"] = n
    judged: list[Attempt] = []
    for number, (key, question, question_verdicts) in enumerate(
        zip(keys, questions, verdicts, strict=True), 1
    ):
        base = question[0].exchange.prompt
        for k, (call, (verdict, reason)) in enumerate(
            zip(question, question_verdicts, strict=True)
        ):
            exchange = call.exchange
            defaults_for_call = defaults[call.ask]
            overrides: dict[str, Any] = {}
            if defaults_for_call.system != exchange.system:
                overrides["system"] = exchange.system
            if defaults_for_call.schema != exchange.schema:
                overrides["schema"] = exchange.schema
            turn = call.turn
            header = _header(call) if turn and k else headers[number - 1]
            feedback = (
                turn.feedback_length if turn else (len(exchange.prompt) - len(base) if k else 0)
            )
            review_round = turn.number - 1 if turn and call.ask.startswith("review_") else None
            problems = []
            if review_round and exchange.reply:
                try:
                    review = settle.Review.model_validate_json(exchange.reply)
                    problems = [problem.line() for problem in review.problems]
                except ValueError:
                    pass
            window_seen, window_limit = _window_seen(call, conversation, windows)
            tokens, budget = _tokens(exchange), _thinking_budget(exchange.request)
            judged.append(
                Attempt(
                    stage=call.stage,
                    ask=call.ask,
                    subject=call.subject,
                    committed_before=0
                    if call.stage == "L1"
                    else positions.get(call.subject, len(conversation.assigned)),
                    aggregate=header.aggregate,
                    graph_size=header.graph_size,
                    expansion_round=_expansion_round(exchange.prompt, feedback)
                    if call.ask.startswith("expand_")
                    else None,
                    problem_count=len(problems),
                    question=number,
                    review_round=review_round,
                    problems=problems,
                    attempt=turn.attempt if turn else k + 1,
                    verdict=verdict,
                    reason=reason,
                    started=call.started,
                    ended=exchange.ended,
                    transcript=str(exchange.path),
                    request=exchange.request,
                    prompt=exchange.prompt,
                    header_range=header.span,
                    request_overrides=overrides,
                    feedback_length=_utf16_length(exchange.prompt[-feedback:]) if feedback else 0,
                    window_seen=window_seen,
                    window_limit=window_limit,
                    reply=exchange.reply,
                    reasoning=exchange.reasoning,
                    usage=exchange.usage,
                    finish=exchange.finish,
                    origin=call.origin,
                    tokens=tokens,
                    thinking_budget=budget,
                    thinking_capped=tokens is not None
                    and budget is not None
                    and tokens.thinking >= budget - HIVE_CAPPED_MARGIN,
                    answer_conforms=_answer_conforms(exchange),
                    superseded=(turn is not None and number - 1 in abandoned)
                    or (verdict in ("failed", "rejected", "revised") and key in answered),
                )
            )
    # A main-loop call made later for an earlier unit (a rerun) stays with that unit's calls, so
    # the page steps through the units in order; within a run each unit's calls are contiguous.
    opened: dict[str, datetime] = {}
    for a in sorted(judged, key=lambda a: a.started or a.ended):
        if a.stage == "LOOP":
            opened.setdefault(a.subject, a.started or a.ended)
    return sorted(
        judged,
        key=lambda a: (opened.get(a.subject, a.started or a.ended), a.started or a.ended, a.ended),
    )


def _tokens(exchange: Exchange) -> TokenUse | None:
    """Codex and Claude report reasoning counts; Hive reports only completion_tokens.

    Claude input includes cache reads and writes. Its answer count includes all
    non-thinking output, not just the final StructuredOutput payload.

    For Hive the answer is counted under the Qwen tokenizer and the rest of the
    completion is thinking, so only the short answer carries the local tokenizer's
    error (within ~7% of the server's).
    """
    usage = exchange.usage
    if exchange.request.get("backend") == "claude":
        details = usage.get("output_tokens_details", {})
        if "thinking_tokens" not in details:
            return None
        thinking = int(details["thinking_tokens"])
        return TokenUse(
            prompt=sum(
                int(usage.get(key, 0))
                for key in (
                    "input_tokens",
                    "cache_creation_input_tokens",
                    "cache_read_input_tokens",
                )
            ),
            thinking=thinking,
            answer=int(usage["output_tokens"]) - thinking,
        )
    if "reasoning_output_tokens" in usage:
        output, thinking = int(usage["output_tokens"]), int(usage["reasoning_output_tokens"])
        return TokenUse(
            prompt=int(usage["input_tokens"]), thinking=thinking, answer=output - thinking
        )
    if "completion_tokens" in usage:
        answer = qwen_tokens(exchange.reply or "")
        return TokenUse(
            prompt=int(usage["prompt_tokens"]),
            thinking=int(usage["completion_tokens"]) - answer,
            answer=answer,
        )
    return None


def _thinking_budget(request: dict[str, Any]) -> int | None:
    """The budget the request body carried, so a run keeps the budget it was sent with.

    `reasoning_budget_tokens` is the field hive-frame's config names for every Qwen client.
    """
    body = request.get("body")
    return body.get("reasoning_budget_tokens") if isinstance(body, dict) else None


HEADER = re.compile(r"<header>\n(.*?)\n</header>", re.S)


def _header_match(prompt: str) -> re.Match[str] | None:
    # Original runs start with their header. New prompts place it after all source blocks.
    if prompt.startswith("<header>\n"):
        return HEADER.match(prompt)
    start = prompt.rfind("\n\n<header>\n")
    return HEADER.match(prompt, start + 2) if start >= 0 else None


def _utf16_length(text: str) -> int:
    return len(text.encode("utf-16-le")) // 2


def _graph_size(value: object) -> int:
    if isinstance(value, list):
        return sum(map(_graph_size, value))
    if not isinstance(value, dict):
        return 0
    if isinstance(value.get("nodes"), dict) and isinstance(value.get("edges"), list):
        return len(value["nodes"]) + len(value["edges"])
    return sum(map(_graph_size, value.values()))


@attrs.frozen(slots=True, auto_attribs=True, kw_only=True)
class _Header:
    """Keep only the fields needed across the two passes, since graphs grow with the run."""

    span: tuple[int, int] | None = None
    graph_size: int | None = None
    aggregate: str | None = None
    part: str = ""
    first_id: str | None = None


def _header(call: Call) -> _Header:
    role = call.ask.removeprefix("review_")
    if role not in LETTERS and role != "segment" and not role.startswith("expand_"):
        return _Header()
    prompt = call.exchange.prompt
    if call.turn and call.turn.tail_length:
        prompt = prompt[: -call.turn.tail_length]
    match = _header_match(prompt)
    if not match:
        return _Header()
    body = match[1]
    header = json.loads(body)
    start = _utf16_length(prompt[: match.start(1)])
    size = None
    if {"graph", "graphs", "standing"}.intersection(header):
        size = sum(
            _graph_size(header.get(k)) for k in ("graph", "graphs", "other_graphs", "standing")
        )
        size += len(header.get("system_messages") or {})
    letter = LETTERS.get(call.ask, call.ask.removeprefix("expand_"))
    standing = header.get("standing", {}).get("nodes", {})
    candidates = header.get("candidates", [])
    part = ""
    if letter == "S":
        part = ",".join(standing)
    elif letter == "D":
        part = header.get("aggregate", "")
    elif letter == "L" or (letter == "B" and "current_topic" not in header):
        part = ",".join(candidates)
    return _Header(
        span=(start, start + _utf16_length(body)),
        graph_size=size,
        aggregate=header.get("aggregate") if LETTERS.get(role) == "D" else None,
        part=part,
        first_id=next(iter(standing or candidates), None),
    )


@attrs.frozen(slots=True, auto_attribs=True, kw_only=True)
class _WindowIndex:
    speeches: list[int]
    messages: dict[str, int]

    @classmethod
    def from_items(cls, items: Sequence[Item]) -> _WindowIndex:
        """A message can cover several items, but its window starts at the first one."""
        speeches = []
        messages: dict[str, int] = {}
        for i, item in enumerate(items):
            if isinstance(item, Speech):
                speeches.append(i)
            if isinstance(item, Segmentable):
                messages.setdefault(item.source.uuid, i)
        return cls(speeches=speeches, messages=messages)


def _window_seen(
    call: Call, conversation: Conversation, windows: _WindowIndex
) -> tuple[list[str] | None, int]:
    """Which earlier rounds the call's window holds, and how many it could have held.

    The window drops whole rounds when it does not fit, so the earlier speeches still
    quoted in it, counted back from the current round, are the rounds it kept.
    """
    prompt = call.exchange.prompt
    tag = "<此前的对话>\n"
    start = prompt.find(tag)
    kind, _, rest = call.subject.partition(":")
    if start < 0 or kind not in ("unit", "message"):
        return None, 0
    items = conversation.items
    if kind == "unit":
        if int(rest) >= len(conversation.steps):
            return None, 0
        index = conversation.steps[int(rest)].index
    else:
        uuid = rest.rsplit(":", 1)[0]
        index = windows.messages[uuid]
    if isinstance(items[index], SystemRules):
        return None, 0
    opening = max(0, bisect_right(windows.speeches, index) - 1)
    earlier = windows.speeches[max(0, opening - conversation.window_rounds) : opening]
    start += len(tag)
    end = prompt.find("\n</此前的对话>", start)
    block = prompt[start : end if end >= 0 else None]
    seen: list[str] = []
    for i in reversed(earlier):
        if round_entry(items[i], conversation.digests) not in block:
            break
        seen.insert(0, items[i].source.uuid)
    return seen, len(earlier)


# The round an expansion prompt names in its last lines.
_EXPANSION_ROUND = re.compile(r"^这是第 (\d+) 轮。上一轮展开的编号：", re.M)


def _expansion_round(prompt: str, feedback: int = 0) -> int | None:
    rounds = _EXPANSION_ROUND.findall(prompt, 0, len(prompt) - feedback)
    return int(rounds[-1]) if rounds else None


def _answer_conforms(exchange: Exchange) -> bool | None:
    if exchange.reply is None:
        return None
    try:
        answer = json.loads(exchange.reply)
    except json.JSONDecodeError:
        return False
    if exchange.schema is None:
        return True
    return jsonschema.Draft202012Validator(exchange.schema).is_valid(answer)


def _capped(call: Call) -> bool:
    """Whether the call's error is only that its thinking reached the cap.

    The call log records a capped reply as an error, but its answer is judged like any other.
    """
    tokens, budget = _tokens(call.exchange), _thinking_budget(call.exchange.request)
    return (
        tokens is not None and budget is not None and tokens.thinking >= budget - HIVE_CAPPED_MARGIN
    )


def _gave_up(call: Call, conversation: Conversation, base: str, first_id: str | None) -> str | None:
    """The record's review reason when it says this call's ask never got a valid answer."""
    if call.ask.startswith("expand_"):
        return _expansion_gave_up(call, conversation, base)
    if call.ask in ("segment", "rule_segment"):
        uuid, offset = call.subject.removeprefix("message:").rsplit(":", 1)
        return next(
            (
                s.review_reason
                for s in conversation.segments.get(uuid, [])
                if str(s.start) == offset
            ),
            None,
        )
    if call.ask not in LETTERS:
        return None
    position = int(call.subject.split(":")[1])
    if position >= len(conversation.assignments):
        return None
    reason = conversation.assignments[position].review_reason or ""
    prefix = f"call {LETTERS[call.ask]} gave no valid answer"
    if call.ask in ("standing", "registry", "rule_registry") and first_id:
        prefix += f" in {extract.CALL_ATTEMPTS} attempts ({first_id})"
    return reason if any(line.startswith(prefix) for line in reason.splitlines()) else None


# The modules whose string literals build prompts; units.py is left out because the
# tool call texts it renders are the conversation's content.
PROMPT_MODULES = (compress, segment, extract, window, settle, expand)
# A literal counts as prompt text only if it carries a tag, a label or a full-width
# punctuation mark; shorter or plainer literals ("\n", "topics") would also match
# inside the conversation's own text.
_PROMPT_MARKS = frozenset("<>【】：（）")


def literal_texts() -> list[str]:
    """Prompt-building string literals of the source, longest first, docstrings left out."""
    found: set[str] = set()
    for module in PROMPT_MODULES:
        tree = ast.parse(inspect.getsource(module))
        docstrings = {
            id(node.body[0].value)
            for node in ast.walk(tree)
            if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef)
            and node.body
            and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
        }
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and id(node) not in docstrings
                and len(node.value.strip()) >= 2
                and _PROMPT_MARKS & set(node.value)
            ):
                found.add(node.value)
    return sorted(found, key=len, reverse=True)


class Rule(BaseModel):
    """A check the code applies to an ask's reply, or feedback it sends with a retry.

    `text` is the message as written in the source, its expressions shown as {source};
    `where` is the definition it is in.
    """

    model_config = ConfigDict(frozen=True)

    kind: Literal["check", "feedback"]
    text: str
    where: str


# The definitions that judge each ask's reply. Their messages in Chinese are the ones
# the model is sent back; the reply models they use are searched too (see ask_rules).
RULE_SOURCES: dict[str, tuple[str, ...]] = {
    "call": ("compress._compress_call",),
    "result": ("compress._summaries",),
    "round": ("compress.summarize_trajectory",),
    "segment": ("segment.next_segment", "segment.locate_end"),
    "rule_segment": ("segment.next_segment", "segment.locate_end"),
    "topic": ("extract._assign.parse",),
    "signal": ("extract._with_intents.parse_a",),
    "registry": ("extract._parse_matches",),
    "rule_registry": ("extract._parse_matches",),
    "aggregate": ("extract._file_under_aggregates.parse",),
    "tool_intent": ("extract._match_tool_intents.parse",),
    "relation": ("extract._relate.parse",),
    "step_relation": ("extract._relate.parse",),
    "standing": ("extract._parse_links",),
    "outcome": ("extract._parse_outcomes",),
    "outcome_summary": ("extract._parse_outcomes",),
    "outcome_update": ("extract._parse_outcomes",),
    **{f"expand_{call}": ("expand.expand",) for call in extract.EXPANSION_PROMPTS},
}


def ask_rules(ask: str) -> list[Rule]:
    """The checks and retry feedback of `ask`, read from the source of RULE_SOURCES[ask].

    Each source also brings the checks of the reply models it names and of the models
    nested in their fields.
    """
    rules: list[Rule] = []
    models: list[type[BaseModel]] = []
    sources = RULE_SOURCES[ask.removeprefix("review_")]
    if ask.startswith("review_"):
        sources = (*sources, "settle.settle")
    for where in (*sources, "settle.run_rounds"):
        module_name, *path = where.split(".")
        module = importlib.import_module(f"intent_aligner.{module_name}")
        source = inspect.getsource(module)
        node = _definition(ast.parse(source), path, where)
        rules += _messages(source, node, where)
        for name in {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}:
            value = getattr(module, name, None)
            if isinstance(value, type) and issubclass(value, BaseModel):
                _collect_models(value, models)
    for model in models:
        source = inspect.getsource(model)
        where = f"{model.__module__.rsplit('.', 1)[-1]}.{model.__name__}"
        rules += _messages(source, ast.parse(source), where)
    unique: dict[str, Rule] = {}
    for rule in rules:
        unique.setdefault(rule.text, rule)
    return list(unique.values())


def _definition(tree: ast.AST, path: Sequence[str], where: str) -> ast.AST:
    node = tree
    for name in path:
        found = [
            child
            for child in ast.walk(node)
            if isinstance(child, ast.FunctionDef | ast.ClassDef) and child.name == name
        ]
        if not found:
            raise ValueError(f"{where} is not in the source; update replay.RULE_SOURCES.")
        node = found[0]
    return node


def _collect_models(model: type[BaseModel], into: list[type[BaseModel]]) -> None:
    if model in into or not model.__module__.startswith("intent_aligner."):
        return
    into.append(model)
    for field in model.model_fields.values():
        for arg in _type_args(field.annotation):
            if isinstance(arg, type) and issubclass(arg, BaseModel):
                _collect_models(arg, into)


def _type_args(annotation: object) -> list[object]:
    args = list(get_args(annotation))
    return [annotation, *[a for arg in args for a in _type_args(arg)]]


def _messages(source: str, node: ast.AST, where: str) -> list[Rule]:
    """Chinese raise messages (checks) and assignments to `feedback` (retry feedback)."""
    rules: list[Rule] = []
    for child in ast.walk(node):
        if isinstance(child, ast.Raise) and isinstance(child.exc, ast.Call) and child.exc.args:
            text = _shown(source, child.exc.args[0])
            if text is not None:
                rules.append(Rule(kind="check", text=text, where=where))
        elif (
            isinstance(child, ast.Call)
            and isinstance(child.func, ast.Attribute)
            and child.func.attr == "append"
            and isinstance(child.func.value, ast.Name)
            and child.func.value.id == "errors"
            and child.args
        ):
            text = _shown(source, child.args[0])
            if text is not None:
                rules.append(Rule(kind="check", text=text, where=where))
        elif isinstance(child, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "feedback" for t in child.targets
        ):
            value = child.value
            if isinstance(value, ast.Name) and value.id == "TRUNCATED_FEEDBACK":
                rules.append(Rule(kind="feedback", text=TRUNCATED_FEEDBACK, where=where))
                continue
            if isinstance(value, ast.JoinedStr) and _is_truncation(value):
                rules.append(Rule(kind="feedback", text=TRUNCATED_FEEDBACK, where=where))
                continue
            text = _shown(source, value)
            if text is not None:
                rules.append(Rule(kind="feedback", text=text.strip(), where=where))
    return rules


def _is_truncation(value: ast.JoinedStr) -> bool:
    return any(
        isinstance(part, ast.FormattedValue)
        and isinstance(part.value, ast.Name)
        and part.value.id == "TRUNCATED_FEEDBACK"
        for part in value.values
    )


def _shown(source: str, expression: ast.expr) -> str | None:
    """A string or f-string with its expressions as {source}; None unless it has Chinese."""
    if isinstance(expression, ast.Constant) and isinstance(expression.value, str):
        text = expression.value
    elif isinstance(expression, ast.JoinedStr):
        text = "".join(
            str(part.value)
            if isinstance(part, ast.Constant)
            # The parts of an f-string are only its literal pieces and FormattedValues.
            else "{"
            + (ast.get_source_segment(source, cast(ast.FormattedValue, part).value) or "")
            + "}"
            for part in expression.values
        )
    else:
        return None
    return text if re.search(r"[\u4e00-\u9fff]", text) else None


def window_rules(window_rounds: int) -> list[str]:
    """The constants and docstrings that decide what a prompt's windows hold."""
    constants = [
        f"window.PROMPT_BUDGET = {window.PROMPT_BUDGET:,} token（提示词的上限，header 里的图谱全部计入；"
        f"单槽 {window.SLOT_TOKENS:,} 扣掉思考预算 {llm.HIVE_THINKING_BUDGET:,} 和留给回答的 "
        f"{window.ANSWER_ROOM:,}）",
        "系统规则不计轮次，也不占用对话窗口。推送观测和 AI 的思考使用第一级概括。思考随工具操作一起压缩。",
        f"--window-rounds = {window_rounds}（这次运行的值。放不下时先压缩最旧的工具记录，"
        "固定内容已超预算或压缩后仍放不下时逐轮减少，1 轮也放不下时这个单元标记 needs_review）",
        f"window.COMPRESSION_BATCH = {window.COMPRESSION_BATCH:,}（一次压缩至少累积这么多 token 的工具记录）",
        f"compress.MESSAGE_ROOM = {compress.MESSAGE_ROOM:,}（压缩提示词里的发言超过这么多 token 时只给开头）",
        f"compress.REVIEW_ROOM = {compress.REVIEW_ROOM:,}（分段概括时为检查和重试留出的 token，"
        "此前各段的概括最多占余下空间的四分之一）",
        f"window.FOLLOWING_ITEMS = {window.FOLLOWING_ITEMS}，window.FOLLOWING_BUDGET = "
        f"{window.FOLLOWING_BUDGET:,}（调用 G 的 <此后的对话>，AI 的思考只计 token，不占条数）",
        f"每轮按实际回答和反馈计算窗口，最多 {settle.MAX_ROUNDS} 个有效轮次。",
    ]
    documented = (
        extract._prompt,
        extract._fitted_prompt,
        extract._within_budget,
        extract._compress_oldest,
        window.render_items,
        window.render_following,
    )
    return constants + [
        f"{f.__module__.rsplit('.', 1)[-1]}.{f.__name__}：{inspect.getdoc(f)}" for f in documented
    ]


class Job(BaseModel):
    """A node of the page's DAG: one job of the run and the record it wrote.

    `column` is the round it belongs to (0 before the first speech); `after`
    lists the jobs whose output it reads. `speaker` identifies the source of a SEG job. `route` is set on an extract unit marked needs_review: the letters
    of the calls its path goes through, so the page can show the ones that were never sent;
    a letter ending in ? runs only if a model answer the unit did not get asks for it.
    `text` is what the job works on when its
    prompt does not show it alone: an extract unit's block or a message's body.
    """

    model_config = ConfigDict(frozen=True)

    id: str
    item: int
    stage: str
    label: str
    column: int
    after: list[str]
    actor: Actor | Literal["environment"] | None = None
    speaker: str = ""
    envelope: str | None = None
    route: list[str] = []
    is_system_message: bool = False
    text: str = ""
    record: Any


def _envelope(item: Item) -> str | None:
    return item.relay.envelope if isinstance(item, UserMessage) and item.relay else None


def run_jobs(conversation: Conversation, stores: Stores) -> list[Job]:
    """Every job the run had to do, whether or not it called the model.

    `stores` starts empty and has each unit folded in, because whether a unit needs a
    call depends on the graph as it stood when the unit ran.

    A speech's segments run one after another. Extract units run in a single chain. The
    barrier between the commands (all L1, then the main loop) is drawn by the page from
    the stages themselves.
    """
    items, digests = conversation.items, conversation.digests
    made: list[Job] = []
    column = 0
    columns: list[int] = []
    for index, item in enumerate(items):
        if isinstance(item, Speech):
            column += 1
        elif isinstance(item, AIThinking):
            made.append(
                Job(
                    id=f"thinking:{item.source.uuid}",
                    item=index,
                    stage="L1",
                    label=window.item_label(item),
                    column=column,
                    after=[],
                    text=item.text,
                    record={"result": _dump(digests.thinking.get(item.source.uuid))},
                )
            )
        elif isinstance(item, Observation) and item.is_system_message:
            made.append(
                Job(
                    id=f"push:{item.source.uuid}",
                    item=index,
                    stage="L1",
                    label="系统观测" if item.origin == "system" else "任务通知",
                    column=column,
                    after=[],
                    record={"result": _dump(digests.pushed.get(item.source.uuid))},
                )
            )
        elif isinstance(item, ToolCall):
            record = {
                "call": _dump(digests.calls.get(item.tool_use_id)),
                "result": _dump(digests.results.get(item.tool_use_id)),
            }
            made.append(
                Job(
                    id=f"tool:{item.tool_use_id}",
                    item=index,
                    stage="L1",
                    label=item.name,
                    column=column,
                    after=[],
                    record=record,
                )
            )
        columns.append(column)
    for index, item in enumerate(items):
        if not isinstance(item, Segmentable):
            continue
        uuid = item.source.uuid
        previous: list[str] = []
        for part in conversation.segments.get(uuid, []):
            job_id = f"message:{uuid}:{part.start}"
            made.append(
                Job(
                    id=job_id,
                    item=index,
                    stage="SEG",
                    label=f"{part.start}–{part.end}",
                    column=columns[index],
                    after=previous,
                    actor=item.speaker,
                    speaker=speaker_label(item),
                    envelope=_envelope(item),
                    text=item.body,
                    record=part.model_dump(mode="json"),
                )
            )
            previous = [job_id]
    for position, step in enumerate(conversation.steps):
        index = step.index
        block = f"<当前单元>\n{render_unit(step.unit, digests)}\n</当前单元>"
        assignment = (
            conversation.assigned[position][1] if position < len(conversation.assigned) else None
        )
        route = (
            _route(step.unit, assignment, stores)
            if assignment is not None and assignment.review_reason is not None
            else []
        )
        if assignment is not None:
            fold_saved(stores, position, step, assignment)
        made.append(
            Job(
                id=f"unit:{position}",
                item=index,
                stage="LOOP",
                label=window.displayed_source(index, step.unit, digests)[0]
                if isinstance(step.unit, UserSignal)
                else block.split("\n", 2)[-1][:40],
                envelope=_envelope(items[index]),
                column=columns[index],
                after=[f"unit:{position - 1}"] if position else [],
                route=route,
                is_system_message=isinstance(step.unit, Observation)
                and step.unit.is_system_message,
                text=block,
                actor=extract.unit_actor(step.unit),
                record={
                    "assignment": _dump(assignment),
                    "compressions": [
                        c.model_dump(mode="json")
                        for c in conversation.compressions
                        if c.through == index
                    ],
                },
            )
        )
    return made


def _route(unit: Unit, record: Assignment, stores: Stores) -> list[str]:
    """The call letters on `unit`'s path, given the graph before it ran.

    Mirrors the branches of the extract loop. Without a topic the graph that decides
    calls B and L is unknown, so they end in ?; so do B, C and S after call A, whose answer
    decides whether the unit has intents at all.
    """
    store = stores.stores.get(record.topic) if record.topic is not None else None
    if isinstance(unit, UserSignal) and unit.signal == "approval":
        return []
    if isinstance(unit, Observation):
        return ["D"]
    links = ["C", "S"] if stores.standing.graph.nodes else ["C"]
    if isinstance(unit, ToolCall):
        may_match = record.topic is None or (store is not None and store.meta.tool_intents)
        return ["T", "G", *(["L?"] if may_match else []), *links]
    if isinstance(unit, TextSegment):
        if isinstance(unit.item, SystemRules):
            return ["B"] if unit.segment.intents and stores.standing.graph.nodes else []
        if not unit.segment.intents:
            return ["T"]
    actor = unit.item.speaker if isinstance(unit, TextSegment) else "user"
    known = record.topic is not None
    done = set() if store is None else completed(store.meta.graph)
    has_candidates = store is not None and any(
        isinstance(node, IntentNode) and node.actor == actor and node_id not in done
        for node_id, node in store.meta.graph.nodes.items()
    )
    if isinstance(unit, TextSegment):
        registry = ["B"] if has_candidates else [] if known else ["B?"]
        return ["T", *registry, *links]
    registry = ["B?"] if has_candidates or not known else []
    return ["T", "A", *registry, *(f"{link}?" for link in links)]


class LogLine(BaseModel):
    """The committed unit that produced a run.log entry."""

    model_config = ConfigDict(frozen=True)
    position: int
    text: str


def _log_lines(path: Path, conversation: Conversation) -> list[LogLine]:
    # The writer can be between flushing an assignment and flushing its log.
    if not path.exists():
        return []
    written = path.read_text(encoding="utf-8").split("\n")
    lines: list[LogLine] = []
    for position, (_, record) in enumerate(conversation.assigned):
        for entry in extract.log_lines(record):
            for text in entry.split("\n"):
                if len(lines) >= len(written) - 1 or written[len(lines)] != text:
                    return lines
                lines.append(LogLine(position=position, text=text))
    return lines


def _dump(model: BaseModel | None) -> Any:
    return None if model is None else model.model_dump(mode="json")


class GraphView(BaseModel):
    """Edges carry their excerpts so the page needs no access to the corpus."""

    model_config = ConfigDict(frozen=True)
    nodes: dict[str, Any]
    edges: list[dict[str, Any]]


def graph_view(stores: Stores, graph: Graph, topic: str | None) -> GraphView:
    data = graph.model_dump(mode="json", by_alias=True, exclude_none=True)
    if topic == "standing":
        for key, source in stores.standing.sources().items():
            if key in data["nodes"]:
                data["nodes"][key].update(name=source.name, heading=source.heading)
    members = (
        {
            key: text
            for listed in stores.stores[topic].meta.tool_intents.values()
            for key, text in listed.items()
        }
        if topic in stores.stores
        else {}
    )
    for edge, original in zip(data["edges"], graph.edges, strict=True):
        edge["quote"] = stores.resolve(original.evidence)
        if original.via:
            edge["via_text"] = [members[i] for i in original.via]
    return GraphView.model_validate(data)


class GraphChange(GraphView):
    """A change belongs to the box of the unit that made it, including cross-box edges."""

    topic: str | None
    removed: list[str]
    removed_edges: list[dict[str, Any]]


def graph_changes(run: Run, conversation: Conversation) -> list[GraphChange]:
    """Show each system message once, even when it changes several topics."""
    stores = conversation.empty_stores(run)
    before: dict[str | None, Graph] = {"standing": stores.standing.graph}
    changes: list[GraphChange] = []
    for position, (step, record) in enumerate(conversation.assigned):
        fold_saved(stores, position, step, record)
        topic = record.topic
        if record.unit.is_system_message:
            (message,) = record.observations
            graph = Graph(
                nodes={message.id: stores.system_messages[message.id]}, edges=record.edges
            )
            view = graph_view(stores, graph, "system")
            changes.append(
                GraphChange(
                    topic="system", nodes=view.nodes, edges=view.edges, removed=[], removed_edges=[]
                )
            )
            # The next topic delta must exclude the edges just shown with the message.
            for edge in record.edges:
                target = stores.topic_of(edge.to)
                before[target] = stores.stores[target].meta.graph
            continue
        if record.unit.kind == "system_segment":
            topic = "standing"
            graph = stores.standing.graph
        else:
            store = stores.stores.get(topic)
            graph = store.meta.graph if store else Graph()
        old = before.get(topic, Graph())
        # Resolve only the changed excerpts. Old tool results can be long.
        previous = {(e.from_, e.to, e.relation): e for e in old.edges}
        current = {(e.from_, e.to, e.relation): e for e in graph.edges}
        delta = Graph(
            nodes={k: v for k, v in graph.nodes.items() if old.nodes.get(k) != v},
            edges=[e for k, e in current.items() if previous.get(k) != e],
        )
        view = graph_view(stores, delta, topic)
        removed = Graph(edges=[e for k, e in previous.items() if current.get(k) != e])
        changes.append(
            GraphChange(
                topic=topic,
                nodes=view.nodes,
                edges=view.edges,
                removed=[k for k in old.nodes if k not in graph.nodes],
                removed_edges=graph_view(stores, removed, topic).edges if removed.edges else [],
            )
        )
        before[topic] = graph
    return changes


class TimelineEntry(BaseModel):
    """The conversation order is independent of the order in which L1 jobs finish."""

    model_config = ConfigDict(frozen=True)

    label: str
    preview: str
    thinking: list[int]
    evidence: list[Address]


def _timeline(conversation: Conversation) -> list[TimelineEntry]:
    items = conversation.items
    cited: dict[int, list[Address]] = defaultdict(list)
    for step, record in conversation.assigned:
        index = step.index
        for pointers in [i.evidence for i in record.intents] + [e.evidence for e in record.edges]:
            for address in pointers:
                if address.source != "c" and isinstance(items[address.item], AIThinking):
                    cited[index].append(address)
    entries = []
    for index, item in enumerate(items):
        leading = thinking_before(items, index)
        if leading and isinstance(item, ToolCall):
            # A digest can already be inspected before the call has an assignment.
            digest = conversation.digests.calls.get(item.tool_use_id)
            if digest:
                sources = window.call_sources(items, index, digest.thinking_start)
                for intent in digest.intents:
                    cited[index].extend(
                        a
                        for a in locate_quote(intent.evidence, sources, unique=False)
                        if a.item != index
                    )
        text = window.raw_text(item)
        entries.append(
            TimelineEntry(
                label=window.item_label(item),
                preview=""
                if isinstance(item, AIThinking)
                else text[:80] + ("…" if len(text) > 80 else ""),
                thinking=leading,
                evidence=list(dict.fromkeys(cited[index])),
            )
        )
    return entries


class Page(BaseModel):
    """What the page's script reads; systems, schemas and rules are stored once per ask.

    `graphs` has one change per extract unit with a record; `files` names
    the file each stage writes its records to. `empty_relays` maps rounds without
    a segment to their sender label and envelope. `finished` means every unit
    up to this run's boundary has a record. After a cut, `next_part` names
    the directory where the remaining units run again.
    """

    model_config = ConfigDict(frozen=True)

    directory: str
    merged: str
    backend: str
    model: str
    systems: dict[str, str]
    schemas: dict[str, Any]
    rules: dict[str, list[Rule]]
    window: list[str]
    window_rounds: int
    calls: list[Attempt]
    literals: list[str] = Field(default_factory=literal_texts)
    jobs: list[Job]
    log: list[LogLine]
    timeline: list[TimelineEntry]
    verbatim_chars: int = compress.VERBATIM_CHARS
    empty_relays: dict[int, tuple[str, str]]
    standing: GraphView
    graphs: list[GraphChange]
    finished: bool
    next_part: str | None
    topics: dict[str, str]
    files: dict[str, str]
    attempts: dict[str, int]

    @computed_field  # type: ignore[prop-decorator]
    @property
    def prompt_room(self) -> int:
        """Tokens an extract prompt may take, by the current source constants.

        A WindowError says how much the window had left, so the page subtracts that from
        this to show what the system prompt, header and current unit took together.
        """
        return window.PROMPT_BUDGET


# Read at import: a live server keeps its loaded code while the files on disk change, and
# source read later no longer lines up with the loaded functions.
ASK_RULES = {ask: ask_rules(ask) for ask in RULE_SOURCES}
ASK_RULES.update(
    {
        f"review_{ask}": ask_rules(f"review_{ask}")
        for ask in RULE_SOURCES
        if not ask.startswith("expand_")
    }
)


def build_page(run: Run) -> Page:
    """Load the run, place its calls and judge them."""
    calls = logged_calls(run)
    conversation = Conversation.load(run)
    stop = block_stop(run.extract, conversation.items)
    try:
        require_complete(
            conversation.items,
            conversation.start,
            stop,
            conversation.segments,
            conversation.digests,
            conversation.assignments,
        )
    except SavedRunMismatch:
        raise
    except ValueError:
        finished = False
    else:
        finished = True
    asks = {c.ask for c in calls}
    stores = conversation.empty_stores(run)
    standing = graph_view(stores, stores.standing.graph, "standing")
    jobs = run_jobs(conversation, stores)
    known_jobs = {j.id for j in jobs}
    positions: dict[str, tuple[Segmentable, int, int]] = {}
    column = 0
    for index, item in enumerate(conversation.items):
        if isinstance(item, Speech):
            column += 1
        if isinstance(item, Segmentable):
            positions[item.source.uuid] = (item, column, index)
    for c in calls:
        if c.stage == "SEG" and c.subject not in known_jobs:
            uuid, offset = c.subject.removeprefix("message:").rsplit(":", 1)
            if uuid not in positions:
                continue
            message, column, index = positions[uuid]
            jobs.append(
                Job(
                    id=c.subject,
                    item=index,
                    stage="SEG",
                    column=column,
                    label=offset + "–…",
                    after=[],
                    actor=message.speaker,
                    speaker=speaker_label(message),
                    envelope=_envelope(message),
                    text=message.body,
                    record={"start": int(offset) if offset.isdecimal() else None, "end": None},
                )
            )
            known_jobs.add(c.subject)
    return Page(
        directory=str(run.directory),
        merged=str(run.merged),
        backend=run.backend,
        model=run.model,
        systems={c.ask: c.exchange.system for c in calls},
        schemas={c.ask: c.exchange.schema for c in calls},
        rules={ask: ASK_RULES[ask] for ask in asks},
        window=window_rules(run.window_rounds),
        window_rounds=conversation.window_rounds,
        calls=judge(calls, conversation),
        jobs=jobs,
        log=_log_lines(run.extract / "run.log", conversation),
        timeline=_timeline(conversation),
        empty_relays={
            number: (speaker_label(item), item.relay.envelope)
            for item, number, _ in positions.values()
            if isinstance(item, UserMessage) and item.relay and not item.body
        },
        standing=standing,
        graphs=graph_changes(run, conversation),
        finished=finished,
        next_part=str(next_part_dir(run.extract.parent))
        if (run.extract / CUT_FILE).exists()
        else None,
        topics={a.topic: a.new_title for a in conversation.assignments if a.topic and a.new_title},
        files={
            "L1": str(run.digests),
            "SEG": str(run.segments),
            "LOOP": str(run.extract / "assignments.jsonl"),
            "inline": str(run.extract / "tool_compressions.jsonl"),
        },
        attempts={
            "L1": compress.MAX_ATTEMPTS,
            "SEG": segment.MAX_ATTEMPTS,
            "expand": expand.NEED_ATTEMPTS,
            "topic": extract.T_ATTEMPTS,
            "LOOP": extract.CALL_ATTEMPTS,
        },
    )


def render(chunks: Sequence[Chunk], refresh_seconds: int | None) -> Iterator[str]:
    """Stream the self-contained page so publication needs no second copy of the payload."""
    template = TEMPLATE.read_text(encoding="utf-8")
    head, tail = template.split("/*PACKED_CHUNKS*/")
    before, after = head.split("/*REPLAY_LIBRARIES*/")
    total = sum(len(data) for _, data in chunks)
    yield before.replace("/*CHUNK_TOTALS*/null", json.dumps([len(chunks), total]))
    for path in REPLAY_LIBRARIES:
        yield path.read_text(encoding="utf-8")
        yield "\n"
    yield after
    for kind, data in chunks:
        yield f'<script>packed("{kind}","{data}")</script>\n'
    yield tail.replace("/*REFRESH_SECONDS*/null", json.dumps(refresh_seconds))


def write_atomic(path: Path, html: Iterable[str]) -> None:
    """Publish a full snapshot with one rename, including with concurrent publishers."""
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        pending = Path(directory) / path.name
        with pending.open("w", encoding="utf-8") as output:
            output.writelines((html,) if isinstance(html, str) else html)
        pending.replace(path)


def _publish(args: argparse.Namespace) -> None:
    """Replace the page in one step, so a reload never reads a half-written file."""
    page = build_page(parse_run(args.run.resolve()))
    write_atomic(args.out, render(pack(page), args.watch))
    stages: dict[str, int] = defaultdict(int)
    for call in page.calls:
        stages[call.stage] += 1
    print(
        f"{len(page.calls)} calls {dict(stages)} -> {args.out}",
        flush=True,
    )


def _watch(args: argparse.Namespace) -> None:
    """Rebuild forever; a rebuild that fails leaves the last good page for the next try.

    The run is still appending to its files, so the last line of one can be half written.
    """
    while True:
        try:
            _publish(args)
        except (OSError, ValueError) as error:
            print(f"Rebuild failed, keeping the last page: {error}", flush=True)
        time.sleep(args.watch)


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Replay a pipeline run as a local HTML page.")
    parser.add_argument("run", type=Path, help="run directory with its run.sh")
    parser.add_argument("--out", type=Path, help="HTML page to write; default RUN/replay.html")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--serve",
        nargs="?",
        type=int,
        const=0,
        metavar="PORT",
        help="serve this run live on loopback (default: choose a free port)",
    )
    group.add_argument(
        "--watch", type=int, metavar="SECONDS", help="rebuild and reload the page every SECONDS"
    )
    args = parser.parse_args()
    args.out = args.out or args.run / "replay.html"
    # kill sends SIGTERM, which ends Python without unwinding, so a page being written would leave its
    # temporary directory behind; SIGTERM therefore stops the process the way Ctrl-C does.
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    if args.serve is not None:
        from intent_aligner.live import serve

        serve(args.run, args.out, args.serve)
    elif args.watch is None:
        _publish(args)
    else:
        with suppress(KeyboardInterrupt):
            _watch(args)


if __name__ == "__main__":
    main()
