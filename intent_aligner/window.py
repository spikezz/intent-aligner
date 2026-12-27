"""The conversation window an LLM call sees around the unit it judges.

AI thinking, tool calls, results and pushes enter as their level-1 digests (intent_aligner.compress),
each in its place on the timeline. When a prompt would not fit, the main loop replaces
the oldest tool records by a passage (ToolCompression). Pushes keep their own digests.
Only user and AI speech open rounds. Standing rules stay out of both windows.
"""

from __future__ import annotations

from argparse import ArgumentTypeError
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Annotated, Literal

import attrs
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from intent_aligner.evidence import Address, SourceText
from intent_aligner.intent import Intent
from intent_aligner.jsonl import checkpoint_lines
from intent_aligner.llm import HIVE_THINKING_BUDGET
from intent_aligner.units import (
    THINKING_SEPARATOR,
    AIThinking,
    Item,
    Observation,
    Segmentable,
    Speech,
    SystemRules,
    ToolCall,
    UserSignal,
    speaker_label,
    thinking_before,
)

# The smaller slot of qwen38-27b-pool-medium: pc-qwen38-np5 gives each slot 36,864 tokens,
# art-qwen38-np2 37,888. The thinking budget is set apart and the prompt and the answer
# share what is left; an answer left without room ends with finish_reason "length"
# (llm.TruncatedReply).
SLOT_TOKENS = 36_864
# The longest of 2,251 main-loop answers in three whole runs was 733 tokens (a call C);
# a longer one is cut at length and retried with truncation feedback.
ANSWER_ROOM = 1_536
PROMPT_BUDGET = SLOT_TOKENS - HIVE_THINKING_BUDGET - ANSWER_ROOM
DEFAULT_WINDOW_ROUNDS = 2
TOOL_WINDOW_DESCRIPTION = "AI 的思考、工具调用和结果逐条显示摘要，放不下时较早的记录按批概括为【AI 此前的工具操作（已压缩）】"
# Call G alone sees what follows its unit; these bound that text.
FOLLOWING_ITEMS = 8
FOLLOWING_BUDGET = 3_000
# A short passage can replace many tokens of older tool operations;
# a much smaller batch would call the model again at nearly every later unit.
COMPRESSION_BATCH = 2_000

Count = Callable[[str], int]


class CallDigest(BaseModel):
    """A tool call compressed to what it is for and the concrete things it acts on.

    `intents` are the call's intents for the main loop as well, so each carries its
    evidence in the thinking or rendered call. `thinking_start` preserves the cut
    across session slices whose timeline indices differ from the original's.
    """

    model_config = ConfigDict(frozen=True)

    kind: Literal["call"] = "call"
    tool_use_id: str
    intents: list[Intent] = Field(min_length=1)
    targets: str
    thinking_start: int = Field(default=0, ge=0)
    review_reason: str | None = None

    @property
    def purpose(self) -> str:
        """The intents as one line, for windows and trajectories."""
        return "；".join(i.text for i in self.intents)


class ResultDigest(BaseModel):
    """A tool result compressed to one sentence per chunk it was cut into.

    `review_reason` is set as on CallDigest, when a chunk needs review.
    """

    model_config = ConfigDict(frozen=True)

    kind: Literal["result"] = "result"
    tool_use_id: str
    summaries: list[str]
    review_reason: str | None = None


class PushedDigest(BaseModel):
    """A system observation or notification, verbatim when short and summarized otherwise."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["pushed"] = "pushed"
    uuid: str
    summaries: list[str]
    review_reason: str | None = None


class ThinkingDigest(BaseModel):
    """AI thinking kept separate from pushes even when both share one record UUID."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["thinking"] = "thinking"
    uuid: str
    summaries: list[str]
    review_reason: str | None = None


Digest = Annotated[
    CallDigest | ResultDigest | PushedDigest | ThinkingDigest, Field(discriminator="kind")
]
DIGEST_ADAPTER: TypeAdapter[Digest] = TypeAdapter(Digest)


@attrs.frozen(slots=True, auto_attribs=True, kw_only=True)
class Digests:
    """Level-1 digests keyed by tool id for tool work and by UUID for pushes and thinking."""

    calls: dict[str, CallDigest] = attrs.field(factory=dict)
    results: dict[str, ResultDigest] = attrs.field(factory=dict)
    pushed: dict[str, PushedDigest] = attrs.field(factory=dict)
    thinking: dict[str, ThinkingDigest] = attrs.field(factory=dict)

    def result(self, item: Observation) -> ResultDigest | PushedDigest:
        """Look up the representation used by the window, evidence and call D."""
        if item.tool_use_id is None:
            return self.pushed[item.source.uuid]
        return self.results[item.tool_use_id]

    def add(self, digest: Digest) -> None:
        """File `digest` under its kind."""
        if isinstance(digest, CallDigest):
            self.calls[digest.tool_use_id] = digest
        elif isinstance(digest, ResultDigest):
            self.results[digest.tool_use_id] = digest
        elif isinstance(digest, ThinkingDigest):
            self.thinking[digest.uuid] = digest
        else:
            self.pushed[digest.uuid] = digest


def window_rounds(text: str) -> int:
    """argparse type of --window-rounds: how many earlier rounds a window may hold."""
    rounds = int(text)
    if rounds < 1:
        raise ArgumentTypeError(f"--window-rounds must be at least 1, got {rounds}.")
    return rounds


def load_digests(path: Path, *, snapshot: bool = False) -> Digests:
    """Read a digest JSONL written by intent_aligner.compress."""
    digests = Digests()
    for line in checkpoint_lines(path, snapshot=snapshot):
        digests.add(DIGEST_ADAPTER.validate_json(line))
    return digests


class WindowError(ValueError):
    """Keep the requests made and any answer in force when the window stopped fitting."""

    calls: int = 0
    answer: object | None = None
    reviews: tuple[str, ...] = ()


class FixedWindowError(WindowError):
    """Even the window without its uncompressed tool records exceeds the budget."""


class ToolCompression(BaseModel):
    """The thinking, tool calls and results among items[begin:through], as one passage.

    Each passage covers records no earlier passage covers, and stays in the window.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    begin: int
    through: int
    summary: str


def covering(position: int, compressions: Sequence[ToolCompression]) -> ToolCompression | None:
    """The passage whose range holds the timeline index `position`."""
    return next((c for c in compressions if c.begin <= position < c.through), None)


def render_items(
    items: Sequence[Item],
    low: int,
    index: int,
    digests: Digests,
    compressions: Sequence[ToolCompression],
    *,
    omit_compressible: bool = False,
) -> str:
    """Render the window without rules, with thinking, calls and observations as level-1 digests.

    The tool records a compression covers are replaced by its passage, put where the
    first of them shows; everything else keeps its place.
    """
    return "\n\n".join(
        f"【{label}】\n{source.text}"
        for label, source in window_sources(
            items, low, index, digests, compressions, omit_compressible=omit_compressible
        )
    )


def window_sources(
    items: Sequence[Item],
    low: int,
    index: int,
    digests: Digests,
    compressions: Sequence[ToolCompression],
    *,
    omit_compressible: bool = False,
) -> Iterator[tuple[str, SourceText]]:
    """Yield exactly the records displayed in the fitted window, in prompt order."""
    placed: set[int] = set()
    for n in range(low, index):
        item = items[n]
        if isinstance(item, SystemRules):
            continue
        if is_tool_record(item):
            passage = covering(n, compressions)
            if passage is not None:
                if passage.begin not in placed:
                    yield (
                        "AI 此前的工具操作（已压缩）",
                        SourceText(passage.begin, "c", passage.summary),
                    )
                    placed.add(passage.begin)
                continue
            if omit_compressible:
                continue
        label, source = displayed_source(n, item, digests)
        yield label, source


def raw_text(item: Item) -> str:
    """The item's own text, which `r` evidence ranges index; a speech's image paths follow it."""
    if isinstance(item, Segmentable):
        return item.body + "".join(f"\n[图片] {path}" for path in item.images)
    return item.text


def call_sources(items: Sequence[Item], index: int, thinking_start: int = 0) -> list[SourceText]:
    """Keep offsets local to each block even when the prompt starts partway through one."""
    sources = []
    for pos in thinking_before(items, index):
        text = raw_text(items[pos])
        if thinking_start < len(text):
            sources.append(SourceText(pos, "r", text[thinking_start:], thinking_start))
        thinking_start = max(0, thinking_start - len(text) - len(THINKING_SEPARATOR))
    sources.append(SourceText(index, "r", raw_text(items[index])))
    return sources


def item_label(item: Item) -> str:
    """Replay needs labels even while level-1 jobs are still running."""
    if isinstance(item, AIThinking):
        return "AI 的思考"
    if isinstance(item, ToolCall):
        return "AI 的工具调用"
    if isinstance(item, Observation):
        return {"tool_result": "工具结果", "task_notification": "任务通知", "system": "系统"}[
            item.origin
        ]
    if isinstance(item, UserSignal):
        return {
            "approval": "用户批准",
            "correction": "用户修改",
            "rejection": "用户拒绝",
            "interrupt": "用户中断",
        }[item.signal]
    return speaker_label(item)


def displayed_source(index: int, item: Item, digests: Digests) -> tuple[str, SourceText]:
    """Use the exact text shown in the window so digest evidence can be resolved later."""
    label = item_label(item)
    if isinstance(item, AIThinking):
        text = " ".join(digests.thinking[item.source.uuid].summaries)
    elif isinstance(item, ToolCall):
        call = digests.calls[item.tool_use_id]
        text = f"{item.name} 意图：{call.purpose} 对象：{call.targets}"
    elif isinstance(item, Observation):
        text = " ".join(digests.result(item).summaries)
    else:
        return label, SourceText(index, "r", raw_text(item))
    return label, SourceText(index, "d", text)


def resolve_address(
    address: Address,
    items: Sequence[Item],
    digests: Digests,
    compressions: Sequence[ToolCompression],
) -> str:
    """Slice the exact raw, digest or compression representation named by the address."""
    index, basis, begin, end = address
    if basis == "s":
        raise ValueError("Standing evidence requires the standing store.")
    if not 0 <= index < len(items):
        raise ValueError(f"unknown evidence item {index}")
    if basis == "r":
        text = raw_text(items[index])
    elif basis == "d":
        if not isinstance(items[index], ToolCall | Observation | AIThinking):
            raise ValueError(f"item {index} has no level-1 digest")
        text = displayed_source(index, items[index], digests)[1].text
    else:
        passage = covering(index, compressions)
        if passage is None or passage.begin != index:
            raise ValueError(f"no compression begins at item {index}")
        text = passage.summary
    if not 0 <= begin < end <= len(text):
        raise ValueError(f"evidence range {begin}:{end} outside item {index} ({basis})")
    return text[begin:end]


def round_entry(item: Item, digests: Digests) -> str:
    """The representation displayed in the context window."""
    label, source = displayed_source(0, item, digests)
    return f"【{label}】\n{source.text}"


def render_following(items: Sequence[Item], index: int, digests: Digests, count: Count) -> str:
    """Thinking uses the following window's token budget without taking an item slot.

    Entries are whole and in order, so the first one over the budget ends the text.
    """
    entries: list[str] = []
    used = 0
    remaining = FOLLOWING_ITEMS
    for n in range(index + 1, len(items)):
        item = items[n]
        if isinstance(item, SystemRules):
            continue
        entry = round_entry(item, digests)
        used += count(entry)
        if used > FOLLOWING_BUDGET:
            break
        entries.append(entry)
        if not isinstance(item, AIThinking):
            remaining -= 1
            if not remaining:
                break
    return "\n\n".join(entries)


def is_tool_record(item: Item) -> bool:
    """Thinking must fit in the same compression passage as the surrounding tool work."""
    return isinstance(item, ToolCall | AIThinking) or _is_tool_result(item)


def _is_tool_result(item: Item) -> bool:
    return isinstance(item, Observation) and item.tool_use_id is not None


def window_start(items: Sequence[Item], low: int, rounds: int) -> int:
    """Where a window opens that holds `rounds` rounds before items[low]; 0 when fewer exist."""
    starts = [i for i in range(low) if isinstance(items[i], Speech)]
    return starts[-rounds] if len(starts) >= rounds else 0


def round_start(items: Sequence[Item], index: int) -> int:
    """The item that opens the round items[index] is in: the last speech up to it, or 0 before any."""
    return max((i for i in range(index + 1) if isinstance(items[i], Speech)), default=0)


def window_reach(items: Sequence[Item], index: int, rounds: int) -> int:
    """The earliest item a `rounds`-round window shows for a unit at items[index]."""
    return window_start(items, round_start(items, index), rounds)


def window_text(
    items: Sequence[Item],
    low: int,
    index: int,
    digests: Digests,
    compressions: Sequence[ToolCompression],
    room: int,
    count: Count,
    rounds: int,
) -> str:
    """`rounds` rounds before items[low], then items[low:index]; WindowError over `room` tokens."""
    rule = index < len(items) and isinstance(items[index], SystemRules)
    start = index if rule else window_start(items, low, rounds)
    text = render_items(items, start, index, digests, compressions)
    needed = count(text)
    if needed > room:
        fixed = render_items(items, start, index, digests, compressions, omit_compressible=True)
        error = FixedWindowError if room < 0 or count(fixed) > room else WindowError
        uuid = items[index].source.uuid if index < len(items) else "end"
        raise error(
            f"The {rounds}-round window before item {index} ({uuid}) "
            f"needs {needed:,} tokens but only {room:,} are left; mark it needs_review."
        )
    return text
