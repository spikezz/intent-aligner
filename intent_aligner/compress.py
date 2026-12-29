"""Compress AI thinking, tool work and pushed observations before the main loop (level 1).

Each call reads the thinking leading to it. Its intents and their evidence carry
through to the main loop. Each result is read against its call. Pushes and thinking
are independent jobs, kept verbatim through 600 characters and otherwise summarized
by the same chunking pass. Valid capped answers are kept and marked for review.

summarize_trajectory is what the main loop calls when a prompt would not fit: it turns
the oldest tool records of the window into one passage (intent_aligner.window).

Usage: python -m intent_aligner.compress MERGED.jsonl --backend hive
           --model deployment/local-model --out DIGESTS.jsonl
           [--workers 6] [--until UUID]
The output is appended to as digests are made, so a stopped run resumes where it was.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import partial
from pathlib import Path
from typing import Any

import attrs
from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, model_validator

from intent_aligner.evidence import locate_quote
from intent_aligner.hook import check_build_cutter
from intent_aligner.intent import INTENT_SCHEMA, Intent
from intent_aligner.llm import (
    CALL_SUBJECT,
    CALLS_FILE,
    Ask,
    CallLog,
    LLMError,
    asker,
    qwen_tokens,
)
from intent_aligner.settle import Reviewable, append_tail
from intent_aligner.units import (
    THINKING_SEPARATOR,
    AIThinking,
    Item,
    Observation,
    Speech,
    ToolCall,
    UserMessage,
    UserSignal,
    conversation_units,
    speaker_label,
)
from intent_aligner.window import (
    ANSWER_ROOM,
    DIGEST_ADAPTER,
    PROMPT_BUDGET,
    CallDigest,
    Count,
    Digest,
    Digests,
    PushedDigest,
    ResultDigest,
    ThinkingDigest,
    WindowError,
    call_sources,
    item_label,
    load_digests,
)

MAX_ATTEMPTS = 3
VERBATIM_CHARS = 600
# Reserve space for the result when repeating call context in every chunk.
MIN_RESULT_ROOM = 1_000
# A round's opening speech is repeated in every batch of its trajectory, so it is cut to
# this many tokens; the corpus has single messages (38cb90a8) larger than a whole prompt.
MESSAGE_ROOM = 2_000
# Current answer with its problems, a rejected reply, and the check and retry wording.
REVIEW_ROOM = 2 * ANSWER_ROOM + 1_024

CALL_SYSTEM_PROMPT = """\
你在提炼 AI 助手一次工具调用的意图，让后面读对话的人不看原文也知道这次调用是做什么的。<调用> 是这次调用的完整原文，前面若有 <思考>，是 AI 在调用前写下的想法。

回答两项：
- intents：这次调用想达成什么。只写意图，不写具体怎么做。一次调用通常只有一个意图；同时做了几件意图不同的事时，每个意图各写一项。每项回答四项：
  - text：意图，一句话。
  - evidence：这个意图在 <思考> 或 <调用> 原文里的依据，原样摘录。可以用 … 省略中间的部分，但被 … 分开的每个片段都必须原样出现在原文里，并且按原文的先后顺序排列。
  - explicit：思考或调用里写明了这个意图就是 true，比如 Bash 调用的 description 字段、代码里说明用途的注释；意图是从命令、路径和参数推断出来的，就是 false。
  - note：explicit 为 false 时，写从什么推断出了这个意图；explicit 为 true 时写空字符串。
- targets：这次调用针对的具体对象：路径、文件名、关键参数和数值。
"""

RESULT_SYSTEM_PROMPT = """\
你在压缩 AI 的思考、工具结果、系统推送或任务通知，让后面读对话的人不看原文也知道它说了什么。工具结果前的 <调用> 给出 AI 的意图，有“原文”一栏时还给出调用原文。若有 <用户修改>，用户改动提议后才批准，理解结果时以修改后的内容为准。<结果> 是待压缩的原文；结果太长时，<结果> 只是其中一段，会注明是第几段。

回答 summary：<结果> 说了什么，一句话。只保留这个结论直接依据的具体信息，例如决定结论的数值、状态、报错的关键原文；其余细节归纳进结论，不逐项列出。
"""

ROUND_SYSTEM_PROMPT = """\
你在概括 AI 助手连续做的一段工具操作。这段概括会放进对话记录，代替这些操作的逐条记录。后面判断意图的人会读它，要靠它知道 AI 这段时间在为什么事做操作、做到了哪一步、发现了什么。<发言> 是紧挨在这段操作前面的那次发言，开头注明是用户说的还是 AI 说的；发言太长时只保留开头，并会注明。如果这次发言是注明了“AI 工作时发出”的用户消息，AI 可能还在接着做之前的请求。对话开头没有发言时，没有 <发言> 这一项。<轨迹> 按时间顺序列出 AI 的思考和每次工具调用的意图、对象和结果，或者更细的轨迹已经写成的几段概括；太长时 <轨迹> 只是其中一段，会注明是第几段，这时只概括这一段。

回答 summary：一小段话，写出 AI 在为什么事做这些操作、最后的状态和结论、还没解决的问题。只保留和最后结论直接相关的对象和数值，例如结论依据的关键数值、改动或产出的文件；单次操作的细节和其余数值归纳进主线，不逐项列出。只供 AI 自己中转的东西不写，例如后台任务 ID 和临时输出文件名。
"""

CALL_SCHEMA = {
    "type": "object",
    "properties": {
        "intents": {"type": "array", "items": INTENT_SCHEMA, "minItems": 1},
        "targets": {"type": "string"},
    },
    "required": ["intents", "targets"],
    "additionalProperties": False,
}

SUMMARY_SCHEMA = {
    "type": "object",
    "properties": {"summary": {"type": "string"}},
    "required": ["summary"],
    "additionalProperties": False,
}


class _CallAnswer(BaseModel):
    """Validate against exactly the visible part of each source."""

    model_config = ConfigDict(frozen=True)

    intents: list[Intent] = Field(min_length=1)
    targets: str

    @model_validator(mode="after")
    def _evidence_quotes_the_call(self, info: ValidationInfo) -> _CallAnswer:
        sources = info.context
        assert isinstance(sources, list)
        errors = []
        for intent in self.intents:
            try:
                locate_quote(intent.evidence, sources, unique=False)
            except ValueError as error:
                errors.append(str(error))
        if errors:
            message = "；".join(errors)
            if len(sources) == 1:
                raise ValueError(f"这些 evidence 不是 <调用> 原文的摘录：{message}")
            raise ValueError(f"请从 <思考> 或 <调用> 中原样摘录依据。{message}")
        return self


class _SummaryAnswer(BaseModel):
    model_config = ConfigDict(frozen=True)

    summary: str


class _ResultAnswer(_SummaryAnswer):
    """A result can become a graph label directly."""

    @model_validator(mode="after")
    def _nonempty(self) -> _ResultAnswer:
        if not self.summary.strip():
            raise ValueError("summary 不能为空。")
        return self


def compress_conversation(
    items: Sequence[Item],
    done: Digests,
    ask_call: Reviewable,
    ask_result: Reviewable,
    count: Count,
    workers: int,
) -> Iterator[Digest]:
    """Yield the digests missing from `done`, adding them there.

    A failed job does not stop the others, because a long run must keep what it can;
    LLMError is raised after the last job when any failed.
    """
    results = {
        item.tool_use_id: item
        for item in items
        if isinstance(item, Observation) and item.origin == "tool_result"
    }
    corrections = {
        item.tool_use_id: item.text
        for item in items
        if isinstance(item, UserSignal) and item.signal == "correction"
    }
    pending = results.keys() - done.results.keys()
    jobs: list[Callable[[], list[Digest]]] = [
        partial(
            _compress_pair,
            items,
            index,
            results.get(item.tool_use_id),
            corrections.get(item.tool_use_id),
            done,
            ask_call,
            ask_result,
            count,
        )
        for index, item in enumerate(items)
        if isinstance(item, ToolCall)
        and (item.tool_use_id not in done.calls or item.tool_use_id in pending)
    ]
    jobs.extend(
        partial(_compress_standalone, item, ask_result, count)
        for item in items
        if (isinstance(item, AIThinking) and item.source.uuid not in done.thinking)
        or (
            isinstance(item, Observation)
            and item.tool_use_id is None
            and item.source.uuid not in done.pushed
        )
    )
    yield from _run_jobs(jobs, done, workers)


def _run_jobs(
    jobs: Sequence[Callable[[], list[Digest]]], done: Digests, workers: int
) -> Iterator[Digest]:
    failures: list[LLMError] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for future in as_completed([pool.submit(job) for job in jobs]):
            try:
                made = future.result()
            except LLMError as error:
                failures.append(error)
                print(error, file=sys.stderr, flush=True)
                continue
            for digest in made:
                done.add(digest)
                yield digest
    if failures:
        raise LLMError(
            f"{len(failures)} of {len(jobs)} jobs failed, the rest are written; rerun the same "
            f"command to retry only those. First failure: {failures[0]}"
        )


def _compress_pair(
    items: Sequence[Item],
    index: int,
    result: Observation | None,
    correction: str | None,
    done: Digests,
    ask_call: Reviewable,
    ask_result: Reviewable,
    count: Count,
) -> list[Digest]:
    """A call (unless done) then its result; a rejected or unanswered call has no result."""
    call = items[index]
    assert isinstance(call, ToolCall)
    CALL_SUBJECT.set(f"tool:{call.tool_use_id}")
    made: list[Digest] = []
    digest = done.calls.get(call.tool_use_id)
    if digest is None:
        digest = _compress_call(items, index, ask_call, count)
        made.append(digest)
    if result is not None and call.tool_use_id not in done.results:
        head = _result_head(call.text, digest.purpose, correction, count)
        made.append(_compress_result(result, head, ask_result, count))
    return made


def _call_prompt(call: ToolCall, thinking: str, count: Count, tail: str) -> tuple[str, int]:
    """Reserve the full call first. Count the label and delimiters with the retained suffix."""
    prompt = append_tail(f"<调用>\n{call.text}\n</调用>", tail)
    room = PROMPT_BUDGET - count(CALL_SYSTEM_PROMPT)
    if count(prompt) > room:
        raise WindowError(
            f"Tool call {call.tool_use_id} needs {count(prompt):,} tokens but the prompt budget "
            f"leaves {room:,}; the largest call in the corpus was 6,116, so check its input."
        )
    if not thinking:
        return prompt, 0

    def with_thinking(start: int) -> str:
        label = "（太长，只保留末尾）" if start else ""
        return f"<思考>{label}\n{thinking[start:]}\n</思考>\n\n{prompt}"

    full = with_thinking(0)
    if count(full) <= room:
        return full, 0
    low, high = 1, len(thinking)
    while low < high:
        middle = (low + high) // 2
        if count(with_thinking(middle)) <= room:
            high = middle
        else:
            low = middle + 1
    if low == len(thinking):
        omitted = f"<思考>（太长，已省略）</思考>\n\n{prompt}"
        return (omitted if count(omitted) <= room else prompt), low
    return with_thinking(low), low


@attrs.frozen(slots=True, kw_only=True)
class _LocatedCall:
    answer: _CallAnswer
    start: int = attrs.field(eq=False)


def _compress_call(items: Sequence[Item], index: int, ask: Reviewable, count: Count) -> CallDigest:
    item = items[index]
    assert isinstance(item, ToolCall)
    sources = call_sources(items, index)
    thinking = THINKING_SEPARATOR.join(s.text for s in sources[:-1])
    start = 0

    def render(tail: str) -> str:
        nonlocal start
        prompt, start = _call_prompt(item, thinking, count, tail)
        return prompt

    def parse(reply: str) -> _LocatedCall:
        shown = call_sources(items, index, start) if start else sources
        return _LocatedCall(
            answer=_CallAnswer.model_validate_json(reply, context=shown), start=start
        )

    try:
        result = ask.settle(render, parse, MAX_ATTEMPTS)
    except WindowError as error:
        if not isinstance(error.answer, _LocatedCall):
            raise LLMError(str(error)) from error
        kept = error.answer
        reviews = [*error.reviews, "review round has no room"]
    else:
        if result.answer is None:
            raise LLMError(
                f"No valid digest for {item.tool_use_id} in {result.calls} attempts: {result.failure}"
            )
        kept, reviews = result.answer, result.reviews
    return CallDigest(
        tool_use_id=item.tool_use_id,
        intents=kept.answer.intents,
        targets=kept.answer.targets,
        thinking_start=kept.start,
        review_reason="; ".join(reviews) or None,
    )


def _compress_standalone(
    item: Observation | AIThinking, ask: Reviewable, count: Count
) -> list[Digest]:
    uuid = item.source.uuid
    if len(item.text) <= VERBATIM_CHARS:
        digest = ThinkingDigest if isinstance(item, AIThinking) else PushedDigest
        return [digest(uuid=uuid, summaries=[item.text])]
    subject = "thinking" if isinstance(item, AIThinking) else "push"
    CALL_SUBJECT.set(f"{subject}:{uuid}")
    return [_compress_result(item, f"【{item_label(item)}】\n", ask, count)]


def _head_room(system: str, tag: str, count: Count, minimum: int) -> int:
    label = f"<{tag}>（第 1 段，后面还有）\n\n</{tag}>"
    return PROMPT_BUDGET - count(system) - count(label) - REVIEW_ROOM - minimum


def _result_head(text: str, purpose: str, correction: str | None, count: Count) -> str:
    """Keep the corrected proposal in view. Only the result's copy of the call can be cut."""
    room = _head_room(RESULT_SYSTEM_PROMPT, "结果", count, MIN_RESULT_ROOM)
    start = f"<调用>\n意图：{purpose}\n"
    end = "</调用>\n\n"
    if correction:
        context = f"<用户修改>\n{correction}\n</用户修改>\n\n"
        if count(start + end + context) > room:
            return (
                start
                + end
                + "<用户修改>用户修改提议后才批准，原文过长，详见用户修改信号。</用户修改>\n\n"
            )
        end += context
    head = f"{start}原文：\n{text}\n{end}"
    if count(head) <= room:
        return head
    prefix = f"{start}原文（太长，只保留开头）：\n"
    available = room - count(prefix + "\n" + end)
    if available <= 0:
        return start + end
    return f"{prefix}{text[: _longest_prefix(text, available, count)]}\n{end}"


def _compress_result(
    item: Observation | AIThinking, head: str, ask: Reviewable, count: Count
) -> ResultDigest | PushedDigest | ThinkingDigest:
    summaries, reviews = _summaries(item.text, head, ask, count, item.digest_key, trajectory=False)
    reason = "; ".join(reviews) or None
    if isinstance(item, AIThinking):
        return ThinkingDigest(uuid=item.source.uuid, summaries=summaries, review_reason=reason)
    if item.tool_use_id is None:
        return PushedDigest(uuid=item.source.uuid, summaries=summaries, review_reason=reason)
    return ResultDigest(tool_use_id=item.tool_use_id, summaries=summaries, review_reason=reason)


def summarize_trajectory(
    speech: Speech | None, trajectory: list[str], ask: Reviewable, count: Count, where: str
) -> tuple[str, list[str]]:
    """One passage for `trajectory`, the level-one lines of consecutive tool records.

    `ask` must carry ROUND_SYSTEM_PROMPT and SUMMARY_SCHEMA; `where` names the records
    in the errors raised. The list holds any review reasons for the passage.
    """
    lines = trajectory
    reviews = []
    minimum = MIN_RESULT_ROOM
    while True:
        head = _speech_block(speech, count, minimum)
        summaries, reasons = _summaries("\n".join(lines), head, ask, count, where, trajectory=True)
        reviews.extend(reasons)
        if len(summaries) <= 1:
            return "".join(summaries), reviews
        # A merge must fit at least two full summaries even after showing earlier parts.
        minimum = 3 * ANSWER_ROOM
        lines = [" ".join(summary.split()) for summary in summaries]


def _speech_block(speech: Speech | None, count: Count, minimum: int) -> str:
    """The `<发言>` block a round prompt starts with; empty for tool work before any speech."""
    if speech is None:
        return ""
    text = speech.body + "".join(f"\n[图片] {path}" for path in speech.images)
    queued = isinstance(speech, UserMessage) and speech.queued and speech.delivered
    label = f"（{speaker_label(speech)}）" + ("（AI 工作时发出）" if queued else "")
    if count(text) > MESSAGE_ROOM:
        text = _first_part(text, 0, MESSAGE_ROOM, count)
        label += "（太长，只保留开头）"
    head = f"<发言>{label}\n{text}\n</发言>\n"
    # A relay's channel and sender can themselves be long.
    if count(head) > _head_room(ROUND_SYSTEM_PROMPT, "轨迹", count, minimum):
        label = label[: _longest_prefix(label, MESSAGE_ROOM, count)]
        return f"<发言>{label}（太长，只保留开头）\n{text}\n</发言>\n"
    return head


def _longest_prefix(text: str, room: int, count: Count, start: int = 0) -> int:
    """Find the end of one part without counting the entire unprocessed suffix each time."""
    if room <= 0:
        raise WindowError("No room for a prefix")
    low, high = start, min(start + room, len(text))
    while count(text[start:high]) <= room:
        if high == len(text):
            return high
        low, high = high, min(start + 2 * (high - start), len(text))
    while low + 1 < high:
        middle = (low + high) // 2
        if count(text[start:middle]) <= room:
            low = middle
        else:
            high = middle
    if low == start:
        raise WindowError("The first character does not fit")
    return low


def _first_part(text: str, start: int, room: int, count: Count) -> str:
    r"""Prefer whole lines. A single overlong line is split inside.

    Examples:
        >>> _first_part("ab\ncd\nef", 0, 7, len)
        'ab\ncd\n'
        >>> _first_part("abcdefgh", 3, 3, len)
        'def'
    """
    end = _longest_prefix(text, room, count, start)
    if end < len(text):
        newline = text.rfind("\n", start, end)
        if newline >= start:
            end = newline + 1
    return text[start:end]


def _earlier_summaries(summaries: list[str], room: int, count: Count) -> str:
    """Show the newest complete summaries that fit, including the omission notice."""
    if not summaries:
        return ""
    shown = ""
    for omitted in range(len(summaries), -1, -1):
        note = f"（更早的 {omitted} 段未显示）\n" if omitted else ""
        prior = "\n".join(summaries[omitted:])
        block = f"<此前各段的概括>\n{note}{prior}\n</此前各段的概括>\n\n"
        if count(block) <= room:
            shown = block
        elif count(prior) > room:
            break
    return shown


def _summaries(
    text: str, head: str, ask: Reviewable, count: Count, where: str, *, trajectory: bool
) -> tuple[list[str], list[str]]:
    tag = "轨迹" if trajectory else "结果"
    system = ROUND_SYSTEM_PROMPT if trajectory else RESULT_SYSTEM_PROMPT
    schema = _SummaryAnswer if trajectory else _ResultAnswer
    budget = PROMPT_BUDGET - count(system)
    room = budget - REVIEW_ROOM - count(f"{head}<{tag}>\n\n</{tag}>")
    summaries: list[str] = []
    reviews: list[tuple[int, str]] = []
    start = 0
    while start < len(text):
        number = len(summaries) + 1
        if not summaries and count(text) <= room:
            part, earlier, label = text, "", ""
        else:
            more = f"（第 {number} 段，后面还有）"
            last = f"（第 {number} 段，最后一段）"
            available = room - max(count(more), count(last))
            earlier = _earlier_summaries(summaries, available // 4, count)
            part = _first_part(text, start, available - count(earlier), count)
            label = last if start + len(part) == len(text) else more
        prompt = f"{head}{earlier}<{tag}>{label}\n{part}\n</{tag}>"

        def render(tail: str, base: str = prompt) -> str:
            fitted = append_tail(base, tail)
            if count(fitted) > budget:
                message = f"{where}: {tag} and feedback exceed the prompt budget"
                if trajectory:
                    raise WindowError(message)
                raise LLMError(message)
            return fitted

        result = ask.settle(render, schema.model_validate_json, MAX_ATTEMPTS)
        if result.answer is None:
            raise LLMError(
                f"No valid digest for {where} in {result.calls} attempts: {result.failure}"
            )
        summaries.append(result.answer.summary)
        reviews.extend((number, r) for r in result.reviews)
        start += len(part)
    return summaries, [f"chunk {n}/{len(summaries)}: {r}" for n, r in reviews]


def _until(items: list[Item], uuid: str | None) -> list[Item]:
    """Items before the user message `uuid`, or all of them."""
    if uuid is None:
        return items
    for index, item in enumerate(items):
        if isinstance(item, UserMessage) and item.source.uuid == uuid:
            return items[:index]
    raise ValueError(
        f"No user message {uuid}; the units file that `python -m intent_aligner.units` writes "
        "for this conversation lists every uuid."
    )


def main() -> None:
    """CLI entry point: compress one merged conversation, appending digests to --out."""
    parser = argparse.ArgumentParser(
        description="Compress AI thinking, tool calls and observations with an LLM."
    )
    parser.add_argument("merged", type=Path)
    parser.add_argument("--backend", choices=["claude", "codex", "hive"], default="hive")
    parser.add_argument("--model", default="qwen38-27b-pool-medium")
    parser.add_argument("--effort", choices=["low", "medium", "high", "xhigh"], default="xhigh")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6, help="np6 serves 6 slots")
    parser.add_argument("--until", help="stop before this user message uuid")
    parser.add_argument(
        "--stream",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="hive only: read the reply as a stream or as one block",
    )
    args = parser.parse_args()
    check_build_cutter()

    items = _until(list(conversation_units(args.merged)), args.until)
    done = load_digests(args.out) if args.out.exists() else Digests()
    llm_args = (args.backend, args.model, args.effort)
    log = CallLog(path=args.out.parent / CALLS_FILE)

    def send_to(name: str, system: str, schema: dict[str, Any]) -> Ask:
        return asker(*llm_args, system, schema, args.stream, log, name, refuse_capped=True)

    ask_call = Reviewable.bind(send_to, "call", CALL_SYSTEM_PROMPT, CALL_SCHEMA)
    ask_result = Reviewable.bind(send_to, "result", RESULT_SYSTEM_PROMPT, SUMMARY_SCHEMA)
    digests = compress_conversation(items, done, ask_call, ask_result, qwen_tokens, args.workers)
    with args.out.open("a", encoding="utf-8") as out:
        for digest in digests:
            line = DIGEST_ADAPTER.dump_json(digest, exclude_none=True).decode()
            out.write(line + "\n")
            out.flush()
            print(line, flush=True)


if __name__ == "__main__":
    main()
