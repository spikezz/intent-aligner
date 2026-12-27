"""Cut user or AI speech and standing system rules into segments with an LLM-driven pointer.

The model never reports offsets: each call shows the whole message split at the
pointer and asks for the intents of the next segment plus the segment's closing
text, copied verbatim. Code locates that text in the rest of the message, so one
segment always ends where the next begins. Each intent carries its evidence, an
excerpt code checks against the located segment, and whether the speaker said it or
the model inferred it, so the main loop takes speech segments' intents from here and
does not ask call A for them.

Speech sees the topic graphs and the conversation window. Rule sections use
only their source, heading path and text and never open a round.

A segment the model cannot place, or a message whose window does not fit, becomes
one `needs_review` segment running to the end of the body, so the segments of every
message still tile it.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from intent_aligner.expand import EVIDENCE_NOTE, answer_prompt, expansion_prompt
from intent_aligner.intent import (
    DONE_WHEN_SAID_RULE,
    STATED_INTENT_SCHEMA,
    StatedIntent,
    stray_evidence,
)
from intent_aligner.llm import (
    TRUNCATED_FEEDBACK,
    Ask,
    ThinkingCapped,
    TruncatedReply,
    capped_review,
)
from intent_aligner.units import Item, Segmentable, SystemRules, speaker_label
from intent_aligner.window import (
    PROMPT_BUDGET,
    TOOL_WINDOW_DESCRIPTION,
    Count,
    Digests,
    ToolCompression,
    window_text,
)

MAX_ATTEMPTS = 4
CONTEXT_CHARS = 30
# Room kept free for retry feedback, which can quote every place an anchor occurs.
FEEDBACK_ROOM = 2_000

_SEG_TASK = "把对话里的一次发言按意图切成连续的段落"

_SEG_PARTS = "要切的发言分成两部分：<已处理> 是前面已经切好的文本，<剩余> 是还没有切的文本。你只确定下一段，它从 <剩余> 的第一个字符开始，到哪里结束由你判断。"

_SEG_INTRO = f"""\
发言可能是用户说的或 AI 对用户说的，<说话的一方> 写明是谁。<header> 的 graphs 是到目前为止每个 topic 的意图图谱（键是 topic 编号），用它看清说话的一方在接着做哪件事，指代的是哪个已有意图。有 <此前的对话> 时，它是这次发言之前的对话，其中{TOOL_WINDOW_DESCRIPTION}；它只用来理解说话的一方在回应什么、指的是什么，不切分它。{_SEG_PARTS}{EVIDENCE_NOTE}"""

_RULE_INTRO = f"要切的是系统给出的一节常驻规则，<规则来源> 写明它来自哪里和标题路径。{_SEG_PARTS}"

_SEG_CONTEXT = """\
一段是一串连续的文本，其中表达的意图集合保持不变；意图集合一变，这一段就结束。一个句子可以被切成几段，几句话也可以是一段。本身没有意图的内容（客套话、粘贴进来的材料、日志、表格、图片标记 [Image #N]）归入用到它、说明它或回应它的那一段，不单独成段。"""

_SEG_ANSWER = f"""\
回答两项：
- intents：这一段里说话的一方的意图。说话的一方自己要做或者要对方做的事不同，才算不同的意图；告知的情况（理由、背景、条件、自己接下来的状态）并入它支撑的那个意图，不单独列出。一段里只有告知、没有要做的事时，告知的内容本身就是意图，比如 AI 报告的结论、回答对方的内容。每个意图回答五项：
  - text：意图，一句话。要脱离对话也能看懂：用 <此前的对话> 把“这个”“当前任务”“继续干”这类指代换成具体的事。
  - evidence：这个意图在这一段原文里的依据，原样摘录。可以用 … 省略中间的部分，但被 … 分开的每个片段都必须原样出现在这一段里，并且按原文的先后顺序排列。
  - explicit：说话的一方在这一段里明说了这个意图，就是 true。text 里有这一段原文没有说出、要靠 <此前的对话> 或常识推断的内容，就是 false，比如原文只有“继续”，要继续做什么来自此前的对话。只把“这个”“那里”换成它明确指向的东西，不算推断。
  - note：explicit 为 false 时，写推断出了什么、依据的是此前对话里的哪件事；explicit 为 true 时写空字符串。
  - {DONE_WHEN_SAID_RULE}
- segment_end：从 <剩余> 里原样抄出这一段末尾的几个字符（不含末尾的空格和换行），一个字符都不能改，包括标点和空格。代码会在 <剩余> 里查找它来确定段落结尾，所以它在 <剩余> 里必须只出现一次；不够唯一就往前多抄几个字。
"""

SYSTEM_PROMPT = answer_prompt(_SEG_TASK, _SEG_INTRO, _SEG_CONTEXT, _SEG_ANSWER)
RULE_SYSTEM_PROMPT = answer_prompt(_SEG_TASK, _RULE_INTRO, _SEG_CONTEXT, _SEG_ANSWER)
EXPANSION_PROMPT = expansion_prompt(_SEG_TASK, _SEG_INTRO, _SEG_CONTEXT)

FROM_START_RULE = (
    "这一次 segment_end 改成从 <剩余> 的第一个字符开始，原样抄到这一段的末尾，"
    "代码会检查 <剩余> 是否以它开头。"
)

SCHEMA = {
    "type": "object",
    "properties": {
        "intents": {"type": "array", "items": STATED_INTENT_SCHEMA},
        "segment_end": {"type": "string"},
    },
    "required": ["intents", "segment_end"],
    "additionalProperties": False,
}


class SegmentAnswer(BaseModel):
    """What the model returns for one segment."""

    model_config = ConfigDict(frozen=True)

    intents: list[StatedIntent]
    segment_end: str = Field(pattern=r"\S")


class Segment(BaseModel):
    """Characters [start, end) of the message body, with the intents the model gave.

    A segment marked `needs_review` retains the last feedback or window error in
    `review_reason`. A placed segment can have `capped_reviews` if it used an answer
    or a round compression that reached the thinking cap.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    start: int
    end: int
    text: str
    intents: list[StatedIntent]
    attempts: int
    needs_review: bool = False
    review_reason: str | None = None
    capped_reviews: list[str] = Field(default_factory=list)


class MessageSegments(BaseModel):
    """One line of the segments file: the next segments of a speech or rule section."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    uuid: str
    segments: list[Segment]


class AnchorError(ValueError):
    """The closing text does not pin down one position; the message goes back to the model."""

    def __init__(self, message: str, *, ambiguous: bool) -> None:
        super().__init__(message)
        self.ambiguous = ambiguous


def locate_end(body: str, start: int, anchor: str, *, from_start: bool) -> int:
    """Return the end of the segment that starts at `start` and closes with `anchor`.

    `anchor` must occur exactly once in body[start:] (overlapping occurrences
    count); with `from_start` it is instead the whole segment and must be a prefix
    of body[start:]. Whitespace right after the match joins the segment.

    Examples:
        >>> locate_end("好的，好的，就这样。\\n\\n下一句", 0, "就这样。", from_start=False)
        12
        >>> locate_end("好的，好的，就这样。", 3, "好的，", from_start=True)
        6
    """
    if not anchor.strip():
        raise AnchorError("segment_end 必须包含非空白字符。", ambiguous=False)
    rest = body[start:]
    if from_start:
        if not rest.startswith(anchor):
            raise AnchorError(
                f"<剩余> 不是以你给的 segment_end 开头。<剩余> 的开头是："
                f"{rest[: len(anchor) + CONTEXT_CHARS]!r}",
                ambiguous=False,
            )
        hits = [0]
    else:
        hits = [i for i in range(len(rest)) if rest.startswith(anchor, i)]
    if not hits:
        raise AnchorError(
            "segment_end 在 <剩余> 里找不到。它必须是 <剩余> 里逐字照抄的一段文本。",
            ambiguous=False,
        )
    if len(hits) > 1:
        places = "\n".join(f"- …{_around(rest, i, len(anchor))}…" for i in hits)
        raise AnchorError(
            f"segment_end 在 <剩余> 里出现了 {len(hits)} 次，无法确定是哪一处：\n{places}",
            ambiguous=True,
        )
    end = start + hits[0] + len(anchor)
    while end < len(body) and body[end].isspace():
        end += 1
    return end


def _around(rest: str, i: int, length: int) -> str:
    left = max(0, i - CONTEXT_CHARS)
    return (
        f"{rest[left:i]}【{rest[i : i + length]}】{rest[i + length : i + length + CONTEXT_CHARS]}"
    )


def build_prompt(header: str, window: str, message: Segmentable, start: int, feedback: str) -> str:
    """Only speech uses the window and header. A rule section names its source and heading."""
    parts = [
        f"<规则来源>\n{message.name}\n{message.heading}\n</规则来源>"
        if isinstance(message, SystemRules)
        else f"<此前的对话>\n{window}\n</此前的对话>",
        f"<说话的一方>\n{speaker_label(message)}\n</说话的一方>",
        f"<已处理>\n{message.body[:start]}\n</已处理>",
        f"<剩余>\n{message.body[start:]}\n</剩余>",
    ]
    if message.images:
        parts.append("这条消息附带的图片（只有路径，内容不可见）：\n" + "\n".join(message.images))
    if not isinstance(message, SystemRules):
        parts.append(header)
    if feedback:
        parts.append(f"你上一次的回答有问题，请重新回答。\n{feedback}")
    return "\n\n".join(parts)


def next_segment(header: str, window: str, message: Segmentable, start: int, ask: Ask) -> Segment:
    """The segment at the pointer `start`; `ask` sends one prompt and returns the reply text.

    A reply whose thinking reached the cap is judged like any other; one that places a
    segment is kept with a capped review. A segment still not located after MAX_ATTEMPTS failed calls
    takes the rest of the body as one `needs_review` segment, because the pointer cannot
    move past it.
    """
    feedback = ""
    from_start = False
    attempt = failures = 0
    while failures < MAX_ATTEMPTS:
        attempt += 1
        capped: ThinkingCapped | None = None
        try:
            reply = ask(build_prompt(header, window, message, start, feedback))
        except TruncatedReply:
            failures += 1
            feedback = TRUNCATED_FEEDBACK
            continue
        except ThinkingCapped as error:
            reply, capped = error.text, error
        # Counted before it is checked: a reply that places a segment returns.
        failures += 1
        try:
            answer = SegmentAnswer.model_validate_json(reply)
            end = locate_end(message.body, start, answer.segment_end, from_start=from_start)
        except ValidationError as error:
            feedback = f"回答不符合要求：{error}"
            continue
        except AnchorError as error:
            from_start = from_start or error.ambiguous
            rule = FROM_START_RULE if from_start else ""
            feedback = f"你给的 segment_end 是 {answer.segment_end!r}。{error}\n{rule}"
            continue
        text = message.body[start:end]
        strays = stray_evidence(answer.intents, text)
        if strays:
            feedback = (
                f"这些 evidence 不是这一段的原文摘录：{strays!r}。这一段按你给的 segment_end "
                f"定位为：{text!r}。evidence 被 … 分开的每个片段都必须原样出现在这一段里，"
                "并且按原文的先后顺序排列。"
            )
            continue
        intents = answer.intents
        if isinstance(message, SystemRules):
            intents = [i.model_copy(update={"done_when_said": False}) for i in intents]
        segment = Segment(start=start, end=end, text=text, intents=intents, attempts=attempt)
        if capped is None:
            return segment
        return segment.model_copy(update={"capped_reviews": [capped_review(capped)]})
    print(
        f"needs_review: segment at char {start} of message {message.source.uuid} was not "
        f"located in {attempt} attempts; last feedback: {feedback}",
        file=sys.stderr,
        flush=True,
    )
    return review_segment(message, start, attempt, feedback.strip())


def review_segment(message: Segmentable, start: int, attempts: int, reason: str) -> Segment:
    """The rest of the body from `start` as one segment for a human to look at."""
    return Segment(
        start=start,
        end=len(message.body),
        text=message.body[start:],
        intents=[],
        attempts=attempts,
        needs_review=True,
        review_reason=reason,
    )


def message_window(
    header: str,
    items: Sequence[Item],
    index: int,
    digests: Digests,
    compressions: Sequence[ToolCompression],
    count: Count,
    rounds: int,
    *,
    start: int = 0,
    note: str = "",
) -> str:
    """The window for segmenting items[index], sized so the longest prompt still fits."""
    message = items[index]
    assert isinstance(message, Segmentable)
    base = build_prompt(header, "", message, start, "")
    if isinstance(message, SystemRules):
        rest = count(RULE_SYSTEM_PROMPT) + count(base)
    else:
        rest = max(
            count(SYSTEM_PROMPT) + count(base),
            count(EXPANSION_PROMPT) + count(f"{base}\n\n{note}"),
        )
    room = PROMPT_BUDGET - rest - FEEDBACK_ROOM
    return window_text(items, index, index, digests, compressions, room, count, rounds)
