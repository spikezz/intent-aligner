"""The first stage of every call whose prompt carries the intent graph.

Each edge's evidence is shown as an id (store.graph_with_status). Before a call does
its task, its own first stage asks the model, round after round, which edges' evidence
it needs in full; the next round shows those edges with their text and the round that
asked for them. The rounds end when a round asks for nothing new, and the task is then
asked against the graph as expanded so far.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Collection, Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError

from intent_aligner.llm import (
    TRUNCATED_FEEDBACK,
    Ask,
    ThinkingCapped,
    TruncatedReply,
    capped_review,
)

# Both stages describe the graph with it, where they describe the header.
EVIDENCE_NOTE = (
    "图谱里每条边的 evidence 是一个编号（如 E003），指向这条边依据的原文；"
    "已经展开的边，evidence 就是原文，expanded_round 是要求展开它的轮次。若有 other_graphs，它列出其他 topic 的图谱，供理解上下文；候选范围仍以本次任务为准。"
    "observation 和 aggregate_observation 节点也可以展开，展开的内容列在 <展开的工具记录> 里："
    "展开 aggregate_observation，列出这个聚合每一次工具调用和工具结果的概括，每条前面有记录编号（如 R412）；"
    "展开记录编号或 observation 节点，列出这条记录的原文；原文较长时分页，先列出第 1 页，并写明其余各页的编号（如 R412.2）。"
)

_RULES = """\
对某条边或某个观测有疑问，或者完成任务要用到它的依据或原文时，把它的编号写进 need，下一轮就能看到展开的内容。提示词末尾写明这是第几轮、上一轮展开了哪些编号。need 为空表示不需要再展开，之后会请你完成任务。

回答 need：要展开的编号，不需要再展开时是空列表。
"""

NEED_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"need": {"type": "array", "items": {"type": "string"}}},
    "required": ["need"],
    "additionalProperties": False,
}

# A record's raw text is paged at this size, because one tool result can outgrow the whole
# prompt budget.
RECORD_CHARS = 4_000

# Retries of a round whose reply is not the schema; the rounds stop after them.
NEED_ATTEMPTS = 3


def answer_prompt(task: str, intro: str, context: str, answer: str) -> str:
    """The system prompt of a call's second stage, which does `task` and answers by `answer`.

    `intro` continues the task's opening paragraph; `context` describes what the prompt
    shows. The first stage shares both, so they are written once for the two stages.
    """
    return f"你在{task}。{intro}\n\n{context}\n\n{answer}"


def expansion_prompt(task: str, intro: str, context: str) -> str:
    """The system prompt of a call's first stage, for the same `task`, `intro` and `context`."""
    opening = (
        f"接下来你要{task}。在那之前，先决定图谱里哪些边的依据要展开成原文，"
        "让你有足够完整的信息来完成这个任务。"
    )
    return f"{opening}{intro}\n\n{context}\n\n{_RULES}"


def round_note(number: int, last: list[str]) -> str:
    """What the prompt of round `number` ends with; `last` are the ids the round before expanded."""
    return f"这是第 {number} 轮。上一轮展开的编号：{'、'.join(last) or '无'}。"


class _Need(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    need: list[str]


def expand(
    ask: Ask, render: Callable[[Mapping[str, int], str], str], known: Collection[str]
) -> tuple[dict[str, int], list[str], str]:
    """The evidence ids the first stage expanded, each with its round, its capped reviews,
    and the prompt of its last round without the round note.

    `render(expanded, note)` gives the prompt with the given ids expanded, fitted so that
    it still fits with `note` after it. The second stage asks its task on the last
    round's prompt, so it sees the same window the expansion was decided on. A round that
    asks only for ids that are unknown or already expanded asks for nothing new and ends
    the rounds, so they end. A round with no valid reply after NEED_ATTEMPTS also ends
    them, with a review, and the task goes on with what was expanded before it. With no
    `known` ids there is nothing to ask for, so no round is asked.
    """
    if not known:
        return {}, [], render({}, "")
    expanded: dict[str, int] = {}
    reviews: list[str] = []
    last: list[str] = []
    for number in itertools.count(1):
        note = round_note(number, last)
        prompt = render(expanded, note)
        need = _need(ask, f"{prompt}\n\n{note}", number, reviews)
        last = [i for i in dict.fromkeys(need or []) if i in known and i not in expanded]
        if not last:
            return expanded, reviews, prompt
        expanded.update(dict.fromkeys(last, number))
    raise AssertionError("itertools.count does not end")


def _need(ask: Ask, prompt: str, number: int, reviews: list[str]) -> list[str] | None:
    """The ids round `number` asks for; None when it gave no valid reply."""
    feedback = ""
    failures = 0
    while failures < NEED_ATTEMPTS:
        try:
            return _Need.model_validate_json(ask(prompt + feedback)).need
        except ThinkingCapped as error:
            try:
                need = _Need.model_validate_json(error.text).need
            except ValidationError as rejected:
                failures += 1
                feedback = _rejection(rejected)
                continue
            reviews.append(f"expansion round {number}: {capped_review(error)}")
            return need
        except TruncatedReply:
            failures += 1
            feedback = f"\n\n{TRUNCATED_FEEDBACK}"
        except ValidationError as error:
            failures += 1
            feedback = _rejection(error)
    reviews.append(f"expansion round {number} gave no valid answer: {feedback.strip()}")
    return None


def _rejection(error: ValidationError) -> str:
    return f"\n\n你上一次的回答不是要求的 JSON，请重新回答：{error}"
