"""Ask which evidence to expand until all ids are shown or two rounds add nothing."""

from __future__ import annotations

import re
from collections.abc import Callable, Collection, Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict

from intent_aligner.llm import Ask
from intent_aligner.settle import Round, run_rounds

# Both stages describe the graph with it, where they describe the header.
EVIDENCE_NOTE = (
    "图谱里每条边的 evidence 是一个编号（如 E003），指向这条边依据的原文；"
    "已经展开的边，evidence 就是原文，expanded_round 是要求展开它的轮次。若有 other_graphs，它列出其他 topic 的图谱，供理解上下文；候选范围仍以本次任务为准。"
    "若有 system_messages，它列出系统推送的消息，不属于任何 topic，图谱里的边可以从它们出发。"
    "系统消息、observation 和 aggregate_observation 节点也可以展开，展开的内容列在 <展开的工具记录> 里："
    "展开 aggregate_observation，列出这个聚合每一次工具调用和工具结果的概括，每条前面有记录编号（如 X412）；"
    "展开记录编号、系统消息或 observation 节点，列出这条记录的原文；原文较长时分页，先列出第 1 页，并写明其余各页的编号（如 X412.2）。"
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


class _Need(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    need: list[str]


def expand(
    ask: Ask,
    render: Callable[[Mapping[str, int], str], str],
    known: Collection[str],
) -> tuple[dict[str, int], list[str]]:
    """Each id keeps the number of the first round that expanded it."""
    if not known:
        return {}, []
    expanded: dict[str, int] = {}

    def parse(reply: str, current: Round[list[str]] | None, number: int) -> Round[list[str]]:
        need = _Need.model_validate_json(reply).need
        added, refused = [], []
        for key in dict.fromkeys(need):
            if key in expanded:
                refused.append(f"{key}：已经展开")
            elif key in known:
                expanded[key] = number
                added.append(key)
            elif re.match(r"[IGLT]\d", key):
                refused.append(f"{key}：这个调用不能展开这种编号")
            else:
                refused.append(f"{key}：编号不存在")
        tail = (
            f"这是第 {number + 1} 轮。上一轮展开的编号：{'、'.join(added) or '无'}。\n"
            f"<上一轮展开请求>\n{reply}\n</上一轮展开请求>\n"
            f"未展开的编号及原因：{'、'.join(refused) or '无'}。"
        )
        return Round(
            answer=need,
            reply=reply,
            tail=tail,
            confirmed=not added,
            done=len(expanded) == len(known),
        )

    result = run_rounds(
        ask,
        None,
        lambda tail: render(expanded, tail),
        parse,
        NEED_ATTEMPTS,
        first_tail="这是第 1 轮。上一轮展开的编号：无。",
    )
    if result.failure is not None:
        result.reviews.append(f"expansion round 1 gave no valid answer: {result.failure}")
    return expanded, result.reviews
