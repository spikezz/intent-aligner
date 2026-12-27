"""Ask for an answer, then check it until two successive rounds agree."""

from __future__ import annotations

import json
import uuid
from collections.abc import Callable
from typing import Any, Literal

import attrs
from pydantic import BaseModel, ConfigDict, Field

from intent_aligner.llm import (
    TRUNCATED_FEEDBACK,
    Ask,
    CallTurn,
    ThinkingCapped,
    TruncatedReply,
    capped_review,
    validating,
)
from intent_aligner.window import WindowError

MAX_ROUNDS = 10

_REVIEW = """\
<目前的回答> 通过了格式检查，但判断是否正确还不知道。请对照上面的内容检查它有没有遗漏或错误。
回答两项：
- problems：每个遗漏或错误一项，写明是哪一项（item）、是遗漏还是错误（kind）和理由（reason）。没有时是空列表，不要为了找出问题而改动正确的内容。
- answer：有问题时，写出改正后的完整回答，格式和 <目前的回答> 相同；没有问题时为 null。"""


class Problem(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    item: str = Field(pattern=r"\S")
    kind: Literal["遗漏", "错误"]
    reason: str = Field(pattern=r"\S")

    def line(self) -> str:
        return f"{self.item}（{self.kind}）：{self.reason}"


class Review(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    problems: list[Problem]
    answer: dict[str, Any] | None


def review_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """The same answer inside a review. JSON pointers still start at the document root."""
    answer = schema.copy()
    definitions = answer.pop("$defs", {})
    review = Review.model_json_schema()
    review["$defs"].update(definitions)
    review["properties"]["answer"] = {"anyOf": [answer, {"type": "null"}]}
    return review


@attrs.frozen(slots=True, kw_only=True)
class Question[Answer]:
    ask: Ask
    review: Ask
    render: Callable[[str], str]
    parse: Callable[[str], Answer]
    attempts: int


@attrs.frozen(slots=True, kw_only=True)
class Settled[Answer]:
    answer: Answer | None
    calls: int
    reviews: list[str]
    failure: str | None = None
    reply: str | None = None


@attrs.frozen(slots=True, kw_only=True)
class Reviewable:
    """Two schemas bound to the same system prompt."""

    ask: Ask
    review: Ask

    @classmethod
    def bind(
        cls,
        send: Callable[[str, str, dict[str, Any]], Ask],
        name: str,
        system: str,
        schema: dict[str, Any],
    ) -> Reviewable:
        return cls(
            ask=send(name, system, schema),
            review=send(f"review_{name}", system, review_schema(schema)),
        )

    def settle[Answer](
        self, render: Callable[[str], str], parse: Callable[[str], Answer], attempts: int
    ) -> Settled[Answer]:
        return settle(
            Question(
                ask=self.ask, review=self.review, render=render, parse=parse, attempts=attempts
            )
        )


def append_tail(prompt: str, tail: str) -> str:
    return f"{prompt}\n\n{tail}" if tail else prompt


def _answer_text(reply: str) -> str:
    """Slice the validated top-level answer without normalizing whitespace or escapes."""
    decoder = json.JSONDecoder()
    pos = reply.index("{") + 1
    while True:
        key, pos = decoder.raw_decode(reply, _skip_space(reply, pos))
        start = _skip_space(reply, reply.index(":", pos) + 1)
        _, end = decoder.raw_decode(reply, start)
        if key == "answer":
            return reply[start:end]
        pos = reply.index(",", end) + 1


def _skip_space(text: str, pos: int) -> int:
    while text[pos].isspace():
        pos += 1
    return pos


@attrs.frozen(slots=True, kw_only=True)
class Round[Answer]:
    """The answer in force after one valid reply and what the next round should see."""

    answer: Answer
    reply: str
    tail: str
    confirmed: bool = False
    done: bool = False


def _review_tail(reply: str, problems: list[Problem] | None) -> str:
    current = f"<目前的回答>\n{reply}\n</目前的回答>"
    if problems is not None:
        lines = "\n".join(p.line() for p in problems) or "没有发现问题"
        current += f"\n\n<上一轮检查>\n{lines}\n</上一轮检查>"
    return append_tail(current, _REVIEW)


def settle[Answer](question: Question[Answer]) -> Settled[Answer]:
    def parse(reply: str, current: Round[Answer] | None, number: int) -> Round[Answer]:
        if current is None:
            return Round(answer=question.parse(reply), reply=reply, tail=_review_tail(reply, None))
        review = Review.model_validate_json(reply)
        if bool(review.problems) != (review.answer is not None):
            raise ValueError("problems 为空时 answer 必须为 null，有问题时必须给出完整的 answer。")
        if review.answer is not None:
            text = _answer_text(reply)
            answer = question.parse(text)
            if answer != current.answer:
                return Round(answer=answer, reply=text, tail=_review_tail(text, review.problems))
        return Round(
            answer=current.answer,
            reply=current.reply,
            confirmed=True,
            tail=_review_tail(current.reply, review.problems),
        )

    return run_rounds(question.ask, question.review, question.render, parse, question.attempts)


def run_rounds[Answer](
    ask: Ask,
    review: Ask | None,
    render: Callable[[str], str],
    parse: Callable[[str, Round[Answer] | None, int], Round[Answer]],
    attempts: int,
    *,
    first_tail: str = "",
) -> Settled[Answer]:
    """Both answer checking and expansion retry within a round, then count confirmations."""
    if attempts < 1:
        raise ValueError("A round needs at least one attempt.")
    question = uuid.uuid4().hex
    current: Round[Answer] | None = None
    reviews: list[str] = []
    calls = confirmations = 0
    stage = "expansion" if review is None else "review"
    for number in range(1, MAX_ROUNDS + 1):
        send = ask if current is None or review is None else review
        note = current.tail if current else first_tail
        feedback = ""
        label = f"{stage} round {number if review is None else number - 1}"
        for attempt in range(1, attempts + 1):
            tail = append_tail(note, feedback) if note else feedback
            try:
                prompt = render(tail)
            except WindowError as error:
                error.calls = calls if review is not None else 0
                error.answer = current.answer if current is not None else None
                error.reviews = tuple(reviews)
                raise
            calls += 1
            turn = CallTurn(
                question=question,
                number=number,
                attempt=attempt,
                tail_length=len(tail),
                feedback_length=len(feedback),
            )
            with validating(turn) as check:
                capped = None
                try:
                    reply = send(prompt)
                except ThinkingCapped as error:
                    capped, reply = error, error.text
                except TruncatedReply as error:
                    feedback = TRUNCATED_FEEDBACK
                    if error.text:
                        feedback = f"<上一轮没有写完的回答>\n{error.text}\n</上一轮没有写完的回答>\n\n{TRUNCATED_FEEDBACK}"
                    check.decision, check.failure = "rejected", TRUNCATED_FEEDBACK
                    continue
                try:
                    result = parse(reply, current, number)
                except WindowError:
                    raise
                except ValueError as error:
                    feedback = (
                        f"<上一轮的回答>\n{reply}\n</上一轮的回答>\n\n"
                        f"上一轮的回答没有通过检查：{error}\n"
                        "请改正这些错误，保留没有问题的部分，重新写出完整的回答。"
                    )
                    check.decision, check.failure = "rejected", str(error)
                    continue
                if capped is not None:
                    prefix = f"{label}: " if review is None or current else ""
                    reviews.append(prefix + capped_review(capped))
                if review is None or current is None:
                    check.decision = "answer"
                else:
                    check.decision = "confirmed" if result.confirmed else "revised"
                current = result
                break
        else:
            if current is None:
                return Settled(answer=None, calls=calls, reviews=reviews, failure=check.failure)
            reviews.append(f"{label} gave no valid answer in {attempts} attempts: {check.failure}")
            break
        confirmations = confirmations + 1 if current.confirmed else 0
        if current.done or confirmations == 2:
            break
    else:
        reviews.append(
            f"{stage} did not settle in {MAX_ROUNDS} valid rounds; kept the current answer"
        )
    assert current is not None
    return Settled(answer=current.answer, calls=calls, reviews=reviews, reply=current.reply)
