"""Questions and their review rounds, with no model or tokenizer."""

from __future__ import annotations

import json
from pathlib import Path

import jsonschema
import pytest

from intent_aligner import extract, llm, segment
from intent_aligner.llm import TRUNCATED_FEEDBACK, ThinkingCapped, TruncatedReply
from intent_aligner.settle import (
    MAX_ROUNDS,
    Question,
    Reviewable,
    Settled,
    append_tail,
    review_schema,
    settle,
)
from tests.test_segment import _answer, _message, _Script

ORIGINAL = '  { "value" : "one" }\n'
CHANGE = r'{ "value": "t\u0077o" }'
OK = '{"problems":[],"answer":null}'
PROBLEM = '{"item":"value","kind":"错误","reason":"应为二"}'


def _revise(text: str = CHANGE) -> str:
    return '{"problems":[' + PROBLEM + '], "answer": ' + text + "}"


def _parse(reply: str) -> str:
    value = json.loads(reply).get("value")
    if not isinstance(value, str) or not value.strip():
        raise ValueError("value 不能为空")
    return value.strip()


def _ask(first: _Script, review: _Script, attempts: int = 2) -> Settled[str]:
    return settle(
        Question(
            ask=first,
            review=review,
            render=lambda tail: append_tail("task", tail),
            parse=_parse,
            attempts=attempts,
        )
    )


@pytest.mark.parametrize(
    ("replies", "answer"),
    [
        ([OK, OK], "one"),
        ([_revise(), OK, OK], "two"),
        ([OK, _revise(), OK, OK], "two"),
        ([_revise('{"value":" one "}'), OK], "one"),
    ],
)
def test_two_successive_confirmations(replies: list[str], answer: str) -> None:
    first, review = _Script(ORIGINAL), _Script(*replies)
    result = _ask(first, review)
    assert (result.answer, result.calls, result.failure, result.reviews) == (
        answer,
        1 + len(replies),
        None,
        [],
    )
    assert first.prompts == ["task"]
    assert not review.answers
    assert "<上一轮检查>" not in review.prompts[0]
    current = ORIGINAL
    for i, prompt in enumerate(review.prompts):
        assert prompt.startswith(f"task\n\n<目前的回答>\n{current}\n</目前的回答>")
        if i:
            last = "没有发现问题" if replies[i - 1] == OK else "value（错误）：应为二"
            assert f"<上一轮检查>\n{last}\n</上一轮检查>" in prompt
        if replies[i] == _revise():
            current = CHANGE
    assert result.reply == current


def test_cap_counts_valid_rounds_including_the_first() -> None:
    revisions = [_revise(json.dumps({"value": str(n)})) for n in range(2, 11)]
    review = _Script("bad", *revisions)
    result = _ask(_Script(ORIGINAL), review)
    assert result.answer == "10" and result.calls == MAX_ROUNDS + 1
    assert len(result.reviews) == 1 and "10 valid rounds" in result.reviews[0]


@pytest.mark.parametrize(
    "bad",
    [
        _revise("null"),
        '{"problems":[],"answer":{"value":"two"}}',
        _revise("{}"),
        _revise().replace("错误", "多余"),
        '{"problems":[]}',
    ],
)
def test_invalid_revision_retries_the_review_and_keeps_the_current_answer(bad: str) -> None:
    review = _Script(OK, bad, OK)
    result = _ask(_Script(ORIGINAL), review)
    assert (result.answer, result.calls, result.reviews) == ("one", 4, [])
    assert review.prompts[-1].startswith(review.prompts[-2] + "\n\n")
    assert f"<上一轮的回答>\n{bad}\n</上一轮的回答>" in review.prompts[-1]
    assert ORIGINAL in review.prompts[-1]


def test_retry_shows_only_the_last_rejection_verbatim() -> None:
    bad = '  { "value": "" }\n'
    first = _Script("bad", bad, ORIGINAL)
    result = _ask(first, _Script(OK, OK), 3)
    assert result.calls == 5
    assert first.prompts[2] == (
        f"task\n\n<上一轮的回答>\n{bad}\n</上一轮的回答>\n\n"
        "上一轮的回答没有通过检查：value 不能为空\n请改正这些错误，保留没有问题的部分，重新写出完整的回答。"
    )


def test_review_failure_keeps_the_last_revision_and_explains_why() -> None:
    review = _Script(_revise(), "oops", _revise("{}"))
    result = _ask(_Script(ORIGINAL), review)
    assert (result.answer, result.calls, result.failure) == ("two", 4, None)
    assert len(result.reviews) == 1 and "value 不能为空" in result.reviews[0]
    assert CHANGE in review.prompts[-1] and "oops" in review.prompts[-1]


def test_first_round_exhausted() -> None:
    result = _ask(_Script("bad", "{}"), _Script())
    assert result.answer is None and result.calls == 2 and result.failure == "value 不能为空"


@pytest.mark.parametrize("partial", ["", '  { "value": "unfini'])
def test_truncated_reply_only_repeats_answer_content(partial: str) -> None:
    first = _Script(TruncatedReply("private", text=partial), ORIGINAL)
    review = _Script(TruncatedReply("private", text=partial), OK, OK)
    result = _ask(first, review)
    assert result.calls == 5 and not result.reviews
    block = f"<上一轮没有写完的回答>\n{partial}\n</上一轮没有写完的回答>\n\n" if partial else ""
    assert first.prompts[1] == "task\n\n" + block + TRUNCATED_FEEDBACK
    assert review.prompts[1] == review.prompts[0] + "\n\n" + block + TRUNCATED_FEEDBACK


def test_hive_length_exposes_only_the_partial_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(llm, "_hive_client", lambda _: {})
    message = {"reasoning_content": "private", "content": "{"}
    monkeypatch.setattr(
        llm,
        "_hive_post",
        lambda *_: (200, {"choices": [{"finish_reason": "length", "message": message}]}),
    )
    call = llm.LLMCall(
        backend="hive", model="fake", effort="low", prompt="task", system_prompt="system"
    )
    with pytest.raises(TruncatedReply) as error:
        llm.complete(call, tmp_path)
    assert error.value.text == "{"


def test_capped_reviews_use_the_same_parser() -> None:
    capped = ThinkingCapped("cap", _revise(), Path("review.jsonl"))
    review = _Script(ThinkingCapped("cap", "{}", Path("bad.jsonl")), capped, OK, OK)
    result = _ask(_Script(ORIGINAL), review)
    assert result.answer == "two" and result.calls == 5
    assert len(result.reviews) == 1 and "review.jsonl" in result.reviews[0]


def test_review_can_change_the_segment_boundary_and_intents() -> None:
    model = Reviewable(
        ask=_Script(_answer("Start.")), review=_Script(_revise(_answer("End.")), OK, OK)
    )
    got = segment.next_segment(_message("Start. End."), 0, model, lambda tail: tail)
    assert got.text == "Start. End." and got.intents[0].evidence == "End."
    assert "展开的工具记录" not in segment.RULE_SYSTEM_PROMPT
    assert "展开的工具记录" in segment.SYSTEM_PROMPT


def test_a_confirmation_ends_the_ambiguous_anchor_retry_rule() -> None:
    # The first revision was ambiguous. Its retry confirms the current answer without
    # parsing a new segment. The next revision must be free to use a unique suffix.
    review = _Script(_revise(_answer("X")), OK, _revise(_answer("End.")), OK, OK)
    ask = Reviewable(ask=_Script(_answer("Start.")), review=review)
    part = segment.next_segment(_message("Start. X X End."), 0, ask, lambda tail: tail)
    assert segment.FROM_START_RULE in review.prompts[1]
    assert segment.FROM_START_RULE not in review.prompts[2]
    assert part.text == "Start. X X End." and part.attempts == 6


def test_standing_review_preserves_schema_references() -> None:
    schema = review_schema(extract.S_SCHEMA)
    jsonschema.validate(json.loads(OK), schema)
    jsonschema.validate(
        json.loads(_revise('{"links":[{"from":"I001","to":"R001","evidence":"x"}]}')), schema
    )
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(json.loads(_revise('{"links":[{}]}')), schema)


def test_one_rejection_reports_all_discoverable_outcome_errors() -> None:
    reply = '{"outcomes":[{"target":"bad","relation":"blocks"},{"target":"bad","relation":"satisfies"}]}'
    with pytest.raises(ValueError) as error:
        extract._parse_outcomes(reply, [], True)
    assert all(text in str(error.value) for text in ("candidates", "每个目标", "summary"))
