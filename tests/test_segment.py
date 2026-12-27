"""The LLM pointer: anchor location offline, the walk with a scripted model."""

from __future__ import annotations

import doctest
import json
import re
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

import pytest

from intent_aligner import segment
from intent_aligner.llm import (
    TRUNCATED_FEEDBACK,
    Ask,
    LLMError,
    ThinkingCapped,
    TruncatedReply,
)
from intent_aligner.segment import (
    AnchorError,
    Segment,
    locate_end,
    next_segment,
)
from intent_aligner.settle import Reviewable, append_tail
from intent_aligner.units import Source, UserMessage

# Synthetic text: paths, wording and boundaries are unrelated to any real session.
PART_ONE = "请阅读/workspace/example-project/项目的使用方法，"
PART_TWO = "接着检查演示环境的基础设施，"
BODY = PART_ONE + PART_TWO + "最后用示例音频/workspace/assets/example.wav制作测试片。\n\n"


def test_docstring_examples_hold() -> None:
    result = doctest.testmod(segment)

    assert result.failed == 0 and result.attempted > 0, result


def test_anchor_gives_the_synthetic_boundaries() -> None:
    assert locate_end(BODY, 0, "项目的使用方法，", from_start=False) == len(PART_ONE)
    assert locate_end(BODY, len(PART_ONE), "基础设施，", from_start=False) == len(
        PART_ONE + PART_TWO
    )
    assert locate_end(BODY, len(PART_ONE + PART_TWO), "制作测试片。", from_start=False) == len(BODY)


def test_earlier_occurrences_do_not_count() -> None:
    assert locate_end("好，好，结束", 2, "好，", from_start=False) == 4


def test_overlapping_occurrences_are_ambiguous() -> None:
    with pytest.raises(AnchorError, match="出现了 2 次") as caught:
        locate_end("哈哈哈", 0, "哈哈", from_start=False)

    assert caught.value.ambiguous


def test_ambiguity_feedback_shows_each_place() -> None:
    with pytest.raises(AnchorError) as caught:
        locate_end("先改A，然后测试，再改B，然后测试，", 0, "然后测试，", from_start=False)

    assert "先改A，【然后测试，】再改B" in str(caught.value), caught.value
    assert "再改B，【然后测试，】" in str(caught.value), caught.value


def test_missing_anchor_is_not_ambiguous() -> None:
    with pytest.raises(AnchorError, match="找不到") as caught:
        locate_end(BODY, 0, "项目的使用方法,", from_start=False)

    assert not caught.value.ambiguous


def test_from_start_must_be_a_prefix() -> None:
    with pytest.raises(AnchorError, match="不是以"):
        locate_end("好，好，结束", 0, "好，结束", from_start=True)


def _message(body: str) -> UserMessage:
    source = Source(session="s", uuid="u", timestamp=datetime(2026, 11, 6, tzinfo=UTC))
    return UserMessage(source=source, body=body, queued=False, images=())


class _Script:
    """A fake model that replays canned answers, raising the ones that are errors."""

    def __init__(self, *answers: str | LLMError) -> None:
        self.answers = list(answers)
        self.prompts: list[str] = []

    def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        answer = self.answers.pop(0)
        if isinstance(answer, LLMError):
            raise answer
        return answer


def _answer(end: str, evidence: str | None = None, *, explicit: bool = True, note: str = "") -> str:
    intent = {"text": "i", "evidence": evidence or end, "explicit": explicit, "note": note}
    return json.dumps({"intents": [intent], "segment_end": end}, ensure_ascii=False)


def _confirm(prompt: str) -> str:
    assert "<目前的回答>" in prompt
    return '{"problems":[],"answer":null}'


def _reviewed(ask: Ask) -> Reviewable:
    return Reviewable(ask=ask, review=_confirm)


def segment_message(window: str, message: UserMessage, ask: Ask) -> list[Segment]:
    segments: list[Segment] = []
    while not segments or segments[-1].end < len(message.body):
        start = segments[-1].end if segments else 0
        base = segment.build_prompt("<header/>", window, message, start, segments)
        segments.append(next_segment(message, start, _reviewed(ask), partial(append_tail, base)))
    return segments


def test_segments_tile_the_body() -> None:
    script = _Script(_answer("基础设施，"), _answer("制作测试片。"))
    segments = segment_message("", _message(BODY), script)

    assert [(s.start, s.end) for s in segments] == [
        (0, len(PART_ONE + PART_TWO)),
        (len(PART_ONE + PART_TWO), len(BODY)),
    ], segments
    earlier = script.prompts[1].split("<已处理各段的意图>\n")[1].split("\n</已处理各段的意图>")[0]
    assert json.loads(earlier) == [[segments[0].intents[0].model_dump()]]
    assert "<已处理>\n请阅读" in script.prompts[1], "the second call must see the first segment"


def test_prompt_carries_the_window_first() -> None:
    script = _Script(_answer("好的。"))
    segment_message("【AI】\n要我继续吗？", _message("好的。"), script)

    assert (
        script.prompts[0]
        .removeprefix("<header/>\n\n")
        .startswith("<此前的对话>\n【AI】\n要我继续吗？")
    ), script.prompts[0]


def test_ambiguous_anchor_switches_to_copy_from_start() -> None:
    body = "先改A，然后测试，再改B，然后测试，"
    script = _Script(
        _answer("然后测试，"), _answer("先改A，然后测试，"), _answer("再改B，然后测试，")
    )
    segments = segment_message("", _message(body), script)

    assert [s.text for s in segments] == ["先改A，然后测试，", "再改B，然后测试，"], segments
    assert segments[0].attempts == 4, segments[0]
    assert segment.FROM_START_RULE in script.prompts[1], script.prompts[1]


def test_bad_json_is_retried() -> None:
    segments = segment_message("", _message("好的。"), _Script("not json", _answer("好的。")))

    assert segments[0].attempts == 4, segments


def test_a_truncated_reply_is_retried() -> None:
    script = _Script(TruncatedReply("length"), _answer("好的。"))
    segments = segment_message("", _message("好的。"), script)

    assert segments[0].attempts == 4, segments
    assert TRUNCATED_FEEDBACK in script.prompts[1], script.prompts[1]


def test_evidence_outside_the_segment_is_retried() -> None:
    script = _Script(_answer("好的。", evidence="就这样"), _answer("好的。"), _answer("就这样。"))
    segments = segment_message("", _message("好的。就这样。"), script)

    assert segments[0].attempts == 4, segments[0]
    assert "不是这一段的原文摘录" in script.prompts[1], script.prompts[1]


def test_evidence_may_skip_the_middle_with_an_ellipsis() -> None:
    script = _Script(_answer("就这样。", evidence="好的…就这样"))
    segments = segment_message("", _message("好的。就这样。"), script)

    assert segments[0].attempts == 3, segments[0]


def test_an_inferred_intent_without_grounds_is_retried() -> None:
    script = _Script(
        _answer("继续", explicit=False),
        _answer("继续", explicit=False, note="此前 AI 在排查 blocked 任务"),
    )
    segments = segment_message("", _message("继续"), script)

    assert segments[0].attempts == 4, segments[0]
    assert segments[0].intents[0].note == "此前 AI 在排查 blocked 任务", segments[0]
    assert "note 必须写推断依据" in script.prompts[1], script.prompts[1]


def _capped(answer: str) -> ThinkingCapped:
    return ThinkingCapped("capped", answer, Path("capped.jsonl"))


def test_a_capped_segment_that_places_itself_is_kept_for_review_and_checked() -> None:
    script = _Script(_capped(_answer("好的。")))
    segments = segment_message("", _message("好的。"), script)

    assert (segments[0].text, segments[0].needs_review) == ("好的。", False), segments[0]
    assert (segments[0].attempts, len(segments[0].capped_reviews)) == (3, 1), segments[0]
    assert segments[0].intents, segments[0]


def test_a_capped_segment_that_does_not_parse_is_asked_again_with_its_error() -> None:
    script = _Script(_capped("不是 JSON"), _answer("好的。"))
    segments = segment_message("", _message("好的。"), script)

    assert "回答没有通过检查" in script.prompts[1], script.prompts[1]
    assert (segments[0].attempts, segments[0].capped_reviews) == (4, []), segments[0]


def test_unlocatable_segment_takes_the_rest_for_review() -> None:
    script = _Script(_answer("好的。"), *[_answer("不存在")] * segment.MAX_ATTEMPTS)
    segments = segment_message("", _message("好的。就这样。"), script)

    assert [(s.text, s.needs_review) for s in segments] == [("好的。", False), ("就这样。", True)]
    assert segments[1].intents == [], segments[1]


def _whole_rest(prompt: str) -> str:
    """A model that makes the whole remaining text one segment."""
    found = re.search(r"<剩余>\n(.*)\n</剩余>", prompt, re.DOTALL)
    assert found, prompt
    return _answer(found.group(1))


@pytest.mark.parametrize("anchor", ["", " ", "\t\n"])
def test_blank_anchor_cannot_stall_even_after_ambiguity(anchor: str) -> None:
    bad = {"intents": [], "segment_end": anchor}
    script = _Script(_answer("a"), json.dumps(bad), _answer("aa"))
    result = next_segment(_message("aa"), 0, _reviewed(script), lambda tail: tail)
    assert (result.end, result.attempts) == (2, 5)
    assert "segment_end" in script.prompts[-1]
    with pytest.raises(AnchorError):
        locate_end(anchor + "ab", 0, anchor, from_start=True)
    properties = segment.SCHEMA["properties"]
    assert isinstance(properties, dict)
    assert properties["segment_end"] == {"type": "string"}
