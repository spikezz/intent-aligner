"""The compressor with scripted models, on the timeline from test_window."""

from __future__ import annotations

import doctest
import json
from collections.abc import Sequence
from pathlib import Path

import pytest

from intent_aligner import compress
from intent_aligner.compress import compress_conversation, summarize_trajectory
from intent_aligner.corpus import TOOL_ROOT
from intent_aligner.evidence import Address
from intent_aligner.llm import TRUNCATED_FEEDBACK, Ask, LLMError, ThinkingCapped, TruncatedReply
from intent_aligner.settle import Reviewable
from intent_aligner.store import Stores
from intent_aligner.units import AIThinking, Item, Observation, Relay, UserSignal
from intent_aligner.window import (
    ANSWER_ROOM,
    PROMPT_BUDGET,
    CallDigest,
    Digest,
    Digests,
    ResultDigest,
    load_digests,
    render_items,
    resolve_address,
)
from tests.test_extract import _assignments, _new_then_first
from tests.test_segment import _confirm, _reviewed, _Script
from tests.test_window import TIMELINE, _call, _call_digest, _result, _source, _user


def test_docstring_examples_hold() -> None:
    result = doctest.testmod(compress)

    assert result.failed == 0 and result.attempted > 0, result


def _intents_answer(prompt: str, text: str, targets: str) -> str:
    """One inferred intent quoting the first line of the call, which is always in it."""
    first_line = prompt.split("\n")[1]
    intent = {"text": text, "evidence": first_line, "explicit": False, "note": "从命令推断"}
    return json.dumps({"intents": [intent], "targets": targets}, ensure_ascii=False)


def _call_answer(prompt: str) -> str:
    return _intents_answer(prompt, "看目录", "ls")


def _result_answer(prompt: str) -> str:
    return json.dumps({"summary": "列出了文件"}, ensure_ascii=False)


def _round_answer(prompt: str) -> str:
    return json.dumps({"summary": "看了目录"}, ensure_ascii=False)


def _run(
    items: Sequence[Item],
    done: Digests,
    ask_call: Ask,
    ask_result: Ask,
) -> list[Digest]:
    return list(
        compress_conversation(items, done, _reviewed(ask_call), _reviewed(ask_result), len, 1)
    )


def test_each_call_and_result_gets_one_digest() -> None:
    made = list(
        compress_conversation(
            TIMELINE, Digests(), _reviewed(_call_answer), _reviewed(_result_answer), len, 4
        )
    )

    got = sorted((d.kind, d.tool_use_id) for d in made if isinstance(d, CallDigest | ResultDigest))
    expected = [("call", "c1"), ("call", "c2"), ("result", "c1"), ("result", "c2")]
    assert got == expected, f"{got!r} vs {expected!r}"


def test_evidence_outside_the_call_is_retried() -> None:
    stray = {"text": "看目录", "evidence": "rm -rf", "explicit": True, "note": ""}
    calls = _Script(
        json.dumps({"intents": [stray], "targets": "ls"}, ensure_ascii=False),
        _call_answer("<调用>\nBash:"),
    )
    made = _run([_call("c1")], Digests(), calls, _result_answer)

    assert "不是 <调用> 原文的摘录" in calls.prompts[1], calls.prompts[1]
    assert [d.kind for d in made] == ["call"], made


def test_a_truncated_reply_is_retried() -> None:
    calls = _Script(TruncatedReply("length"), _call_answer("<调用>\nBash:"))
    made = _run([_call("c1")], Digests(), calls, _result_answer)

    assert TRUNCATED_FEEDBACK in calls.prompts[1], calls.prompts[1]
    assert [d.kind for d in made] == ["call"], made


def test_a_call_with_two_purposes_keeps_both() -> None:
    both = [
        {"text": "建分析目录", "evidence": "Bash", "explicit": False, "note": "mkdir"},
        {"text": "读文档", "evidence": "ls", "explicit": False, "note": "cat"},
    ]
    answer = json.dumps({"intents": both, "targets": "ls"}, ensure_ascii=False)
    made = _run([_call("c1")], Digests(), lambda _: answer, _result_answer)

    call = next(d for d in made if isinstance(d, CallDigest))
    assert call.purpose == "建分析目录；读文档", call


def test_a_call_is_read_alone() -> None:
    calls = _Script(*[_call_answer("<调用>\nBash:")] * 2)
    _run(TIMELINE, Digests(), calls, _result_answer)

    assert calls.prompts[0] == "<调用>\nBash:\ncommand: ls\n</调用>", calls.prompts[0]


def test_a_result_is_read_against_its_calls_intent_and_full_text() -> None:
    call = _call("c1").model_copy(update={"text": "Bash:\ncommand: " + "z" * 2_000})
    results = _Script(_result_answer(""))
    _run([call, _result("c1")], Digests(), _call_answer, results)

    expected = f"<调用>\n意图：看目录\n原文：\n{call.text}\n</调用>"
    assert expected in results.prompts[0], results.prompts[0][:200]


def test_only_the_results_copy_of_a_large_call_is_shortened() -> None:
    text = "Bash:\n" + "z" * 17_000
    item = _call("c1").model_copy(update={"text": text})
    calls = _Script(_explicit("Bash"))
    results = _Script(*[_result_answer("")] * 10)
    _run([item, _result("c1")], Digests(), calls, results)
    assert text in calls.prompts[0]
    assert "太长，只保留开头" in results.prompts[0]
    assert "Bash:\nzzz" in results.prompts[0] and text not in results.prompts[0]
    assert results.prompts[0].count("x") >= compress.MIN_RESULT_ROOM


def test_a_long_trajectory_is_summarized_again() -> None:
    rounds = _Script(_round_answer(""), _round_answer(""), _round_answer(""))
    summary, reviews = summarize_trajectory(
        _user("u1", "做"), ["意" * (PROMPT_BUDGET // 2)] * 2, _reviewed(rounds), len, "r"
    )

    assert (summary, reviews) == ("看了目录", []), (summary, reviews)
    assert "<此前各段的概括>\n看了目录\n</此前各段的概括>" in rounds.prompts[1]
    assert "（第 2 段，最后一段）" in rounds.prompts[1], rounds.prompts[1][:60]
    assert (
        rounds.prompts[2] == "<发言>（用户）\n做\n</发言>\n<轨迹>\n看了目录\n看了目录\n</轨迹>"
    ), rounds.prompts[2]


def test_tool_work_before_any_message_has_no_message_block() -> None:
    rounds = _Script(_round_answer(""))
    summarize_trajectory(None, ["一行"], _reviewed(rounds), len, "r")

    assert rounds.prompts[0].startswith("<轨迹>"), rounds.prompts[0]


def test_a_long_queued_message_is_cut_and_marked() -> None:
    queued = _user("u1", "长" * 3_000).model_copy(update={"queued": True})
    rounds = _Script(_round_answer(""))
    summarize_trajectory(queued, ["一行"], _reviewed(rounds), len, "r")

    head = rounds.prompts[0].split("</发言>")[0]
    assert head.startswith("<发言>（用户）（AI 工作时发出）（太长，只保留开头）\n"), head[:60]
    body = head.split("\n", 1)[1]
    assert body == "长" * compress.MESSAGE_ROOM + "\n", len(body)


@pytest.mark.parametrize("sender_size", [12_500, 20_000])
def test_trajectory_with_a_long_relay_label_can_merge_full_summaries(sender_size: int) -> None:
    relay = Relay(via="plugin:demo", sender="z" * sender_size, envelope="")
    speech = _user("u", "Start").model_copy(update={"relay": relay})
    prompts: list[str] = []
    summary = "s" * 1400

    def answer(prompt: str) -> str:
        prompts.append(prompt)
        assert len(prompts) < 20
        return json.dumps({"summary": summary})

    def review(prompt: str) -> str:
        assert len(prompt) + len(compress.ROUND_SYSTEM_PROMPT) <= PROMPT_BUDGET
        return _confirm(prompt)

    model = Reviewable(ask=answer, review=review)
    assert summarize_trajectory(speech, ["x" * 20_000], model, len, "test") == (summary, [])
    assert sum(p.count("x") for p in prompts) == 20_000
    assert ("太长，只保留开头" in prompts[0]) == (sender_size == 20_000)
    assert "太长，只保留开头" in prompts[-1] and "Start" in prompts[-1]


def test_a_long_result_is_summarized_chunk_by_chunk() -> None:
    # Two lines of half the budget under len() as the count: each fits, both together do not.
    line = "y" * (PROMPT_BUDGET // 2 - 1) + "\n"
    long_result = _result("c1").model_copy(update={"text": line * 2})
    results = _Script(*[_result_answer("")] * 2)
    made = _run([_call("c1"), long_result], Digests(), _call_answer, results)

    digest = next(d for d in made if isinstance(d, ResultDigest))
    assert len(digest.summaries) == 2, digest
    assert "<此前各段的概括>\n列出了文件\n</此前各段的概括>" in results.prompts[1]
    assert "（第 2 段，最后一段）" in results.prompts[1], results.prompts[1][:200]


def test_existing_digests_are_not_redone() -> None:
    done = Digests(
        calls={"c1": _call_digest("c1", "i")},
        results={"c1": ResultDigest(tool_use_id="c1", summaries=["s"])},
    )
    made = _run(TIMELINE, done, _call_answer, _result_answer)

    assert [(d.kind) for d in made] == ["call", "result"], made


def test_a_failed_job_keeps_the_others() -> None:
    def ask_call(prompt: str) -> str:
        if "command: bad" in prompt:
            raise LLMError("quota")
        return _call_answer(prompt)

    bad = _call("c1").model_copy(update={"text": "Bash:\ncommand: bad"})
    made: list[Digest] = []
    with pytest.raises(LLMError, match="1 of 2 jobs failed"):
        for digest in compress_conversation(
            [bad, _call("c2")], Digests(), _reviewed(ask_call), _reviewed(_result_answer), len, 1
        ):
            made.append(digest)

    assert [d.kind for d in made] == ["call"], made


def test_bad_json_is_retried_then_fails() -> None:
    calls = _Script(*["not json"] * compress.MAX_ATTEMPTS)

    with pytest.raises(LLMError, match="No valid digest for c1"):
        _run(TIMELINE[:3], Digests(), calls, _result_answer)


def _capped(answer: str) -> ThinkingCapped:
    return ThinkingCapped("capped", answer, Path("capped.jsonl"))


def test_a_capped_call_that_does_not_parse_is_asked_again_with_its_error() -> None:
    calls = _Script(_capped("not json"), _call_answer("<调用>\nBash:"))
    made = _run([_call("c1")], Digests(), calls, _result_answer)

    assert "回答没有通过检查" in calls.prompts[1], calls.prompts
    assert [(d.kind, d.review_reason) for d in made] == [("call", None)], made


def test_a_capped_call_that_validates_is_kept_for_review_and_checked() -> None:
    calls = _Script(_capped(_call_answer("<调用>\nBash:")))
    made = _run([_call("c1")], Digests(), calls, _result_answer)

    call = next(d for d in made if isinstance(d, CallDigest))
    assert call.purpose == "看目录" and "cap" in (call.review_reason or ""), call
    assert len(calls.prompts) == 1, calls.prompts


def test_a_capped_result_that_validates_is_marked_for_review() -> None:
    results = _Script(_capped(_result_answer("")))
    made = _run([_call("c1"), _result("c1")], Digests(), _call_answer, results)

    result = next(d for d in made if isinstance(d, ResultDigest))
    assert result.summaries == ["列出了文件"], result
    assert "chunk 1/1" in (result.review_reason or ""), result


def test_a_capped_trajectory_that_validates_keeps_its_passage_for_review() -> None:
    rounds = _Script(_capped(_round_answer("")))
    summary, reviews = summarize_trajectory(None, ["一行"], _reviewed(rounds), len, "r")

    assert summary == "看了目录" and len(reviews) == 1, (summary, reviews)
    assert "capped.jsonl" in reviews[0], reviews


def test_capped_answers_that_never_validate_fail_the_job() -> None:
    calls = _Script(*[_capped("not json")] * compress.MAX_ATTEMPTS)

    with pytest.raises(LLMError, match="No valid digest for c1"):
        _run([_call("c1")], Digests(), calls, _result_answer)


def test_pushes_use_their_own_keys_and_compress_only_above_600(tmp_path: Path) -> None:
    short = Observation(
        source=_source("short"),
        origin="task_notification",
        text="短" * 600,
        tool_use_id=None,
        is_error=False,
    )
    long = short.model_copy(
        update={"source": _source("same"), "origin": "system", "text": "长" * 601}
    )
    items: list[Item] = [_call("same"), _result("same"), short, long]
    ask = _Script(_result_answer(""), '{"summary":"系统消息"}')
    made = _run(items, Digests(), _call_answer, ask)
    assert len(ask.prompts) == 2 and long.text in ask.prompts[1]
    path = tmp_path / "digests.jsonl"
    path.write_text("".join(d.model_dump_json() + "\n" for d in made))
    done = load_digests(path)
    assert done.result(short).summaries == [short.text]
    assert done.result(long).summaries == ["系统消息"]
    assert done.result(_result("same")).summaries == ["列出了文件"]
    assert render_items(items, 3, 4, done, []) == "【系统】\n系统消息"
    assert not _run(items, done, _Script(), _Script())


def test_a_large_notification_uses_the_result_chunker() -> None:
    notice = Observation(
        source=_source("n"),
        origin="task_notification",
        text="x" * (2 * PROMPT_BUDGET),
        tool_use_id=None,
        is_error=False,
    )
    digests = Digests()
    prompts: list[str] = []

    def result(prompt: str) -> str:
        prompts.append(prompt)
        return json.dumps({"summary": str(len(prompts))})

    _run([notice], digests, _Script(), result)
    assert len(prompts) >= 3
    assert all(len(p) < PROMPT_BUDGET and "任务通知" in p for p in prompts)
    assert sum(p.count("x") for p in prompts) == len(notice.text)
    assert digests.result(notice).summaries == [str(i + 1) for i in range(len(prompts))]


def test_result_compression_uses_the_correction_without_changing_the_proposal() -> None:
    call = _call("c1").model_copy(update={"name": "Write", "text": "Write:\ncontent: draft"})
    signal = UserSignal(
        source=_source("s"), signal="correction", text="Final: green", tool_use_id="c1"
    )
    calls = _Script(_call_answer("<调用>\nWrite:"))
    results = _Script(_result_answer(""))
    done = Digests()
    _run([call, signal, _result("c1")], done, calls, results)
    assert "green" not in calls.prompts[0]
    assert f"\n原文：\n{call.text}\n" in results.prompts[0]
    assert "<用户修改>\nFinal: green\n</用户修改>" in results.prompts[0]
    assert render_items([signal], 0, 1, done, []) == "【用户修改】\nFinal: green"


def test_relay_label_reaches_trajectory_compression_without_the_envelope() -> None:
    relay = Relay(via="plugin:telegram:telegram", sender="Sam", envelope="<channel hidden>")
    speech = _user("u", "start").model_copy(update={"relay": relay})
    rounds = _Script(_round_answer(""))
    summarize_trajectory(speech, ["step"], _reviewed(rounds), len, "demo")
    assert "用户，经 telegram 转达，发送者 Sam" in rounds.prompts[0]
    assert "start" in rounds.prompts[0] and "hidden" not in rounds.prompts[0]


def test_oversize_correction_stays_in_the_window_and_the_result_still_compresses() -> None:
    signal = UserSignal(
        source=_source("s"), signal="correction", text="a" * PROMPT_BUDGET, tool_use_id="c1"
    )
    results = _Script(_result_answer(""))
    done = Digests()
    _run([_call("c1"), signal, _result("c1")], done, _call_answer, results)
    assert "\n原文：\n" not in results.prompts[0]
    assert "有“原文”一栏时还给出调用原文" in compress.RESULT_SYSTEM_PROMPT
    assert "原文过长" in results.prompts[0]
    assert "c1" in done.results
    assert render_items([signal], 0, 1, done, []) == "【用户修改】\n" + signal.text


def _explicit(evidence: str) -> str:
    intent = {"text": "检查目录", "evidence": evidence, "explicit": True, "note": ""}
    return json.dumps({"intents": [intent], "targets": "ls"})


def test_parallel_calls_share_only_their_leading_thinking(tmp_path: Path) -> None:
    first = _call("one")
    second = _call("two").model_copy(update={"source": first.source})
    third = _call("three")
    items: list[Item] = [
        AIThinking(source=_source("a"), text="目的"),
        AIThinking(source=_source("b"), text="🔍检查目录"),
        first,
        second,
        third,
    ]
    calls = _Script(
        _explicit("目的…检查目录…command: ls"), _explicit("检查目录"), _explicit("Bash")
    )
    made = _run(items, Digests(), calls, _Script())
    assert (
        calls.prompts[:2]
        == [f"<思考>\n目的\n\n🔍检查目录\n</思考>\n\n<调用>\n{first.text}\n</调用>"] * 2
    )
    assert calls.prompts[2] == f"<调用>\n{third.text}\n</调用>"
    path = tmp_path / "digests.jsonl"
    path.write_text("".join(d.model_dump_json() + "\n" for d in made))
    done = load_digests(path)
    assert not _run(items, done, _Script(), _Script())
    stores = Stores(merged_file="demo", items=items)
    records = _assignments(items, {}, done, _new_then_first([]), stores=stores)
    assert [r.unit.tool_use_id for r in records] == ["one", "two", "three"]
    intents = [r.intents[0] for r in records]
    assert all(i.explicit for i in intents)
    assert intents[0].evidence == (
        Address(0, "r", 0, 2),
        Address(1, "r", 1, 5),
        Address(2, "r", 6, 17),
    )
    assert intents[1].evidence == (Address(1, "r", 1, 5),)
    assert intents[2].evidence == (Address(4, "r", 0, 4),)
    assert [stores.resolve(i.evidence) for i in intents] == [
        "目的…检查目录…command: ls",
        "检查目录",
        "Bash",
    ]
    assert len(stores.stores["T001"].spans) == 1


def test_overlong_thinking_preserves_tail_and_original_offsets() -> None:
    text = "不要引用开头 检查目录" + "长" * (PROMPT_BUDGET * 2) + "🔍检查目录"
    items: list[Item] = [
        AIThinking(source=_source("a"), text="earlier"),
        AIThinking(source=_source("b"), text=text),
        _call("tx"),
    ]
    prompts: list[str] = []

    def result(prompt: str) -> str:
        prompts.append(prompt)
        return '{"summary":"摘要"}'

    calls = _Script(_explicit("不要引用开头"), _explicit("检查目录"))
    done = Digests()
    _run(items, done, calls, result)
    prompt = calls.prompts[0]
    assert "earlier" not in prompt and "不要引用开头" not in prompt
    assert prompt.startswith("<思考>（太长，只保留末尾）")
    assert "🔍检查目录\n</思考>\n\n<调用>\nBash:" in prompt
    assert len(prompt) + len(compress.CALL_SYSTEM_PROMPT) <= PROMPT_BUDGET
    assert "回答没有通过检查" in calls.prompts[1]
    assert all("【AI 的思考】" in p for p in prompts)
    assert sum(p.count("长") for p in prompts) == text.count("长")
    assert len(prompts) == len(done.thinking["b"].summaries) >= 3
    (record,) = _assignments(items, {}, done, _new_then_first([]))
    assert record.intents[0].evidence == (Address(1, "r", len(text) - 4, len(text)),)


def test_thinking_keeps_its_own_digest_at_the_verbatim_boundary() -> None:
    items: list[Item] = [
        AIThinking(source=_source("same"), text="短" * 600),
        Observation(
            source=_source("same"), text="系统", origin="system", tool_use_id=None, is_error=False
        ),
        AIThinking(source=_source("end"), text="长" * 601),
    ]
    done = Digests()
    ask = _Script('{"summary":"想法"}')
    _run(items, done, _Script(), ask)
    assert len(ask.prompts) == 1 and "长" * 601 in ask.prompts[0]
    assert (
        render_items(items, 0, 3, done, [])
        == "【AI 的思考】\n" + "短" * 600 + "\n\n【系统】\n系统\n\n【AI 的思考】\n想法"
    )
    assert resolve_address(Address(2, "d", 0, 2), items, done, []) == "想法"
    assert resolve_address(Address(2, "r", 0, 2), items, done, []) == "长长"


def test_call_digest_and_extraction_accept_the_first_matching_source() -> None:
    items: list[Item] = [AIThinking(source=_source("a"), text="检查 Bash"), _call("t")]
    calls = _Script(_explicit("Bash\nBash:"), _explicit("Bash"), _explicit("检查 Bash"))
    done = Digests()
    _run(items, done, calls, _Script())
    assert len(calls.prompts) == 2 and "回答没有通过检查" in calls.prompts[1]
    (record,) = _assignments(items, {}, done, _new_then_first([]))
    assert record.intents[0].evidence == (Address(0, "r", 3, 7),)


@pytest.mark.parametrize(
    ("readme", "condition", "excluded"),
    [
        ("README.md", "timeline is unchanged", "before the extractor read AI thinking"),
        ("README.zh.md", "时间线不变", "尚未读取 AI 思考"),
    ],
)
def test_digest_copy_instructions_require_the_same_timeline(
    readme: str, condition: str, excluded: str
) -> None:
    paragraphs = (TOOL_ROOT / readme).read_text().split("\n\n")
    assert any(
        all(term in p for term in ("digests.jsonl", "calls.jsonl", condition, excluded))
        for p in paragraphs
    )


def test_thinking_shrinks_around_the_call_and_review() -> None:
    room = PROMPT_BUDGET - len(compress.CALL_SYSTEM_PROMPT) - 1000
    text = "Bash:" + "x" * (room - len("<调用>\nBash:\n</调用>"))
    call = _call("only").model_copy(update={"text": text})
    items: list[Item] = [AIThinking(source=_source("a"), text="目的" * 600), call]
    calls = _Script(_explicit("Bash"))
    done = Digests()
    _run(items, done, calls, _result_answer)
    assert calls.prompts[0].endswith(f"<调用>\n{text}\n</调用>")
    assert done.calls["only"].thinking_start > 0


def test_a_full_call_is_never_cut_to_make_space_for_a_review() -> None:
    room = PROMPT_BUDGET - len(compress.CALL_SYSTEM_PROMPT)
    text = "Bash:" + "x" * (room - len("<调用>\nBash:\n</调用>"))
    call = _call("only").model_copy(update={"text": text})
    calls = _Script(_explicit("Bash"))
    done = Digests()
    _run([AIThinking(source=_source("a"), text="目的"), call], done, calls, _Script())
    assert calls.prompts == [f"<调用>\n{text}\n</调用>"]
    assert done.calls["only"].purpose == "检查目录"
    assert done.calls["only"].review_reason == "review round has no room"
    assert done.calls["only"].thinking_start == 2


def test_a_full_call_without_a_valid_answer_still_fails() -> None:
    call = _call("big").model_copy(update={"text": "x" * PROMPT_BUDGET})
    with pytest.raises(LLMError, match="Tool call big"):
        _run([call], Digests(), _Script(), _Script())


def test_no_room_in_a_later_review_keeps_the_revision_and_its_reasons() -> None:
    from tests.test_settle import _revise

    room = PROMPT_BUDGET - len(compress.CALL_SYSTEM_PROMPT) - 800
    call = _call("big").model_copy(update={"text": "Bash:\n" + "x" * (room - 24)})
    answer = _intents_answer("<调用>\nBash:", "更新", "a" * 1000)
    review = _Script(_capped(_revise(answer)))
    digest = compress._compress_call([call], 0, Reviewable(ask=_call_answer, review=review), len)
    assert digest.purpose == "更新"
    assert digest.review_reason and "capped.jsonl" in digest.review_reason
    assert "review round has no room" in digest.review_reason


def _tokens(text: str) -> int:
    return (len(text) + 3) // 4


@pytest.mark.parametrize("reply_size", [6, 300, 1400])
@pytest.mark.parametrize(
    "call_size", [8, 512, 4000, 8000, 11000, 13000, 13500, 14000, 15000, 16500, 17000]
)
def test_summary_sizes(call_size: int, reply_size: int) -> None:
    call = _call("c").model_copy(update={"text": "Bash:\n" + "c" * (4 * call_size - 6)})
    assert _tokens(call.text) == call_size
    parts: list[str] = []
    summary = "s" * (4 * reply_size - len('{"summary":""}'))
    reply = json.dumps({"summary": summary}, separators=(",", ":"))
    assert _tokens(reply) == reply_size

    def checked(system: str, send: Ask) -> Ask:
        def ask(prompt: str) -> str:
            assert _tokens(system) + _tokens(prompt) <= PROMPT_BUDGET
            return send(prompt)

        return ask

    def model(system: str, send: Ask) -> Reviewable:
        return Reviewable(ask=checked(system, send), review=checked(system, _confirm))

    def result(prompt: str) -> str:
        label, part = prompt.split("<结果>", 1)[1].removesuffix("\n</结果>").split("\n", 1)
        if label:
            state = "最后一段" if len(part) + sum(map(len, parts)) == len(text) else "后面还有"
            assert label == f"（第 {len(parts) + 1} 段，{state}）"
        else:
            assert part == text
        parts.append(part)
        return reply

    calls = model(compress.CALL_SYSTEM_PROMPT, _call_answer)
    results = model(compress.RESULT_SYSTEM_PROMPT, result)
    for size in (
        100,
        1000,
        7999,
        8000,
        14_100,
        15_000,
        17_000,
        18_500,
        20_000,
        40_000,
        70_000,
        100_000,
    ):
        parts.clear()
        text = "abcd" * size
        item = _result("c").model_copy(update={"text": text})
        digests = compress._compress_pair(
            [call, item], 0, item, None, Digests(), calls, results, _tokens
        )
        assert "".join(parts) == text
        assert isinstance(digests[0], CallDigest)
        assert isinstance(digests[1], ResultDigest)
        assert digests[1].summaries == [summary] * len(parts)
        assert all(d.review_reason is None for d in digests)


def test_one_part_including_review_room_keeps_its_prompt_through_a_rejected_check() -> None:
    head = "<调用>\n意图：看目录\n原文：\nBash:\ncommand: ls\n</调用>\n\n"
    budget = PROMPT_BUDGET - len(compress.RESULT_SYSTEM_PROMPT)
    room = budget - len(head + "<结果>\n\n</结果>") - compress.REVIEW_ROOM
    text = "x" * room
    reply = '{"summary":"' + "s" * (ANSWER_ROOM - len('{"summary":""}')) + '"}'
    first = _Script(reply)
    ok = '{"problems":[],"answer":null}'
    review = _Script("!" * ANSWER_ROOM, ok, ok)
    result = compress._compress_result(
        _result("c").model_copy(update={"text": text}),
        head,
        Reviewable(ask=first, review=review),
        len,
    )
    assert first.prompts == [f"{head}<结果>\n{text}\n</结果>"]
    assert len(review.prompts) == 3 and all(len(p) <= budget for p in review.prompts)
    assert result.summaries == [json.loads(reply)["summary"]]


def test_earlier_summaries_keep_the_newest_quarter_and_count_omissions() -> None:
    prior = ["one" * 400, "two" * 400, "three" * 240, "four" * 300]
    shown = compress._earlier_summaries(prior, 2600, len)
    assert len(shown) <= 2600
    assert "更早的 2 段未显示" in shown
    assert "one" not in shown and "two" not in shown
    assert "\n".join(prior[2:]) in shown
    assert "更早的 4 段未显示" in compress._earlier_summaries(prior, 250, len)
