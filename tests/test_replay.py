from __future__ import annotations

import base64
import json
import os
import re
import shutil
import zlib
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path

import attrs
import pytest

from intent_aligner import extract, llm
from intent_aligner.compress import compress_conversation
from intent_aligner.corpus import TOOL_ROOT
from intent_aligner.evidence import Address
from intent_aligner.extract import header_block, into_stores
from intent_aligner.intent import Intent
from intent_aligner.join import build_join, load_block, seam_window
from intent_aligner.live import Snapshots
from intent_aligner.llm import LLM_HOME
from intent_aligner.packing import CALL_BLOCK, LINE_CHUNK, pack
from intent_aligner.replay import (
    RULE_SOURCES,
    Call,
    Conversation,
    Exchange,
    Page,
    Run,
    ask_rules,
    build_page,
    graph_changes,
    graph_view,
    judge,
    logged_calls,
    parse_run,
    read_exchange,
)
from intent_aligner.saved_run import CUT_FILE, Cut, SavedRunMismatch
from intent_aligner.segment import MessageSegments, Segment
from intent_aligner.units import claude_units
from intent_aligner.window import (
    CallDigest,
    Digests,
    PushedDigest,
    ResultDigest,
    ThinkingDigest,
    load_digests,
)
from tests.test_claude_capture import _assistant, _text, _thinking
from tests.test_claude_capture import _call as _tool_call
from tests.test_claude_capture import _result as _tool_result
from tests.test_compress import _explicit
from tests.test_extract import _assignments, _new_then_first, _rule_answer
from tests.test_live import check_browser, make_run, rendered, unpack_page
from tests.test_segment import _answer, _reviewed, _Script
from tests.test_units import _attachment, _claude_user, _system, _write

SOL_RUN = Path(
    os.environ.get("INTENT_ALIGNER_CODEX_RUN", str(TOOL_ROOT / "corpus/results/demo-codex"))
)
T0 = datetime(2026, 11, 8, 19, 0, tzinfo=UTC)


def _call(subject: str, prompt: str, minute: int, error: str | None = None) -> Call:
    exchange = Exchange(
        path=Path(f"/x/{minute}.jsonl"),
        model="m",
        system="s",
        prompt=prompt,
        schema=None,
        reply="{}",
        reasoning=None,
        usage={},
        finish="stop" if error is None else error,
        request={},
        ended=T0 + timedelta(minutes=minute),
    )
    return Call(
        stage="L1", ask="call", subject=subject, started=None, exchange=exchange, error=error
    )


def _empty() -> Conversation:
    return Conversation(
        items=[],
        start=0,
        digests=Digests(),
        segments={},
        assignments=[],
        compressions=[],
        steps=[],
        assigned=[],
        window_rounds=2,
    )


def test_retry_rejects_the_attempt_before_it_with_its_feedback() -> None:
    calls = [_call("tool:a", "P", 0), _call("tool:a", "P\n\n你上一次的回答不符合要求", 1)]
    got = [(a.attempt, a.verdict, a.reason, a.feedback_length) for a in judge(calls, _empty())]
    expected = [
        (1, "rejected", "你上一次的回答不符合要求", 0),
        (2, "accepted", "", len("\n\n你上一次的回答不符合要求")),
    ]
    assert got == expected, f"{got!r} vs {expected!r}"


def test_question_asked_again_from_scratch_fails_the_earlier_one() -> None:
    calls = [_call("tool:a", "P", 0), _call("tool:b", "P", 1), _call("tool:a", "P", 2)]
    got = [(a.subject, a.verdict) for a in judge(calls, _empty())]
    expected = [("tool:a", "failed"), ("tool:b", "accepted"), ("tool:a", "accepted")]
    assert got == expected, f"{got!r} vs {expected!r}"


def test_a_shorter_window_identifies_a_restart_in_older_journals() -> None:
    calls = [
        attrs.evolve(_call("unit:0", prompt, i), stage="LOOP", ask="topic")
        for i, prompt in enumerate(("longer window", "shorter window"))
    ]
    assert [a.verdict for a in judge(calls, _empty())] == ["failed", "accepted"]


def test_window_counts_only_the_contiguous_rounds_before_a_message() -> None:
    from intent_aligner.window import round_entry
    from tests.test_window import _user

    items = [_user(key, key) for key in ("first", "second", "third", "current")]
    conversation = attrs.evolve(_empty(), items=items)
    calls = []
    for i, previous in enumerate((items[:3], items[2:3], items[:2])):
        window = "\n".join(round_entry(item, conversation.digests) for item in previous)
        call = _call("message:current:0", f"<此前的对话>\n{window}\n</此前的对话>", i)
        calls.append(attrs.evolve(call, stage="SEG", ask="segment"))
    assert [(a.window_seen, a.window_limit) for a in judge(calls, conversation)] == [
        (["second", "third"], 2),
        (["third"], 2),
        ([], 2),
    ]


@pytest.mark.parametrize("cut", [False, True])
@pytest.mark.parametrize("expand_again", [False, True])
def test_restarted_question_abandons_all_expansion_and_review_rounds(
    cut: bool, expand_again: bool
) -> None:
    from intent_aligner.llm import CallTurn

    calls: list[Call] = []

    def add(ask: str, question: str, number: int, decision: str, window: str) -> None:
        turn = CallTurn(
            question=question, number=number, attempt=1, tail_length=0, feedback_length=0
        )
        prompt = f"<此前的对话>\n{window}\n</此前的对话>\n\n<header>\n{{}}\n</header>"
        calls.append(
            attrs.evolve(
                _call("unit:0", prompt, len(calls)),
                ask=ask,
                stage="LOOP",
                turn=turn,
                decision=decision,
            )
        )

    add("expand_T", "first expansion", 1, "answer", "old")
    add("expand_T", "first expansion", 2, "answer", "old")
    add("topic", "first answer", 1, "answer", "old")
    add("review_topic", "first answer", 2, "revised", "old")
    add("review_topic", "first answer", 3, "confirmed", "old")
    window = "shorter" if cut else "old"
    if expand_again:
        add("expand_T", "new expansion", 1, "answer", window)
    add("topic", "new answer", 1, "answer", window)
    add("review_topic", "new answer", 2, "confirmed", window)
    add("review_topic", "new answer", 3, "confirmed", window)
    attempts = judge(calls, _empty())
    assert all(a.verdict == "failed" and a.superseded for a in attempts[:5])
    assert all("没有被保留" in a.reason for a in attempts[:5])
    assert all(not a.superseded for a in attempts[5:])
    assert [a.verdict for a in attempts[-3:]] == ["accepted", "confirmed", "confirmed"]


@pytest.mark.parametrize(
    ("ask", "first", "second"),
    [
        ("standing", {"standing": {"nodes": {"R001": {}}}}, {"standing": {"nodes": {"R002": {}}}}),
        ("registry", {"candidates": ["R001"]}, {"candidates": ["R002"]}),
        ("tool_intent", {"candidates": ["L001"]}, {"candidates": ["L002"]}),
        ("outcome", {"aggregate": "G001"}, {"aggregate": "G002"}),
    ],
)
def test_a_separate_batch_or_aggregate_is_not_a_restart(
    ask: str, first: dict[str, object], second: dict[str, object]
) -> None:
    from intent_aligner.llm import CallTurn

    calls = [
        attrs.evolve(
            _call("unit:0", header_block(header), i),
            ask=ask,
            stage="LOOP",
            decision="answer",
            turn=CallTurn(question=str(i), number=1, attempt=1, tail_length=0, feedback_length=0),
        )
        for i, header in enumerate((first, second))
    ]
    assert [a.verdict for a in judge(calls, _empty())] == ["accepted", "accepted"]


def test_keyboard_interrupt_has_no_finish_record_and_replays_as_interrupted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from intent_aligner import llm
    from intent_aligner.settle import Reviewable

    run = parse_run(make_run(tmp_path / "demo"))
    log = llm.CallLog(path=run.extract / llm.CALLS_FILE)

    def interrupted(call: llm.LLMCall) -> llm.LLMReply:
        raise KeyboardInterrupt

    monkeypatch.setattr(llm, "complete", interrupted)
    monkeypatch.setattr(llm, "producer_identity", lambda pid: None)
    ask = llm.asker("codex", "demo", "low", "s", {}, False, log, "topic")
    token = llm.CALL_SUBJECT.set("unit:0")
    try:
        with pytest.raises(KeyboardInterrupt):
            Reviewable(ask=ask, review=ask).settle(str, str, 1)
    finally:
        llm.CALL_SUBJECT.reset(token)
    (event,) = log.path.read_text().splitlines()
    assert json.loads(event)["event"] == "started"
    (attempt,) = judge(logged_calls(run), _empty())
    assert attempt.verdict == "interrupted"


def test_only_the_accepted_attempt_of_an_answered_question_is_not_superseded() -> None:
    calls = [
        _call("tool:a", "P", 0, error="The thinking reached the cap"),
        _call("tool:a", "P", 1),
        _call("tool:a", "P\n\n你上一次的回答不符合要求", 2),
        _call("tool:b", "P", 3, error="The thinking reached the cap"),
        _call("tool:b", "P", 4, error="The thinking reached the cap"),
    ]
    got = [(a.subject, a.verdict, a.superseded) for a in judge(calls, _empty())]
    expected = [
        ("tool:a", "failed", True),
        ("tool:a", "rejected", True),
        ("tool:a", "accepted", False),
        ("tool:b", "failed", False),
        ("tool:b", "failed", False),
    ]
    assert got == expected, f"{got!r} vs {expected!r}"


def test_errored_call_fails() -> None:
    got = [a.verdict for a in judge([_call("tool:a", "P", 0, error="HTTP 500")], _empty())]
    assert got == ["failed"], got


needs_sol = pytest.mark.skipif(
    not (SOL_RUN / "run.sh").exists() or not (LLM_HOME / "codex").exists(),
    reason="set INTENT_ALIGNER_CODEX_RUN to a local run with codex transcripts",
)


@needs_sol
def test_run_sh_names_the_runs_files() -> None:
    run = parse_run(SOL_RUN)
    assert run.merged.is_file() and run.merged.suffix == ".jsonl"
    got = (run.backend, run.model, run.digests, run.extract)
    expected = (
        "codex",
        "gpt-6.1-sol",
        SOL_RUN / "digests.jsonl",
        SOL_RUN / "extract",
    )
    assert got == expected, f"{got!r} vs {expected!r}"


@needs_sol
def test_old_run_matches_every_call_its_records_account_for() -> None:
    run = parse_run(SOL_RUN)
    page = build_page(run)
    # digests.jsonl and assignments.jsonl miss L1 retries and a call cut off by a restart
    # before its unit was written, so the calls.jsonl files are what accounts for every call.
    expected = Counter(
        json.loads(line)["ask"]
        for path in (run.digests.with_name("calls.jsonl"), run.extract / "calls.jsonl")
        for line in path.read_text().splitlines()
    )
    got = Counter(c.ask for c in page.calls)
    assert got == expected, f"{got!r} vs {expected!r}"


def test_every_ask_has_retry_feedback_and_parsed_asks_have_checks() -> None:
    no_checks = {"round", *(a for a in RULE_SOURCES if a.startswith("expand_"))}
    got = {
        ask: (
            any(r.kind == "feedback" for r in ask_rules(ask)),
            any(r.kind == "check" for r in ask_rules(ask)),
        )
        for ask in RULE_SOURCES
    }
    expected = {ask: (True, ask not in no_checks) for ask in RULE_SOURCES}
    assert got == expected, f"{got!r} vs {expected!r}"


@needs_sol
def test_window_reports_the_rounds_really_sent() -> None:
    page = build_page(parse_run(SOL_RUN))
    windowed = [c for c in page.calls if c.window_seen is not None]
    assert windowed, "no call of the run has a window"
    bad = [
        c.subject
        for c in windowed
        if not min(1, c.window_limit) <= len(c.window_seen or []) <= c.window_limit
    ]
    assert bad == [], bad


@needs_sol
def test_needs_review_units_have_a_route_with_their_unsent_steps() -> None:
    page = build_page(parse_run(SOL_RUN))
    units = [j for j in page.jobs if j.stage == "LOOP"]
    wrong = [
        j.id
        for j in units
        if bool(j.route) != bool((j.record["assignment"] or {}).get("needs_review"))
    ]
    assert wrong == [], wrong


def test_codex_reasoning_summaries_are_read_from_the_transcript(tmp_path: Path) -> None:
    events = [
        {"type": "request", "model": "m", "system_prompt": "s", "prompt": "p"},
        {"type": "item.completed", "item": {"type": "reasoning", "text": "甲"}},
        {"type": "item.completed", "item": {"type": "reasoning", "text": "乙"}},
        {"type": "item.completed", "item": {"type": "agent_message", "text": "{}"}},
    ]
    path = tmp_path / "t.jsonl"
    path.write_text("\n".join(json.dumps(e) for e in events), encoding="utf-8")
    exchange = read_exchange(path)
    assert exchange is not None and exchange.reasoning == "甲\n\n乙", exchange


@needs_sol
def test_graph_changes_add_up_to_the_final_graphs() -> None:
    run = parse_run(SOL_RUN)
    conversation = Conversation.load(run)
    stores = conversation.empty_stores(run)
    initial = graph_view(stores, stores.standing.graph, "standing")
    nodes: dict[str | None, dict[str, object]] = {"standing": initial.nodes}
    edges: dict[str | None, list[object]] = {"standing": list(initial.edges)}
    for change in graph_changes(run, conversation):
        topic_nodes = nodes.setdefault(change.topic, {})
        for removed in change.removed:
            del topic_nodes[removed]
        topic_nodes.update(change.nodes)
        kept = [e for e in edges.get(change.topic, []) if e not in change.removed_edges]
        edges[change.topic] = kept + change.edges
    for step, record in conversation.assigned:
        into_stores(stores, step, record)
    graphs = {
        topic: graph_view(stores, store.meta.graph, topic).model_dump(mode="json")
        for topic, store in stores.stores.items()
    }
    graphs["standing"] = graph_view(stores, stores.standing.graph, "standing").model_dump(
        mode="json"
    )
    if stores.system_messages:
        messages = {
            key: n.model_dump(mode="json", exclude_none=True)
            for key, n in stores.system_messages.items()
        }
        outcomes = []
        for graph in graphs.values():
            moved = [
                e for e in graph["edges"] if e["from"] in messages and e["relation"] != "triggers"
            ]
            outcomes.extend(moved)
            graph["edges"] = [e for e in graph["edges"] if e not in moved]
        graphs["system"] = {"nodes": messages, "edges": outcomes}
    # Replay appends a replaced edge where the store keeps its place; order is not drawn.
    got = {topic: (nodes[topic], sorted(map(_flat, edges[topic]))) for topic in nodes}
    expected = {topic: (g["nodes"], sorted(map(_flat, g["edges"]))) for topic, g in graphs.items()}
    assert got == expected, f"{got!r} vs {expected!r}"


def _flat(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


QWEN_RUN = Path(
    os.environ.get("INTENT_ALIGNER_HIVE_RUN", str(TOOL_ROOT / "corpus/results/demo-hive"))
)


def _run_sh(directory: Path, digests: Path, segments: Path) -> Path:
    directory.mkdir()
    (directory / "run.sh").write_text(
        f"$PY -m intent_aligner.extract {TOOL_ROOT}/corpus/merged/claude-demo.jsonl "
        f"--digests {digests} --segments {segments} "
        f"--backend hive --model deployment/local-model --out {directory}/extract\n",
        encoding="utf-8",
    )
    return directory


def test_a_run_before_its_first_call_has_no_calls(tmp_path: Path) -> None:
    run_dir = tmp_path / "new"
    run = parse_run(_run_sh(run_dir, run_dir / "digests.jsonl", run_dir / "segments.jsonl"))
    (run_dir / "digests.jsonl").write_text("", encoding="utf-8")

    assert logged_calls(run) == [], logged_calls(run)


@pytest.mark.skipif(
    not (QWEN_RUN / "extract" / "calls.jsonl").exists() or not (LLM_HOME / "hive").exists(),
    reason="set INTENT_ALIGNER_HIVE_RUN to a local run with hive transcripts",
)
def test_reused_digests_and_segments_bring_their_calls(tmp_path: Path) -> None:
    run = parse_run(
        _run_sh(tmp_path / "reuse", QWEN_RUN / "digests.jsonl", QWEN_RUN / "segments.jsonl")
    )
    calls = logged_calls(run)

    assert calls is not None
    stages = Counter(c.stage for c in calls)
    assert set(stages) == {"L1", "SEG"}, stages
    assert all(c.origin == str(QWEN_RUN) for c in calls), {c.origin for c in calls}


@pytest.mark.parametrize("subject,ask", [("unit:0", "expand_T"), ("message:u:2", "expand_SEG")])
def test_gave_up_is_scoped_to_the_attempted_round_and_its_unit(subject: str, ask: str) -> None:
    from attrs import evolve

    from intent_aligner.replay import _expansion_gave_up
    from intent_aligner.saved_run import Assignment, UnitRef
    from intent_aligner.segment import Segment

    reason = f"call {ask[7:]} expansion round 2 gave no valid answer: invalid JSON"
    convo = evolve(
        _empty(),
        assignments=[
            Assignment(
                unit=UnitRef(kind="user_segment", uuid="u"),
                topic=None,
                attempts=0,
                capped_reviews=[reason],
            )
        ],
        segments={
            "u": [
                Segment(start=2, end=3, text="x", intents=[], attempts=1, capped_reviews=[reason])
            ]
        },
    )
    call = evolve(
        _call(subject, "这是第 2 轮。上一轮展开的编号：无。", 0),
        ask=ask,
        stage="SEG" if ask == "expand_SEG" else "LOOP",
    )
    assert _expansion_gave_up(call, convo) == reason
    feedback = "\n\n你上一次的回答包含无效字符串：\n这是第 99 轮。上一轮展开的编号：无。"
    retry = evolve(
        call,
        exchange=evolve(
            call.exchange, prompt=call.exchange.prompt + feedback, ended=T0 + timedelta(minutes=1)
        ),
    )
    attempts = judge([call, retry], convo)
    assert attempts[1].reason == reason
    assert [a.expansion_round for a in attempts] == [2, 2]

    other = evolve(
        call, exchange=evolve(call.exchange, prompt="这是第 1 轮。上一轮展开的编号：无。")
    )
    assert _expansion_gave_up(other, convo) is None


def test_tool_output_quoting_a_header_is_preserved_verbatim() -> None:
    for quoted in ('{"graphs":{}}', "a note on the format"):
        prompt = "<结果>\ncommand output\n\n<header>\n" + quoted + "\n</header>\n</结果>"
        (attempt,) = judge([_call("tool:a", prompt, 0)], _empty())
        assert attempt.header_range is None and attempt.graph_size is None
        assert attempt.prompt == prompt


def test_capped_attempt_actually_adopted_by_pipeline() -> None:
    from intent_aligner.window import ResultDigest

    capped = "The thinking reached the cap"
    calls = [_call("tool:a", "P", i, error) for i, error in enumerate([capped, capped, None])]
    convo = _empty()
    convo.digests.add(
        ResultDigest(
            tool_use_id="a",
            summaries=["adopted"],
            review_reason="the last capped answer is kept, see /x/1.jsonl",
        )
    )
    got = judge(calls, convo)
    assert [(a.attempt, a.verdict, a.superseded) for a in got] == [
        (1, "failed", True),
        (2, "accepted", False),
        (3, "rejected", True),
    ]
    assert all(a.feedback_length == 0 for a in got)


def _capped_call(subject: str, prompt: str, minute: int) -> Call:
    from attrs import evolve

    call = _call(subject, prompt, minute, "The thinking reached the 100-token cap")
    exchange = evolve(
        call.exchange,
        usage={"input_tokens": 10, "output_tokens": 102, "reasoning_output_tokens": 100},
        request={"body": {"reasoning_budget_tokens": 100}},
    )
    return evolve(call, exchange=exchange)


def test_a_capped_call_whose_answer_was_kept_is_accepted() -> None:
    (attempt,) = judge([_capped_call("tool:a", "P", 0)], _empty())

    assert (attempt.verdict, attempt.thinking_capped) == ("accepted", True), attempt


def test_a_capped_call_is_rejected_when_its_answer_drew_feedback_and_failed_when_asked_again_unchanged() -> (
    None
):
    fed_back = judge(
        [_capped_call("tool:a", "P", 0), _call("tool:a", "P\n\n你上一次的回答不符合要求", 1)],
        _empty(),
    )
    asked_again = judge([_capped_call("tool:a", "P", 0), _call("tool:a", "P", 1)], _empty())

    assert [a.verdict for a in fed_back] == ["rejected", "accepted"], fed_back
    assert [a.verdict for a in asked_again] == ["failed", "accepted"], asked_again


def test_the_json_check_follows_the_reply_and_its_schema_not_the_verdict() -> None:
    from attrs import evolve

    schema = {"type": "object", "properties": {"need": {"type": "array"}}, "required": ["need"]}

    def answered(reply: str) -> bool | None:
        call = _call("tool:a", "P", 0)
        (attempt,) = judge(
            [evolve(call, exchange=evolve(call.exchange, reply=reply, schema=schema))], _empty()
        )
        return attempt.answer_conforms

    got = [answered('{"need": []}'), answered('{"need": 1}'), answered("{need")]
    assert got == [True, False, False], got
    rejected = judge(
        [_call("tool:a", "P", 0), _call("tool:a", "P\n\n你上一次的回答有问题", 1)], _empty()
    )
    assert (rejected[0].verdict, rejected[0].answer_conforms) == ("rejected", True), rejected[0]


@pytest.fixture
def system_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    directory = make_run(tmp_path / "demo")
    path = _write(
        directory,
        _attachment("instructions", "rules", files=[{"path": "Demo.md", "content": "Check."}]),
        _claude_user("u", "Go."),
        _attachment("invoked_skills", "skill", skills=[{"name": "demo", "content": "Run."}]),
        _system("scheduled_task_fire", "push", content="ready"),
        {
            "type": "assistant",
            "uuid": "a",
            "sessionId": "s",
            "timestamp": "2026-01-01T00:00:00Z",
            "message": {"model": "demo", "content": [{"type": "text", "text": "Done."}]},
        },
        name="claude-demo.jsonl",
    )
    items = list(claude_units(path))
    push = PushedDigest(uuid="push", summaries=["ready"])
    (directory / "digests.jsonl").write_text(push.model_dump_json() + "\n")
    trigger = '{"edges":[{"from":"O001","to":"I002","relation":"triggers","evidence":"ready"}]}'
    c = _Script('{"edges":[]}', trigger)
    segments: dict[str, list[Segment]] = {}
    records = _assignments(
        items,
        segments,
        Digests(pushed={"push": push}),
        _new_then_first([]),
        segment=_Script(*map(_answer, ["Go.", "Done."])),
        rule_segment=_Script(*map(_rule_answer, ["Check.", "Run."])),
        outcome_summary=_Script(
            '{"outcomes":[{"target":"I001","relation":"satisfies"}],"summary":"Ready."}'
        ),
        relation=c,
    )
    (directory / "segments.jsonl").write_text(
        "".join(
            MessageSegments(uuid=k, segments=v).model_dump_json() + "\n"
            for k, v in segments.items()
            if v
        )
    )
    (directory / "extract" / "assignments.jsonl").write_text(
        "".join(a.model_dump_json() + "\n" for a in records)
    )
    call = _call("unit:4", c.prompts[-1], 0)
    logged = attrs.evolve(
        call, stage="LOOP", ask="relation", exchange=attrs.evolve(call.exchange, reply=trigger)
    )
    monkeypatch.setattr("intent_aligner.replay.logged_calls", lambda _: [logged])
    return directory


def test_replay_and_join_keep_rules_in_graphs_and_out_of_rounds(system_run: Path) -> None:
    page = build_page(parse_run(system_run))
    assert [(j.speaker, j.column) for j in page.jobs if j.stage == "SEG"] == [
        ("系统", 0),
        ("用户", 1),
        ("系统", 1),
        ("AI", 2),
    ]
    assert [j.id for j in page.jobs if j.stage == "L1"] == ["push:push"]
    assert page.graphs[3].topic == "system"
    assert page.graphs[3].nodes["O001"]["origin"] == "system"
    assert "done_when_said" not in page.graphs[1].nodes["I001"]
    assert page.graphs[4].topic == "T001"
    assert [[(e["relation"], e["to"]) for e in g.edges] for g in page.graphs[3:]] == [
        [("satisfies", "I001")],
        [("triggers", "I002")],
    ]
    loaded = load_block(system_run)
    assert list(loaded.block.system_messages) == ["O001"]
    assert list(loaded.block.topics) == ["T001"]
    assert "O001" not in loaded.block.topics["T001"].nodes
    assert [e["from"] for e in loaded.block.topics["T001"].edges] == ["O001", "O001"]
    assert loaded.block.intent_candidates == {
        "user": ["I001"],
        "ai": ["I002"],
    }
    assert [e.text for e in seam_window(loaded, loaded)] == [
        "【AI】\nDone.",
        "【用户】\nGo.",
        "【系统】\nready",
    ]


def test_browser_system_message_closes_an_intent_across_boxes(
    system_run: Path, tmp_path: Path
) -> None:
    check_browser(
        tmp_path,
        rendered(build_page(parse_run(system_run))),
        """<script>
    try {
      const byId = id => document.getElementById(id);
      const show = selector => document.querySelector("#dag "+selector).dispatchEvent(new MouseEvent("click",{bubbles:true}));
      show('rect.node[data-id="unit:3"]');
      const cy = byId("bench")._cyreg.cy, get = id => cy.getElementById(id);
      const cssVar = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
      if (!byId("unit").textContent.includes("系统消息，不属于任何 topic")) throw Error("place");
      function check(count) {
        const box = get("O001").parent();
        if (box.data("label") !== "系统消息" || box.parent().length || get("I001").parent().id() !== "topic:T001") throw Error("boxes");
        if (cy.nodes().filter(n => n.data("kind") === "M").length !== 1 || cy.edges().length !== count) throw Error("duplicate");
        if (get("O001").data("color") !== cssVar("--M") || cssVar("--M") === cssVar("--O")) throw Error("color");
        if (!get("I001").hasClass("done") || !get("O001").edgesTo(get("I001")).length) throw Error("outcome");
      }
      check(1);
      show('rect[data-call="0"]');
      check(2);
      byId("next").click();
      check(2);
      get("O001").edgesTo(get("I002")).emit("tap");
      if (!byId("gnote").textContent.includes("unit:4")) throw Error("trigger history");
      document.body.dataset.testResult="ok";
    } catch(e) { document.body.dataset.testResult=String(e); }
    </script>""",
    )


def test_browser_join_has_a_separate_system_box_per_block(system_run: Path, tmp_path: Path) -> None:
    from intent_aligner.join import render as render_join

    page = build_join(system_run, _other_session(system_run, tmp_path))
    assert page.frames[0].note.count("有 1 个 topic") == 2
    check_browser(
        tmp_path,
        render_join(page),
        """<script>
    try {
      const cy=document.getElementById("bench")._cyreg.cy;
      for (const key of ["earlier","later"]) {
        const boxes=cy.getElementById(key).children().filter(n => n.data("label") === "系统消息");
        const message=cy.getElementById(key+":O001"), intent=cy.getElementById(key+":I001");
        if (boxes.length!==1 || !boxes.children().same(message) || !message.edgesTo(intent).length) throw Error(key);
        if (message.data("color") !== cssVar("--M") || cssVar("--M") === cssVar("--O")) throw Error("color");
      }
      document.body.dataset.testResult="ok";
    } catch(e) { document.body.dataset.testResult=String(e); }
    </script>""",
    )


def test_browser_replay_and_join_draw_only_connected_system_messages(
    system_run: Path, tmp_path: Path
) -> None:
    from intent_aligner.join import render as render_join

    replay = build_page(parse_run(system_run))
    bare = [g.model_copy(update={"edges": []}) for g in replay.graphs]
    joined = build_join(system_run, _other_session(system_run, tmp_path))
    topics = {k: g.model_copy(update={"edges": []}) for k, g in joined.earlier.topics.items()}
    earlier = joined.earlier.model_copy(update={"topics": topics})
    check = """<script>
    try {
      const byId = id => document.getElementById(id), cy = byId("bench")._cyreg.cy;
      byId("slider").value = byId("slider").max; byId("slider").dispatchEvent(new Event("input"));
      const drawn = cy.nodes().filter(n => n.data("kind") === "M").map(n => n.id()).join();
      const boxes = cy.nodes().filter(n => n.data("label") === "系统消息").length;
      const listed = [...byId("messages").children].map(x => x.textContent.split(" · ").at(-1)).join();
      const got = [drawn, boxes, listed, byId("gtitle").textContent.includes("1 条系统消息没有连接")].join("|");
      document.body.dataset.testResult = got === "EXPECTED" ? "ok" : got;
    } catch(e) { document.body.dataset.testResult=String(e); }
    </script>"""
    check_browser(
        tmp_path,
        rendered(replay.model_copy(update={"graphs": bare})),
        check.replace("EXPECTED", "|0|未连接|true"),
    )
    check_browser(
        tmp_path,
        render_join(joined.model_copy(update={"earlier": earlier})),
        check.replace("EXPECTED", "later:O001|1|未连接,已连接|true"),
    )


@pytest.mark.parametrize("joined", [False, True])
def test_browser_checkboxes_hide_and_restore_rules_and_messages(
    system_run: Path, tmp_path: Path, joined: bool
) -> None:
    from intent_aligner.join import render as render_join

    page = build_page(parse_run(system_run))
    link = {"from": "I001", "to": "R001", "relation": "serves", "quote": "Go."}
    last = page.graphs[-1]
    linked = last.model_copy(update={"edges": [*last.edges, link]})
    page = page.model_copy(update={"graphs": [*page.graphs[:-1], linked]})
    pair = build_join(system_run, _other_session(system_run, tmp_path))
    topic = pair.earlier.topics["T001"]
    topics = {"T001": topic.model_copy(update={"edges": [*topic.edges, link]})}
    pair = pair.model_copy(update={"earlier": pair.earlier.model_copy(update={"topics": topics})})
    check_browser(
        tmp_path,
        render_join(pair) if joined else rendered(page),
        """<script>
    try {
      const byId = id => document.getElementById(id), cy = byId("bench")._cyreg.cy;
      byId("slider").value = byId("slider").max; byId("slider").dispatchEvent(new Event("input"));
      const drawn = kind => cy.nodes().filter(n => n.data("kind") === kind).length;
      const edges = () => cy.edges().length;
      const all = edges(), messages = drawn("M"), title = byId("gtitle").textContent;
      const listed = byId("standing").children.length;
      if (drawn("S") !== 1 || !messages) throw Error("start " + drawn("S") + " " + messages);
      byId("show-standing").click();
      if (drawn("S") || drawn("M") !== messages || edges() !== all - 1) throw Error("rules");
      byId("show-messages").click();
      if (drawn("M") || edges() >= all - 1 || !drawn("I")) throw Error("messages");
      if (byId("gtitle").textContent === title || byId("standing").children.length !== listed) throw Error("title");
      if (document.activeElement.type === "checkbox") throw Error("focus");
      const place = () => JSON.stringify(cy.nodes().filter(n => n.data("kind")).map(n => [n.id(), n.position()]).sort());
      byId("relayout").click();
      byId("show-standing").click(); byId("show-messages").click();
      const restored = place();
      byId("relayout").click();
      if (place() !== restored) throw Error("place");
      if (drawn("S") !== 1 || drawn("M") !== messages || edges() !== all) throw Error("restore");
      if (byId("gtitle").textContent !== title) throw Error("title restore");
      document.body.dataset.testResult = "ok";
    } catch(e) { document.body.dataset.testResult=String(e); }
    </script>""",
    )


def test_relay_envelope_is_available_separately_on_segment_and_loop_jobs(tmp_path: Path) -> None:
    directory = make_run(tmp_path / "relay")
    tag = '<channel source="telegram" user="Kai" chat_id="private">'
    _write(directory, _claude_user("u", tag + "Go.</channel>"), name="claude-demo.jsonl")
    part = Segment(start=0, end=3, text="Go.", intents=[], attempts=1)
    (directory / "segments.jsonl").write_text(
        MessageSegments(uuid="u", segments=[part]).model_dump_json() + "\n"
    )
    page = build_page(parse_run(directory))
    seg, loop = page.jobs
    assert seg.speaker == "用户，经 telegram 转达，发送者 Kai"
    assert seg.text == "Go." and seg.speaker in loop.text
    assert seg.envelope == loop.envelope == tag
    assert "private" not in loop.text and "private" not in seg.text


def test_empty_bridge_has_details_but_no_segment(tmp_path: Path) -> None:
    directory = make_run(tmp_path / "empty")
    envelope = "<bridge_context>\nsender_id: 8\n</bridge_context>"
    _write(directory, _claude_user("u", envelope + "\n\n"), name="claude-demo.jsonl")
    page = build_page(parse_run(directory))
    assert page.jobs == []
    assert page.empty_relays == {1: ("用户，经 bridge 转达，发送者 8", envelope)}


def test_correction_in_replay_has_its_own_label_and_marks_the_aggregate(tmp_path: Path) -> None:
    directory = make_run(tmp_path / "correction")
    path = _write(
        directory,
        _tool_call("Write", content="draft"),
        _tool_result("saved", toolUseResult={"content": "final", "userModified": True}),
        name="claude-demo.jsonl",
    )
    call = CallDigest(
        tool_use_id="tx",
        intents=[Intent(text="Write a draft", evidence="draft", explicit=True, note="")],
        targets="draft",
    )
    result = ResultDigest(tool_use_id="tx", summaries=["saved"])
    digests = Digests(calls={"tx": call}, results={"tx": result})
    (directory / "digests.jsonl").write_text(
        call.model_dump_json() + "\n" + result.model_dump_json() + "\n"
    )
    records = _assignments(list(claude_units(path)), {}, digests, _new_then_first([]))
    (directory / "extract" / "assignments.jsonl").write_text(
        "".join(a.model_dump_json() + "\n" for a in records)
    )
    page = build_page(parse_run(directory))
    correction = next(job for job in page.jobs if job.id == "unit:1")
    assert correction.label == "用户修改" and "Final: final" in correction.text
    assert page.graphs[1].nodes["G001"]["approved_tool_use_ids"] == ["tx"]


def test_replay_links_raw_and_digest_evidence_to_the_thinking_timeline(tmp_path: Path) -> None:
    directory = make_run(tmp_path / "thinking")
    why = "🧪<验证>文件"
    before_speech = "长" * 601
    path = _write(
        directory,
        _assistant(
            _thinking(why),
            {"type": "tool_use", "id": "read", "name": "Read", "input": {}},
            _thinking(before_speech),
            _text("Done."),
            _thinking("末尾"),
        ),
        name="claude-demo.jsonl",
    )
    items = list(claude_units(path))
    digests = Digests()
    made = compress_conversation(
        items,
        digests,
        _reviewed(_Script(_explicit("验证"))),
        _reviewed(_Script('{"summary":"🔍得出结论"}')),
        len,
        1,
    )
    (directory / "digests.jsonl").write_text("".join(d.model_dump_json() + "\n" for d in made))
    segments: dict[str, list[Segment]] = {}
    edge = {"from": "I001", "to": "G001", "relation": "serves", "evidence": "得出结论"}
    records = _assignments(
        items,
        segments,
        digests,
        _new_then_first([]),
        segment=_Script(_rule_answer("Done.")),
        relation=_Script('{"edges":[]}', json.dumps({"edges": [edge]})),
    )
    (directory / "segments.jsonl").write_text(
        MessageSegments(uuid="a", segments=segments["a"]).model_dump_json() + "\n"
    )
    (directory / "extract" / "assignments.jsonl").write_text(
        "".join(a.model_dump_json() + "\n" for a in records)
    )
    page = build_page(parse_run(directory))
    assert [(j.item, j.column) for j in page.jobs if j.stage == "LOOP"] == [(1, 0), (3, 1)]
    assert [(j.item, j.text) for j in page.jobs if j.id.startswith("thinking:")] == [
        (0, why),
        (2, before_speech),
        (4, "末尾"),
    ]
    assert [t.label for t in page.timeline] == [
        "AI 的思考",
        "AI 的工具调用",
        "AI 的思考",
        "AI",
        "AI 的思考",
    ]
    assert page.timeline[1].thinking == [0] and page.timeline[1].evidence == [Address(0, "r", 2, 4)]
    assert page.timeline[3].thinking == [2] and page.timeline[3].evidence == [Address(2, "d", 1, 5)]
    assert page.graphs[1].edges[0]["quote"] == "得出结论"
    loaded = load_block(directory)
    assert loaded.block.ends_session and loaded.block.last_item == 4
    assert [s.text for s in seam_window(loaded, loaded)][:2] == [
        "【AI】\nDone.",
        "【AI 的思考】\n末尾",
    ]


def test_thinking_alone_is_visible_even_without_a_model_call(tmp_path: Path) -> None:
    directory = make_run(tmp_path / "only")
    _write(directory, _assistant(_thinking("Unfinished")), name="claude-demo.jsonl")
    page = build_page(parse_run(directory))
    assert page.calls == [] and page.graphs == []
    (job,) = page.jobs
    assert (job.id, job.item, job.column, job.text) == ("thinking:a", 0, 0, "Unfinished")
    assert [t.label for t in page.timeline] == ["AI 的思考"]


def _other_session(cut_directory: Path, tmp_path: Path) -> Path:
    second = tmp_path / "second"
    shutil.copytree(cut_directory, second)
    script = second / "run.sh"
    text = script.read_text().replace(str(cut_directory), str(second))
    script.write_text(text.replace("claude-demo", "claude-next"))
    (second / "claude-demo.jsonl").rename(second / "claude-next.jsonl")
    return second


def test_join_note_names_the_thinking_at_the_seam(cut_directory: Path, tmp_path: Path) -> None:
    frame = build_join(cut_directory, _other_session(cut_directory, tmp_path)).frames[-1]
    assert "【AI 的思考】\nPlan" in [entry.text for entry in frame.seam]
    assert "AI 的思考" in frame.note


@pytest.mark.parametrize(
    "change",
    [
        "shift",
        "extra",
        "thinking",
        "push",
        "topic",
        "new_title",
        "attempts",
        "format",
        "speech",
        "obsolete",
        "actor",
    ],
)
def test_saved_prefix_is_checked_by_all_readers(
    tmp_path: Path, change: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    import argparse

    from intent_aligner import extract
    from intent_aligner.live import Snapshots

    directory = make_run(tmp_path / "saved")
    run = parse_run(directory)
    source = [
        _attachment("instructions", "r", files=[{"path": "Demo.md", "content": "A. B."}]),
        _claude_user("u", "Stop!"),
        _system("scheduled_task_fire", "p", content="ready"),
    ]
    _write(directory, *source, name=run.merged.name)
    digest = PushedDigest(uuid="p", summaries=["ready"])
    run.digests.write_text(digest.model_dump_json() + "\n")
    segments: dict[str, list[Segment]] = {}
    records = _assignments(
        list(claude_units(run.merged)),
        segments,
        Digests(pushed={"p": digest}),
        _new_then_first([]),
        segment=_Script(_rule_answer("Stop!")),
        rule_segment=_Script(*map(_rule_answer, ["A.", "B."])),
    )
    data = [a.model_dump(mode="json") for a in records]
    if change == "shift":
        segments["r#rule-1"].pop()
    elif change == "extra":
        data.append(data[-1])
    elif change == "thinking":
        _write(
            directory, *source[:1], _assistant(_thinking("Plan")), *source[1:], name=run.merged.name
        )
        thought = ThinkingDigest(uuid="a", summaries=["Plan"])
        with run.digests.open("a") as out:
            print(thought.model_dump_json(), file=out)
    elif change == "push":
        data[-1]["observations"] = []
    elif change in {"topic", "new_title", "attempts", "format"}:
        data[-1][change] = {
            "topic": "T001",
            "new_title": "bad",
            "attempts": 1,
            "format": "standing-v1",
        }[change]
    elif change == "speech":
        data[2]["observations"] = data[-1]["observations"]
    elif change == "obsolete":
        data[-1]["pending_text"] = "ready"
    else:
        data[2]["intents"][0].update(id="I001", label=None, done_when_said=False)
    run.segments.write_text(
        "".join(
            MessageSegments(uuid=k, segments=v).model_dump_json() + "\n"
            for k, v in segments.items()
            if v
        )
    )
    (run.extract / "assignments.jsonl").write_text("".join(json.dumps(a) + "\n" for a in data))
    args = argparse.Namespace(
        backend="hive",
        model="demo",
        effort="low",
        stream=False,
        digests=run.digests,
        window_rounds=2,
    )
    monkeypatch.setattr(
        extract, "asker", lambda *a, **kw: lambda _: pytest.fail("unexpected model call")
    )
    for reader in (
        lambda: build_page(run),
        lambda: load_block(directory),
        Snapshots(directory, directory / "page.html").refresh,
        lambda: extract._run_part(args, run.merged, run.extract, run.segments),
        lambda: extract._roll_back(
            run.extract,
            list(claude_units(run.merged)),
            segments,
            load_digests(run.digests),
            0,
            1,
            run.merged,
        ),
    ):
        with pytest.raises(SavedRunMismatch, match="--out"):
            reader()
    assert not (run.extract / "run.log").exists()


@pytest.mark.parametrize("body", ["speech", "rule"])
@pytest.mark.parametrize(
    "bad", ["empty", "overrun", "gap", "zero", "wrong", "unknown", "no_reason", "stray_reason"]
)
def test_invalid_cached_segments_rejected_before_publication(
    tmp_path: Path, body: str, bad: str
) -> None:
    directory = make_run(tmp_path / "cache")
    run = parse_run(directory)
    record = (
        _claude_user("u", "NO")
        if body == "speech"
        else _attachment("instructions", "u", files=[{"path": "Demo.md", "content": "NO"}])
    )
    _write(directory, record, name=run.merged.name)
    key = "u" if body == "speech" else "u#rule-1"
    start, end = {"overrun": (0, 5), "gap": (1, 2), "zero": (0, 0)}.get(bad, (0, 2))
    segment = Segment(
        start=start,
        end=end,
        text="ON" if bad == "wrong" else "NO"[start:end],
        intents=[],
        attempts=1,
        needs_review=bad == "no_reason",
        review_reason="failed" if bad == "stray_reason" else None,
    )
    run.segments.write_text(
        MessageSegments(
            uuid="other" if bad == "unknown" else key, segments=[] if bad == "empty" else [segment]
        ).model_dump_json()
        + "\n"
    )
    with pytest.raises(ValueError, match="fresh segments file"):
        Conversation.load(run)


@pytest.mark.parametrize("missing", ["empty", "step", "segment", "next"])
def test_join_requires_every_unit_through_the_slice_end(tmp_path: Path, missing: str) -> None:
    directory = make_run(tmp_path / "incomplete")
    run = parse_run(directory)
    source = [_claude_user("u", "X. Y.")]
    if missing == "next":
        source.append(_claude_user("v", "Z."))
    _write(directory, *source, name=run.merged.name)
    segments: dict[str, list[Segment]] = {}
    records = _assignments(
        list(claude_units(run.merged)),
        segments,
        Digests(),
        _new_then_first([]),
        segment=_Script(*map(_rule_answer, ["X.", "Y.", "Z."])),
    )
    if missing == "segment":
        segments["u"].pop()
    if missing == "next":
        del segments["v"]
    run.segments.write_text(
        MessageSegments(uuid="u", segments=segments["u"]).model_dump_json() + "\n"
    )
    count = {"empty": 0, "step": 1, "segment": 1, "next": 2}[missing]
    (run.extract / "assignments.jsonl").write_text(
        "".join(a.model_dump_json() + "\n" for a in records[:count])
    )
    with pytest.raises(ValueError, match=r"missing .*([uv]|unit 0)"):
        load_block(directory)


@pytest.fixture
def cut_directory(tmp_path: Path) -> Path:
    """A system message and thinking can form a block without topics."""

    from intent_aligner.extract import _roll_back

    directory = make_run(tmp_path / "seam")
    run = parse_run(directory)
    _write(
        directory,
        _system("scheduled_task_fire", "push", content="ready"),
        _assistant(_thinking("Plan")),
        _claude_user("v", "Next."),
        name=run.merged.name,
    )
    items = list(claude_units(run.merged))
    digests = Digests()
    run.digests.write_text(
        "".join(
            d.model_dump_json() + "\n"
            for d in compress_conversation(
                items, digests, _reviewed(_Script()), _reviewed(_Script()), len, 1
            )
        )
    )
    segments: dict[str, list[Segment]] = {}
    records = _assignments(
        items,
        segments,
        digests,
        _Script('{"topic":"NEW","title":"Next"}'),
        segment=_Script(_rule_answer("Next.")),
    )
    run.segments.write_text(
        MessageSegments(uuid="v", segments=segments["v"]).model_dump_json() + "\n"
    )
    (run.extract / "assignments.jsonl").write_text(
        "".join(a.model_dump_json() + "\n" for a in records)
    )
    _roll_back(run.extract, items, segments, digests, 0, 2, run.merged)
    return directory


def test_seam_stops_at_cut_and_distinguishes_system_messages_from_context(
    cut_directory: Path,
) -> None:
    loaded = load_block(cut_directory)
    assert loaded.block.last_item == 1
    later = [e for e in seam_window(loaded, loaded) if e.block == "later"]
    assert not loaded.block.topics
    assert [(e.item, e.topics, e.is_system_message) for e in later] == [
        (0, [], True),
        (1, [], False),
    ]
    assert all(e.in_block for e in later)


def test_browser_seam_labels_inside_and_outside_items(cut_directory: Path, tmp_path: Path) -> None:
    from intent_aligner.join import Frame, JoinPage
    from intent_aligner.join import render as render_join

    loaded = load_block(cut_directory)
    entries = [e for e in seam_window(loaded, loaded) if e.block == "later"]
    outside = entries[-1].model_copy(update={"in_block": False, "item": 2, "text": "Next."})
    page = JoinPage(
        earlier=loaded.block,
        later=loaded.block,
        frames=[Frame(title="Window", note="", seam=[*entries, outside])],
    )
    check_browser(
        tmp_path,
        render_join(page),
        """<script>
    const tags=[...document.querySelectorAll('#seam .tag')].map(e=>e.textContent);
    const ok=tags.length===3 && tags[0].includes("系统消息") && tags[1].includes("块内上下文")
      && tags[2].includes("不是这一块的单元");
    document.body.dataset.testResult=ok?'ok':JSON.stringify(tags);
    </script>""",
    )


def test_log_lines_belong_to_the_complete_unit_ref(tmp_path: Path) -> None:
    from intent_aligner.extract import log_lines

    directory = make_run(tmp_path / "log")
    run = parse_run(directory)
    keys = ("p", "p#push-2")
    _write(
        directory,
        *(_system("scheduled_task_fire", key, content=key) for key in keys),
        name=run.merged.name,
    )
    digests = {key: PushedDigest(uuid=key, summaries=[key]) for key in keys}
    run.digests.write_text("".join(d.model_dump_json() + "\n" for d in digests.values()))
    records = _assignments(
        list(claude_units(run.merged)),
        {},
        Digests(pushed=digests),
        _new_then_first([]),
        outcome_summary=_Script('{"summary":"ready","outcomes":[]}', "{}", "{}", "{}"),
    )
    (run.extract / "assignments.jsonl").write_text(
        "".join(a.model_dump_json() + "\n" for a in records)
    )
    lines = [line for a in records for line in log_lines(a)]
    assert len(lines) == 1 and "system messages" in lines[0]
    (run.extract / "run.log").write_text("\n".join(lines) + "\n")
    page = build_page(run)
    assert [(entry.position, entry.text) for entry in page.log] == [
        (1, text) for text in lines[0].split("\n")
    ]
    assert next(j for j in page.jobs if j.id == "unit:1").route == ["D"]


@pytest.fixture
def graph_frames(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Page:
    directory = make_run(tmp_path / "frames")
    run = parse_run(directory)
    quoted = "Example <说话的一方>\n系统\n</说话的一方>"
    _write(
        directory,
        _attachment(
            "instructions", "rules", files=[{"path": "Demo.md", "content": "Fact. Check."}]
        ),
        _claude_user("u", quoted),
        _tool_call("Read", file="X"),
        _tool_result("Done"),
        name=run.merged.name,
    )
    call = CallDigest(
        tool_use_id="tx",
        targets="",
        intents=[
            Intent(text=word, evidence=word, explicit=True, note="") for word in ("Read", "X")
        ],
    )
    result = ResultDigest(tool_use_id="tx", summaries=["Done"])
    run.digests.write_text(call.model_dump_json() + "\n" + result.model_dump_json() + "\n")
    segments: dict[str, list[Segment]] = {}
    speech = _rule_answer(quoted)
    seg = _Script('{"intents":[],"segment_end":"Fact."}', _rule_answer("Check."), speech)
    replies = [
        json.dumps({"outcomes": [{"relation": "satisfies", "target": g}]}) for g in ("G001", "G002")
    ]
    outcomes = _Script(*replies)
    topics: list[str] = []
    records = _assignments(
        list(claude_units(run.merged)),
        segments,
        Digests(calls={"tx": call}, results={"tx": result}),
        _new_then_first(topics),
        segment=seg,
        rule_segment=seg,
        aggregate=_Script(
            '{"answers":[{"aggregate":"NEW","title":"Read"},{"aggregate":"NEW","title":"X"}]}'
        ),
        outcome=outcomes,
    )
    run.segments.write_text(
        "".join(
            MessageSegments(uuid=k, segments=v).model_dump_json() + "\n"
            for k, v in segments.items()
        )
    )
    (run.extract / "assignments.jsonl").write_text(
        "".join(a.model_dump_json() + "\n" for a in records)
    )
    calls = []
    opened = json.dumps({"topic": "NEW", "title": records[2].new_title})
    for minute, (subject, ask, prompt, reply) in enumerate(
        [
            ("message:u:0", "segment", seg.prompts[-1], speech),
            ("unit:2", "topic", topics[0], opened),
            *(
                ("unit:4", "outcome", prompt, reply)
                for prompt, reply in zip(outcomes.prompts, replies, strict=True)
            ),
        ]
    ):
        c = _call(subject, prompt, minute)
        calls.append(
            attrs.evolve(
                c,
                stage="SEG" if ask == "segment" else "LOOP",
                ask=ask,
                exchange=attrs.evolve(c.exchange, reply=reply),
            )
        )
    monkeypatch.setattr("intent_aligner.replay.logged_calls", lambda _: calls)
    return build_page(run)


def test_calls_use_committed_prefix_speaker_and_judged_aggregate(graph_frames: Page) -> None:
    assert [(c.committed_before, c.aggregate) for c in graph_frames.calls] == [
        (2, None),
        (2, None),
        (4, "G001"),
        (4, "G002"),
    ]
    assert [j.actor for j in graph_frames.jobs if j.stage == "LOOP"] == [
        "system",
        "system",
        "user",
        "ai",
        "environment",
    ]


def test_packed_prompts_preserve_lines_and_restart_copies_at_block_boundaries(
    graph_frames: Page,
) -> None:
    shared = "a\rb\r\nc\u2028🦁\n"
    prompts = [
        shared + "end",
        shared + "other",
        "",
        "no newline",
        "x\n" * 17,
        "".join(f"{i}\n" for i in range(LINE_CHUNK + 1)),
        *[shared] * CALL_BLOCK,
    ]
    calls = [
        graph_frames.calls[0].model_copy(update={"prompt": p, "header_range": None})
        for p in prompts
    ]
    page = graph_frames.model_copy(update={"calls": calls})
    chunks = pack(page)
    assert [kind for kind, _ in chunks] == ["index", "lines", "lines", "details", "details"]
    decoded = [json.loads(zlib.decompress(base64.b64decode(data), wbits=-15)) for _, data in chunks]
    index, first, second, block, following = decoded
    assert first + second == list(
        dict.fromkeys(line for p in prompts for line in p.splitlines(keepends=True))
    )
    assert len(first) == index["line_chunk_size"] == LINE_CHUNK
    assert len(block) == index["block_size"] == CALL_BLOCK
    assert block[1]["prompt"][:2] == [-1, 4]
    assert following[0]["prompt"] == [0, 4]
    assert not ({"prompt", "problems", "reply", "header_range"} & index["calls"].keys())
    assert {"graph_size", "expansion_round", "problem_count"} <= index["calls"].keys()
    assert unpack_page(rendered(page)) == page
    empty = page.model_copy(update={"calls": []})
    assert unpack_page(rendered(empty)) == empty
    assert pack(empty, calls=iter(calls)) == chunks


def test_judged_header_and_feedback_use_javascript_offsets() -> None:
    graph = {"nodes": {"I001": {"label": "🧪"}}, "edges": [{}, {}]}
    header = header_block(
        {
            "graph": graph,
            "other_graphs": {"T002": graph},
            "standing": graph,
            "system_messages": {"O001": {}},
            "aggregate": "G001",
        }
    )
    prefix = "🦁\n\n"
    base = prefix + header
    feedback = "\n\n重试🚀"
    calls = [
        attrs.evolve(_call("unit:0", p, i), stage="LOOP", ask="outcome")
        for i, p in enumerate((base, base + feedback))
    ]
    first, retry = judge(calls, _empty())
    assert first.feedback_length == 0 and retry.feedback_length == len(feedback) + 1
    assert retry.graph_size == 10 and retry.aggregate == "G001"
    assert retry.header_range is not None
    a, b = retry.header_range
    assert retry.prompt == base + feedback
    body = header.removeprefix("<header>\n").removesuffix("\n</header>")
    assert retry.prompt.encode("utf-16-le")[2 * a : 2 * b].decode("utf-16-le") == body


def test_browser_formats_header_verbatim_and_highlights_utf16_feedback(
    graph_frames: Page, tmp_path: Path
) -> None:
    header = {
        "10": [1.0, 1e-7, 2**65, -0.0],
        "1": {"🧪": ['"\\"{}[],:\n', True, None, {}, []]},
        "graphs": {},
    }
    raw = json.dumps(header, ensure_ascii=False)
    prefix = "<此前的对话>\n🦁\n</此前的对话>\n\n<header>\n"
    suffix = "\n</header>"
    prompt = prefix + raw + suffix
    expected = prefix + json.dumps(json.loads(raw), ensure_ascii=False, indent=2) + suffix
    feedback = "\n\n再试🚀"
    calls = [
        attrs.evolve(_call("unit:2", p, i), stage="LOOP", ask="topic")
        for i, p in enumerate((prompt, prompt + feedback))
    ]
    attempts = judge(calls, _empty())
    assert attempts[0].graph_size == 0
    page = graph_frames.model_copy(update={"calls": attempts})
    check_browser(
        tmp_path,
        rendered(page),
        """<script>
        try {
          const c = PAGE.calls[1];
          if (!document.getElementById("loading").hidden) throw Error("still loading");
          const bar = document.querySelector("#loading progress");
          if (bar.value !== bar.max || bar.max <= 1) throw Error("progress");
          if (!Object.hasOwn(c,"graph_size") || Object.hasOwn(c,"prompt")) throw Error("eager prompt");
          if (c.prompt !== EXPECTED || c.wire_prompt !== RAW) throw Error("header spelling");
          if (c.prompt.slice(c.feedback_at) !== FEEDBACK) throw Error("feedback");
          if (!c.fixed.some(([a,b]) => c.prompt.slice(a,b).includes("<此前的对话>"))) throw Error("literal");
          document.getElementById("next").click();
          if ([...document.querySelectorAll("#request mark")].map(e => e.textContent).join("") !== FEEDBACK)
            throw Error("feedback highlight");
          document.body.dataset.testResult = "ok";
        } catch(e) { document.body.dataset.testResult = String(e); }
        </script>""".replace("EXPECTED", json.dumps(expected + feedback))
        .replace("RAW", json.dumps(prompt + feedback))
        .replace("FEEDBACK", json.dumps(feedback)),
    )


def test_page_requires_the_last_assignment(graph_frames: Page) -> None:
    assert graph_frames.finished and graph_frames.next_part is None
    records = Path(graph_frames.files["LOOP"])
    records.write_text("".join(records.read_text().splitlines(keepends=True)[:-1]))
    page = build_page(parse_run(Path(graph_frames.directory)))
    assert not page.finished and page.next_part is None


def test_page_rejects_a_record_beyond_the_cut(graph_frames: Page) -> None:
    cut = Path(graph_frames.files["LOOP"]).parent / CUT_FILE
    cut.parent.mkdir()
    cut.write_text(Cut(index=1, uuid="u").model_dump_json() + "\n")
    with pytest.raises(SavedRunMismatch, match="beyond the cut"):
        build_page(parse_run(Path(graph_frames.directory)))


@pytest.fixture
def moved_frames(graph_frames: Page) -> Page:
    directory = Path(graph_frames.directory)
    state = Snapshots(directory, directory / "replay.html")
    records = Path(graph_frames.files["LOOP"])
    records.write_text("".join(records.read_text().splitlines(keepends=True)[:2]))
    state.refresh()
    assert not unpack_page(state.data).finished
    cut = records.parent / CUT_FILE
    cut.parent.mkdir()
    cut.write_text(Cut(index=1, uuid="u").model_dump_json() + "\n")
    state.refresh()
    return unpack_page(state.data)


def test_cut_alone_finishes_the_live_snapshot(moved_frames: Page) -> None:
    assert moved_frames.finished and len(moved_frames.graphs) == 2
    assert moved_frames.next_part == moved_frames.directory + ".1"


def test_browser_explains_moved_intents_and_the_cut(moved_frames: Page, tmp_path: Path) -> None:
    page = moved_frames.model_copy(update={"next_part": f"{moved_frames.next_part}/<part>&"})
    check_browser(
        tmp_path,
        rendered(page),
        """<script>
    try {
      const byId = id => document.getElementById(id);
      document.querySelector('#dag rect[data-call="1"]').dispatchEvent(new MouseEvent("click", {bubbles:true}));
      const cy = byId("bench")._cyreg.cy;
      if (!byId("gtitle").textContent.includes("这个单元移到了下一块，不会写进这张图")
        || cy.getElementById("group:unit").data("label") !== "当前单元的意图（移到下一块重新处理）") throw Error("moved unit");
      const slider = byId("slider");
      slider.value = slider.max;
      slider.dispatchEvent(new Event("input"));
      if (byId("fmeta").textContent !== `上下文已满，从 unit:2 开始的内容移到了下一块 ${PAGE.next_part}，在那里重新处理，所以不在这张图里。`
        || cy.elements().length) throw Error("cut overview");
      document.body.dataset.testResult = "ok";
    } catch (e) { document.body.dataset.testResult = String(e); }
    </script>""",
    )


def test_browser_final_frame_fits_the_committed_graph(graph_frames: Page, tmp_path: Path) -> None:
    # Chrome's virtual clock advances timers independently of screen refreshes.
    page = rendered(graph_frames).replace(
        "<head>",
        "<head><script>window.requestAnimationFrame = f => setTimeout(() => f(performance.now()), 16);</script>",
        1,
    )
    check_browser(
        tmp_path,
        page,
        """<script>
    (async () => {
      const byId = id => document.getElementById(id);
      const slider = byId("slider"), stage = document.querySelector(".stage");
      const last = document.querySelector('#dag rect[data-call="3"]');
      last.dispatchEvent(new MouseEvent("click", {bubbles:true}));
      const cy = byId("bench")._cyreg.cy;
      async function checkFit() {
        while (cy.animated()) await new Promise(resolve => setTimeout(resolve, 20));
        const view = cy.extent(), box = cy.elements().boundingBox();
        if (box.x1 < view.x1 || box.y1 < view.y1 || box.x2 > view.x2 || box.y2 > view.y2) throw Error("graph clipped");
        if (cy.elements(".focus, .answer").length || cy.nodes().some(n => n.id().startsWith("group:"))) throw Error("call overlay");
      }
      cy.pan({x: -2000, y: -2000});
      byId("next").click();
      await checkFit();
      if (slider.value !== slider.max || byId("badge").textContent !== "完成"
        || byId("ftitle").textContent !== "这次运行的完整图谱"
        || byId("fmeta").textContent !== "全部单元都已处理完，图里是最后提交的结果。"
        || !byId("gtitle").textContent.endsWith("完整图谱")
        || ["verdict", "freason", "unit"].some(id => byId(id).textContent)) throw Error("overview header");
      const units = [...document.querySelectorAll('#dag rect[data-id^="unit:"]')];
      if (!units.length || units.some(r => r.getAttribute("fill") === "var(--pending)")) throw Error("unit not passed");
      if (getComputedStyle(stage).display !== "none" || document.querySelector('#dag [stroke="var(--active)"]')) throw Error("active call");
      for (const change of PAGE.graphs) {
        for (const id of Object.keys(change.nodes)) {
          if (change.topic === "standing" ? !byId("standing").textContent.includes(id) : !cy.getElementById(id).length) throw Error(id);
        }
        for (const e of change.edges) {
          if (!cy.getElementById(JSON.stringify([e.from, e.to, e.relation])).length) throw Error("missing edge");
        }
      }
      byId("bench").scrollIntoView();
      byId("bench").dispatchEvent(new WheelEvent("wheel"));
      cy.pan({x: -2000, y: -2000});
      byId("prev").click();
      byId("next").click();
      if (cy.animated() || cy.pan().x !== -2000) throw Error("free camera moved");
      document.dispatchEvent(new KeyboardEvent("keydown", {key: "f"}));
      await checkFit();
      const floor = cy.minZoom();
      byId("bench").style.height = "60px";
      byId("bench").style.minHeight = "0";
      while (cy.minZoom() === floor) await new Promise(resolve => setTimeout(resolve, 20));
      await checkFit();
      byId("prev").click();
      if (getComputedStyle(stage).display === "none" || last.getAttribute("stroke-width") !== "2") throw Error("last call");
      document.body.dataset.testResult = "ok";
    })().catch(e => document.body.dataset.testResult = String(e));
    </script>""",
        # The resize step waits for a real screen refresh, which a short budget can outrun.
        virtual_time_ms=20_000,
    )


def test_browser_autoplay_stops_on_the_final_frame(graph_frames: Page, tmp_path: Path) -> None:
    check_browser(
        tmp_path,
        rendered(graph_frames),
        """<script>
    document.querySelector('#dag rect[data-call="3"]').dispatchEvent(new MouseEvent("click", {bubbles:true}));
    for (let i = 0; i < 3; i++) document.getElementById("speed").click();
    document.getElementById("play").click();
    document.addEventListener("replay-stopped", () => {
      const slider = document.getElementById("slider");
      const ok = slider.value === slider.max && document.getElementById("badge").textContent === "完成"
        && !document.querySelector("#play.on");
      document.body.dataset.testResult = ok ? "ok" : "stopped on wrong frame";
    }, {once: true});
    </script>""",
    )


def test_browser_shows_silent_commit_quoted_tag_and_second_outcome(
    graph_frames: Page, tmp_path: Path
) -> None:
    check_browser(
        tmp_path,
        rendered(graph_frames),
        """<script>
    try {
      function show(i) {
        document.querySelector('#dag rect[data-call="'+i+'"]').dispatchEvent(new MouseEvent('click',{bubbles:true}));
        return document.getElementById('bench')._cyreg.cy;
      }
      const user=show(0);
      if(user.getElementById('R001').length || user.getElementById('I001').length || !document.getElementById('standing').textContent.includes('R001')) throw Error('silent commit');
      if(!user.nodes('.answer').some(n=>n.data('name').includes('说完时已经做成'))) throw Error('speaker');
      const edge=show(3).edges('.answer');
      if(edge.length!==1 || edge.source().id()!=='O002' || edge.target().id()!=='G002') throw Error('outcome');
      document.body.dataset.testResult='ok';
    } catch(e) {document.body.dataset.testResult=String(e);}
    </script>""",
    )


def _record_replies(
    run: Run, monkeypatch: pytest.MonkeyPatch, responses: list[str]
) -> list[llm.LLMCall]:
    """Exercise the journal and replay using local Codex-format receipts."""
    import argparse

    run.digests.write_text("")
    monkeypatch.setattr(extract, "qwen_tokens", len)
    replies = iter(responses)
    sent: list[llm.LLMCall] = []

    def complete(call: llm.LLMCall) -> llm.LLMReply:
        sent.append(call)
        text = next(replies)
        path = run.directory / f"{call.id}.jsonl"
        events = [
            {"type": "request", **call.model_dump()},
            {"type": "item.completed", "item": {"type": "agent_message", "text": text}},
            {
                "type": "turn.completed",
                "usage": {"input_tokens": 10, "output_tokens": 5, "reasoning_output_tokens": 3},
            },
        ]
        path.write_text("".join(json.dumps(e) + "\n" for e in events))
        return llm.LLMReply(text=text, session_id=call.id, transcript=path)

    monkeypatch.setattr(llm, "complete", complete)
    args = argparse.Namespace(
        backend="codex",
        model="fake",
        effort="low",
        stream=False,
        digests=run.digests,
        window_rounds=2,
    )
    assert extract._run_part(args, run.merged, run.extract, run.segments) is None
    assert len(sent) == len(responses)
    return sent


def test_review_with_retry_is_one_question_in_the_journal_and_page(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from intent_aligner.settle import review_schema
    from tests.test_settle import OK, _revise

    run = parse_run(make_run(tmp_path / "demo"))
    old = '{"topic":"NEW","title":"old"}'
    new = '{"topic":"NEW","title":"new"}'
    sent = _record_replies(
        run,
        monkeypatch,
        ['{"intents":[],"segment_end":"tests."}', OK, OK, old, _revise("{}"), _revise(new), OK, OK],
    )
    assert sent[3].json_schema == extract.T_SCHEMA
    assert all(
        c.system_prompt == extract.T_SYSTEM_PROMPT
        and c.json_schema == review_schema(extract.T_SCHEMA)
        for c in sent[4:]
    )
    page = build_page(run)
    assert page.topics["T001"] == "new"
    assert [c.ask for c in page.calls[:3]] == ["segment", "review_segment", "review_segment"]
    topic = page.calls[3:]
    assert {c.subject for c in topic} == {"unit:0"}
    assert len({c.question for c in topic}) == 1
    assert [c.ask for c in topic] == ["topic", *(["review_topic"] * 4)]
    assert [(c.review_round, c.attempt, c.verdict) for c in topic] == [
        (None, 1, "revised"),
        (1, 1, "rejected"),
        (1, 2, "accepted"),
        (2, 1, "confirmed"),
        (3, 1, "confirmed"),
    ]
    assert topic[0].reason == "后来被修改"
    assert topic[1].answer_conforms is False
    assert topic[2].answer_conforms is True
    assert topic[2].problems == ["value（错误）：应为二"]
    assert topic[2].problem_count == 1
    assert topic[2].feedback_length > 0
    assert topic[2].prompt[-topic[2].feedback_length :].startswith("<上一轮的回答>")
    assert old in topic[2].prompt and new in topic[3].prompt
    assert all(c.header_range for c in topic)
    assert sum(c.tokens.prompt for c in page.calls if c.tokens) == 80
    assert "review_topic" in page.rules


def test_rule_seg_and_two_registry_batches_replay_their_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from intent_aligner.segment import RULE_SYSTEM_PROMPT, SCHEMA
    from intent_aligner.settle import review_schema
    from tests.test_settle import OK, _revise
    from tests.test_standing import instructions, matches, segment

    run = parse_run(make_run(tmp_path / "rules"))
    _write(
        run.directory,
        instructions("root", "One Two"),
        instructions("later", "One Three"),
        name=run.merged.name,
    )
    monkeypatch.setattr(extract, "STANDING_ROOM", 1)

    def cut(*texts: str) -> str:
        intents = [i.model_dump() for i in segment(*texts).intents]
        return json.dumps({"intents": intents, "segment_end": texts[-1]})

    sent = _record_replies(
        run,
        monkeypatch,
        [
            cut("One", "Two"),
            OK,
            OK,
            cut("One", "Three"),
            OK,
            OK,
            matches("NEW", "NEW"),
            _revise(matches("R001", "NEW")),
            OK,
            OK,
            matches("NEW"),
            OK,
            OK,
        ],
    )
    page = build_page(run)
    assert len(page.calls) == len(sent)
    for start, stop, name, system, schema in [
        (0, 3, "rule_segment", RULE_SYSTEM_PROMPT, SCHEMA),
        (3, 6, "rule_segment", RULE_SYSTEM_PROMPT, SCHEMA),
        (6, 10, "rule_registry", extract.RULE_B_SYSTEM_PROMPT, extract.B_SCHEMA),
        (10, 13, "rule_registry", extract.RULE_B_SYSTEM_PROMPT, extract.B_SCHEMA),
    ]:
        calls = page.calls[start:stop]
        assert len({c.question for c in calls}) == 1
        assert {c.subject for c in calls} == {calls[0].subject}
        assert [c.verdict for c in calls[-2:]] == ["confirmed", "confirmed"]
        for n, (c, request) in enumerate(zip(calls, sent[start:stop], strict=True)):
            assert c.ask == ("review_" + name if n else name)
            assert c.review_round == (n or None)
            assert c.ask in page.rules
            assert request.system_prompt == system
            assert request.json_schema == (review_schema(schema) if n else schema)
            assert not re.search(r"graphs?|E\d+|<展开", request.prompt)
            if name == "rule_segment":
                assert c.stage == "SEG" and c.header_range is None
                assert "<header>" not in request.prompt and "<此前的对话>" not in request.prompt
            else:
                assert c.stage == "LOOP" and c.header_range is not None
                header = json.loads(request.prompt.split("<header>\n")[1].split("\n</header>")[0])
                assert set(header) == {"unit", "standing", "candidates"}
                assert header["candidates"] == (["R001"] if start == 6 else ["R002"])
    assert [c.verdict for c in page.calls[6:8]] == ["revised", "accepted"]
    for request in sent[10:]:
        assert "One：R001\nThree：前面各批里没有相同的规则" in request.prompt
        assert matches("R001", "NEW") not in request.prompt


def test_attempt_indexes_header_graphs_without_scanning_retry_feedback() -> None:
    """Headers can mix a current graph, nested topic maps and standalone system messages."""
    graph = {"nodes": {"u": {}, "v": {}}, "edges": [{"from": "u", "to": "v"}]}
    header = {
        "graph": graph,
        "graphs": {"a": graph},
        "other_graphs": {"b": graph},
        "standing": graph,
        "system_messages": {"s": {}},
    }
    prompt = header_block(header) + "\n这是第 3 轮。上一轮展开的编号：无。"
    calls = [
        attrs.evolve(_call("unit:0", prompt + tail, i), stage="LOOP", ask="expand_C")
        for i, tail in enumerate(("", "\n\n这是第 9 轮。上一轮展开的编号：无。"))
    ]
    first, retry, plain = judge([*calls, _call("tool:a", "P", 2)], _empty())
    assert first.graph_size == retry.graph_size == 13
    assert first.expansion_round == retry.expansion_round == 3
    assert plain.graph_size is plain.expansion_round is None
    assert plain.problem_count == 0


@pytest.fixture
def many_calls(tmp_path: Path) -> Page:
    """A long job chain with usage on every call exercises both SVGs and the token plots."""
    from intent_aligner.replay import Job, TokenUse

    page = build_page(parse_run(make_run(tmp_path / "long")))
    (sample,) = judge([_call("unit:0", "p", 0)], _empty())
    jobs = [
        Job(
            id=f"unit:{i}",
            stage="LOOP",
            column=1,
            item=0,
            label="Synthetic",
            after=[f"unit:{i - 1}"] if i else [],
            record={"assignment": None},
        )
        for i in range(5000)
    ]
    calls = [
        sample.model_copy(
            update={
                "ask": "topic",
                "stage": "LOOP",
                "subject": job.id,
                "question": i + 1,
                "started": T0 + timedelta(seconds=i),
                "ended": T0 + timedelta(seconds=i + 1),
                "tokens": TokenUse(prompt=50, thinking=i, answer=10),
            }
        )
        for i, job in enumerate(jobs)
    ]
    return page.model_copy(update={"jobs": jobs, "calls": calls})


def test_browser_large_replay_keeps_dom_bounded(many_calls: Page, tmp_path: Path) -> None:
    """The final overview must not materialize the skipped jobs or the entire timeline."""
    check_browser(
        tmp_path,
        rendered(many_calls),
        """<script>
    try {
      const byId = id => document.getElementById(id), slider = byId("slider");
      function check(what) {
        const size = document.querySelectorAll("*").length;
        if (size >= 5000) throw Error(what + " DOM size " + size);
        if (!document.querySelector("#strip path") || !document.querySelector("#tokScatter path.mark")
          || !document.querySelector("#tokBars rect.mark") || !byId("tokAggregation").textContent)
          throw Error("missing marks");
      }
      if (slider.max !== "5000" || slider.value !== "0") throw Error("initial frame");
      check("first");
      slider.value = slider.max;
      slider.dispatchEvent(new Event("input"));
      if (byId("badge").textContent !== "完成") throw Error("last frame");
      check("last");
      const bars = document.querySelectorAll("#tokBars rect.mark");
      const last = bars[bars.length - 1];
      last.dispatchEvent(new MouseEvent("mousemove", {bubbles: true}));
      if (!byId("toktip").textContent.includes("代表 4 次调用")) throw Error("bar count");
      last.dispatchEvent(new MouseEvent("click", {bubbles: true}));
      if (slider.value !== "4999" || byId("ftitle").textContent.indexOf("unit:4999") < 0)
        throw Error("tallest call");
      document.querySelector('#tokTabs [data-tab="context"]').click();
      if (document.querySelectorAll('#tokBars [data-column="1"]').length !== 3) throw Error("stack");
      for (let i = 0; i < 10; i++) document.querySelector('#tokZoomBar [data-zoom="in"]').click();
      if (byId("tokAggregation").textContent) throw Error("zoomed bars");
      document.body.dataset.testResult = "ok";
    } catch (e) { document.body.dataset.testResult = String(e); }
    </script>""",
    )


def test_browser_dag_scroll_paints_the_current_prefix(many_calls: Page, tmp_path: Path) -> None:
    """A manual scroll leaves the selected frame alone, even for newly materialized jobs."""
    page = rendered(many_calls).replace(
        "<head>",
        "<head><script>window.requestAnimationFrame = f => setTimeout(() => f(performance.now()), 16);</script>",
        1,
    )
    check_browser(
        tmp_path,
        page,
        """<script>
    (async () => {
      const pane = document.getElementById("dag"), slider = document.getElementById("slider");
      const job = i => pane.querySelector('rect.node[data-id="unit:' + i + '"]');
      const bar = i => pane.querySelector('rect.bar[data-call="' + i + '"]');
      if (!job(0) || job(4999)) throw Error("initial range");
      slider.value = 2500;
      slider.dispatchEvent(new Event("input"));
      if (job(0) || bar(2500)?.getAttribute("stroke") !== "var(--active)" ||
          pane.querySelector("tspan.cur")?.dataset.calls !== "2500") throw Error("auto scroll");
      async function scroll(top, i, fill) {
        pane.scrollTop = top;
        pane.dispatchEvent(new Event("scroll"));
        await new Promise(requestAnimationFrame);
        if (slider.value !== "2500" || job(i)?.getAttribute("fill") !== fill ||
            bar(i)?.getAttribute("fill") !== fill || pane.querySelector("tspan.cur"))
          throw Error("wrong state for job " + i);
      }
      await scroll(pane.scrollHeight, 4999, "var(--pending)");
      await scroll(0, 0, "var(--loop)");
      job(0).dispatchEvent(new MouseEvent("click", {bubbles: true}));
      if (slider.value !== "0") throw Error("job jump");
      document.body.dataset.testResult = "ok";
    })().catch(e => document.body.dataset.testResult = String(e));
    </script>""",
        virtual_time_ms=2000,
    )


def test_browser_graph_history_matches_prefix_replay(graph_frames: Page, tmp_path: Path) -> None:
    """Jumps cross two checkpoints, including a replacement and a deletion at their boundaries."""
    check_browser(
        tmp_path,
        rendered(graph_frames),
        """<script>
    try {
      const a = {from:"a", to:"b", relation:"x"}, b = {...a, relation:"y"};
      const page = {standing:{nodes:{r:{}}, edges:[]}, topics:{t:"T"}, graphs:[]};
      for (let i = 0; i < 520; i++) {
        const delta = {topic:"t", nodes:{}, removed:[], edges:[], removed_edges:[]};
        if (i === 0 || i === 256 || i === 512) {
          delta.nodes = {a:{label:i}, b:{}}; delta.edges = [a,b];
        } else if (i === 255 || i === 511) {
          delta.removed = ["a"]; delta.removed_edges = [a,b];
        } else if (i === 10 || i === 300) {
          delta.removed_edges = [a]; delta.edges = [{...a,quote:"changed"}];
        } else if (i % 7 === 0) { delta.topic = null; delta.nodes = {c:{label:i}}; }
        else delta.nodes = {b:{label:i}};
        page.graphs.push(delta);
      }
      function naive(limit) {
        const result = structuredClone({standing:page.standing});
        for (const change of page.graphs.slice(0,limit)) {
          const g = result[change.topic ?? "未归属"] ??= {nodes:{},edges:[]};
          for (const id of change.removed) delete g.nodes[id];
          Object.assign(g.nodes, change.nodes);
          g.edges = g.edges.filter(e => !change.removed_edges.some(r =>
            e.from === r.from && e.to === r.to && e.relation === r.relation)).concat(change.edges);
        }
        return result;
      }
      let seed = 43;
      const random = Array.from({length:60}, () => (seed = seed * 16807 % 2147483647) % 521);
      const history = new GraphHistory(page), held = [];
      for (const n of [0,1,11,255,256,257,511,512,520,512,511,256,255,1,0,...random]) {
        const graph = history.after(n), expected = JSON.stringify(naive(n));
        if (JSON.stringify(graph) !== expected) throw Error("history at " + n);
        held.push([graph,expected]);
      }
      if (held.some(([graph,saved]) => JSON.stringify(graph) !== saved)) throw Error("mutated snapshot");
      if (history.nodeHistory("t","a").length !== 5 || history.edgeHistory('["a","b","x"]').length !== 9)
        throw Error("history index");
      document.body.dataset.testResult = "ok";
    } catch (e) { document.body.dataset.testResult = String(e); }
    </script>""",
    )


def test_browser_dragging_a_box_and_fading(graph_frames: Page, tmp_path: Path) -> None:
    """Letting go of a box keeps every node in place, and what is outside the focus stays faded while dragged."""
    check_browser(
        tmp_path,
        rendered(graph_frames),
        """<script>
    (async () => {
      const cy = document.getElementById("bench")._cyreg.cy, slider = document.getElementById("slider");
      const show = i => { slider.value = i; slider.dispatchEvent(new Event("input")); };
      show(slider.max);
      const box = cy.nodes(":parent").toArray().find(b => b.children().length > 1), nodes = box.children();
      nodes.forEach(n => n.shift({x: 60, y: 35}));
      const moved = JSON.stringify(nodes.map(n => n.position()));
      nodes.forEach(n => n.emit("dragfree"));
      box.emit("dragfree");
      await new Promise(resolve => setTimeout(resolve, 0));
      if (JSON.stringify(nodes.map(n => n.position())) !== moved) throw Error("box torn apart");

      const strength = el => {
        const canvas = document.createElement("canvas");
        canvas.width = cy.width(); canvas.height = cy.height();
        const ctx = canvas.getContext("2d"), {zoom, pan} = {zoom: cy.zoom(), pan: cy.pan()};
        ctx.setTransform(zoom, 0, 0, zoom, pan.x, pan.y);
        cy.renderer().drawCachedElements(ctx, [el], 1, cy.extent());
        return ctx.getImageData(0, 0, canvas.width, canvas.height).data.reduce((top, v, i) => i % 4 === 3 ? Math.max(top, v) : top, 0) / 255;
      };
      let checked = false;
      for (let i = 0; i < +slider.max && !checked; i++) {
        show(i);
        cy.stop(true); cy.elements().stop(true).removeStyle("opacity"); cy.fit();
        const near = cy.elements(".focus").nodes().union(cy.elements(".focus").edges().connectedNodes()).closedNeighborhood();
        const leaves = cy.nodes().filter(n => n.data("h") !== undefined), far = leaves.difference(near), lit = leaves.intersection(near);
        if (!lit.length || !far.length) continue;
        if (Math.abs(strength(far[0]) - 0.22) > 0.02) throw Error("not faded: " + strength(far[0]));
        if (strength(lit[0]) < 0.9) throw Error("focus faded");
        checked = true;
      }
      if (!checked) throw Error("no frame with a focus");
      document.body.dataset.testResult = "ok";
    })().catch(e => document.body.dataset.testResult = String(e));
    </script>""",
    )


def test_browser_live_update_keeps_the_scroll_position_in_an_opened_thought(
    graph_frames: Page, tmp_path: Path
) -> None:
    index = len(graph_frames.timeline)
    loop = next(j for j in graph_frames.jobs if j.id == graph_frames.calls[-1].subject)
    thought = loop.model_copy(
        update={"id": "thinking:x", "item": index, "record": {}, "text": "长\n" * 700}
    )
    timeline = [*graph_frames.timeline, graph_frames.timeline[loop.item]]
    timeline[loop.item] = timeline[loop.item].model_copy(update={"thinking": [index]})
    page = graph_frames.model_copy(
        update={"jobs": [*graph_frames.jobs, thought], "timeline": timeline}
    )
    check_browser(
        tmp_path,
        rendered(page),
        """<script>
    (async () => {
      const slider = document.getElementById("slider"), wait = () => new Promise(resolve => setTimeout(resolve, 50));
      slider.value = slider.max - 1; slider.dispatchEvent(new Event("input"));
      const section = () => document.querySelector("#unit details.thought");
      if (section().open || section().querySelector("pre")) throw Error("long thought starts open");
      section().querySelector("summary").click();
      await wait();
      section().querySelector("pre").style.height = "90px";
      section().querySelector("pre").scrollTop = 500;
      const boxes = document.querySelectorAll(".unit pre, .col, .col pre").length;
      const state = unmount();
      app.innerHTML = initialMarkup;
      unmount = mountReplay(PAGE, state);
      const pre = section().querySelector("pre");
      if (!pre || pre.style.height !== "90px" || pre.scrollTop !== 500) throw Error("scroll lost: " + pre?.scrollTop);
      await wait();
      if (document.querySelectorAll(".unit pre, .col, .col pre").length !== boxes) throw Error("filled twice");
      document.body.dataset.testResult = "ok";
    })().catch(e => document.body.dataset.testResult = String(e));
    </script>""",
    )


def test_browser_incremental_layout_matches_direct_open(graph_frames: Page, tmp_path: Path) -> None:
    """Restoring a removed node must use appearance order even with a focus and a pinned position."""
    from intent_aligner.replay import GraphChange

    node = {"type": "intent", "actor": "user", "label": "Synthetic"}
    edge = {"from": "a", "to": "c", "relation": "serves"}
    base = GraphChange(topic="T", nodes={}, edges=[], removed=[], removed_edges=[])
    changes = [
        base.model_copy(update={"nodes": dict.fromkeys("abcd", node), "edges": [edge]}),
        base.model_copy(update={"nodes": {"e": node}}),
        base.model_copy(update={"nodes": {"f": node}}),
        base.model_copy(update={"removed": ["b"]}),
        base.model_copy(update={"nodes": {"b": node}}),
    ]
    page = graph_frames.model_copy(update={"calls": [], "graphs": changes, "topics": {"T": "T"}})
    setup = f"""<script>
    history.replaceState(null, "", "#frame=3");
    const directory = {json.dumps(page.directory)};
    localStorage.setItem("intent-aligner-focus:" + directory, JSON.stringify({{T:"a"}}));
    localStorage.setItem("intent-aligner-dragged:" + directory, JSON.stringify({{T:{{d:{{x:330,y:221}}}}}}));
    </script>"""
    check_browser(
        tmp_path,
        rendered(page).replace("<head>", "<head>" + setup, 1),
        """<script>
    try {
      const cy = document.getElementById("bench")._cyreg.cy, get = id => cy.getElementById(id);
      const positions = () => JSON.stringify([..."abcdef"].map(id => get(id).position()));
      const direct = positions(), a = get("a")[0];
      if (!a.selected() || get("d").position().x !== 330 || get("d").position().y !== 221 ||
          get("a").position().x >= get("c").position().x) throw Error("direct focus/drag");
      document.getElementById("next").click();
      if (get("b").length) throw Error("not removed");
      document.getElementById("next").click();
      if (!get("b").length) throw Error("not restored");
      document.getElementById("prev").click();
      document.getElementById("prev").click();
      if (a !== get("a")[0] || positions() !== direct) throw Error("rewind layout");
      document.getElementById("prev").click();
      document.getElementById("next").click();
      if (positions() !== direct) throw Error("forward layout");
      document.body.dataset.testResult = "ok";
    } catch (e) { document.body.dataset.testResult = String(e); }
    </script>""",
    )
