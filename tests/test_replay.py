from __future__ import annotations

import json
import os
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from intent_aligner.compress import compress_conversation
from intent_aligner.corpus import TOOL_ROOT
from intent_aligner.evidence import Address
from intent_aligner.extract import header_block, into_stores, walk
from intent_aligner.intent import Intent
from intent_aligner.join import build_join, load_block, seam_window
from intent_aligner.llm import LLM_HOME
from intent_aligner.replay import (
    RULE_SOURCES,
    Call,
    Conversation,
    Exchange,
    ask_rules,
    build_page,
    graph_changes,
    judge,
    literal_ranges,
    literal_texts,
    logged_calls,
    parse_run,
    read_exchange,
    readable,
)
from intent_aligner.segment import MessageSegments, Segment
from intent_aligner.store import Stores
from intent_aligner.units import AIThinking, claude_units
from intent_aligner.window import CallDigest, Digests, PushedDigest, ResultDigest, ThinkingDigest
from tests.test_claude_capture import _assistant, _text, _thinking
from tests.test_claude_capture import _call as _tool_call
from tests.test_claude_capture import _result as _tool_result
from tests.test_compress import _explicit
from tests.test_extract import _assignments, _new_then_first, _rule_answer
from tests.test_live import make_run
from tests.test_segment import _Script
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
        units=[],
        unit_items=[],
        round_of={},
        window_rounds=2,
    )


def test_retry_rejects_the_attempt_before_it_with_its_feedback() -> None:
    calls = [_call("tool:a", "P", 0), _call("tool:a", "P\n\n你上一次的回答不符合要求", 1)]
    got = [(a.attempt, a.verdict, a.reason, a.feedback_at) for a in judge(calls, _empty())]
    expected = [(1, "rejected", "你上一次的回答不符合要求", None), (2, "accepted", "", 1)]
    assert got == expected, f"{got!r} vs {expected!r}"


def test_question_asked_again_from_scratch_fails_the_earlier_one() -> None:
    calls = [_call("tool:a", "P", 0), _call("tool:b", "P", 1), _call("tool:a", "P", 2)]
    got = [(a.subject, a.verdict) for a in judge(calls, _empty())]
    expected = [("tool:a", "failed"), ("tool:b", "accepted"), ("tool:a", "accepted")]
    assert got == expected, f"{got!r} vs {expected!r}"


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


def test_prompt_literals_cover_the_tags_of_a_prompt() -> None:
    prompt = "<此前的对话>\nhello\n</此前的对话>"
    got = [prompt[a:b] for a, b in literal_ranges(prompt, literal_texts())]
    assert "hello" not in "".join(got), got
    assert any("<此前的对话>" in part for part in got), got


@needs_sol
def test_graph_changes_add_up_to_the_final_graphs() -> None:
    run = parse_run(SOL_RUN)
    conversation = Conversation.load(run)
    nodes: dict[str | None, dict[str, object]] = {}
    edges: dict[str | None, list[object]] = {}
    for change in graph_changes(run, conversation):
        topic_nodes = nodes.setdefault(change.topic, {})
        for removed in change.removed:
            del topic_nodes[removed]
        topic_nodes.update(change.nodes)
        kept = [e for e in edges.get(change.topic, []) if e not in change.removed_edges]
        edges[change.topic] = kept + change.edges
    stores = Stores(merged_file=str(run.merged), items=conversation.items)
    for step, record in zip(
        walk(conversation.items, conversation.segments), conversation.assignments, strict=False
    ):
        into_stores(stores, step, record)
    graphs = {
        topic: store.meta.graph.model_dump(mode="json", by_alias=True, exclude_none=True)
        for topic, store in stores.stores.items()
    }
    # Replay appends a replaced edge where the store keeps its place; order is not drawn.
    got = {topic: (nodes[topic], sorted(map(_flat, edges[topic]))) for topic in nodes}
    expected = {topic: (g["nodes"], sorted(map(_flat, g["edges"]))) for topic, g in graphs.items()}
    assert got == expected, f"{got!r} vs {expected!r}"


def _flat(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


@needs_sol
def test_the_page_shows_the_header_the_model_got_indented() -> None:
    """Each graph node and edge is one line for the model; the page's indented copy parses equal."""
    calls = [json.loads(line) for line in (SOL_RUN / "extract" / "calls.jsonl").open()]
    shown = 0
    for call in calls:
        exchange = read_exchange(Path(call["transcript"]))
        if exchange is None or "<header>" not in exchange.prompt:
            continue
        before, rest = exchange.prompt.split("<header>\n", 1)
        old, after = rest.split("\n</header>", 1)
        header = json.loads(old)
        sent = before + header_block(header) + after
        lines = sent.split("<header>\n", 1)[1].split("\n</header>", 1)[0].splitlines()
        on_lines = {line.rstrip(",") for line in lines}
        for graph in [header.get("graph"), *header.get("graphs", {}).values()]:
            if graph is None:
                continue
            entries = [_flat(k) + ":" + _flat(v) for k, v in graph["nodes"].items()]
            entries += [_flat(edge) for edge in graph["edges"]]
            missing = [e for e in entries if e not in on_lines]
            assert not missing, f"not one line each: {missing[:2]}"
        page = readable(sent)
        assert json.loads(page.split("<header>\n", 1)[1].split("\n</header>", 1)[0]) == header
        assert page.startswith(before) and page.endswith(after), call["transcript"]
        shown += 1
    assert shown, "no extract prompt with a header in the run"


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

    from intent_aligner.extract import Assignment, UnitRef
    from intent_aligner.replay import _expansion_gave_up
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
    assert judge([call, retry], convo)[1].reason == reason

    other = evolve(
        call, exchange=evolve(call.exchange, prompt="这是第 1 轮。上一轮展开的编号：无。")
    )
    assert _expansion_gave_up(other, convo) is None


def test_tool_output_quoting_a_header_is_preserved_verbatim() -> None:
    for quoted in ('{"graphs":{}}', "a note on the format"):
        prompt = "<结果>\ncommand output\n\n<header>\n" + quoted + "\n</header>\n</结果>"
        (attempt,) = judge([_call("tool:a", prompt, 0)], _empty())
        assert attempt.wire_prompt is None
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
    assert all(a.feedback_at is None for a in got)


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


def test_replay_and_join_keep_rules_in_graphs_and_out_of_rounds(tmp_path: Path) -> None:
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
    segments: dict[str, list[Segment]] = {}
    records = _assignments(
        items,
        segments,
        Digests(pushed={"push": push}),
        _new_then_first([]),
        segment=_Script(*map(_rule_answer, ["Check.", "Go.", "Run.", "Done."])),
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
    page = build_page(parse_run(directory))
    assert [(j.speaker, j.column) for j in page.jobs if j.stage == "SEG"] == [
        ("系统", 0),
        ("用户", 1),
        ("系统", 1),
        ("AI", 2),
    ]
    assert [j.id for j in page.jobs if j.stage == "L1"] == ["push:push"]
    assert page.graphs[3].nodes["O001"]["origin"] == "system"
    loaded = load_block(directory)
    assert loaded.block.intent_candidates == {
        "user": ["I002"],
        "ai": ["I004"],
        "system": ["I001", "I003"],
    }
    assert [e.text for e in seam_window(loaded, loaded)] == [
        "【AI】\nDone.",
        "【用户】\nGo.",
        "【系统】\nready",
    ]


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
        items, digests, _Script(_explicit("验证")), _Script('{"summary":"🔍得出结论"}'), len, 1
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


def test_join_note_names_the_thinking_at_the_seam(tmp_path: Path) -> None:
    first = make_run(tmp_path / "first")
    second = make_run(tmp_path / "second")
    script = second / "run.sh"
    script.write_text(script.read_text().replace("claude-demo", "claude-next"))
    (second / "claude-demo.jsonl").rename(second / "claude-next.jsonl")
    _write(first, _assistant(_thinking("Unfinished")), name="claude-demo.jsonl")
    digest = ThinkingDigest(uuid="a", summaries=["Unfinished"])
    (first / "digests.jsonl").write_text(digest.model_dump_json() + "\n")
    frame = build_join(first, second).frames[-1]
    assert frame.seam[0].text == "【AI 的思考】\nUnfinished"
    assert "AI 的思考" in frame.note
    assert AIThinking.digest_key.__doc__
