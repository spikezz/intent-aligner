"""The pointer and call T over the small hand-made timeline of test_window."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from pathlib import Path

import attrs
import pytest
import yaml

from intent_aligner.evidence import Address, Pointers
from intent_aligner.expand import RECORD_CHARS
from intent_aligner.extract import (
    CALL_ATTEMPTS,
    EXPANSION_PROMPTS,
    G_SYSTEM_PROMPT,
    T_ATTEMPTS,
    T_SYSTEM_PROMPT,
    Asks,
    extract_units,
    log_lines,
    topics_from,
    write_topic_files,
)
from intent_aligner.intent import Intent, StatedIntent
from intent_aligner.llm import (
    TRUNCATED_FEEDBACK,
    Ask,
    ThinkingCapped,
    TruncatedReply,
)
from intent_aligner.saved_run import (
    Assignment,
    SavedRunMismatch,
    UnitRef,
    load_segments,
    walk_so_far,
)
from intent_aligner.segment import MessageSegments, Segment
from intent_aligner.store import (
    UNASSIGNED_FILE,
    AggregateNode,
    Edge,
    EvidenceEntry,
    IntentNode,
    ObservationNode,
    Stores,
    TopicStore,
    completed,
    dump_store,
    graph_with_status,
    load_standing,
    load_store,
    write_evidence,
)
from intent_aligner.units import (
    AIText,
    AIThinking,
    Item,
    Observation,
    SystemRules,
    UserMessage,
    UserSignal,
)
from intent_aligner.window import (
    PROMPT_BUDGET,
    Count,
    Digests,
    PushedDigest,
    ResultDigest,
    ThinkingDigest,
    ToolCompression,
    render_items,
)
from tests.test_segment import _answer, _confirm, _reviewed, _Script, _whole_rest
from tests.test_window import TIMELINE, _call, _call_digest, _result, _source, _user

FULL = Digests(
    calls={c: _call_digest(c, f"意图{c}", f"对象{c}") for c in ("c1", "c2")},
    results={c: ResultDigest(tool_use_id=c, summaries=[f"结果{c}"]) for c in ("c1", "c2")},
)


def _segment(start: int, end: int, body: str = "第一条") -> Segment:
    return Segment(start=start, end=end, text=body[start:end], intents=[], attempts=1)


SEGMENTS = {
    "u1": [_segment(0, 2), _segment(2, 3)],
    "u2": [_segment(0, 3, "第二条")],
    "u3": [_segment(0, 3, "第三条")],
    "a1": [_segment(0, 2, "好的")],
}


def _header(prompt: str) -> dict[str, object]:
    match = re.search(r"<header>\n(.*?)\n</header>", prompt, re.S)
    assert match, prompt
    header: dict[str, object] = json.loads(match.group(1))
    return header


def _new_then_first(prompts: list[str]) -> Ask:
    """Opens a topic on the first call, then answers the first registered topic."""

    def ask(prompt: str) -> str:
        prompts.append(prompt)
        topics = _header(prompt)["topics"]
        assert isinstance(topics, list)
        if not topics:
            return json.dumps({"topic": "NEW", "title": "做第一件事"})
        return json.dumps({"topic": topics[0]["id"], "title": ""})

    return ask


def _no_need(prompt: str) -> str:
    return json.dumps({"need": []})


NO_EXPANSION: dict[str, Ask] = dict.fromkeys(EXPANSION_PROMPTS, _no_need)


def _not_asked(prompt: str) -> str:
    raise AssertionError(f"every digest and segment of this test already exists: {prompt[:200]}")


def _no_round(prompt: str) -> str:
    raise AssertionError("the small timeline never needs a compression")


def _unit_intents(prompt: str) -> list[str]:
    listed = prompt.split("<本单元的意图>\n")[1].split("\n</本单元的意图>")[0]
    return listed.split("\n")


def _all_new(prompt: str) -> str:
    return json.dumps(
        {"answers": [{"match": "NEW", "complete": True} for _ in _unit_intents(prompt)]}
    )


def _one_aggregate(prompt: str) -> str:
    """Files everything under the first aggregate, opening it when there is none."""
    candidates = _header(prompt)["candidates"]
    assert isinstance(candidates, list)
    answer = {"aggregate": candidates[0], "title": ""} if candidates else None
    answer = answer or {"aggregate": "NEW", "title": "调查项目"}
    return json.dumps({"answers": [answer for _ in _unit_intents(prompt)]})


def _no_repeats(prompt: str) -> str:
    return json.dumps({"answers": [{"match": "NEW"} for _ in _unit_intents(prompt)]})


def _no_signal_intents(prompt: str) -> str:
    return json.dumps({"intents": []})


def _no_edges(prompt: str) -> str:
    return json.dumps({"edges": []})


def _no_links(prompt: str) -> str:
    return '{"links":[]}'


def _no_outcomes(prompt: str) -> str:
    return json.dumps({"outcomes": []})


def _no_outcomes_summary(prompt: str) -> str:
    return json.dumps({"outcomes": [], "summary": "概括"})


def _unchanged_outcomes(prompt: str) -> str:
    return json.dumps({"outcomes": [], "summary": "概括"})


def _assignments(
    items: list[Item],
    segments: dict[str, list[Segment]],
    digests: Digests,
    ask: Ask,
    count: Count = len,
    done: list[Assignment] | None = None,
    *,
    signal: Ask = _no_signal_intents,
    registry: Ask = _all_new,
    rule_registry: Ask = _all_new,
    aggregate: Ask = _one_aggregate,
    tool_intent: Ask = _no_repeats,
    stores: Stores | None = None,
    relation: Ask = _no_edges,
    step_relation: Ask = _no_edges,
    standing: Ask = _no_links,
    outcome: Ask = _no_outcomes,
    outcome_summary: Ask = _no_outcomes_summary,
    outcome_update: Ask = _unchanged_outcomes,
    round_ask: Ask = _no_round,
    segment: Ask = _not_asked,
    rule_segment: Ask = _not_asked,
) -> list[Assignment]:
    asks = Asks(
        topic=_reviewed(ask),
        signal=_reviewed(signal),
        registry=_reviewed(registry),
        aggregate=_reviewed(aggregate),
        tool_intent=_reviewed(tool_intent),
        relation=_reviewed(relation),
        step_relation=_reviewed(step_relation),
        standing=_reviewed(standing),
        outcome=_reviewed(outcome),
        outcome_summary=_reviewed(outcome_summary),
        outcome_update=_reviewed(outcome_update),
        round=_reviewed(round_ask),
        segment=_reviewed(segment),
        rule_segment=_reviewed(rule_segment),
        rule_registry=_reviewed(rule_registry),
        expand=NO_EXPANSION,
    )
    stores = stores or Stores(merged_file="merged.jsonl", items=items)
    events = extract_units(items, segments, digests, done or [], [], asks, count, stores, 2)
    return [event for event in events if isinstance(event, Assignment)]


def _run(ask: Ask, done: list[Assignment] | None = None) -> list[Assignment]:
    return _assignments(TIMELINE, SEGMENTS, FULL, ask, done=done)


def test_every_unit_is_assigned_in_order() -> None:
    got = [(a.unit.kind, a.unit.uuid, a.topic) for a in _run(_new_then_first([]))]

    assert got == [
        ("user_segment", "u1", "T001"),
        ("user_segment", "u1", "T001"),
        ("ai_segment", "a1", "T001"),
        ("tool_call", "c1", "T001"),
        ("observation", "r-c1", "T001"),
        ("user_segment", "u2", "T001"),
        ("tool_call", "c2", "T001"),
        ("observation", "r-c2", "T001"),
        ("user_segment", "u3", "T001"),
    ], got


def test_tool_results_take_their_calls_topic_without_call_t() -> None:
    prompts: list[str] = []
    assignments = _run(_new_then_first(prompts))

    assert len(prompts) == 7, f"{len(prompts)} calls; results must not reach call T"
    results = [a for a in assignments if a.unit.kind == "observation"]
    assert all(a.attempts == 0 for a in results), results


def test_a_rejected_call_is_the_users_decision_and_asks_call_t() -> None:
    rejection = UserSignal(
        source=_source("rej-c1"),
        signal="rejection",
        text="The user doesn't want to proceed with this tool use.",
        tool_use_id="c1",
    )
    prompts: list[str] = []
    items: list[Item] = [_user("u1", "第一条"), _call("c1"), rejection]
    assignments = _assignments(items, {"u1": [_segment(0, 3)]}, FULL, _new_then_first(prompts))

    got = [(a.unit.kind, a.attempts) for a in assignments]
    assert got == [("user_segment", 3), ("tool_call", 3), ("user_signal", 3)], got
    assert len(prompts) == 3, f"{len(prompts)} calls; the rejection must reach call T"


def test_a_new_topic_is_listed_for_the_next_unit() -> None:
    prompts: list[str] = []
    first = _run(_new_then_first(prompts))[0]

    assert (first.topic, first.new_title) == ("T001", "做第一件事"), first
    assert _header(prompts[1])["topics"] == [{"id": "T001", "title": "做第一件事"}], prompts[1]


def test_segments_are_made_in_the_loop_seeing_the_graphs_so_far() -> None:
    made: dict[str, list[str]] = {"segment": [], "t": []}

    def recording(name: str, answer: Ask) -> Ask:
        def ask(prompt: str) -> str:
            made[name].append(prompt)
            return answer(prompt)

        return ask

    timeline = [*TIMELINE[:1], *TIMELINE[2:]]
    got = _assignments(
        timeline,
        {},
        FULL,
        recording("t", _new_then_first([])),
        segment=recording("segment", _whole_rest),
    )

    speeches = {a.unit.uuid for a in got if a.unit.kind == "user_segment"}
    assert speeches == {"u1", "u2", "u3"}, got
    assert _header(made["segment"][0])["graphs"] == {}, made["segment"][0]
    assert "T001" in str(_header(made["segment"][-1])["graphs"]), made["segment"][-1]
    assert "T001" in str(_header(made["t"][-1])["graphs"]), made["t"][-1]


def test_segments_written_one_per_line_load_as_one_speech(tmp_path: Path) -> None:
    path = tmp_path / "segments.jsonl"
    lines = [
        MessageSegments(uuid="u1", segments=[_segment(0, 2)]),
        MessageSegments(uuid="u1", segments=[_segment(2, 3)]),
    ]
    path.write_text("".join(m.model_dump_json() + "\n" for m in lines), encoding="utf-8")

    got = [(s.start, s.end) for s in load_segments(path)["u1"]]
    assert got == [(0, 2), (2, 3)], got


def test_a_segment_is_marked_inside_the_whole_message() -> None:
    prompts: list[str] = []
    _run(_new_then_first(prompts))

    assert "【用户】\n第一<当前段落>条</当前段落>" in prompts[1], prompts[1]
    assert _header(prompts[1])["unit"] == {
        "kind": "user_segment",
        "actor": "user",
        "session": "s",
        "timestamp": "2026-11-06T00:00:00+00:00",
        "chars": [2, 3],
    }, prompts[1]


def test_the_current_round_shows_level_one_digests_up_to_the_unit() -> None:
    prompts: list[str] = []
    _run(_new_then_first(prompts))
    c2 = prompts[5]

    assert "【AI 的工具调用】\nBash 意图：意图c1 对象：对象c1" in c2, (
        "earlier rounds show level one"
    )
    assert "概括u2" not in c2, "the round in hand must not show how it ended"
    assert "<当前单元>\n【AI 的工具调用】\nBash 意图：意图c2 对象：对象c2\n</当前单元>" in c2


def test_render_items_shows_calls_and_results() -> None:
    text = render_items(TIMELINE, 0, 4, FULL, [])

    assert text == (
        "【用户】\n第一条\n\n【AI】\n好的\n\n"
        "【AI 的工具调用】\nBash 意图：意图c1 对象：对象c1\n\n【工具结果】\n结果c1"
    ), text


def test_two_bad_answers_leave_the_unit_and_its_result_unassigned() -> None:
    def ask(prompt: str) -> str:
        if "【AI 的工具调用】\nBash 意图：意图c1" in prompt.split("<当前单元>")[1]:
            return json.dumps({"topic": "T999", "title": ""})
        return _new_then_first([])(prompt)

    by_id = {a.unit.uuid: a for a in _run(ask)}

    assert by_id["c1"].topic is None and by_id["c1"].needs_review, by_id["c1"]
    assert by_id["c1"].attempts == T_ATTEMPTS, by_id["c1"]
    assert "T999" in (by_id["c1"].review_reason or ""), by_id["c1"]
    assert by_id["r-c1"].topic is None, "the result follows its unassigned call"


def test_retry_feedback_reaches_the_model() -> None:
    prompts: list[str] = []

    def ask(prompt: str) -> str:
        prompts.append(prompt)
        return "不是 JSON" if len(prompts) == 1 else json.dumps({"topic": "NEW", "title": "事"})

    first = _run(ask)[0]

    assert first.attempts == 4, first
    assert "回答没有通过检查" in prompts[1], prompts[1]


def test_a_truncated_reply_is_retried() -> None:
    prompts: list[str] = []

    def ask(prompt: str) -> str:
        prompts.append(prompt)
        if len(prompts) == 1:
            raise TruncatedReply("length")
        return json.dumps({"topic": "NEW", "title": "事"})

    first = _run(ask)[0]

    assert first.attempts == 4, first
    assert TRUNCATED_FEEDBACK in prompts[1], prompts[1]


def test_a_window_that_does_not_fit_needs_review_without_a_call() -> None:
    def ask(prompt: str) -> str:
        raise AssertionError("no call T when the window does not fit")

    got = _assignments(TIMELINE, SEGMENTS, FULL, ask, lambda t: 1000 * len(t))

    assert all(a.topic is None and a.attempts == 0 for a in got), got
    assert all(a.needs_review for a in got), "no unit may be skipped silently"
    assert [a.observations[0].label for a in got if a.unit.kind == "observation"] == [
        "结果c1",
        "结果c2",
    ], got


def test_a_rerun_resumes_after_the_done_units() -> None:
    done = _run(_new_then_first([]))[:6]
    prompts: list[str] = []
    rest = _run(_new_then_first(prompts), done)

    assert [a.unit.uuid for a in rest] == ["c2", "r-c2", "u3"], rest
    assert _header(prompts[0])["topics"] == [{"id": "T001", "title": "做第一件事"}], prompts[0]


def test_a_rerun_refuses_assignments_that_no_longer_line_up() -> None:
    done = _run(_new_then_first([]))[1:3]

    with pytest.raises(ValueError, match="start a new --out"):
        _run(_new_then_first([]), done)


def test_topic_files_follow_the_store_format(tmp_path: Path) -> None:
    stores = Stores(merged_file="merged.jsonl", items=TIMELINE)
    assignments = _assignments(TIMELINE, SEGMENTS, FULL, _new_then_first([]), stores=stores)
    write_topic_files(tmp_path, topics_from(assignments, tmp_path), stores)

    listing = yaml.safe_load((tmp_path / "topics.yaml").read_text(encoding="utf-8"))
    store = load_store(tmp_path / "topics" / "T001.yaml")
    assert listing == {
        "topics": [
            {"id": "T001", "title": "做第一件事", "file": str(tmp_path / "topics/T001.yaml")}
        ]
    }, listing
    nodes = {i: (n.type, n.label) for i, n in store.meta.graph.nodes.items()}
    assert nodes == {
        "G001": ("aggregate", "调查项目"),
        "O001": ("aggregate_observation", "概括"),
    }, nodes
    spans = [(s.id, s.kind, s.chars, [i.id for i in s.intents]) for s in store.spans]
    assert spans == [
        ("S001", "user_text", (0, 2), []),
        ("S002", "user_text", (2, 3), []),
        ("S003", "ai_text", (0, 2), []),
        ("S004", "tool_calls", None, ["L001"]),
        ("S005", "user_text", (0, 3), []),
        ("S006", "tool_calls", None, ["L002"]),
        ("S007", "user_text", (0, 3), []),
    ], spans
    assert not (tmp_path / "topics" / UNASSIGNED_FILE).exists(), "nothing went unassigned"


def test_the_synthetic_store_loads_and_dumps_unchanged() -> None:
    path = Path(__file__).parents[1] / "examples" / "topic.yaml"
    store = load_store(path)

    assert TopicStore.model_validate(yaml.safe_load(dump_store(store))) == store
    assert yaml.safe_load(dump_store(store)) == yaml.safe_load(path.read_text(encoding="utf-8"))


def _said(*texts: str) -> list[StatedIntent]:
    return [StatedIntent(text=t, evidence="第", explicit=True, note="") for t in texts]


def _with_user_intents(
    first: Sequence[Intent], second: Sequence[Intent]
) -> dict[str, list[Segment]]:
    return {
        **SEGMENTS,
        "u1": [_segment(0, 2).model_copy(update={"intents": list(first)}), _segment(2, 3)],
        "u2": [_segment(0, 3, "第二条").model_copy(update={"intents": list(second)})],
    }


def _matching(answers: list[dict[str, object]]) -> Ask:
    def registry(prompt: str) -> str:
        return json.dumps({"answers": answers})

    return registry


def test_topic_sees_the_segments_intents_in_both_stages_before_registration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first_stage: list[str] = []
    task_stage: list[str] = []

    def expand_topic(prompt: str) -> str:
        first_stage.append(prompt)
        return _no_need(prompt)

    monkeypatch.setitem(NO_EXPANSION, "T", expand_topic)
    intents = _said("做甲", "做乙")
    _assignments(TIMELINE, _with_user_intents(intents, []), FULL, _new_then_first(task_stage))
    rounds_saw = [_header(prompt)["graphs"] for prompt in first_stage]
    assert all("O001" in str(graphs) for graphs in rounds_saw), (
        "a first-stage round is asked only once the graph has an observation node to expand",
        rounds_saw,
    )
    for prompts in (task_stage,):
        first = _header(prompts[0])
        assert first["graphs"] == {}
        assert first["unit_intents"] == [intent.model_dump() for intent in intents]
        assert _header(prompts[1])["unit_intents"] == []
        assert any("unit_intents" not in _header(prompt) for prompt in prompts)


def test_call_b_is_skipped_until_the_topic_has_intents_and_sees_only_user_ones() -> None:
    registry_prompts: list[str] = []

    def registry(prompt: str) -> str:
        registry_prompts.append(prompt)
        return _all_new(prompt)

    segments = _with_user_intents(_said("做甲"), _said("做乙"))
    _assignments(TIMELINE, segments, FULL, _new_then_first([]), registry=registry)

    assert len(registry_prompts) == 1, "u1 opens the registry and tool calls never reach call B"
    header = _header(registry_prompts[0])
    assert header["candidates"] == ["I001"], header
    assert header["current_topic"] == "T001", header
    assert _unit_intents(registry_prompts[0]) == ["1. 做乙（依据：第）"], registry_prompts[0]


def test_ai_speech_gets_its_own_nodes_and_is_matched_only_against_the_ai() -> None:
    items: list[Item] = [
        _user("u1", "第一条"),
        AIText(source=_source("a1"), text="回答甲"),
        AIText(source=_source("a2"), text="回答乙"),
        _user("u2", "第二条"),
    ]
    segments = {
        uuid: [
            _segment(0, 3, body).model_copy(
                update={
                    "intents": [
                        StatedIntent(
                            text=uuid,
                            evidence="回答" if uuid.startswith("a") else "第",
                            explicit=True,
                            note="",
                        )
                    ]
                }
            )
        ]
        for uuid, body in (("u1", "第一条"), ("a1", "回答甲"), ("a2", "回答乙"), ("u2", "第二条"))
    }
    candidates: list[object] = []

    def registry(prompt: str) -> str:
        candidates.append(_header(prompt)["candidates"])
        return _all_new(prompt)

    stores = Stores(merged_file="merged.jsonl", items=items)
    made = _assignments(
        items, segments, Digests(), _new_then_first([]), registry=registry, stores=stores
    )
    store = stores.stores["T001"]

    assert candidates == [["I002"], ["I001"]], candidates
    assert [a.unit.kind for a in made] == [
        "user_segment",
        "ai_segment",
        "ai_segment",
        "user_segment",
    ], made
    actors = {i: getattr(n, "actor", None) for i, n in store.meta.graph.nodes.items()}
    assert actors == {"I001": "user", "I002": "ai", "I003": "ai", "I004": "user"}, actors
    assert [s.kind for s in store.spans] == ["user_text", "ai_text", "ai_text", "user_text"], store


def test_a_complete_match_keeps_the_registered_id_once_per_unit() -> None:
    stores = Stores(merged_file="merged.jsonl", items=TIMELINE)
    segments = _with_user_intents(_said("做甲"), _said("甲一", "甲二"))
    registry = _matching([{"match": "I001", "complete": True}] * 2)
    by_id = {
        a.unit.uuid + str(a.unit.chars): a
        for a in _assignments(
            TIMELINE, segments, FULL, _new_then_first([]), registry=registry, stores=stores
        )
    }

    assert [i.id for i in by_id["u2(0, 3)"].intents] == ["I001"], by_id
    assert list(stores.topic_nodes("T001")) == ["I001", "G001", "O001"], "a match registers nothing"


def test_an_incomplete_match_registers_a_refining_intent() -> None:
    stores = Stores(merged_file="merged.jsonl", items=TIMELINE)
    segments = _with_user_intents(_said("做甲"), _said("细化", "另一件"))
    registry = _matching([{"match": "I001", "complete": False}, {"match": "NEW", "complete": True}])
    records = _assignments(
        TIMELINE, segments, FULL, _new_then_first([]), registry=registry, stores=stores
    )
    second = next(a for a in records if a.unit.uuid == "u2")

    got = [(i.id, i.label) for i in second.intents]
    assert got == [("I002", "细化"), ("I003", "另一件")], got


def test_call_b_answers_that_never_fit_leave_the_segment_in_its_topic_for_review() -> None:
    prompts: list[str] = []

    def registry(prompt: str) -> str:
        prompts.append(prompt)
        return json.dumps({"answers": [{"match": "I999", "complete": True}]})

    stores = Stores(merged_file="merged.jsonl", items=TIMELINE)
    segments = _with_user_intents(_said("做甲"), _said("做乙"))
    records = _assignments(
        TIMELINE, segments, FULL, _new_then_first([]), registry=registry, stores=stores
    )
    second = next(a for a in records if a.unit.uuid == "u2")

    assert len(prompts) == CALL_ATTEMPTS, prompts
    assert "'I999'" in prompts[1], "the retry says which match was wrong"
    assert (second.topic, second.needs_review, second.intents) == ("T001", True, []), second


def _two_intents() -> Digests:
    intents = [
        Intent(text=f"操作{n}", evidence="Bash", explicit=False, note="推断") for n in (1, 2)
    ]
    return attrs.evolve(
        FULL, calls={**FULL.calls, "c1": FULL.calls["c1"].model_copy(update={"intents": intents})}
    )


def test_call_g_files_tool_intents_and_only_aggregates_enter_the_graph() -> None:
    prompts: list[str] = []
    stores = Stores(merged_file="merged.jsonl", items=TIMELINE)

    def aggregate(prompt: str) -> str:
        prompts.append(prompt)
        return _one_aggregate(prompt)

    _assignments(
        TIMELINE, SEGMENTS, _two_intents(), _new_then_first([]), aggregate=aggregate, stores=stores
    )

    assert _header(prompts[0])["candidates"] == [], prompts[0]
    assert _header(prompts[1])["candidates"] == ["G001"], prompts[1]
    assert list(stores.topic_nodes("T001")) == ["G001", "O001"], stores.topic_nodes("T001")
    span = next(s for s in stores.stores["T001"].spans if s.kind == "tool_calls")
    got = [(i.id, i.note) for i in span.intents]
    assert got == [("L001", "推断"), ("L002", "推断")], got
    mapping = stores.stores["T001"].meta.tool_intents
    assert mapping == {"G001": {"L001": "操作1", "L002": "操作2", "L003": "意图c2"}}, mapping


def test_new_aggregates_with_one_title_are_one_and_others_are_separate() -> None:
    stores = Stores(merged_file="merged.jsonl", items=TIMELINE)
    answers = [{"aggregate": "NEW", "title": t} for t in ("甲", " 甲 ")]
    calls = iter([answers, [{"aggregate": "NEW", "title": "乙"}]])

    def aggregate(prompt: str) -> str:
        return json.dumps({"answers": next(calls)})

    records = _assignments(
        TIMELINE, SEGMENTS, _two_intents(), _new_then_first([]), aggregate=aggregate, stores=stores
    )
    by_id = {a.unit.uuid: a for a in records}

    assert [(i.aggregate, i.label) for i in by_id["c1"].intents] == [("G001", "甲"), ("G001", None)]
    assert [(i.aggregate, i.label) for i in by_id["c2"].intents] == [("G002", "乙")]


def test_call_g_rejects_an_unknown_aggregate_and_an_empty_title() -> None:
    prompts: list[str] = []
    replies = iter(
        [
            {"answers": [{"aggregate": "G999", "title": ""}] * 2},
            {"answers": [{"aggregate": "NEW", "title": " "}] * 2},
            {"answers": [{"aggregate": "NEW", "title": ""}]},
        ]
    )

    def aggregate(prompt: str) -> str:
        prompts.append(prompt)
        return json.dumps(next(replies))

    digests = _two_intents()
    items: list[Item] = [_user("u1", "第一条"), _call("c1")]
    stores = Stores(merged_file="merged.jsonl", items=items)
    got = _assignments(
        items,
        {"u1": [_segment(0, 3)]},
        digests,
        _new_then_first([]),
        aggregate=aggregate,
        stores=stores,
    )[-1]

    assert "'G999'" in prompts[1] and "title 不能为空" in prompts[2], prompts
    assert (got.topic, got.needs_review, got.intents) == ("T001", True, []), got
    assert "call G" in (got.review_reason or ""), got


def test_a_repeated_tool_intent_keeps_its_id_and_the_mapping_stays_one_entry() -> None:
    prompts: list[str] = []

    def tool_intent(prompt: str) -> str:
        prompts.append(prompt)
        return json.dumps({"answers": [{"match": "L001"}]})

    items: list[Item] = _same_intent_calls([])
    stores = Stores(merged_file="merged.jsonl", items=items)
    _assignments(
        items,
        {"u1": [_segment(0, 3)]},
        FULL,
        _new_then_first([]),
        tool_intent=tool_intent,
        stores=stores,
    )

    assert len(prompts) == 1, "the call that opened the aggregate has nothing to match"
    assert _header(prompts[0])["candidates"] == ["L001"], prompts[0]
    assert "L001：意图c1" in prompts[0], prompts[0]
    mapping = stores.stores["T001"].meta.tool_intents
    assert mapping == {"G001": {"L001": "意图c1"}}, mapping
    span = stores.stores["T001"].spans[-1]
    assert [i.id for i in span.intents] == ["L001", "L001"], span.intents


def test_call_l_answers_that_never_fit_leave_the_call_for_review() -> None:
    prompts: list[str] = []

    def tool_intent(prompt: str) -> str:
        prompts.append(prompt)
        return json.dumps({"answers": [{"match": "L999"}]})

    items: list[Item] = [_user("u1", "第一条"), _call("c1"), _result("c1"), _call("c2")]
    stores = Stores(merged_file="merged.jsonl", items=items)
    got = _assignments(
        items,
        {"u1": [_segment(0, 3)]},
        FULL,
        _new_then_first([]),
        tool_intent=tool_intent,
        stores=stores,
    )[-1]

    assert len(prompts) == CALL_ATTEMPTS and "'L999'" in prompts[1], prompts
    assert (got.topic, got.needs_review, got.intents) == ("T001", True, []), got
    assert "call L" in (got.review_reason or ""), got


def _same_intent_calls(between: list[Item]) -> list[Item]:
    return [_user("u1", "第一条"), _call("c1"), _result("c1"), *between, _call("c2"), _result("c2")]


def _tool_spans(items: list[Item], aggregate: Ask = _one_aggregate) -> list[list[str] | None]:
    stores = Stores(merged_file="merged.jsonl", items=items)
    _assignments(
        items,
        {"u1": [_segment(0, 3)]},
        FULL,
        _new_then_first([]),
        aggregate=aggregate,
        segment=_whole_rest,
        stores=stores,
    )
    return [s.source.tool_use_ids for s in stores.stores["T001"].spans if s.kind == "tool_calls"]


def test_adjacent_calls_in_the_same_aggregate_share_a_span() -> None:
    assert _tool_spans(_same_intent_calls([])) == [["c1", "c2"]]


def test_adjacent_calls_in_different_aggregates_get_separate_spans() -> None:
    titles = iter(["甲", "乙"])

    def aggregate(prompt: str) -> str:
        return json.dumps({"answers": [{"aggregate": "NEW", "title": next(titles)}]})

    assert _tool_spans(_same_intent_calls([]), aggregate) == [["c1"], ["c2"]]


def test_ai_text_between_calls_starts_a_new_span() -> None:
    spans = _tool_spans(_same_intent_calls([AIText(source=_source("a1"), text="接着")]))

    assert spans == [["c1"], ["c2"]], spans


def test_a_merged_span_carries_both_calls_text() -> None:
    items = _same_intent_calls([])
    stores = Stores(merged_file="merged.jsonl", items=items)
    _assignments(
        items,
        {"u1": [_segment(0, 3)]},
        FULL,
        _new_then_first([]),
        stores=stores,
    )
    span = stores.stores["T001"].spans[-1]

    assert span.text == "Bash:\ncommand: ls\n\nBash:\ncommand: ls", span.text
    assert [i.id for i in span.intents] == ["L001", "L002"], span.intents


def test_segments_that_leave_a_gap_fail_the_coverage_check() -> None:
    with pytest.raises(SavedRunMismatch, match="expected start"):
        _assignments(
            TIMELINE,
            {**SEGMENTS, "u1": [_segment(0, 1), _segment(2, 3)]},
            FULL,
            _new_then_first([]),
        )


def test_an_unassigned_call_goes_to_the_unassigned_file(tmp_path: Path) -> None:
    def ask(prompt: str) -> str:
        if "【AI 的工具调用】\nBash 意图：意图c1" in prompt.split("<当前单元>")[1]:
            return json.dumps({"topic": "T999", "title": ""})
        return _new_then_first([])(prompt)

    stores = Stores(merged_file="merged.jsonl", items=TIMELINE)
    assignments = _assignments(TIMELINE, SEGMENTS, FULL, ask, stores=stores)
    write_topic_files(tmp_path, topics_from(assignments, tmp_path), stores)

    unassigned = load_store(tmp_path / "topics" / UNASSIGNED_FILE)
    assert unassigned.meta.topic is None, unassigned.meta
    got = [(s.kind, s.source.tool_use_ids, s.needs_review, s.intents) for s in unassigned.spans]
    assert got == [("tool_calls", ["c1"], True, [])], got
    assert "topic: null" in (tmp_path / "topics" / UNASSIGNED_FILE).read_text(encoding="utf-8")


REJECTION = UserSignal(
    source=_source("rej-c1"),
    signal="rejection",
    text="The user doesn't want to proceed with this tool use. the user said:\n先别删",
    tool_use_id="c1",
)


def test_call_a_gives_a_signal_its_intents() -> None:
    prompts: list[str] = []

    def signal(prompt: str) -> str:
        prompts.append(prompt)
        evidence = "先别删" if len(prompts) > 1 else "不在原文里"
        intent = {"text": "暂时保留文件", "evidence": evidence, "explicit": True, "note": ""}
        return json.dumps({"intents": [intent]})

    items: list[Item] = [_user("u1", "第一条"), _call("c1"), REJECTION]
    stores = Stores(merged_file="merged.jsonl", items=items)
    got = _assignments(
        items,
        {"u1": [_segment(0, 3)]},
        FULL,
        _new_then_first([]),
        signal=signal,
        stores=stores,
    )[-1]

    assert len(prompts) == 2 and "不在原文里" in prompts[1], prompts
    assert [(i.id, i.label, i.explicit) for i in got.intents] == [("I001", "暂时保留文件", True)]
    node = stores.topic_nodes("T001")["I001"]
    assert getattr(node, "actor", None) == "user", node
    span = stores.stores["T001"].spans[-1]
    assert (span.kind, span.source.tool_use_id, span.intents[0].note) == (
        "user_signal",
        "c1",
        None,
    ), span


def test_only_the_first_speech_opens_a_topic_after_system_messages(tmp_path: Path) -> None:
    notices = [
        _pushed("permission").model_copy(update={"text": "已启用计划模式"}),
        _pushed("task").model_copy(update={"text": "任务已结束", "origin": "task_notification"}),
        _pushed("goal").model_copy(update={"text": "目标进行中"}),
    ]
    items: list[Item] = [*notices, _user("u1", "第一条")]
    stores = Stores(merged_file="merged.jsonl", items=items)
    digests = Digests(
        pushed={
            n.source.uuid: PushedDigest(uuid=n.source.uuid, summaries=[n.text]) for n in notices
        }
    )
    t: list[str] = []
    d = _Script(*(json.dumps({"summary": n.text, "outcomes": []}) for n in notices))
    seg = _Script(_answer("第一条"))
    records = _assignments(
        items, {}, digests, _new_then_first(t), stores=stores, outcome_summary=d, segment=seg
    )
    assert len(t) == 1 and _header(t[0])["topics"] == []
    assert len(d.prompts) == 3 and all(_header(p)["graphs"] == {} for p in d.prompts)
    assert "system_messages" not in _header(d.prompts[0])
    assert [r.topic for r in records] == [None, None, None, "T001"]
    assert all(r.unit.is_system_message and r.attempts == 0 for r in records[:3])
    assert records[-1].new_title
    assert list(stores.stores) == ["T001"]
    assert list(stores.topic_nodes("T001")) == ["I001"]
    write_topic_files(tmp_path, topics_from(records, tmp_path), stores)
    data = yaml.safe_load((tmp_path / "system_messages.yaml").read_text())
    assert list(data) == ["nodes"] and list(data["nodes"]) == ["O001", "O002", "O003"]
    assert [n["source"] for n in data["nodes"].values()] == [
        {"uuid": n.source.uuid} for n in notices
    ]
    expected = {
        key: {"origin": n["origin"], "label": n["label"]} for key, n in data["nodes"].items()
    }
    assert (
        _header(t[0])["system_messages"] == _header(seg.prompts[0])["system_messages"] == expected
    )
    assert list(load_store(tmp_path / "topics/T001.yaml").meta.graph.nodes) == ["I001"]
    assert not (tmp_path / "topics" / UNASSIGNED_FILE).exists()


def test_a_rerun_rebuilds_the_same_stores() -> None:
    whole = Stores(merged_file="merged.jsonl", items=TIMELINE)
    done = _assignments(TIMELINE, SEGMENTS, FULL, _new_then_first([]), stores=whole)[:5]
    resumed = Stores(merged_file="merged.jsonl", items=TIMELINE)
    _assignments(TIMELINE, SEGMENTS, FULL, _new_then_first([]), done=done, stores=resumed)

    assert resumed.stores == whole.stores
    got = (resumed.intents, resumed.aggregates, resumed.tool_intents, resumed.spans)
    assert got == (whole.intents, whole.aggregates, whole.tool_intents, whole.spans), got


PAIRS = 20
LONG: list[Item] = [_user("u1", "做一件事"), AIText(source=_source("a1"), text="好的，我开始")]
for _n in range(PAIRS):
    LONG += [_call(f"c{_n}"), _result(f"c{_n}")]
LONG_DIGESTS = Digests(
    calls={f"c{n}": _call_digest(f"c{n}", f"意图{n}") for n in range(PAIRS)},
    results={
        f"c{n}": ResultDigest(tool_use_id=f"c{n}", summaries=[f"结果{n}"]) for n in range(PAIRS)
    },
)
LONG_SEGMENTS: dict[str, list[Segment]] = {
    "u1": [_segment(0, 4, "做一件事")],
    "a1": [_segment(0, 6, "好的，我开始")],
}


def _heavy_results(text: str) -> int:
    """Each level-1 result costs an eighth of the budget, so the round outgrows it after a few."""
    return len(text) + PROMPT_BUDGET // 8 * text.count("【工具结果】")


def _long_run(
    round_prompts: list[str],
    t_prompts: list[str],
    compressed: list[ToolCompression] | None = None,
    aggregate: Ask = _one_aggregate,
) -> list[Assignment | ToolCompression]:
    def ask_round(prompt: str) -> str:
        round_prompts.append(prompt)
        return json.dumps({"summary": f"压缩{len(round_prompts)}"})

    asks = Asks(
        topic=_reviewed(_new_then_first(t_prompts)),
        signal=_reviewed(_no_signal_intents),
        registry=_reviewed(_all_new),
        aggregate=_reviewed(aggregate),
        tool_intent=_reviewed(_no_repeats),
        relation=_reviewed(_no_edges),
        step_relation=_reviewed(_no_edges),
        standing=_reviewed(_not_asked),
        outcome=_reviewed(_no_outcomes),
        outcome_summary=_reviewed(_no_outcomes_summary),
        outcome_update=_reviewed(_unchanged_outcomes),
        round=_reviewed(ask_round),
        segment=_reviewed(_not_asked),
        rule_segment=_reviewed(_not_asked),
        rule_registry=_reviewed(_not_asked),
        expand=NO_EXPANSION,
    )
    stores = Stores(merged_file="merged.jsonl", items=LONG)
    events = extract_units(
        LONG, LONG_SEGMENTS, LONG_DIGESTS, [], compressed or [], asks, _heavy_results, stores, 2
    )
    return [e for e in events if isinstance(e, Assignment | ToolCompression)]


@pytest.fixture
def no_following(monkeypatch: pytest.MonkeyPatch) -> None:
    """Call G's lookahead would trigger compressions before T's prompts need them."""
    monkeypatch.setattr("intent_aligner.extract.render_following", lambda *_: "")


def test_the_oldest_records_are_compressed_only_when_the_prompt_would_not_fit(
    no_following: None,
) -> None:
    t_prompts: list[str] = []
    events = _long_run([], t_prompts)
    first = next(e for e in events if isinstance(e, ToolCompression))

    assert first.begin == 2, f"the oldest tool record is item 2: {first}"
    assert not any(isinstance(e, Assignment) and e.needs_review for e in events), events
    budget = PROMPT_BUDGET
    before = [p for p in t_prompts if "已压缩" not in p]
    used = _heavy_results(T_SYSTEM_PROMPT) + _heavy_results(before[-1])
    assert used <= budget, f"the last uncompressed prompt must fit: {used:,}"
    assert used + PROMPT_BUDGET // 8 > budget, f"one more result would still have fit: {used:,}"


def test_the_passage_replaces_only_tool_records() -> None:
    t_prompts: list[str] = []
    _long_run([], t_prompts)
    compressed = next(p for p in t_prompts if "已压缩" in p)
    window = compressed.split("<此前的对话>")[1].split("</此前的对话>")[0]

    assert window.startswith(
        "\n【用户】\n做一件事\n\n【AI】\n好的，我开始\n\n【AI 此前的工具操作（已压缩）】\n压缩"
    ), window
    assert "意图0 " not in window, "compressed calls must not show again"
    assert "【AI 的工具调用】" in window, "the newer records stay one by one"


def test_each_compression_is_its_own_passage() -> None:
    round_prompts: list[str] = []
    t_prompts: list[str] = []
    events = _long_run(round_prompts, t_prompts)
    compressions = [e for e in events if isinstance(e, ToolCompression)]

    assert len(compressions) >= 2, compressions
    first, second = compressions[:2]
    assert second.begin == first.through, "a compression covers the records after the last one"
    assert "压缩1" not in round_prompts[1], "an earlier passage is never compressed again"
    assert all("<发言>（AI）\n好的，我开始\n</发言>" in p for p in round_prompts), round_prompts
    last = t_prompts[-1]
    assert last.index("压缩1") < last.index("压缩2"), "every passage stays in the window, in order"


def test_impossible_fixed_content_never_requests_a_tool_compression() -> None:
    huge = "固定" * PROMPT_BUDGET
    items: list[Item] = [_user("u1", huge), _call("c1"), _result("c1"), _user("u2", "继续")]
    # The default round_ask raises if a compression is attempted.
    assignments = _assignments(
        items,
        {"u1": [_segment(0, len(huge), huge)], "u2": [_segment(0, 2, "继续")]},
        FULL,
        _new_then_first([]),
    )
    assert assignments[-1].needs_review and assignments[-1].topic is None


def test_a_rerun_reuses_the_compressions_in_force() -> None:
    events = _long_run([], [])
    first = next(e for e in events if isinstance(e, ToolCompression))
    again = _long_run([], [], [first])

    assert first not in again, "a compression already in force is not written again"
    assert next(e for e in again if isinstance(e, ToolCompression)).begin == first.through, again


def test_earlier_passages_count_against_the_budget(no_following: None) -> None:
    t_prompts: list[str] = []
    _long_run([], t_prompts)
    budget = PROMPT_BUDGET
    with_first_only = [p for p in t_prompts if "压缩1" in p and "压缩2" not in p]
    used = _heavy_results(T_SYSTEM_PROMPT) + _heavy_results(with_first_only[-1])

    assert used <= budget, f"the last prompt before the second compression must fit: {used:,}"
    assert used + PROMPT_BUDGET // 8 > budget, (
        f"second compression too early: {used:,} of {budget:,} used with passage 1 counted"
    )


def test_what_call_g_sees_ahead_counts_against_the_budget() -> None:
    g_prompts: list[str] = []

    def aggregate(prompt: str) -> str:
        g_prompts.append(prompt)
        return _one_aggregate(prompt)

    _long_run([], [], aggregate=aggregate)
    budget = PROMPT_BUDGET
    ahead = [p for p in g_prompts if "【工具结果】" in p.split("<此后的对话>")[1]]
    used = [_heavy_results(G_SYSTEM_PROMPT) + _heavy_results(p) for p in ahead]

    assert all(u <= budget for u in used), f"a prompt with what follows must fit: {used}"
    assert max(used) + PROMPT_BUDGET // 8 > budget, f"never near the budget: {max(used):,}"


def test_call_g_alone_sees_what_follows_the_unit() -> None:
    aggregate_prompts: list[str] = []
    match_prompts: list[str] = []

    def aggregate(prompt: str) -> str:
        aggregate_prompts.append(prompt)
        return _one_aggregate(prompt)

    def tool_intent(prompt: str) -> str:
        match_prompts.append(prompt)
        return _no_repeats(prompt)

    _assignments(
        TIMELINE,
        SEGMENTS,
        _two_intents(),
        _new_then_first([]),
        aggregate=aggregate,
        tool_intent=tool_intent,
    )

    following = aggregate_prompts[0].split("<此后的对话>")[1]
    assert "意图c2" in following, aggregate_prompts[0]
    assert match_prompts, "c2 joins an aggregate that has members"
    assert all("<此后的对话>" not in p for p in match_prompts), match_prompts


def test_an_earlier_round_is_compressed_before_the_current_one(no_following: None) -> None:
    items: list[Item] = [_user("u1", "第一轮")]
    items += [r for n in range(7) for r in (_call(f"c{n}"), _result(f"c{n}"))]
    items += [_user("u2", "第二轮")]
    items += [r for n in range(7, 11) for r in (_call(f"c{n}"), _result(f"c{n}"))]
    digests = Digests(
        calls={f"c{n}": _call_digest(f"c{n}", f"意图{n}") for n in range(11)},
        results={
            f"c{n}": ResultDigest(tool_use_id=f"c{n}", summaries=[f"结果{n}"]) for n in range(11)
        },
    )
    segments = {"u1": [_segment(0, 3, "第一轮")], "u2": [_segment(0, 3, "第二轮")]}
    asks = Asks(
        topic=_reviewed(_new_then_first([])),
        signal=_reviewed(_no_signal_intents),
        registry=_reviewed(_all_new),
        aggregate=_reviewed(_one_aggregate),
        tool_intent=_reviewed(_no_repeats),
        relation=_reviewed(_no_edges),
        step_relation=_reviewed(_no_edges),
        standing=_reviewed(_not_asked),
        outcome=_reviewed(_no_outcomes),
        outcome_summary=_reviewed(_no_outcomes_summary),
        outcome_update=_reviewed(_unchanged_outcomes),
        round=_reviewed(lambda _: json.dumps({"summary": "压缩"})),
        segment=_reviewed(_not_asked),
        rule_segment=_reviewed(_not_asked),
        rule_registry=_reviewed(_not_asked),
        expand=NO_EXPANSION,
    )
    stores = Stores(merged_file="merged.jsonl", items=items)
    events = list(extract_units(items, segments, digests, [], [], asks, _heavy_results, stores, 2))
    first = next(e for e in events if isinstance(e, ToolCompression))

    assert (first.begin, first.through <= 15) == (1, True), first


ONE_ROUND: list[Item] = [
    _user("u1", "第一条"),
    _call("c1"),
    _result("c1"),
    _call("c2"),
    _result("c2"),
]
ONE_SEGMENT = {"u1": [_segment(0, 3)]}
# Both calls are filed before the first result, so the second result can update an
# aggregate the first one completed.
TWO_CALLS_THEN_RESULTS: list[Item] = [
    _user("u1", "第一条"),
    _call("c1"),
    _call("c2"),
    _result("c1"),
    _result("c2"),
]


def _one_round(
    relation: Ask = _no_edges,
    outcome: Ask = _no_outcomes,
    aggregate: Ask = _one_aggregate,
    outcome_update: Ask = _unchanged_outcomes,
    items: list[Item] = ONE_ROUND,
    registry: Ask = _all_new,
) -> tuple[list[Assignment], Stores]:
    stores = Stores(merged_file="merged.jsonl", items=items)
    got = _assignments(
        items,
        ONE_SEGMENT,
        FULL,
        _new_then_first([]),
        aggregate=aggregate,
        registry=registry,
        stores=stores,
        relation=relation,
        step_relation=relation,
        outcome=outcome,
        outcome_update=outcome_update,
    )
    return got, stores


def _edges(stores: Stores) -> list[tuple[str, str, str, str | None]]:
    graph = stores.stores["T001"].meta.graph
    return [(e.from_, e.to, e.relation, e.span) for e in graph.edges]


def test_an_update_replaces_the_text_and_the_edges_of_the_aggregates_node() -> None:
    _, stores = _one_round(
        items=TWO_CALLS_THEN_RESULTS,
        outcome=lambda prompt: '{"outcomes": [{"relation": "satisfies", "target": "G001"}]}',
        outcome_update=lambda prompt: json.dumps(
            {
                "outcomes": [{"relation": "satisfies", "target": "G001"}],
                "summary": "合并",
            }
        ),
    )

    graph = stores.stores["T001"].meta.graph
    node = graph.nodes["O001"]
    assert node.type == "aggregate_observation" and node.aggregate == "G001", node
    assert node.label == "合并", node
    assert [(e.from_, e.to, e.relation, e.evidence) for e in graph.edges] == [
        ("O001", "G001", "satisfies", (Address(3, "d", 0, 4),))
    ], graph.edges
    nodes = graph_with_status(graph, stores.evidence_ids, {}, stores.resolve)["nodes"]
    status = nodes["G001"]["status"]  # type: ignore[index]
    assert status == "已完成", status


def test_an_update_that_no_longer_shows_it_done_puts_the_aggregate_back_to_pending() -> None:
    _, stores = _one_round(
        items=TWO_CALLS_THEN_RESULTS,
        outcome=lambda prompt: '{"outcomes": [{"relation": "satisfies", "target": "G001"}]}',
        outcome_update=lambda _: '{"outcomes": [], "summary": "已撤销"}',
    )

    graph = stores.stores["T001"].meta.graph
    assert graph.edges == [], graph.edges
    nodes = graph_with_status(graph, stores.evidence_ids, {}, stores.resolve)["nodes"]
    status = nodes["G001"]["status"]  # type: ignore[index]
    assert status == "待完成", status


_SATISFIES_G001 = '{"outcomes": [{"relation": "satisfies", "target": "G001"}]}'


def test_work_after_an_aggregate_is_done_opens_a_new_one_that_call_c_may_link() -> None:
    seen: list[list[object]] = []

    def aggregate(prompt: str) -> str:
        candidates = _header(prompt)["candidates"]
        assert isinstance(candidates, list)
        seen.append(candidates)
        return json.dumps({"answers": [{"aggregate": "NEW", "title": "调查项目"}]})

    relation_candidates: list[object] = []

    def relation(prompt: str) -> str:
        relation_candidates.append(_header(prompt)["candidates"])
        return '{"edges": []}'

    _, stores = _one_round(
        outcome=lambda prompt: _SATISFIES_G001, aggregate=aggregate, relation=relation
    )

    assert seen == [[], []], "a completed aggregate is no candidate of call G"
    nodes = stores.stores["T001"].meta.graph.nodes
    assert [i for i, n in nodes.items() if n.type == "aggregate"] == ["G001", "G002"], nodes
    assert "G001" in str(relation_candidates[-1]), "an edge may still point at a completed node"


def test_call_c_pages_through_a_long_record_and_quotes_its_second_page(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    late = "第二页里独特的一句"
    text = "y" * 4_500 + late + "y" * 500
    first_result = _result("c1").model_copy(update={"text": text})
    items = [ONE_ROUND[0], ONE_ROUND[1], first_result, *ONE_ROUND[3:]]
    asked = [["O001"], ["X2"], ["X2.2"], []]

    def need(prompt: str) -> str:
        shown = prompt.count("的原文（") + ("<展开的工具记录>" in prompt)
        return json.dumps({"need": asked[shown]})

    tasks: list[str] = []

    def relation(prompt: str) -> str:
        if "X2.2 的原文" not in prompt:
            return '{"edges": []}'
        tasks.append(prompt)
        edge = {"from": "O001", "to": "G002", "relation": "triggers", "evidence": late}
        return json.dumps({"edges": [edge]}, ensure_ascii=False)

    monkeypatch.setitem(NO_EXPANSION, "C", need)
    _, stores = _one_round(outcome=lambda prompt: _SATISFIES_G001, relation=relation, items=items)

    assert len(tasks) == 1, tasks
    assert tasks[0].index("</header>") < tasks[0].index("<展开的工具记录>"), tasks[0]
    shown = tasks[0].split("<展开的工具记录>\n")[1].split("\n</展开的工具记录>")[0]
    listing, first, second = shown.split("\n\n")
    assert listing.splitlines() == [
        "O001 的工具记录（第 1 轮展开）：",
        "X1【AI 的工具调用】",
        "Bash 意图：意图c1 对象：对象c1",
        "X2【工具结果】",
        "结果c1",
    ], listing
    page = RECORD_CHARS
    assert first == (
        f"X2 的原文（第 2 轮展开，第 1 页，共 2 页，字符 [0, {page})）：\n{text[:page]}"
        f"\n（这条记录共 {len(text)} 个字符，其余各页的编号是 X2.2。）"
    ), first[-120:]
    assert second == (
        f"X2.2 的原文（第 3 轮展开，第 2 页，共 2 页，字符 [{page}, {len(text)})）：\n{text[page:]}"
    ), second[:120]
    edges = [e for e in stores.stores["T001"].meta.graph.edges if e.relation == "triggers"]
    begin = text.index(late)
    assert [e.evidence for e in edges] == [(Address(2, "r", begin, begin + len(late)),)], edges
    assert stores.resolve(edges[0].evidence) == late


def test_call_c_reads_an_excerpt_in_conversation_order_although_expanded_records_come_last(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked = [["O001"], []]
    monkeypatch.setitem(
        NO_EXPANSION, "C", lambda prompt: json.dumps({"need": asked["<展开的工具记录>" in prompt]})
    )
    rejected: list[str] = []

    def relation(prompt: str) -> str:
        if "<展开的工具记录>" not in prompt:
            return '{"edges": []}'
        rejected.extend(p for p in [prompt] if "回答没有通过检查" in p)
        edge = {"from": "O001", "to": "G002", "relation": "triggers", "evidence": "意图c2…对象："}
        return json.dumps({"edges": [edge]}, ensure_ascii=False)

    _, stores = _one_round(outcome=lambda prompt: _SATISFIES_G001, relation=relation)

    assert not rejected, rejected[0][-200:]
    edges = [e for e in stores.stores["T001"].meta.graph.edges if e.relation == "triggers"]
    assert [{a.item for a in e.evidence} for e in edges] == [{3}], edges


def test_header_ids_resolve_to_the_stored_digest_ranges() -> None:
    graphs: list[object] = []

    def relation(prompt: str) -> str:
        graphs.append(_header(prompt)["graph"])
        return '{"edges": []}'

    _, stores = _one_round(outcome=lambda prompt: _SATISFIES_G001, relation=relation)

    shown = graphs[-1]
    assert isinstance(shown, dict), shown
    assert shown["edges"] == [
        {"from": "O001", "to": "G001", "relation": "satisfies", "evidence": "E001"}
    ], shown["edges"]
    stored = stores.stores["T001"].meta.graph.edges
    assert [e.evidence for e in stored] == [(Address(2, "d", 0, 4),), (Address(4, "d", 0, 4),)]
    assert [stores.resolve(e.evidence) for e in stored] == ["结果c1", "结果c2"]
    assert [stores.evidence_ids[e.evidence] for e in stored] == ["E001", "E002"]


def test_edges_with_the_same_evidence_share_an_id_and_the_table_lists_each_once(
    tmp_path: Path,
) -> None:
    stores = Stores(merged_file="merged.jsonl", items=[])
    stores.open_topic("T001")

    for _ in range(4):
        stores.register_intent("T001", stores.next_intent_id(), "Check", "user", False)

    def edge(source: str, evidence: Pointers) -> Edge:
        return Edge.model_validate(
            {"from": source, "to": "I001", "relation": "serves", "evidence": evidence}
        )

    first: Pointers = (Address(0, "r", 0, 2),)
    second: Pointers = (Address(0, "r", 2, 4),)
    stores.add_edges("T001", [edge("I002", first), edge("I003", second), edge("I004", first)])
    stores.add_edges("T001", [edge("I002", (Address(0, "r", 4, 6),))])

    graph = graph_with_status(
        stores.stores["T001"].meta.graph, stores.evidence_ids, {}, stores.resolve
    )
    shown = [e["evidence"] for e in graph["edges"]]  # type: ignore[attr-defined]
    assert shown == ["E001", "E002", "E001"], shown
    path = tmp_path / "evidence.jsonl"
    write_evidence(path, stores)
    table = [EvidenceEntry.model_validate_json(line) for line in path.read_text().splitlines()]
    assert [(e.id, e.evidence) for e in table] == [("E001", first), ("E002", second)], table


def test_a_completed_intent_is_no_candidate_of_call_b() -> None:
    first, second = _said("做第一件事"), _said("再做第一件事")
    segments = {k: v for k, v in _with_user_intents(first, second).items() if k in {"u1", "u2"}}
    asked: list[object] = []

    def registry(prompt: str) -> str:
        asked.append(_header(prompt)["candidates"])
        return _all_new(prompt)

    items: list[Item] = [_user("u1", "第一条"), _call("c1"), _result("c1"), _user("u2", "第二条")]
    stores = Stores(merged_file="merged.jsonl", items=items)
    _assignments(
        items,
        segments,
        FULL,
        _new_then_first([]),
        stores=stores,
        registry=registry,
        outcome=lambda prompt: '{"outcomes": [{"relation": "satisfies", "target": "I001"}]}',
    )

    assert asked == [], "with I001 done, call B has no candidates and is skipped"
    nodes = stores.stores["T001"].meta.graph.nodes
    assert [i for i, n in nodes.items() if n.type == "intent"] == ["I001", "I002"], nodes


def test_calls_and_results_are_paired_outside_the_graph() -> None:
    _, stores = _one_round()

    meta = stores.stores["T001"].meta
    got = [(p.tool_use_id, p.result) for p in meta.tool_pairs["G001"]]
    assert got == [("c1", "结果c1"), ("c2", "结果c2")], got
    assert sum(n.type == "aggregate_observation" for n in meta.graph.nodes.values()) == 1


def test_an_aggregates_first_result_is_its_observation_as_summarized() -> None:
    titles = iter(["甲", "乙"])

    def aggregate(prompt: str) -> str:
        return json.dumps({"answers": [{"aggregate": "NEW", "title": next(titles)}]})

    _, stores = _one_round(aggregate=aggregate)

    nodes = stores.stores["T001"].meta.graph.nodes
    got = [(i, n.label) for i, n in nodes.items() if n.type == "aggregate_observation"]
    assert got == [("O001", "结果c1"), ("O002", "结果c2")], got


def test_a_call_that_joins_an_existing_aggregate_is_asked_only_for_its_step() -> None:
    asked: list[tuple[str, str]] = []

    def ask_for(name: str) -> Ask:
        def answer(prompt: str) -> str:
            asked.append((name, re.findall(r'"unit_intents":\s*\[\{"id":\s*"(\w+)"', prompt)[0]))
            return '{"edges": []}'

        return answer

    stores = Stores(merged_file="merged.jsonl", items=ONE_ROUND)
    _assignments(
        ONE_ROUND,
        ONE_SEGMENT,
        FULL,
        _new_then_first([]),
        stores=stores,
        relation=ask_for("relation"),
        step_relation=ask_for("step_relation"),
    )

    assert asked == [("relation", "G001"), ("step_relation", "G001")], asked


def test_call_c_drops_a_trigger_into_the_aggregate_that_produced_the_observation() -> None:
    prompts: list[str] = []

    def relation(prompt: str) -> str:
        prompts.append(prompt)
        if "O001" not in prompt:
            return '{"edges": []}'
        edge = {"from": "O001", "to": "G001", "relation": "triggers", "evidence": "结果c1"}
        return json.dumps({"edges": [edge]})

    got, stores = _one_round(relation=relation)

    assert not any("回答没有通过检查" in p for p in prompts), "dropping the edge must not ask again"
    assert not any(a.needs_review for a in got), got
    assert _edges(stores) == [], "the dropped edge must not be stored"


def test_call_c_retries_an_edge_against_the_direction_of_its_relation() -> None:
    prompts: list[str] = []

    def relation(prompt: str) -> str:
        prompts.append(prompt)
        if "O001" not in prompt or len(prompts) > 2:
            return '{"edges": []}'
        edge = {"from": "G001", "to": "O001", "relation": "triggers", "evidence": "结果c1"}
        return json.dumps({"edges": [edge]})

    got, stores = _one_round(relation=relation)

    assert "方向必须是" in prompts[2], prompts[2]
    assert not any(a.needs_review for a in got), got
    assert _edges(stores) == [], "the rejected edge must not be stored"


def test_call_c_keeps_an_aggregate_responding_to_what_the_user_said() -> None:
    prompts: list[str] = []

    def relation(prompt: str) -> str:
        prompts.append(prompt)
        unit = re.findall(r'"unit_intents":\s*\[\{"id":\s*"(\w+)"', prompt)[0]
        if unit != "G001":
            return '{"edges": []}'
        edge = {"from": "G001", "to": "I001", "relation": "responds", "evidence": "第一条"}
        return json.dumps({"edges": [edge]})

    timeline: list[Item] = [_user("u1", "第一条"), _call("c1"), _result("c1")]
    said = StatedIntent(text="说话", evidence="第", explicit=True, note="")
    segments = {"u1": [Segment(start=0, end=3, text="第一条", intents=[said], attempts=1)]}
    stores = Stores(merged_file="merged.jsonl", items=timeline)
    got = _assignments(
        timeline, segments, FULL, _new_then_first([]), stores=stores, relation=relation
    )

    assert not any("回答没有通过检查" in p for p in prompts), prompts
    assert not any(a.needs_review for a in got), got
    assert [e[:3] for e in _edges(stores)] == [("G001", "I001", "responds")], _edges(stores)


def test_call_c_keeps_responds_between_user_and_ai_and_retries_it_between_two_users() -> None:
    timeline: list[Item] = [
        _user("u1", "第一条"),
        AIText(source=_source("a1"), text="第二条"),
        _user("u2", "第三条"),
    ]
    said = StatedIntent(text="说话", evidence="第", explicit=True, note="")
    segments = {
        u: [Segment(start=0, end=3, text=body, intents=[said], attempts=1)]
        for u, body in (("u1", "第一条"), ("a1", "第二条"), ("u2", "第三条"))
    }
    stores = Stores(merged_file="merged.jsonl", items=timeline)
    prompts: list[str] = []

    def relation(prompt: str) -> str:
        prompts.append(prompt)
        unit = re.findall(r'"unit_intents":\s*\[\{"id":\s*"(\w+)"', prompt)[0]
        if unit == "I001" or len(prompts) > 3:
            return '{"edges": []}'
        edge = {"from": unit, "to": "I001", "relation": "responds", "evidence": "第二条"}
        return json.dumps({"edges": [edge]})

    _assignments(timeline, segments, FULL, _new_then_first([]), stores=stores, relation=relation)

    assert (
        "responds 只连用户和 AI 之间的相互回应，('I003', 'I001') 两端都是用户一方的。" in prompts[3]
    ), prompts[3]
    assert [e[:3] for e in _edges(stores)] == [("I002", "I001", "responds")], _edges(stores)


def test_call_c_keeps_responds_from_a_user_signal_to_the_ai() -> None:
    interrupt = UserSignal(
        source=_source("s1"),
        signal="interrupt",
        text="[Request interrupted by user]",
        tool_use_id=None,
    )
    timeline: list[Item] = [
        _user("u1", "第一条"),
        AIText(source=_source("a1"), text="第二条"),
        interrupt,
    ]
    said = StatedIntent(text="说话", evidence="第", explicit=True, note="")
    segments = {
        u: [Segment(start=0, end=3, text=body, intents=[said], attempts=1)]
        for u, body in (("u1", "第一条"), ("a1", "第二条"))
    }
    stores = Stores(merged_file="merged.jsonl", items=timeline)
    prompts: list[str] = []

    def signal(prompt: str) -> str:
        intent = {"text": "停下", "evidence": "Request interrupted", "explicit": True, "note": ""}
        return json.dumps({"intents": [intent]})

    def relation(prompt: str) -> str:
        prompts.append(prompt)
        unit = re.findall(r'"unit_intents":\s*\[\{"id":\s*"(\w+)"', prompt)[0]
        if unit != "I003":
            return '{"edges": []}'
        edge = {
            "from": unit,
            "to": "I002",
            "relation": "responds",
            "evidence": "Request interrupted",
        }
        return json.dumps({"edges": [edge]})

    got = _assignments(
        timeline,
        segments,
        FULL,
        _new_then_first([]),
        signal=signal,
        stores=stores,
        relation=relation,
    )

    assert not any(a.needs_review for a in got), [a.review_reason for a in got]
    assert [e[:3] for e in _edges(stores)] == [("I003", "I002", "responds")], _edges(stores)


def test_call_c_does_not_offer_or_keep_an_edge_between_intents_of_one_speech() -> None:
    timeline: list[Item] = [_user("u1", "第一条第二条")]
    said = StatedIntent(text="做事", evidence="第", explicit=True, note="")
    segments = {
        "u1": [
            Segment(start=a, end=a + 3, text="第一条第二条"[a : a + 3], intents=[said], attempts=1)
            for a in (0, 3)
        ]
    }
    stores = Stores(merged_file="merged.jsonl", items=timeline)
    prompts: list[str] = []

    def relation(prompt: str) -> str:
        prompts.append(prompt)
        if len(prompts) != 2:
            return '{"edges": []}'
        edge = {"from": "I002", "to": "I001", "relation": "serves", "evidence": "第"}
        return json.dumps({"edges": [edge]})

    def registry(prompt: str) -> str:
        return json.dumps({"answers": [{"match": "NEW", "complete": True}]})

    _assignments(
        timeline,
        segments,
        FULL,
        _new_then_first([]),
        registry=registry,
        stores=stores,
        relation=relation,
    )

    assert _header(prompts[1])["candidates"] == [], _header(prompts[1])["candidates"]
    assert len(prompts) == 2, "dropping the edge must not ask again"
    assert _edges(stores) == [], _edges(stores)


def test_an_incomplete_intent_serves_the_one_it_adds_to_without_asking_call_c() -> None:
    timeline: list[Item] = [_user("u1", "第一条"), _user("u2", "第二条")]
    said = StatedIntent(text="做事", evidence="第", explicit=True, note="")
    segments = {
        u: [Segment(start=0, end=3, text=body, intents=[said], attempts=1)]
        for u, body in (("u1", "第一条"), ("u2", "第二条"))
    }
    stores = Stores(merged_file="merged.jsonl", items=timeline)

    def registry(prompt: str) -> str:
        return json.dumps({"answers": [{"match": "I001", "complete": False}]})

    _assignments(timeline, segments, FULL, _new_then_first([]), registry=registry, stores=stores)

    assert _edges(stores) == [("I002", "I001", "serves", "S002")], _edges(stores)


def test_an_intent_done_when_said_is_registered_done_and_offered_to_no_later_unit() -> None:
    timeline: list[Item] = [_user("u1", "第一条"), _user("u2", "第二条")]
    told = StatedIntent(text="告知", evidence="第", explicit=True, note="", done_when_said=True)
    segments = {
        u: [Segment(start=0, end=3, text=body, intents=[told], attempts=1)]
        for u, body in (("u1", "第一条"), ("u2", "第二条"))
    }
    stores = Stores(merged_file="merged.jsonl", items=timeline)
    asked: list[str] = []

    def registry(prompt: str) -> str:
        asked.append(prompt)
        return json.dumps({"answers": [{"match": "NEW", "complete": True}]})

    _assignments(timeline, segments, FULL, _new_then_first([]), registry=registry, stores=stores)

    graph = stores.stores["T001"].meta.graph
    node = graph.nodes["I001"]
    assert isinstance(node, IntentNode), node
    assert node.done_when_said is True, node
    assert completed(graph) == {"I001", "I002"}, completed(graph)
    assert asked == [], "a done intent is no candidate, so call B has nothing to ask"


def test_a_failed_call_d_leaves_a_needs_review_node() -> None:
    _, stores = _one_round(
        outcome=lambda prompt: '{"outcomes": [{"relation": "x", "target": "y"}]}'
    )

    node = stores.stores["T001"].meta.graph.nodes["O001"]
    assert node.type == "observation" and node.needs_review is True, node
    assert node.origin == "system" and node.source.tool_use_id == "c1"
    assert not stores.system_messages


def test_replaying_the_assignments_rebuilds_the_same_stores() -> None:
    answers = iter(['{"outcomes": [{"relation": "blocks", "target": "G001"}]}'])

    def outcome(prompt: str) -> str:
        return next(answers, '{"outcomes": []}')

    got, stores = _one_round(outcome=outcome)
    replayed = Stores(merged_file="merged.jsonl", items=ONE_ROUND)
    assert _assignments(ONE_ROUND, ONE_SEGMENT, FULL, _no_round, done=got, stores=replayed) == [], (
        "every unit is done"
    )

    assert replayed.stores == stores.stores


def test_a_new_topic_does_not_hide_a_failure_from_the_log() -> None:
    unit = UnitRef(kind="user_segment", uuid="u1", chars=(0, 3))
    record = Assignment(
        unit=unit,
        topic="T001",
        new_title="标题",
        needs_review=True,
        review_reason="原因",
        attempts=1,
    )

    got = log_lines(record)

    assert len(got) == 2 and "new topic" in got[0] and "needs_review" in got[1], got


def test_a_message_without_intents_is_logged_as_a_placeholder() -> None:
    got = _assignments([_user("u1", "第一条")], ONE_SEGMENT, FULL, _new_then_first([]))

    assert got[0].placeholder, got
    assert any("placeholder" in line for line in log_lines(got[0])), got


def test_a_whole_rule_section_of_facts_is_a_placeholder_without_review() -> None:
    rule = SystemRules(
        source=_source("r"), name="Demo.md", heading="Facts", body="# Facts\nOne file."
    )
    items: list[Item] = [rule]
    stores = Stores(merged_file="merged.jsonl", items=items)
    (record,) = _assignments(
        items,
        {},
        Digests(),
        _new_then_first([]),
        stores=stores,
        rule_segment=_Script('{"intents":[],"segment_end":"One file."}'),
        rule_registry=_not_asked,
        relation=_not_asked,
    )
    assert record.placeholder and not record.needs_review and record.review_reason is None
    assert any("rule section" in line and "placeholder" in line for line in log_lines(record))
    assert not stores.stores and not stores.standing.graph.nodes
    (span,) = stores.standing.spans
    assert span.text == rule.body and not span.intents and not span.needs_review


def test_a_fact_segment_needs_no_review_but_an_unlocated_rule_segment_does() -> None:
    rule = SystemRules(source=_source("r"), name="Demo.md", heading="", body="One file. Read it.")
    items: list[Item] = [rule]
    stores = Stores(merged_file="merged.jsonl", items=items)
    segments: dict[str, list[Segment]] = {}

    def cut(prompt: str) -> str:
        if "<剩余>\nOne file." in prompt:
            return '{"intents":[],"segment_end":"One file."}'
        return '{"intents":[],"segment_end":"Missing."}'

    first, last = _assignments(
        items,
        segments,
        Digests(),
        _new_then_first([]),
        stores=stores,
        rule_segment=cut,
        rule_registry=_not_asked,
        relation=_not_asked,
    )
    assert not first.placeholder and not first.needs_review
    assert not last.placeholder and last.needs_review
    assert [s.needs_review for s in segments["r"]] == [False, True]
    assert last.review_reason == segments["r"][1].review_reason
    assert last.review_reason and "Missing." in last.review_reason
    assert [(s.text, s.needs_review) for s in stores.standing.spans] == [
        ("One file. ", None),
        ("Read it.", True),
    ]


def test_a_call_whose_compression_was_capped_keeps_its_intents_for_review() -> None:
    capped = FULL.calls["c1"].model_copy(update={"review_reason": "capped"})
    digests = Digests(calls={**FULL.calls, "c1": capped}, results=FULL.results)

    got = _assignments(TIMELINE, SEGMENTS, digests, _new_then_first([]))
    call = next(a for a in got if a.unit.uuid == "c1")

    assert call.needs_review and call.review_reason is None and call.intents, call
    assert call.capped_reviews == ["level-1 compression: capped"], call


def test_a_result_whose_compression_was_capped_still_updates_its_aggregate() -> None:
    capped = FULL.results["c1"].model_copy(update={"review_reason": "capped"})
    digests = Digests(calls=FULL.calls, results={**FULL.results, "c1": capped})

    got = _assignments(TIMELINE, SEGMENTS, digests, _new_then_first([]))
    result = next(a for a in got if a.unit.uuid == "r-c1")

    assert result.needs_review and result.review_reason is None and result.aggregate_observations, (
        result
    )
    assert result.capped_reviews == ["level-1 compression: capped"], result


def _capped_first(times: int) -> tuple[Ask, list[str]]:
    """Call T whose first `times` replies reached the thinking cap, each still answering NEW."""
    prompts: list[str] = []
    answer = json.dumps({"topic": "NEW", "title": "事"})

    def ask(prompt: str) -> str:
        prompts.append(prompt)
        if len(prompts) <= times:
            raise ThinkingCapped("capped", answer, Path(f"capped-{len(prompts)}.jsonl"))
        return _new_then_first([])(prompt)

    return ask, prompts


def test_a_capped_answer_that_passes_validation_is_kept_and_checked() -> None:
    ask, _ = _capped_first(1)
    got = _run(ask)
    first = got[0]

    assert (first.topic, first.needs_review, first.attempts) == ("T001", True, 3), first
    assert len(first.capped_reviews) == 1, first
    assert first.capped_reviews[0].startswith("call T: "), first.capped_reviews
    assert "capped-1.jsonl" in first.capped_reviews[0], "the review points at the capped call"
    assert any(line.startswith("capped in T001: ") for line in log_lines(first)), log_lines(first)
    assert all(a.topic == "T001" for a in got), "the units after it run as usual"


def test_a_capped_answer_that_does_not_parse_is_a_failed_call_and_its_error_is_fed_back() -> None:
    prompts: list[str] = []

    def ask(prompt: str) -> str:
        prompts.append(prompt)
        if len(prompts) == 1:
            raise ThinkingCapped("capped", "不是 JSON", Path("capped.jsonl"))
        return _new_then_first([])(prompt)

    first = _run(ask)[0]

    assert (first.topic, first.attempts, first.capped_reviews) == ("T001", 4, []), first
    assert "回答没有通过检查" not in prompts[0], prompts[0]
    assert "回答没有通过检查" in prompts[1], prompts[1]


def test_an_expansion_round_and_the_task_read_the_same_observation_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    timeline = [*ONE_ROUND, _user("u9", "第九条")]
    segments = {**ONE_SEGMENT, "u9": [_segment(0, 3, "第九条")]}
    seen: list[str] = []
    tasks: list[str] = []

    def need(prompt: str) -> str:
        if "第九条" not in prompt:
            return '{"need":[]}'
        seen.append(prompt)
        return '{"need":["E001"]}' if len(seen) == 1 else '{"need":[]}'

    monkeypatch.setitem(NO_EXPANSION, "T", need)
    _assignments(
        timeline, segments, FULL, _new_then_first(tasks), outcome=lambda _: _SATISFIES_G001
    )
    assert len(seen) == 3
    before = json.loads(seen[0].split("<header>\n")[1].split("\n</header>")[0])
    after = json.loads(seen[1].split("<header>\n")[1].split("\n</header>")[0])
    assert before["graphs"]["T001"]["edges"][0]["evidence"] == "E001"
    edge = after["graphs"]["T001"]["edges"][0]
    assert (edge["evidence"], edge["expanded_round"]) == ("结果c1", 1)
    assert _header(tasks[-1]) == after
    assert seen[1].startswith(tasks[-1] + "\n\n这是第 2 轮")


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ('{"outcomes":[{"relation":"blocks","target":"G001"}],"summary":"仍受阻"}', "blocks"),
        ('{"outcomes":[{"relation":"satisfies","target":"G001"}],"summary":"完成"}', "satisfies"),
    ],
)
def test_an_update_keeps_a_block_it_repeats_with_its_evidence_or_replaces_it(
    answer: str, expected: str
) -> None:
    _, stores = _one_round(
        items=TWO_CALLS_THEN_RESULTS,
        outcome=lambda _: '{"outcomes":[{"relation":"blocks","target":"G001"}]}',
        outcome_update=lambda _: answer,
    )
    edges = stores.stores["T001"].meta.graph.edges
    assert [(e.relation, e.evidence) for e in edges] == [
        (expected, (Address(3 if expected == "blocks" else 4, "d", 0, 4),))
    ]


def test_an_aggregate_update_is_shown_the_outcomes_it_already_holds() -> None:
    headers = []

    def outcome_update(prompt: str) -> str:
        headers.append(_header(prompt))
        return '{"outcomes":[],"summary":"仍在等"}'

    _one_round(
        items=TWO_CALLS_THEN_RESULTS,
        outcome=lambda _: '{"outcomes":[{"relation":"blocks","target":"G001"}]}',
        outcome_update=outcome_update,
    )
    got = headers[0]["outcomes_so_far"]
    assert got == [{"relation": "blocks", "target": "G001"}], got


def test_an_aggregate_update_retries_a_missing_summary_or_contradictory_outcomes() -> None:
    contradictory = [
        {"relation": "satisfies", "target": "G001"},
        {"relation": "blocks", "target": "G001"},
    ]
    answers = iter(
        [
            '{"outcomes":[]}',
            json.dumps({"outcomes": contradictory, "summary": "矛盾"}),
            '{"outcomes":[],"summary":"不再成立"}',
        ]
    )
    _, stores = _one_round(
        items=TWO_CALLS_THEN_RESULTS,
        outcome=lambda _: _SATISFIES_G001,
        outcome_update=lambda _: next(answers),
    )
    assert list(answers) == []
    assert stores.stores["T001"].meta.graph.edges == []


def test_unrelated_topics_supply_context_but_c_can_only_link_its_candidates() -> None:
    timeline: list[Item] = [_user("u1", "第一条"), _user("u2", "第二条")]
    stores = Stores(merged_file="demo", items=timeline)
    headers = []

    def relation(prompt: str) -> str:
        headers.append(_header(prompt))
        return '{"edges":[]}'

    _assignments(
        timeline,
        {
            u: [_segment(0, 3, body).model_copy(update={"intents": _said(t)})]
            for u, body, t in (("u1", "第一条", "第一件事"), ("u2", "第二条", "第二件事"))
        },
        FULL,
        lambda _: '{"topic":"NEW","title":"新话题"}',
        stores=stores,
        relation=relation,
    )
    last = headers[-1]
    assert last["current_topic"] == "T002" and last["candidates"] == []
    assert "I001" in last["other_graphs"]["T001"]["nodes"]  # type: ignore[index]


def test_expansion_cannot_request_retired_evidence() -> None:
    from intent_aligner.extract import _visible_evidence

    _, stores = _one_round(
        items=TWO_CALLS_THEN_RESULTS,
        outcome=lambda _: _SATISFIES_G001,
        outcome_update=lambda _: '{"outcomes":[],"summary":"撤销"}',
    )
    assert "E001" in stores.evidence_ids.values()
    assert not _visible_evidence(stores)


def test_segmentation_budget_accounts_for_the_actual_expansion_note(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from intent_aligner import segment
    from intent_aligner.window import FixedWindowError

    monkeypatch.setattr(segment, "PROMPT_BUDGET", 5_000)
    with pytest.raises(FixedWindowError):
        segment.message_window(
            "{}", [_user("demo", "分段")], 0, Digests(), [], len, 1, start=1, note="E001 " * 1_000
        )


def test_pointer_assignments_and_topic_yaml_round_trip_on_resume(tmp_path: Path) -> None:
    items = ONE_ROUND
    records, stores = _one_round(outcome=lambda _: _SATISFIES_G001)
    saved = [Assignment.model_validate_json(a.model_dump_json(by_alias=True)) for a in records]
    resumed = Stores(merged_file=stores.merged_file, items=items)
    more = _assignments(items, ONE_SEGMENT, FULL, _not_asked, done=saved, stores=resumed)
    assert not more and resumed.evidence_ids == stores.evidence_ids
    write_topic_files(tmp_path, topics_from(saved, tmp_path), resumed)
    topic_file = tmp_path / "topics" / "T001.yaml"
    assert "evidence: [[2, d, 0, 4]]" in topic_file.read_text()
    topic = load_store(topic_file)
    edge = topic.meta.graph.edges[0]
    assert resumed.resolve(edge.evidence) == "结果c1"
    tool_intent = next(intent for span in topic.spans for intent in span.intents)
    assert resumed.resolve(tool_intent.evidence) == "Bash"
    entry = json.loads((tmp_path / "evidence.jsonl").read_bytes().splitlines()[0])
    assert entry["evidence"] == [[2, "d", 0, 4]]


def _rule_answer(text: str) -> str:
    intent = StatedIntent(
        text="常规要求", evidence=text, explicit=True, note="", done_when_said=True
    )
    return json.dumps({"intents": [intent.model_dump()], "segment_end": text})


def _pushed(uuid: str) -> Observation:
    return Observation(
        source=_source(uuid), origin="system", text="raw" * 1000, tool_use_id=None, is_error=False
    )


def test_rules_have_no_topic_even_when_resuming(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = SystemRules(
        source=_source("a#rule-1"), name="Demo.md", heading="Tests", body="# Tests\nCheck. Verify."
    )
    second = SystemRules(
        source=_source("a#rule-2"), name="Demo.md", heading="Docs", body="# Docs\nWrite."
    )
    items: list[Item] = [_pushed("p"), first, second]
    digests = Digests(pushed={"p": PushedDigest(uuid="p", summaries=["window-only"])})
    segment = _Script(*map(_rule_answer, ["Check.", "Verify.", "Write."]))
    topics: list[str] = []
    matches: list[str] = []

    def registry(prompt: str) -> str:
        matches.append(prompt)
        return _all_new(prompt)

    monkeypatch.setitem(NO_EXPANSION, "SEG", _not_asked)
    segments: dict[str, list[Segment]] = {}
    stores = Stores(merged_file="merged.jsonl", items=items)
    records = _assignments(
        items,
        segments,
        digests,
        _new_then_first(topics),
        rule_segment=segment,
        rule_registry=registry,
        relation=_not_asked,
        stores=stores,
    )
    assert all(a.topic is None and a.attempts == 0 for a in records)
    assert not topics and len(segment.prompts) == 3
    assert [_header(p)["candidates"] for p in matches] == [["R001"], ["R001", "R002"]]
    for prompt in [*segment.prompts, *matches]:
        assert "<此前的对话>" not in prompt and "window-only" not in prompt
        assert "graph" not in prompt and "E001" not in prompt
    for prompt in segment.prompts:
        assert "<header>" not in prompt and "R001" not in prompt
        assert all(tag in prompt for tag in ("<规则来源>", "<说话的一方>", "<已处理>", "<剩余>"))
    assert "<已处理各段的意图>" not in segment.prompts[0] + segment.prompts[2]
    earlier = segment.prompts[1].split("<已处理各段的意图>\n")[1].split("\n</已处理各段的意图>")[0]
    assert json.loads(earlier) == [[segments["a#rule-1"][0].intents[0].model_dump()]]
    assert all(set(_header(p)) == {"unit", "standing", "candidates"} for p in matches)
    assert all(not a.intents[0].done_when_said for a in records[1:])
    topic = stores.standing
    assert not completed(topic.graph)
    assert [(s.kind, s.source.heading) for s in topic.spans] == [
        ("system_text", "Tests"),
        ("system_text", "Tests"),
        ("system_text", "Docs"),
    ]
    assert "".join(s.text for s in topic.spans) == first.body + second.body
    for node in topic.graph.nodes.values():
        if isinstance(node, IntentNode):
            assert node.actor == "system" and not node.done_when_said
    write_topic_files(tmp_path, topics_from(records, tmp_path), stores)
    assert load_standing(tmp_path / "standing.yaml") == topic
    path = tmp_path / "segments.jsonl"
    path.write_text(
        MessageSegments(
            uuid=first.source.uuid, segments=[segments[first.source.uuid][0]]
        ).model_dump_json()
        + "\n"
    )
    resumed = Stores(merged_file="merged.jsonl", items=items)
    calls: list[str] = []
    tail = _assignments(
        items,
        load_segments(path),
        digests,
        _new_then_first(calls),
        done=records[:2],
        rule_segment=_Script(_rule_answer("Verify."), _rule_answer("Write.")),
        relation=_not_asked,
        stores=resumed,
    )
    assert not calls and resumed.standing == topic
    assert tail == records[2:] and resumed.stores == stores.stores
    assert resumed.system_messages == stores.system_messages


def test_only_user_and_ai_can_respond_and_rules_never_become_outcomes() -> None:
    items: list[Item] = [
        SystemRules(source=_source("r"), name="Demo.md", heading="", body="Check."),
        _user("u", "第一项"),
        AIText(source=_source("a"), text="第二项"),
        _pushed("p"),
    ]
    segments = {
        key: [_segment(0, 3, body).model_copy(update={"intents": _said(key)})]
        for key, body in (("u", "第一项"), ("a", "第二项"))
    }
    digests = Digests(pushed={"p": PushedDigest(uuid="p", summaries=["visible"])})

    c = _Script(
        '{"edges":[{"from":"I001","to":"R001","relation":"responds","evidence":"第一项"},'
        '{"from":"I001","to":"I999","relation":"triggers","evidence":"missing"}]}',
        _no_edges(""),
        _no_edges(""),
    )
    d = _Script(
        '{"outcomes":[{"target":"R001","relation":"satisfies"},'
        '{"target":"I999","relation":"blocks"}],"summary":""}',
        '{"outcomes":[{"target":"I001","relation":"satisfies"}],"summary":"done"}',
    )
    stores = Stores(merged_file="merged.jsonl", items=items)
    records = _assignments(
        items,
        segments,
        digests,
        _new_then_first([]),
        stores=stores,
        rule_segment=_Script(_rule_answer("Check.")),
        relation=c,
        standing=_Script(
            '{"links":[{"from":"I001","to":"R001","evidence":"第一项"}]}',
            _no_links(""),
        ),
        registry=_not_asked,
        rule_registry=_not_asked,
        outcome_summary=d,
    )
    assert all(not a.needs_review for a in records)
    assert c.prompts[1].split("上一轮的回答没有通过检查：")[1].splitlines()[:-1] == [
        "responds 必须一端在 unit_intents 里，另一端在 candidates 里。",
        "triggers 必须一端在 unit_intents 里，另一端在 candidates 里。",
    ]
    assert d.prompts[1].split("上一轮的回答没有通过检查：")[1].splitlines()[:-1] == [
        "outcomes 第 1 项的 target 不在 candidates 里。",
        "outcomes 第 2 项的 target 不在 candidates 里。",
        "summary 不能为空。",
    ]
    assert [_header(p)["candidates"] for p in (c.prompts[0], c.prompts[-1], d.prompts[0])] == [
        [],
        ["I001"],
        ["I001", "I002"],
    ]
    # The second prompt of each quotes the rejected reply that made the rule ID up.
    shown = [p for call in (c, d) for p in (call.prompts[0], *call.prompts[2:])]
    assert all("R001" not in p and "Check." not in p for p in shown)
    assert "visible" in d.prompts[0] and "raw" * 100 not in d.prompts[0]
    graph = stores.stores["T001"].meta.graph
    assert [(e.relation, e.to) for e in graph.edges] == [("serves", "R001"), ("satisfies", "I001")]
    assert graph.edges[-1].evidence == (Address(3, "d", 0, 7),)
    assert completed(graph) == {"I001"}
    bad = graph.edges[-1].model_copy(update={"to": "R001"})
    assert not completed(graph.model_copy(update={"edges": [bad]}))


def test_system_message_closes_intents_in_two_topics_and_resumes(tmp_path: Path) -> None:
    from intent_aligner.saved_run import load_assignments

    items: list[Item] = [
        _user("u1", "第一条"),
        AIText(source=_source("a"), text="第二条"),
        _call("c1"),
        _pushed("p"),
        _user("u3", "第三条"),
    ]
    segments = {
        key: [_segment(0, 3, body).model_copy(update={"intents": _said(body)})]
        for key, body in (("u1", "第一条"), ("a", "第二条"), ("u3", "第三条"))
    }
    digests = attrs.evolve(FULL, pushed={"p": PushedDigest(uuid="p", summaries=["完成两项"])})
    stores = Stores(merged_file="demo", items=items)
    t = _Script(
        '{"topic":"NEW","title":"一"}',
        '{"topic":"NEW","title":"二"}',
        '{"topic":"T002","title":""}',
        '{"topic":"T001","title":""}',
    )
    d = _Script(
        '{"summary":"两项已完成","outcomes":[{"target":"I002","relation":"satisfies"},{"target":"I001","relation":"satisfies"}]}'
    )
    records = _assignments(items, segments, digests, t, stores=stores, outcome_summary=d)
    header = _header(d.prompts[0])
    assert not {"graph", "current_topic", "other_graphs"} & header.keys()
    assert header["candidates"] == ["I001", "I002", "G001"]
    assert isinstance(header["graphs"], dict) and list(header["graphs"]) == ["T001", "T002"]
    next_header = _header(t.prompts[-1])
    assert next_header["system_messages"] == {"O001": {"origin": "system", "label": "两项已完成"}}
    graphs = next_header["graphs"]
    assert isinstance(graphs, dict)
    topics = topics_from(records, tmp_path)
    write_topic_files(tmp_path, topics, stores)
    for topic, target in [("T001", "I001"), ("T002", "I002")]:
        local = stores.stores[topic].meta.graph
        assert completed(local) == {target} and "O001" not in local.nodes
        assert graphs[topic]["nodes"][target]["status"] == "已完成"
        assert graphs[topic]["edges"][0]["from"] == "O001"
        saved = load_store(tmp_path / "topics" / f"{topic}.yaml").meta.graph
        assert saved.nodes == {**local.nodes, "O001": stores.system_messages["O001"]}
        (edge,) = saved.edges
        assert (edge.from_, edge.to, edge.evidence) == ("O001", target, (Address(3, "d", 0, 4),))
    path = tmp_path / "assignments.jsonl"
    path.write_text("".join(r.model_dump_json() + "\n" for r in records))
    expected = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    resumed = Stores(merged_file="demo", items=items)
    assert not _assignments(
        items, segments, digests, _not_asked, done=load_assignments(path), stores=resumed
    )
    write_topic_files(tmp_path, topics, resumed)
    assert expected == {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}


def test_cut_removes_later_system_messages_and_their_edges(tmp_path: Path) -> None:
    from intent_aligner.extract import _roll_back
    from intent_aligner.saved_run import load_assignments

    items: list[Item] = [
        _user("u1", "第一条"),
        _pushed("first"),
        _user("u2", "第二条"),
        _pushed("later"),
    ]
    segments = {
        "u1": [_segment(0, 3).model_copy(update={"intents": _said("第一条")})],
        "u2": SEGMENTS["u2"],
    }
    digests = Digests(
        pushed={key: PushedDigest(uuid=key, summaries=[key]) for key in ("first", "later")}
    )
    stores = Stores(merged_file="demo", items=items)
    d = _Script(
        _no_outcomes_summary(""),
        '{"summary":"完成","outcomes":[{"target":"I001","relation":"satisfies"}]}',
    )
    records = _assignments(
        items, segments, digests, _new_then_first([]), stores=stores, outcome_summary=d
    )
    (tmp_path / "assignments.jsonl").write_text(
        "".join(r.model_dump_json() + "\n" for r in records)
    )
    write_topic_files(tmp_path, topics_from(records, tmp_path), stores)
    topic = tmp_path / "topics/T001.yaml"
    assert completed(load_store(topic).meta.graph) == {"I001"}
    _roll_back(tmp_path, items, segments, digests, 0, 2, Path("demo"))
    assert load_assignments(tmp_path / "after-cut/assignments.jsonl") == records[2:]
    assert list(yaml.safe_load((tmp_path / "system_messages.yaml").read_text())["nodes"]) == [
        "O001"
    ]
    kept = load_store(topic).meta.graph
    assert list(kept.nodes) == ["I001"] and not kept.edges


def test_system_messages_can_trigger_a_new_ai_intent(tmp_path: Path) -> None:
    items: list[Item] = [
        _pushed("p"),
        _pushed("q").model_copy(update={"origin": "task_notification"}),
        AIText(source=_source("u"), text="第一项"),
    ]
    digests = Digests(
        pushed={key: PushedDigest(uuid=key, summaries=[key + " notice"]) for key in ("p", "q")}
    )
    c = _Script(
        '{"edges":[{"from":"O001","to":"I001","relation":"triggers","evidence":"p notice"}]}'
    )
    stores = Stores(merged_file="merged.jsonl", items=items)
    records = _assignments(
        items,
        {"u": [_segment(0, 3, "第一项").model_copy(update={"intents": _said("做事")})]},
        digests,
        _new_then_first([]),
        relation=c,
        stores=stores,
    )
    assert [a.observations[0].id for a in records[:2] if not a.edges] == ["O001", "O002"]
    assert _header(c.prompts[0])["candidates"] == ["O001", "O002"]
    graph = stores.stores["T001"].meta.graph
    assert _header(c.prompts[0])["system_messages"] == {
        "O001": {"origin": "system", "label": "概括"},
        "O002": {"origin": "task_notification", "label": "概括"},
    }
    assert list(graph.nodes) == ["I001"]
    assert graph.edges[0].evidence == (Address(0, "d", 0, 8),)
    write_topic_files(tmp_path, topics_from(records, tmp_path), stores)
    loaded = load_store(tmp_path / "topics/T001.yaml").meta.graph
    assert loaded.nodes == {**graph.nodes, "O001": stores.system_messages["O001"]}
    assert loaded.edges == graph.edges


def test_failed_system_message_stays_separate_from_a_failed_topic(tmp_path: Path) -> None:
    items: list[Item] = [_pushed("p"), _call("c1"), _result("c1")]
    digests = attrs.evolve(FULL, pushed={"p": PushedDigest(uuid="p", summaries=["brief"])})
    stores = Stores(merged_file="demo", items=items)
    records = _assignments(
        items, {}, digests, _Script("{}", "{}"), outcome_summary=lambda _: "{}", stores=stores
    )
    assert all(r.topic is None and r.needs_review for r in records)
    assert "system messages" in log_lines(records[0])[0]
    assert "unassigned" in log_lines(records[1])[0]
    write_topic_files(tmp_path, [], stores)
    messages = yaml.safe_load((tmp_path / "system_messages.yaml").read_text())["nodes"]
    assert list(messages) == ["O001"]
    node = ObservationNode.model_validate(messages["O001"])
    assert node.needs_review and node.label == "brief"
    unassigned = load_store(tmp_path / "topics" / UNASSIGNED_FILE)
    assert unassigned.spans[0].source.tool_use_ids == ["c1"]
    assert list(unassigned.meta.graph.nodes) == ["O002"]
    assert not records[-1].unit.is_system_message


def test_empty_system_push_still_has_a_review_node() -> None:
    items: list[Item] = [_pushed("empty").model_copy(update={"text": ""})]
    digests = Digests(pushed={"empty": PushedDigest(uuid="empty", summaries=[""])})
    stores = Stores(merged_file="merged.jsonl", items=items)
    _assignments(items, {}, digests, _new_then_first([]), stores=stores, outcome_summary=_not_asked)
    node = stores.system_messages["O001"]
    assert node.needs_review and node.label == ""


def test_expanding_a_short_push_keeps_its_digest_address(monkeypatch: pytest.MonkeyPatch) -> None:
    items: list[Item] = [_pushed("p").model_copy(update={"text": "notice"}), _user("u", "第一项")]
    digests = Digests(pushed={"p": PushedDigest(uuid="p", summaries=["notice"])})
    monkeypatch.setitem(NO_EXPANSION, "C", _Script('{"need":["O001"]}', '{"need":[]}'))
    c = _Script('{"edges":[{"from":"O001","to":"I001","relation":"triggers","evidence":"notice"}]}')
    records = _assignments(
        items,
        {"u": [_segment(0, 3, "第一项").model_copy(update={"intents": _said("做事")})]},
        digests,
        _new_then_first([]),
        relation=c,
    )
    assert "O001（记录 X0） 的原文" in c.prompts[0]
    assert records[1].edges[0].evidence == (Address(0, "d", 0, 6),)


def test_approval_needs_no_model_and_replays_on_the_call_aggregate() -> None:
    signal = UserSignal(source=_source("s"), signal="approval", text="Approved", tool_use_id="c1")
    items: list[Item] = [_call("c1"), signal, _result("c1")]
    stores = Stores(merged_file="demo", items=items)
    prompts: list[str] = []
    done = _assignments(items, {}, FULL, _new_then_first(prompts), signal=_not_asked, stores=stores)
    assert len(prompts) == 1 and done[1].attempts == 0 and done[1].topic == "T001"
    node = stores.topic_nodes("T001")["G001"]
    assert isinstance(node, AggregateNode) and node.approved_tool_use_ids == ("c1",)
    replayed = Stores(merged_file="demo", items=items)
    assert _assignments(items, {}, FULL, _not_asked, done=done, stores=replayed) == []
    assert replayed.stores == stores.stores
    assert "approved_tool_use_ids" in dump_store(stores.stores["T001"])


@pytest.mark.parametrize("separate_topic", [False, True])
def test_correction_gets_intents_and_approves_the_original_call(separate_topic: bool) -> None:
    correction = UserSignal(
        source=_source("s"), signal="correction", text="Final: blue", tool_use_id="c1"
    )
    items: list[Item] = [_call("c1"), correction, _result("c1")]
    stores = Stores(merged_file="demo", items=items)
    intent = {"text": "Choose blue", "evidence": "blue", "explicit": True, "note": ""}
    ask = _Script(json.dumps({"intents": [intent]}))
    topic = (
        _Script('{"topic":"NEW","title":"Write"}', '{"topic":"NEW","title":"Color"}')
        if separate_topic
        else _new_then_first([])
    )
    done = _assignments(items, {}, FULL, topic, signal=ask, stores=stores)
    assert len(ask.prompts) == 1 and "【用户修改】\nFinal: blue" in ask.prompts[0]
    assert done[1].topic == ("T002" if separate_topic else "T001")
    assert done[1].intents[0].label == "Choose blue"
    node = stores.topic_nodes("T001")["G001"]
    assert isinstance(node, AggregateNode) and node.approved_tool_use_ids == ("c1",)
    replayed = Stores(merged_file="demo", items=items)
    _assignments(items, {}, FULL, _not_asked, done=done, stores=replayed, signal=_not_asked)
    assert replayed.stores == stores.stores


def test_thinking_in_speech_windows_never_becomes_a_unit() -> None:
    items: list[Item] = [
        AIText(source=_source("first"), text="开始"),
        AIThinking(source=_source("plan"), text="先找依据"),
        AIText(source=_source("second"), text="结束"),
        AIThinking(source=_source("last"), text="还要核对"),
    ]
    digests = Digests(
        thinking={
            i.source.uuid: ThinkingDigest(uuid=i.source.uuid, summaries=[i.text])
            for i in items
            if isinstance(i, AIThinking)
        }
    )
    segments: dict[str, list[Segment]] = {}
    seg = _Script(_answer("开始"), _answer("结束"))
    topics: list[str] = []
    registry = _Script('{"answers":[{"match":"NEW","complete":true}]}')
    edge = {"from": "I002", "to": "I001", "relation": "serves", "evidence": "先找依据"}
    relation = _Script('{"edges":[]}', json.dumps({"edges": [edge]}))
    stores = Stores(merged_file="demo", items=items)
    records = _assignments(
        items,
        segments,
        digests,
        _new_then_first(topics),
        segment=seg,
        registry=registry,
        relation=relation,
        stores=stores,
    )
    assert [a.unit.uuid for a in records] == ["first", "second"]
    assert [(s.index, s.round_start) for s in walk_so_far(items, segments, digests)] == [
        (0, 0),
        (2, 2),
    ]
    assert len(stores.stores["T001"].meta.graph.nodes) == 2
    assert len(stores.stores["T001"].spans) == 2
    assert records[1].edges[0].evidence == (Address(1, "d", 0, 4),)
    assert stores.resolve(records[1].edges[0].evidence) == "先找依据"
    for prompt in [seg.prompts[1], topics[1], registry.prompts[0], relation.prompts[1]]:
        assert prompt.count("【AI 的思考】\n先找依据") == 1
        assert "<思考>" not in prompt and "还要核对" not in prompt
        assert "I001" in str(_header(prompt))
    assert not _assignments(items, segments, digests, _not_asked, done=records)


def test_compression_passage_includes_thinking_and_surrounding_tools(no_following: None) -> None:
    items: list[Item] = [
        _call("c1"),
        AIThinking(source=_source("why"), text="接着查"),
        _result("c1"),
        _user("last", "汇报"),
    ]
    digests = attrs.evolve(FULL, thinking={"why": ThinkingDigest(uuid="why", summaries=["接着查"])})
    stores = Stores(merged_file="demo", items=items)
    rounds = _Script('{"summary":"查完"}')
    prompts: list[str] = []

    def count(text: str) -> int:
        return len(text) + (
            PROMPT_BUDGET
            if "【工具结果】\n结果c1" in text and "【AI 的思考】\n接着查" in text
            else 0
        )

    records = _assignments(
        items,
        {"last": [_segment(0, 2, "汇报")]},
        digests,
        _new_then_first(prompts),
        count=count,
        round_ask=rounds,
        stores=stores,
    )
    assert not any(a.needs_review for a in records), [r.review_reason for r in records]
    assert stores.compressions == [ToolCompression(begin=0, through=3, summary="查完")]
    assert "【AI 的思考】 接着查" in rounds.prompts[0]
    assert "【AI 的工具调用】" in rounds.prompts[0] and "【工具结果】" in rounds.prompts[0]
    assert "查完" in prompts[-1] and "接着查" not in prompts[-1]


@pytest.mark.parametrize(
    "source,target,relation",
    [
        ("O999", "I001", "triggers"),
        ("I001", "I999", "serves"),
        ("O001", "R001", "satisfies"),
        ("O001", "R001", "blocks"),
        ("R001", "O001", "serves"),
        ("I001", "R001", "responds"),
        ("R001", "I001", "serves"),
        ("O001", "R001", "triggers"),
        ("I001", "G001", "triggers"),
        ("O001", "O002", "blocks"),
        ("I001", "G001", "satisfies"),
    ],
)
def test_graph_rejects_invalid_edges_on_insert_and_load(
    source: str, target: str, relation: str
) -> None:
    topic = load_store(Path("examples/topic.yaml"))
    stores = Stores(merged_file="demo", items=[], stores={"T001": topic})
    edge = Edge.model_validate(
        {"from": source, "to": target, "relation": relation, "evidence": [[0, "r", 0, 1]]}
    )
    with pytest.raises(ValueError, match=f"T001.*{source}.*{target}"):
        stores.add_edges("T001", [edge])
    data = topic.model_dump()
    data["meta"]["graph"]["edges"].append(edge.model_dump())
    with pytest.raises(ValueError, match=f"T001.*{source}.*{target}"):
        TopicStore.model_validate(data)


def test_system_rule_cannot_be_registered_or_loaded_as_completed() -> None:
    stores = Stores(merged_file="demo", items=[])
    stores.open_topic("T001")
    with pytest.raises(ValueError, match=r"T001.*I001"):
        stores.register_intent("T001", "I001", "Check", "system", True)
    data = load_store(Path("examples/topic.yaml")).model_dump()
    data["meta"]["graph"]["nodes"]["R001"]["done_when_said"] = True
    with pytest.raises(ValueError, match=r"T001.*R001"):
        TopicStore.model_validate(data)


@pytest.mark.parametrize("wrong_id", ["R001", "G001", "I999", "L001"])
def test_span_cannot_reuse_another_actors_or_missing_intent(wrong_id: str) -> None:
    topic = load_store(Path("examples/topic.yaml"))
    stores = Stores(merged_file="demo", items=[], stores={"T001": topic})
    ref = topic.spans[0].intents[0].model_copy(update={"id": wrong_id})
    with pytest.raises(ValueError, match=f"T001.*{wrong_id}"):
        stores.add_segment("T001", _user("other", "Go"), (0, 2), [ref], False)
    with pytest.raises(ValueError, match=f"T001.*{wrong_id}"):
        stores.add_user_signal("T001", REJECTION, [ref], False)
    with pytest.raises(ValueError, match=r"T001.*I001"):
        stores.add_tool_call(
            "T001", _call("c"), 0, topic.spans[0].intents, frozenset({"G001"}), False
        )
    data = topic.model_dump()
    data["spans"][0]["intents"] = [ref.model_dump()]
    with pytest.raises(ValueError, match=f"T001.*{wrong_id}"):
        TopicStore.model_validate(data)


def _offline_answers(monkeypatch: pytest.MonkeyPatch) -> None:
    from intent_aligner import extract

    def segment(prompt: str) -> str:
        rest = prompt.split("<剩余>\n", 1)[1].split("\n</剩余>", 1)[0]
        return _answer(rest.partition(".")[0] + "." if "." in rest else rest)

    replies: dict[str, Ask] = {
        "segment": segment,
        "rule_segment": segment,
        "rule_registry": _all_new,
        "topic": _new_then_first([]),
        "signal": _no_signal_intents,
        "registry": _all_new,
        "relation": _no_edges,
        "standing": _no_links,
        "aggregate": _one_aggregate,
        "outcome": lambda _: _SATISFIES_G001,
        "outcome_summary": _no_outcomes_summary,
    }
    monkeypatch.setattr(
        extract,
        "asker",
        lambda *args, **kw: (
            _confirm if args[7].startswith("review_") else replies.get(args[7], _no_need)
        ),
    )
    monkeypatch.setattr(extract, "qwen_tokens", len)


def _offline_part(monkeypatch: pytest.MonkeyPatch, directory: Path) -> None:
    import argparse

    from intent_aligner import extract

    _offline_answers(monkeypatch)
    args = argparse.Namespace(
        backend="hive",
        model="demo",
        effort="low",
        stream=False,
        digests=directory / "digests.jsonl",
        window_rounds=2,
    )
    assert (
        extract._run_part(
            args,
            directory / "claude-demo.jsonl",
            directory / "extract",
            directory / "segments.jsonl",
        )
        is None
    )


def test_restart_after_each_flushed_assignment_rebuilds_every_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from intent_aligner import extract
    from intent_aligner.saved_run import load_assignments
    from tests.test_claude_capture import _call as tool_call
    from tests.test_claude_capture import _result as tool_result
    from tests.test_units import _attachment, _claude_user, _system, _write

    _write(
        tmp_path,
        _attachment(
            "instructions", "rule", files=[{"path": "Demo.md", "content": "Check. Verify."}]
        ),
        _system("scheduled_task_fire", "push", content="ready"),
        _claude_user("interrupt", "[Request interrupted by user]"),
        tool_call("Read"),
        _attachment("queued_command", "queue", origin={"kind": "human"}, prompt="Wait."),
        tool_result("Done"),
        name="claude-demo.jsonl",
    )
    digests = [
        _call_digest("tx", "Read").model_copy(
            update={"intents": [Intent(text="Read", evidence="Read", explicit=True, note="")]}
        ),
        ResultDigest(tool_use_id="tx", summaries=["Done"]),
        PushedDigest(uuid="push", summaries=["ready"]),
    ]
    (tmp_path / "digests.jsonl").write_text("".join(d.model_dump_json() + "\n" for d in digests))
    out, segments = tmp_path / "extract", tmp_path / "segments.jsonl"

    def snapshot() -> dict[Path, bytes]:
        return {p: p.read_bytes() for p in [segments, *out.rglob("*")] if p.is_file()}

    _offline_part(monkeypatch, tmp_path)
    records = load_assignments(out / "assignments.jsonl")
    assert [a.unit.kind for a in records] == [
        "system_segment",
        "system_segment",
        "observation",
        "user_signal",
        "tool_call",
        "user_segment",
        "observation",
    ]
    expected = snapshot()
    for stop in range(1, len(records) + 1):
        out.rename(tmp_path / f"prior-{stop}")
        segments.rename(tmp_path / f"prior-{stop}" / "segments.jsonl")

        def interrupt(
            directory: Path, topics: Sequence[extract.TopicEntry], stores: Stores, at: int = stop
        ) -> None:
            if len(load_assignments(directory / "assignments.jsonl")) == at:
                raise InterruptedError
            write_topic_files(directory, topics, stores)

        with monkeypatch.context() as patch:
            patch.setattr(extract, "write_topic_files", interrupt)
            with pytest.raises(InterruptedError):
                _offline_part(patch, tmp_path)
        _offline_part(monkeypatch, tmp_path)
        assert snapshot() == expected, stop


@pytest.mark.parametrize("item", [_user("u", "Stop!"), AIText(source=_source("a"), text="OK.")])
def test_unlocated_speech_is_reviewed_in_segment_assignment_span_and_log(
    item: AIText | UserMessage,
) -> None:
    items: list[Item] = [item]
    stores = Stores(merged_file="demo", items=items)
    segments: dict[str, list[Segment]] = {}
    (record,) = _assignments(
        items,
        segments,
        Digests(),
        _new_then_first([]),
        stores=stores,
        segment=lambda _: '{"intents":[],"segment_end":"absent"}',
    )
    assert segments[item.source.uuid][0].needs_review and record.needs_review
    assert record.review_reason and not record.placeholder
    assert stores.stores["T001"].spans[0].needs_review
    assert any("needs_review" in line and record.unit.uuid in line for line in log_lines(record))


def test_prompts_describe_the_actual_signal_and_window_formats() -> None:
    from intent_aligner import extract, segment

    for prompt in (
        segment.SYSTEM_PROMPT,
        segment.EXPANSION_PROMPT,
        T_SYSTEM_PROMPT,
        extract.T_EXPANSION_PROMPT,
        extract.A_SYSTEM_PROMPT,
        extract.A_EXPANSION_PROMPT,
    ):
        assert "逐条" in prompt and "【AI 此前的工具操作（已压缩）】" in prompt
        assert "每轮一段" not in prompt
    nodes = extract.C_SYSTEM_PROMPT.split("nodes 是", 1)[1].split("，edges", 1)[0]
    for prompt in (
        extract.A_SYSTEM_PROMPT,
        extract.A_EXPANSION_PROMPT,
        extract.B_SYSTEM_PROMPT,
        extract.B_EXPANSION_PROMPT,
    ):
        assert nodes in prompt
    assert "其中 intent 节点" in extract.B_SYSTEM_PROMPT
    for prompt in (segment.RULE_SYSTEM_PROMPT, extract.RULE_B_SYSTEM_PROMPT):
        assert "graph" not in prompt and "E003" not in prompt
    assert "<header>" not in segment.RULE_SYSTEM_PROMPT
    assert "系统规则始终为 false" in segment.RULE_SYSTEM_PROMPT
    assert "standing 是一直有效的系统规则" in extract.RULE_B_SYSTEM_PROMPT
    for prompt in (
        *extract.EXPANSION_PROMPTS.values(),
        segment.SYSTEM_PROMPT,
        T_SYSTEM_PROMPT,
        extract.A_SYSTEM_PROMPT,
        extract.B_SYSTEM_PROMPT,
        extract.C_SYSTEM_PROMPT,
        extract.C_STEP_SYSTEM_PROMPT,
        extract.G_SYSTEM_PROMPT,
        extract.L_SYSTEM_PROMPT,
        extract.D_SYSTEM_PROMPT,
        extract.D_SUMMARY_SYSTEM_PROMPT,
        extract.D_UPDATE_SYSTEM_PROMPT,
    ):
        assert not re.search(r"R\d+", prompt)
        assert (
            prompt.count(
                "若有 system_messages，它列出系统推送的消息，不属于任何 topic，图谱里的边可以从它们出发。"
            )
            == 1
        )
    assert "信号" in extract.B_SYSTEM_PROMPT and "<当前单元>" in extract.B_SYSTEM_PROMPT


@pytest.mark.parametrize("damage", ["missing", "extra", "failure", "review", "call", "evidence"])
def test_checkpoint_requires_the_observation_of_the_actual_result(damage: str) -> None:
    from intent_aligner.saved_run import SavedRunMismatch

    records, stores = _one_round(outcome=(lambda _: "{}") if damage == "failure" else _no_outcomes)
    resumed = Stores(merged_file="merged.jsonl", items=ONE_ROUND)
    assert not _assignments(ONE_ROUND, ONE_SEGMENT, FULL, _not_asked, done=records, stores=resumed)
    assert resumed.stores == stores.stores
    result = records[2]
    if damage == "call":
        records[1] = records[1].model_copy(
            update={"aggregate_observations": result.aggregate_observations}
        )
    elif damage == "evidence":
        intent = records[1].intents[0].model_copy(update={"evidence": (Address(1, "r", 0, 9999),)})
        records[1] = records[1].model_copy(update={"intents": [intent]})
    else:
        changes: dict[str, dict[str, object]] = {
            "missing": {"aggregate_observations": []},
            "extra": {"aggregate_observations": result.aggregate_observations * 2},
            "failure": {"observations": []},
            "review": {"needs_review": True},
        }
        records[2] = result.model_copy(update=changes[damage])
    with pytest.raises(SavedRunMismatch, match="--out"):
        _assignments(ONE_ROUND, ONE_SEGMENT, FULL, _not_asked, done=records)


def test_review_that_cannot_fit_without_a_topic_marks_the_unit() -> None:
    def count(text: str) -> int:
        return PROMPT_BUDGET if "<目前的回答>" in text else len(text)

    (first,) = _assignments(
        [_user("u1", "第一条")], ONE_SEGMENT, FULL, _new_then_first([]), count=count
    )
    assert first.needs_review and first.topic is None and first.attempts == 1
    assert "window" in str(first.review_reason)


def test_interrupted_topic_review_restarts_from_the_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import argparse

    from intent_aligner import extract
    from intent_aligner.replay import parse_run
    from intent_aligner.saved_run import load_assignments
    from tests.test_live import make_run

    run = parse_run(make_run(tmp_path / "demo"))
    run.digests.write_text("")
    args = argparse.Namespace(
        backend="codex",
        model="fake",
        effort="low",
        stream=False,
        digests=run.digests,
        window_rounds=2,
    )
    answers = _Script('{"topic":"NEW","title":"draft"}', '{"topic":"NEW","title":"final"}')
    calls: list[str] = []

    def review(prompt: str) -> str:
        calls.append(prompt)
        if len(calls) == 1:
            raise InterruptedError
        return _confirm(prompt)

    models = {
        "segment": _Script('{"intents":[],"segment_end":"tests."}'),
        "review_segment": _confirm,
        "topic": answers,
        "review_topic": review,
    }
    monkeypatch.setattr(extract, "asker", lambda *a, **kw: models.get(a[7], _not_asked))
    monkeypatch.setattr(extract, "qwen_tokens", len)
    with pytest.raises(InterruptedError):
        extract._run_part(args, run.merged, run.extract, run.segments)
    assert not load_assignments(run.extract / "assignments.jsonl")
    assert extract._run_part(args, run.merged, run.extract, run.segments) is None
    (record,) = load_assignments(run.extract / "assignments.jsonl")
    assert record.new_title == "final"
    assert len(answers.prompts) == 2 and answers.prompts[0] == answers.prompts[1]
    assert "draft" in calls[0] and "draft" not in calls[1] and "final" in calls[1]
