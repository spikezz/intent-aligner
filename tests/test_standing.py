"""Synthetic sessions exercising the standing registry across calls, cuts and frames."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import attrs
import pytest
import yaml

from intent_aligner import extract, join, replay
from intent_aligner.extract import CALL_ATTEMPTS, _roll_back, topics_from, write_topic_files
from intent_aligner.intent import StatedIntent
from intent_aligner.live import Snapshots
from intent_aligner.llm import Ask
from intent_aligner.parts import initial_standing
from intent_aligner.saved_run import Assignment, SavedRunMismatch, load_assignments
from intent_aligner.segment import MessageSegments, Segment
from intent_aligner.settle import Reviewable
from intent_aligner.store import StandingStore, Stores, load_standing, load_store
from intent_aligner.units import Item, Segmentable, SystemRules, claude_units
from intent_aligner.window import Digests, PushedDigest
from tests.test_extract import (
    FULL,
    NO_EXPANSION,
    REJECTION,
    _all_new,
    _assignments,
    _header,
    _new_then_first,
    _no_edges,
    _no_links,
    _no_need,
    _no_outcomes,
    _no_outcomes_summary,
    _no_repeats,
    _no_signal_intents,
    _not_asked,
    _one_aggregate,
    _pushed,
    _unchanged_outcomes,
    _unit_intents,
)
from tests.test_live import check_browser, make_run
from tests.test_replay import _call, _empty
from tests.test_segment import _confirm, _Script
from tests.test_units import _attachment, _claude_user, _write
from tests.test_window import _call as tool
from tests.test_window import _result, _source, _user


def rule(key: str, text: str) -> SystemRules:
    return SystemRules(source=_source(key), name="Guide.md", heading=key, body=text)


def segment(*texts: str) -> Segment:
    body = " ".join(texts)
    return Segment(
        start=0,
        end=len(body),
        text=body,
        attempts=1,
        intents=[StatedIntent(text=t, evidence=t, explicit=True, note="") for t in texts],
    )


def answer(text: str) -> str:
    return json.dumps({"intents": [segment(text).intents[0].model_dump()], "segment_end": text})


def link(source: str, target: str, evidence: str) -> str:
    return json.dumps({"links": [{"from": source, "to": target, "evidence": evidence}]})


def matches(*ids: str) -> str:
    return json.dumps(
        {
            "answers": [
                {"match": key.removesuffix("+"), "complete": not key.endswith("+")} for key in ids
            ]
        }
    )


def test_connected_components_are_derived_for_every_topic_and_on_resume(tmp_path: Path) -> None:
    items: list[Item] = [
        rule("a", "Root Spare"),
        rule("b", "Child"),
        _user("u", "Start"),
        rule("c", "Sibling"),
        _user("v", "Next"),
    ]
    segments = {
        "a": [segment("Root", "Spare")],
        "b": [segment("Child")],
        "c": [segment("Sibling")],
        "u": [segment("Start")],
        "v": [segment("Next")],
    }
    stores = Stores(merged_file="demo", items=items)
    t = _Script('{"topic":"NEW","title":"A"}', '{"topic":"NEW","title":"B"}')
    c = _Script(_no_edges(""), _no_edges(""))
    s = _Script(link("I001", "R003", "Start"), link("I002", "R003", "Next"))
    records = _assignments(
        items,
        segments,
        Digests(),
        t,
        stores=stores,
        relation=c,
        standing=s,
        rule_registry=_Script(matches("R001+"), matches("R001+")),
    )
    assert [a.topic for a in records] == [None, None, "T001", None, "T002"]
    assert not any(a.needs_review for a in records)
    for prompt in [*t.prompts, *c.prompts]:
        assert not re.search(r"R\d+|Root|Child|Sibling|Spare", prompt)
    assert all(_header(p)["candidates"] == [] for p in c.prompts)
    assert "I001" in str(_header(c.prompts[-1])["other_graphs"])
    assert set(_header(s.prompts[0])) == {"unit", "unit_intents", "standing"}
    assert "Guide.md" in s.prompts[0] and "Spare" in s.prompts[0]
    assert set(stores.stores) == {"T001", "T002"}
    assert list(stores.topic_nodes("T001")) == ["I001"]
    write_topic_files(tmp_path, topics_from(records, tmp_path), stores)
    assert load_standing(tmp_path / "standing.yaml") == stores.standing
    for topic, local in [("T001", "I001"), ("T002", "I002")]:
        graph = load_store(tmp_path / "topics" / f"{topic}.yaml").meta.graph
        assert set(graph.nodes) == {local, "R001", "R003", "R004"}
        assert [(e.from_, e.to) for e in graph.edges] == [
            (local, "R003"),
            ("R003", "R001"),
            ("R004", "R001"),
        ]
        assert [stores.resolve(e.evidence) for e in graph.edges[1:]] == ["Child", "Sibling"]
    assert not extract._visible_evidence(stores)
    path = tmp_path / "assignments.jsonl"
    path.write_text("".join(a.model_dump_json() + "\n" for a in records))
    resumed = Stores(merged_file="demo", items=items)
    assert not _assignments(
        items, segments, Digests(), _not_asked, stores=resumed, done=load_assignments(path)
    )
    assert (resumed.standing, resumed.stores, resumed.evidence_ids) == (
        stores.standing,
        stores.stores,
        stores.evidence_ids,
    )
    _roll_back(tmp_path, items, segments, Digests(), 0, 2, Path("demo"))
    assert not yaml.safe_load((tmp_path / "topics.yaml").read_text())["topics"]
    assert list(load_standing(tmp_path / "standing.yaml").graph.nodes) == ["R001", "R002", "R003"]
    assert load_assignments(tmp_path / "after-cut/assignments.jsonl") == records[2:]


def test_only_s_and_rule_b_see_registered_rules_after_a_link(tmp_path: Path) -> None:
    items: list[Item] = [
        rule("r", "PrivateRule SpareRule"),
        _pushed("push"),
        _user("a", "One"),
        rule("d", "DetailRule"),
        _user("b", "Two"),
        _user("c", "Three"),
        tool("c1"),
        _result("c1"),
        REJECTION,
        tool("c2"),
        _result("c2"),
        _user("f", "Four"),
    ]
    digests = attrs.evolve(FULL, pushed={"push": PushedDigest(uuid="push", summaries=["Notice"])})
    stores = Stores(merged_file="demo", items=items)
    prompts: dict[str, list[str]] = {}

    def capture(name: str, ask: Ask) -> Ask:
        def reply(prompt: str) -> str:
            prompts.setdefault(name, []).append(prompt)
            return ask(prompt)

        return reply

    def expand(prompt: str) -> str:
        # Request the hidden links as well as a local edge and a tool record.
        return '{"need":["E001","E002","E003","O002"]}'

    def model(name: str, ask: Ask) -> Reviewable:
        return Reviewable(ask=capture(name, ask), review=capture("review_" + name, _confirm))

    ordinary_edge = '{"edges":[{"from":"I002","to":"I001","relation":"serves","evidence":"Two"}]}'
    asks = extract.Asks(
        topic=model("T", _new_then_first([])),
        segment=model("SEG", _Script(*map(answer, ["One", "Two", "Three", "Four"]))),
        rule_segment=model("rule_segment", _Script(answer("DetailRule"))),
        rule_registry=model("rule_registry", _Script(matches("R001+"))),
        signal=model("A", _no_signal_intents),
        registry=model("B", _all_new),
        aggregate=model("G", _one_aggregate),
        tool_intent=model("L", _no_repeats),
        relation=model("C", _Script(_no_edges(""), ordinary_edge, *[_no_edges("")] * 3)),
        step_relation=model("step_relation", _no_edges),
        outcome=model("D", _no_outcomes),
        outcome_summary=model("outcome_summary", _no_outcomes_summary),
        outcome_update=model("outcome_update", _unchanged_outcomes),
        standing=model("S", _Script(link("I001", "R001", "One"), *[_no_links("")] * 5)),
        round=model("round", _not_asked),
        expand={name: capture("expand_" + name, expand) for name in NO_EXPANSION},
    )
    events = extract.extract_units(
        items, {"r": [segment("PrivateRule", "SpareRule")]}, digests, [], [], asks, len, stores, 2
    )
    records = [event for event in events if isinstance(event, Assignment)]
    assert not any(r.needs_review for r in records)
    roles = {
        "SEG",
        "T",
        "A",
        "B",
        "G",
        "L",
        "C",
        "step_relation",
        "D",
        "outcome_summary",
        "outcome_update",
        "S",
        "rule_segment",
        "rule_registry",
    }
    assert set(prompts) == {
        *roles,
        *("review_" + name for name in roles),
        *("expand_" + name for name in NO_EXPANSION),
    }
    for role in roles:
        assert len(prompts["review_" + role]) == 2 * len(prompts[role])
    for name, calls in prompts.items():
        role = name.removeprefix("review_")
        for prompt in calls:
            if role in {"S", "rule_registry", "rule_segment", "outcome_summary"}:
                assert "system_messages" not in prompt
            else:
                assert _header(prompt)["system_messages"] == {
                    "O001": {"origin": "system", "label": "概括"}
                }
            if role in {"S", "rule_registry"}:
                assert "R001" in prompt and "PrivateRule" in prompt
            else:
                assert not re.search(r"R\d+|PrivateRule|SpareRule", prompt), name
                # A guessed evidence ID may return in the previous need and its refusal only.
                supplied, _, report = prompt.partition("<上一轮展开请求>")
                assert "E001" not in supplied and "E002" not in supplied
                if report:
                    assert "E001：编号不存在" in report and "E002：编号不存在" in report
                if role != "rule_segment":
                    assert "DetailRule" not in prompt
    assert extract._visible_evidence(stores) == {"E003"}
    assert "X6【AI 的工具调用】" in prompts["C"][-1]
    graph = _header(prompts["C"][-1])["graph"]
    assert isinstance(graph, dict)
    assert set(graph["nodes"]) == {"I001", "I002", "I003", "G001", "O002"}
    (edge,) = graph["edges"]
    assert (edge["from"], edge["to"], edge["evidence"], edge["expanded_round"]) == (
        "I002",
        "I001",
        "Two",
        1,
    )
    write_topic_files(tmp_path, topics_from(records, tmp_path), stores)
    assert "R002" in load_standing(tmp_path / "standing.yaml").graph.nodes
    result = load_store(tmp_path / "topics/T001.yaml").meta.graph
    assert set(result.nodes) == {*graph["nodes"], "I004", "R001", "R003"}
    assert [(e.from_, e.to) for e in result.edges] == [
        ("I001", "R001"),
        ("I002", "I001"),
        ("R003", "R001"),
    ]


@pytest.fixture(scope="module")
def large_registry() -> StandingStore:
    parts = [
        [f"Independent{i:03}" for i in range(start, start + 20)] for start in range(0, 300, 20)
    ]
    parts.append(["Root"])
    parts.extend([f"Detail{i:03}" for i in range(start, start + 15)] for start in range(0, 165, 15))
    parts.extend([["Later"], ["Last"]])
    items: list[Item] = [rule(f"s{n}", " ".join(part)) for n, part in enumerate(parts)]
    stores = Stores(merged_file="demo", items=items)
    split = _Script(
        *[
            json.dumps(
                {
                    "intents": [i.model_dump() for i in segment(*part).intents],
                    "segment_end": part[-1],
                }
            )
            for part in parts
        ]
    )

    def register(prompt: str) -> str:
        header = _header(prompt)
        assert set(header) == {"unit", "standing", "candidates"}
        candidates = header["candidates"]
        assert isinstance(candidates, list)
        assert "evidence" not in prompt and "E001" not in prompt
        return matches(
            *[
                "R301+" if "Detail" in line and "R301" in candidates else "NEW"
                for line in _unit_intents(prompt)
            ]
        )

    records = _assignments(
        items, {}, Digests(), _not_asked, stores=stores, rule_segment=split, rule_registry=register
    )
    assert len(records) == len(split.prompts) == len(parts)
    assert all(not a.needs_review and a.topic is None for a in records)
    assert all("<header>" not in p and "graph" not in p and "E001" not in p for p in split.prompts)
    return stores.standing


def test_rule_sections_still_fit_after_300_independent_and_166_connected_rules(
    large_registry: StandingStore,
) -> None:
    assert len(large_registry.graph.nodes) == 468
    assert len(large_registry.graph.edges) == 165
    assert large_registry.graph.nodes["R467"].label == "Later"
    assert large_registry.graph.nodes["R468"].label == "Last"


def test_link_to_166_rules_leaves_the_next_c_prompt_unchanged(
    large_registry: StandingStore, tmp_path: Path
) -> None:
    items: list[Item] = [_user("u", "Start"), _user("v", "Continue")]

    def serve(prompt: str) -> str:
        header = _header(prompt)
        intents, standing = header["unit_intents"], header["standing"]
        assert isinstance(intents, list) and isinstance(standing, dict)
        if intents[0]["id"] == "I001" and "R302" in standing["nodes"]:
            return link("I001", "R302", "Start")
        return _no_links(prompt)

    def run(standing: Ask) -> str:
        stores = Stores(merged_file="demo", items=items, standing=large_registry)
        c = _Script(_no_edges(""), _no_edges(""))
        records = _assignments(
            items,
            {},
            Digests(),
            _new_then_first([]),
            stores=stores,
            segment=_Script(answer("Start"), answer("Continue")),
            relation=c,
            standing=standing,
        )
        assert not any(a.needs_review for a in records)
        write_topic_files(tmp_path, topics_from(records, tmp_path), stores)
        return c.prompts[1]

    baseline = run(_no_links)
    assert run(serve) == baseline
    graph = load_store(tmp_path / "topics/T001.yaml").meta.graph
    assert {k for k in graph.nodes if k.startswith("R")} == {f"R{i}" for i in range(301, 467)}
    assert len(graph.edges) == 166


def test_rule_window_error_is_saved_on_the_segment_and_assignment() -> None:
    segments: dict[str, list[Segment]] = {}
    (record,) = _assignments([rule("huge", "a" * 30000)], segments, Digests(), _not_asked)
    saved = MessageSegments(uuid="huge", segments=segments["huge"]).model_dump_json()
    (part,) = MessageSegments.model_validate_json(saved).segments
    assert part.needs_review and record.needs_review
    assert part.review_reason == record.review_reason
    assert part.review_reason and "1-round window before item 0 (huge)" in part.review_reason


def test_rollback_removes_link_and_refinement_from_surviving_topic(tmp_path: Path) -> None:
    items: list[Item] = [
        rule("r", "Rule"),
        _user("a", "One"),
        _user("b", "Two"),
        rule("d", "Detail"),
    ]
    segments = {i.source.uuid: [segment(i.body)] for i in items if isinstance(i, Segmentable)}
    stores = Stores(merged_file="demo", items=items)
    records = _assignments(
        items,
        segments,
        Digests(),
        _new_then_first([]),
        stores=stores,
        rule_registry=_Script(matches("R001+")),
        standing=_Script(_no_links(""), link("I002", "R001", "Two")),
    )
    (tmp_path / "assignments.jsonl").write_text(
        "".join(a.model_dump_json() + "\n" for a in records)
    )
    write_topic_files(tmp_path, topics_from(records, tmp_path), stores)
    topic = tmp_path / "topics/T001.yaml"
    assert len(load_store(topic).meta.graph.edges) == 2
    _roll_back(tmp_path, items, segments, Digests(), 0, 2, Path("demo"))
    remaining = load_store(topic).meta.graph
    assert list(remaining.nodes) == ["I001"] and not remaining.edges
    standing = load_standing(tmp_path / "standing.yaml")
    assert list(standing.graph.nodes) == ["R001"] and not standing.graph.edges
    assert (tmp_path / "evidence.jsonl").read_text() == ""


def test_s_does_not_cut_when_a_rule_exceeds_the_prompt_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(extract, "STANDING_ROOM", 1)
    items: list[Item] = [rule("r", "Huge Small"), _user("a", "One")]

    def count(text: str) -> int:
        return 50000 if '"standing"' in text and "Huge" in text else len(text)

    ask = _Script(link("I001", "R002", "One"))
    _, unit = _assignments(
        items,
        {"r": [segment("Huge", "Small")], "a": [segment("One")]},
        Digests(),
        _new_then_first([]),
        count=count,
        standing=ask,
    )
    assert unit.needs_review and "call S (R001)" in str(unit.review_reason)
    assert [e.to for e in unit.edges] == ["R002"]


def test_batches_settle_refinements_then_match_the_rest(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(extract, "STANDING_ROOM", 1)
    items: list[Item] = [rule("a", "First Second"), rule("b", "Detail Second"), _user("u", "Start")]
    segments = {
        "a": [segment("First", "Second")],
        "b": [segment("Detail", "Second")],
        "u": [segment("Start")],
    }
    b = _Script(matches("R001+", "NEW"), matches("R002"))
    s = _Script(
        link("I001", "R002", "Start"),
        link("I001", "R001", "Start"),
        link("I001", "R002", "Start"),
        _no_links(""),
    )
    stores = Stores(merged_file="demo", items=items)
    records = _assignments(
        items, segments, Digests(), _new_then_first([]), rule_registry=b, standing=s, stores=stores
    )
    assert [(i.id, i.details_of) for i in records[1].intents] == [("R003", "R001"), ("R002", None)]
    assert "Detail：R001\nSecond：前面各批里没有相同的规则" in b.prompts[1]
    assert matches("R001+", "NEW") not in b.prompts[1]
    assert link("I001", "R001", "Start") in s.prompts[2]
    assert link("I001", "R002", "Start") in s.prompts[3]
    assert link("I001", "R001", "Start") in s.prompts[3]
    assert [len(_unit_intents(p)) for p in b.prompts] == [2, 1]
    assert [_header(p)["candidates"] for p in b.prompts] == [["R001"], ["R002"]]
    batches = [
        json.loads(p.split("<header>\n")[1].split("\n</header>")[0])["standing"] for p in s.prompts
    ]
    assert [list(g["nodes"]) for g in batches] == [["R001"], ["R001"], ["R002"], ["R003"]]
    assert all(not g["edges"] for g in batches)
    assert [e.to for e in records[-1].edges] == ["R001", "R002"]
    assert all(not r.needs_review for r in records)
    monkeypatch.setattr(extract, "STANDING_ROOM", 6000)
    ((keys, whole),) = extract._standing_batches(stores, len)
    assert len(keys) == 3 and whole["edges"] == [
        {"from": "R003", "to": "R001", "relation": "serves"}
    ]
    monkeypatch.setattr(extract, "STANDING_ROOM", len(extract._compact(whole)) - 1)
    assert [ids for ids, _ in extract._standing_batches(stores, len)] == [
        ["R001", "R002"],
        ["R003"],
    ]


def test_b_keeps_settled_matches_and_does_not_infer_new_rules_after_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(extract, "STANDING_ROOM", 1)
    items: list[Item] = [rule("a", "One Two Three"), rule("b", "One Three Four Five")]
    b = _Script(
        matches("R001", "NEW", "NEW", "NEW"),
        *(["{}"] * CALL_ATTEMPTS),
        matches("R003", "NEW", "NEW"),
    )
    first, record = _assignments(
        items,
        {"a": [segment("One", "Two", "Three")], "b": [segment("One", "Three", "Four", "Five")]},
        Digests(),
        _not_asked,
        rule_registry=b,
    )
    reason = record.review_reason
    assert record.needs_review and reason and "(R002)" in reason
    assert "Four" in reason and "Five" in reason and "Three" not in reason
    assert [i.id for i in record.intents] == ["R001", "R003"]
    assert len(_unit_intents(b.prompts[-1])) == 3
    calls = [
        attrs.evolve(_call("unit:1", prompt, n), stage="LOOP", ask="rule_registry")
        for n, prompt in enumerate(b.prompts)
    ]
    judged = replay.judge(calls, attrs.evolve(_empty(), assignments=[first, record]))
    assert [c.verdict for c in judged] == ["accepted", *(["rejected"] * CALL_ATTEMPTS), "accepted"]


def test_c_cannot_link_a_rule_and_its_failure_does_not_skip_s() -> None:
    bad = '{"edges":[{"from":"I002","to":"R001","relation":"serves","evidence":"Two"}]}'
    c = _Script(_no_edges(""), *([bad] * CALL_ATTEMPTS))
    s = _Script(link("I001", "R001", "One"), link("I002", "R001", "Two"))
    records = _assignments(
        [rule("r", "Rule"), _user("a", "One"), _user("b", "Two")],
        {"r": [segment("Rule")], "a": [segment("One")], "b": [segment("Two")]},
        Digests(),
        _new_then_first([]),
        relation=c,
        standing=s,
    )
    assert all("R001" not in prompt for prompt in c.prompts[:2])
    assert _header(c.prompts[1])["candidates"] == ["I001"]
    assert records[-1].needs_review and "call C" in str(records[-1].review_reason)
    assert [e.to for e in records[-1].edges] == ["R001"]


def test_s_failure_keeps_c_and_other_batches(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(extract, "STANDING_ROOM", 1)
    items: list[Item] = [rule("a", "First Second"), _user("u", "Begin"), _user("v", "Finish")]
    segments = {
        "a": [segment("First", "Second")],
        "u": [segment("Begin")],
        "v": [segment("Finish")],
    }
    c = _Script(
        _no_edges(""),
        '{"edges":[{"from":"I002","to":"I001","relation":"serves","evidence":"Finish"}]}',
    )
    s = _Script(
        _no_links(""),
        _no_links(""),
        link("I001", "R001", "Finish"),
        link("I002", "R001", "First"),
        "{}",
        link("I002", "R002", "Begin"),
    )
    stores = Stores(merged_file="demo", items=items)
    records = _assignments(
        items, segments, Digests(), _new_then_first([]), relation=c, standing=s, stores=stores
    )
    assert records[-1].needs_review and "call S" in str(records[-1].review_reason)
    assert len(s.prompts) == 3 + CALL_ATTEMPTS
    assert [e.to for e in records[-1].edges] == ["I001", "R002"]
    assert [e.span for e in stores.stores["T001"].meta.graph.edges] == ["S002", "S002"]
    assert any("call S" in line for line in extract.log_lines(records[-1]))
    conversation = attrs.evolve(_empty(), assignments=records)
    calls = [
        attrs.evolve(_call("unit:2", prompt, n), stage="LOOP", ask="standing")
        for n, prompt in enumerate(s.prompts[2:])
    ]
    assert [c.verdict for c in replay.judge(calls, conversation)] == [
        "rejected",
        "rejected",
        "rejected",
        "accepted",
    ]


def test_s_of_a_later_step_uses_via_and_skips_an_empty_registry() -> None:
    items: list[Item] = [_user("u", "Go"), rule("a", "Check"), tool("c1"), tool("c2")]
    s = _Script(_no_links(""), link("G001", "R001", "意图c2"))
    stores = Stores(merged_file="demo", items=items)
    records = _assignments(
        items,
        {"u": [segment("Go")], "a": [segment("Check")]},
        FULL,
        _new_then_first([]),
        stores=stores,
        standing=s,
    )
    assert not any(r.needs_review for r in records)
    (edge,) = stores.stores["T001"].meta.graph.edges
    assert (edge.from_, edge.to, edge.span, edge.via) == ("G001", "R001", "S002", ["L002"])
    assert stores.resolve(edge.evidence) == "意图c2"


def test_invalid_standing_store_and_obsolete_run_are_refused(tmp_path: Path) -> None:
    standing = load_standing(Path("examples/standing.yaml"))
    data = standing.model_dump()
    data["spans"][0]["intents"][0]["evidence"] = [[5, "s", 0, 10]]
    with pytest.raises(ValueError, match="standing reference"):
        StandingStore.model_validate(data)
    path = tmp_path / "assignments.jsonl"
    path.write_text(
        '{"unit":{"kind":"system_segment","uuid":"rule"},"topic":"T001","attempts":1}\n'
    )
    with pytest.raises(SavedRunMismatch, match=r"old run.*fresh"):
        load_assignments(path)


def instructions(key: str, text: str) -> dict[str, Any]:
    return _attachment("instructions", key, files=[{"path": "Guide.md", "content": text}])


@pytest.fixture
def cut_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    directory = make_run(tmp_path / "part-1")
    run = replay.parse_run(directory)
    _write(
        directory,
        instructions("rules", "Always. Narrow. Spare."),
        _claude_user("u", "First."),
        _claude_user("v", "Later " * 200 + "Second."),
        instructions("more", "Last."),
        name=run.merged.name,
    )
    run.digests.write_text("")

    def split(prompt: str) -> str:
        rest = prompt.split("<剩余>\n")[1].split("\n</剩余>")[0]
        return answer(rest.partition(".")[0] + ".")

    monkeypatch.setattr("intent_aligner.segment.PROMPT_BUDGET", 8000)
    first = json.loads(answer("First."))
    first["intents"][0]["text"] = "Long topic intent " * 300
    speech = _Script(json.dumps(first), answer("Second."))
    topics: list[str] = []
    standing = _Script(link("I001", "R002", "First."), link("I001", "R001", "Second."))
    registry = _Script(matches("R001+"), matches("NEW"), matches("NEW"))
    asks: dict[str, Ask] = {
        "segment": speech,
        "rule_segment": split,
        "topic": _new_then_first(topics),
        "rule_registry": registry,
        "expand_B": _not_asked,
        "relation": _no_edges,
        "standing": standing,
    }
    monkeypatch.setattr(
        extract,
        "asker",
        lambda *a, **kw: _confirm if a[7].startswith("review_") else asks.get(a[7], _no_need),
    )
    monkeypatch.setattr(extract, "qwen_tokens", len)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "extract",
            str(run.merged),
            "--out",
            str(run.extract),
            "--digests",
            str(run.digests),
            "--segments",
            str(run.segments),
        ],
    )
    extract.main()
    extract.main()
    for prompt in [speech.prompts[-1], topics[-1]]:
        assert _header(prompt)["graphs"] == {}
        assert "Long topic intent" not in prompt
    carried = _header(registry.prompts[-1])
    assert carried["standing"] == _header(standing.prompts[-1])["standing"]
    assert set(carried) == {"unit", "standing", "candidates"}
    assert "evidence" not in registry.prompts[-1] and "E001" not in registry.prompts[-1]
    return directory


def test_cut_carries_self_contained_rules_and_join_links_both_sides(cut_run: Path) -> None:
    later = cut_run.with_name("part-1.1")
    run = replay.parse_run(later)
    first = load_standing(cut_run / "extract/standing.yaml")
    assert initial_standing(run.merged) == first
    stores = Stores(merged_file="demo", items=[], standing=first)
    assert stores.resolve(first.graph.edges[0].evidence) == "Narrow."
    assert list(load_standing(run.extract / "standing.yaml").graph.nodes) == [
        "R001",
        "R002",
        "R003",
        "R004",
    ]
    page = join.build_join(cut_run, later)
    assert not re.search(r"R\d+|Always|Narrow|Spare|Last", page.frames[-1].model_dump_json())
    for block, target in [(page.earlier, "R002"), (page.later, "R001")]:
        assert block.intent_candidates == {"user": ["I001"], "ai": []}
        graph = block.topics["T001"]
        assert set(graph.nodes) == {"I001", "R001", "R002"}
        assert [(e["from"], e["to"]) for e in graph.edges] == [("I001", target), ("R002", "R001")]
    assert len(replay.build_page(run).standing.nodes) == 3
    live = Snapshots(later, later / "page.html")
    live.refresh()
    assert len(json.loads(live.data)["standing"]["nodes"]) == 3


def test_browser_join_draws_shared_rules_once(cut_run: Path, tmp_path: Path) -> None:
    page = join.build_join(cut_run, cut_run.with_name("part-1.1"))
    check_browser(
        tmp_path,
        join.render(page),
        """<script>
    try {
      const graph=document.getElementById("bench")._cyreg.cy;
      if(graph.nodes(".leaf").length!==4 || graph.edges().length!==3) throw Error("map size");
      if(graph.getElementById("R001").parent().data("label")!=="常驻规则") throw Error("rule box");
      if(document.querySelectorAll("#standing li").length!==4 || !document.getElementById("gtitle").textContent.includes("另有 2 条常驻规则")) throw Error("registry");
      document.body.dataset.testResult="ok";
    } catch(e) { document.body.dataset.testResult=String(e); }
    </script>""",
    )


@pytest.fixture
def frames(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> replay.Page:
    directory = make_run(tmp_path / "frames")
    run = replay.parse_run(directory)
    _write(
        directory,
        instructions("r", "Root. Child. Spare."),
        _claude_user("u", "Start."),
        _claude_user("v", "After."),
        name=run.merged.name,
    )
    segments: dict[str, list[Segment]] = {}
    c = _Script(_no_edges(""), _no_edges(""))
    linked = link("I001", "R002", "Start.")
    s = _Script(linked, _no_links(""), _no_links(""), _no_links(""))
    monkeypatch.setattr(extract, "STANDING_ROOM", 180)
    records = _assignments(
        list(claude_units(run.merged)),
        segments,
        Digests(),
        _new_then_first([]),
        rule_segment=_Script(*map(answer, ["Root.", "Child.", "Spare."])),
        segment=_Script(answer("Start."), answer("After.")),
        rule_registry=_Script(matches("R001+"), matches("NEW")),
        relation=c,
        standing=s,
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
    # The interrupted attempt saw a single batch, so its reply is still marked accepted.
    old = _header(s.prompts[0])
    head = extract.header_block(old)
    first, second = old["standing"], _header(s.prompts[1])["standing"]
    assert isinstance(first, dict) and isinstance(second, dict)
    first["nodes"].update(second["nodes"])
    previous = s.prompts[0].replace(head, extract.header_block(old))
    calls = []
    for i, (ask, prompt, reply) in enumerate(
        [
            ("standing", previous, link("I001", "R003", "Start.")),
            ("relation", c.prompts[0], _no_edges("")),
            ("standing", s.prompts[0], linked),
            ("standing", s.prompts[1], _no_links("")),
        ]
    ):
        call = _call("unit:3", prompt, i)
        calls.append(
            attrs.evolve(
                call, stage="LOOP", ask=ask, exchange=attrs.evolve(call.exchange, reply=reply)
            )
        )
    monkeypatch.setattr(replay, "logged_calls", lambda _: calls)
    return replay.build_page(run)


def test_replay_timeline_separates_registered_rules_from_s_replies(frames: replay.Page) -> None:
    assert not frames.standing.nodes
    assert [change.topic for change in frames.graphs] == ["standing"] * 3 + ["T001", "T001"]
    assert frames.graphs[0].nodes["R001"]["name"] == "Guide.md"
    assert frames.graphs[1].edges[0]["quote"] == "Child."
    assert [c.ask for c in frames.calls] == ["standing", "relation", "standing", "standing"]
    assert frames.calls[0].reply == link("I001", "R003", "Start.")
    assert all(c.committed_before == 3 and c.verdict == "accepted" for c in frames.calls)
    assert [e["to"] for e in frames.graphs[3].edges] == ["R002"]
    assert not frames.graphs[4].edges
    assert replay.LETTERS[frames.calls[2].ask] == "S"
    assert all(c.stage == "LOOP" for c in frames.calls)


def test_browser_replay_connects_on_s_and_keeps_rules_on_a_silent_commit(
    frames: replay.Page, tmp_path: Path
) -> None:
    check_browser(
        tmp_path,
        replay.render(frames, None),
        """<script>
    try {
      const bench=document.getElementById("bench"), title=document.getElementById("gtitle");
      const show=selector=>document.querySelector("#dag "+selector).dispatchEvent(new MouseEvent("click",{bubbles:true}));
      const get=id=>bench._cyreg.cy.getElementById(id);
      show('rect.node[data-id="unit:1"]');
      if(bench._cyreg.cy.elements().length || !title.textContent.includes("0 个节点，0 条边；另有 2 条常驻规则")) throw Error("rules only");
      if(document.querySelectorAll("#standing li").length!==2 || !document.getElementById("standing").textContent.includes("Child.")) throw Error("registered");
      show('rect[data-call="0"]');
      if(get("R003").length) throw Error("abandoned attempt");
      show('rect[data-call="1"]');
      if(get("R001").length || get("topic:standing").length || !title.textContent.includes("另有 3 条常驻规则")) throw Error("before");
      show('rect[data-call="2"]');
      if(!get("R001").length || !get("R002").length || get("R003").length || bench._cyreg.cy.edges(".answer").length!==1) throw Error("S reply");
      if(!title.textContent.includes("3 个节点，2 条边；另有 1 条常驻规则")) throw Error("title");
      get("R002").emit("dbltap");
      get("R002").position({x:300,y:150}).emit("dragfree");
      show('rect[data-call="1"]');
      if(get("R002").length) throw Error("rewind");
      window.dispatchEvent(new KeyboardEvent("keydown",{key:"z",ctrlKey:true}));
      show('rect[data-call="3"]');
      if(!get("R002").length || get("R003").length || bench._cyreg.cy.edges().length!==2) throw Error("batch commit");
      show('rect.node[data-id="unit:4"]');
      if(get("R002").parent().data("label")!=="常驻规则" || get("R003").length || !get("I002").length || bench._cyreg.cy.edges().length!==2) throw Error("silent commit");
      if(!document.getElementById("standing").textContent.includes("Guide.md") || document.querySelectorAll("#standing li").length!==3) throw Error("sources");
      document.body.dataset.testResult="ok";
    } catch(e) {document.body.dataset.testResult=String(e);}
    </script>""",
    )


def test_browser_live_replay_starts_collecting_links_again_at_c(
    frames: replay.Page, tmp_path: Path
) -> None:
    jobs = [
        j.model_copy(update={"record": {**j.record, "assignment": None}}) if j.id == "unit:3" else j
        for j in frames.jobs
        if j.id != "unit:4"
    ]
    pending = frames.model_copy(update={"graphs": frames.graphs[:3], "jobs": jobs})
    check_browser(
        tmp_path,
        replay.render(pending, None),
        """<script>
    try {
      const show=i=>document.querySelector('#dag rect[data-call="'+i+'"]').dispatchEvent(new MouseEvent("click",{bubbles:true}));
      const has=id=>document.getElementById("bench")._cyreg.cy.getElementById(id).length;
      show(0);
      if(!has("R003") || has("R002")) throw Error("first attempt");
      show(1);
      if(has("R003") || has("R002")) throw Error("restart");
      show(3);
      if(has("R003") || !has("R002") || !has("R001")) throw Error("second attempt");
      document.body.dataset.testResult="ok";
    } catch(e) {document.body.dataset.testResult=String(e);}
    </script>""",
    )
