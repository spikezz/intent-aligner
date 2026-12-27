from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

from intent_aligner.evidence import Address, Pointers
from intent_aligner.expand import expand
from intent_aligner.llm import TRUNCATED_FEEDBACK, Ask, ThinkingCapped, TruncatedReply
from intent_aligner.settle import append_tail
from intent_aligner.store import Edge, Graph, IntentNode, graph_with_status
from tests.test_segment import _Script


def _render(expanded: Mapping[str, int], note: str) -> str:
    return append_tail(json.dumps(dict(expanded)), note)


def _scripted(*needs: list[str]) -> tuple[list[str], Ask]:
    prompts: list[str] = []
    replies = iter(needs)

    def ask(prompt: str) -> str:
        prompts.append(prompt)
        return json.dumps({"need": next(replies)})

    return prompts, ask


def test_a_graph_without_edges_asks_no_round() -> None:
    prompts, ask = _scripted()
    assert expand(ask, _render, set()) == ({}, [])
    assert not prompts


def test_all_known_ids_expanded_stops_immediately() -> None:
    prompts, ask = _scripted(["E001", "E002"], ["E003"])
    expanded, reviews = expand(ask, _render, {"E001", "E002", "E003"})
    assert expanded == {"E001": 1, "E002": 1, "E003": 2}
    assert not reviews
    assert prompts[0] == "{}\n\n这是第 1 轮。上一轮展开的编号：无。"
    assert "上一轮展开的编号：E001、E002。" in prompts[1]
    assert '{"need": ["E001", "E002"]}' in prompts[1]


def test_two_rounds_without_new_ids_and_reasons_for_refused_ids() -> None:
    first = ' { "need" : ["E001","E404","I001"] } '
    ask = _Script(first, '{"need":["E001"]}', '{"need":[]}')
    assert expand(ask, _render, {"E001", "E002"}) == ({"E001": 1}, [])
    assert first in ask.prompts[1]
    assert "E404：编号不存在" in ask.prompts[1]
    assert "I001：这个调用不能展开这种编号" in ask.prompts[1]
    assert "E001：已经展开" in ask.prompts[2]


def test_repeated_ids_in_one_request_are_only_processed_once() -> None:
    first = '{"need":["E001","E001","E404","E404"]}'
    ask = _Script(first, '{"need":["E001","E001"]}', '{"need":[]}')
    assert expand(ask, _render, {"E001", "E002"}) == ({"E001": 1}, [])
    assert first in ask.prompts[1]
    assert "已经展开" not in ask.prompts[1]
    assert ask.prompts[1].count("E404：编号不存在") == 1
    assert ask.prompts[2].count("E001：已经展开") == 1


def test_request_for_a_new_id_resets_the_count() -> None:
    prompts, ask = _scripted([], ["E001"], [], [])
    assert expand(ask, _render, {"E001", "E002"}) == ({"E001": 2}, [])
    assert len(prompts) == 4


def test_a_round_without_a_valid_reply_ends_the_rounds_with_a_review() -> None:
    expanded, reviews = expand(lambda _: "不是 JSON", _render, {"E001"})
    assert expanded == {}
    assert len(reviews) == 1 and reviews[0].startswith("expansion round 1 gave no valid")


def test_a_capped_round_is_kept_with_a_review() -> None:
    ask = _Script(ThinkingCapped("capped", '{"need":["E001"]}', Path("capped.jsonl")))
    expanded, reviews = expand(ask, _render, {"E001"})
    assert expanded == {"E001": 1}
    assert len(reviews) == 1 and reviews[0].startswith("expansion round 1:")


def test_each_attempt_is_fitted_with_the_whole_note() -> None:
    notes: list[str] = []

    def render(expanded: Mapping[str, int], note: str) -> str:
        notes.append(note)
        return append_tail("prompt", note)

    ask = _Script('{"need":[]}', "not json", TruncatedReply("cut", text='{"need":'), '{"need":[]}')
    assert expand(ask, render, {"E001"}) == ({}, [])
    assert ask.prompts == ["prompt\n\n" + note for note in notes]
    assert "not json" in notes[2] and notes[2].startswith(notes[1])
    assert (
        TRUNCATED_FEEDBACK in notes[3] and '{"need":' in notes[3] and notes[3].startswith(notes[1])
    )


def test_an_expanded_edge_shows_its_excerpt_and_round_and_the_rest_show_ids() -> None:
    first: Pointers = (Address(0, "r", 0, 3),)
    second: Pointers = (Address(0, "r", 3, 6),)
    graph = Graph(
        nodes={
            "I001": IntentNode(type="intent", actor="user", label="先查"),
            "I002": IntentNode(type="intent", actor="ai", label="再改"),
        },
        edges=[
            Edge.model_validate(
                {"from": "I002", "to": "I001", "relation": "serves", "evidence": first}
            ),
            Edge.model_validate(
                {"from": "I001", "to": "I002", "relation": "responds", "evidence": second}
            ),
        ],
    )
    ids: dict[Pointers, str] = {first: "E001", second: "E002"}
    texts = {first: "原文一", second: "原文二"}

    edges = graph_with_status(graph, ids, {"E002": 1}, texts.__getitem__)["edges"]

    assert [(e["evidence"], e.get("expanded_round")) for e in edges] == [  # type: ignore[attr-defined]
        ("E001", None),
        ("原文二", 1),
    ], edges
