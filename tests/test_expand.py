from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

from intent_aligner.evidence import Address, Pointers
from intent_aligner.expand import expand, round_note
from intent_aligner.llm import ThinkingCapped
from intent_aligner.store import Edge, Graph, IntentNode, graph_with_status


def _render(expanded: Mapping[str, int], note: str) -> str:
    return json.dumps(dict(expanded))


def _scripted(*needs: list[str]) -> tuple[list[str], object]:
    prompts: list[str] = []
    replies = iter(needs)

    def ask(prompt: str) -> str:
        prompts.append(prompt)
        return json.dumps({"need": next(replies)})

    return prompts, ask


def test_a_graph_without_edges_asks_no_round() -> None:
    prompts, ask = _scripted()
    expanded, reviews, last = expand(ask, _render, set())  # type: ignore[arg-type]
    assert (prompts, expanded, reviews, last) == ([], {}, [], "{}"), (
        prompts,
        expanded,
        reviews,
        last,
    )


def test_each_round_shows_what_the_rounds_before_expanded_until_one_asks_for_nothing() -> None:
    prompts, ask = _scripted(["E001", "E002"], ["E003"], [])

    expanded, reviews, last = expand(ask, _render, {"E001", "E002", "E003"})  # type: ignore[arg-type]

    assert expanded == {"E001": 1, "E002": 1, "E003": 2}, expanded
    assert reviews == [], reviews
    assert last == '{"E001": 1, "E002": 1, "E003": 2}', last
    assert prompts == [
        f"{{}}\n\n{round_note(1, [])}",
        f'{{"E001": 1, "E002": 1}}\n\n{round_note(2, ["E001", "E002"])}',
        f'{{"E001": 1, "E002": 1, "E003": 2}}\n\n{round_note(3, ["E003"])}',
    ], prompts
    assert round_note(1, []) == "这是第 1 轮。上一轮展开的编号：无。", round_note(1, [])


def test_a_round_asking_only_for_unknown_or_expanded_ids_ends_the_rounds() -> None:
    prompts, ask = _scripted(["E001", "E009"], ["E001", "E404"])

    expanded, _, _ = expand(ask, _render, {"E001", "E002"})  # type: ignore[arg-type]

    assert expanded == {"E001": 1}, expanded
    assert len(prompts) == 2, prompts
    assert prompts[1].endswith(round_note(2, ["E001"])), prompts[1]


def test_a_round_without_a_valid_reply_ends_the_rounds_with_a_review() -> None:
    def ask(prompt: str) -> str:
        return "不是 JSON"

    expanded, reviews, _ = expand(ask, _render, {"E001"})

    assert expanded == {}, expanded
    assert len(reviews) == 1 and reviews[0].startswith("expansion round 1 gave no valid"), reviews


def test_a_capped_round_is_kept_with_a_review() -> None:
    def ask(prompt: str) -> str:
        if prompt.endswith(round_note(1, [])):
            raise ThinkingCapped("capped", json.dumps({"need": ["E001"]}), Path("capped.jsonl"))
        return json.dumps({"need": []})

    expanded, reviews, _ = expand(ask, _render, {"E001"})

    assert expanded == {"E001": 1}, expanded
    assert len(reviews) == 1 and reviews[0].startswith("expansion round 1:"), reviews


def test_each_round_is_fitted_with_room_for_its_own_note() -> None:
    _, ask = _scripted(["E001"], [])
    notes: list[str] = []

    def render(expanded: Mapping[str, int], note: str) -> str:
        notes.append(note)
        return "prompt"

    expand(ask, render, {"E001"})  # type: ignore[arg-type]

    assert notes == [round_note(1, []), round_note(2, ["E001"])], notes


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
