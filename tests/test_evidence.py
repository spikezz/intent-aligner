"""Persisted proof must round-trip to exactly the representation the model saw."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from intent_aligner.evidence import Address, SourceText, locate_quote
from intent_aligner.store import Edge, EvidenceEntry, Stores, graph_with_status, write_evidence
from intent_aligner.window import ToolCompression, window_sources
from tests.test_window import DIGESTS, TIMELINE


def test_excerpt_order_and_code_points_survive_json() -> None:
    sources = [SourceText(6, "r", "🦁开始结束", 7), SourceText(8, "c", "✅通过")]
    pointers = locate_quote("开始…通过", sources)
    entry = EvidenceEntry(id="E001", evidence=pointers)
    assert json.loads(entry.model_dump_json())["evidence"] == [[6, "r", 8, 10], [8, "c", 1, 3]]
    assert EvidenceEntry.model_validate_json(entry.model_dump_json()) == entry
    with pytest.raises(ValueError, match="按顺序"):
        locate_quote("通过…开始", sources)


def test_quote_across_thinking_blocks_splits_only_when_no_source_has_it_whole() -> None:
    sources = [
        SourceText(2, "r", "先检查", 10),
        SourceText(3, "r", "再运行"),
        SourceText(4, "r", "Bash"),
    ]
    quote = "检查\n\n再运行…Bash"
    assert locate_quote(quote, sources) == (
        Address(2, "r", 11, 13),
        Address(3, "r", 0, 3),
        Address(4, "r", 0, 4),
    )
    sources.insert(2, SourceText(5, "r", "检查\n\n再运行"))
    assert locate_quote(quote, sources) == (Address(5, "r", 0, 7), Address(4, "r", 0, 4))


@pytest.mark.parametrize("ambiguous", [False, True])
def test_retry_quotes_at_most_200_characters_of_evidence(ambiguous: bool) -> None:
    quote = "长" * 200 + "尾" * 5000
    sources = [SourceText(0, "r", quote * 2 if ambiguous else "短")]
    with pytest.raises(ValueError, match="多个可能" if ambiguous else "按顺序") as error:
        locate_quote(quote, sources)
    assert "尾" not in str(error.value)


def test_ambiguous_or_hidden_quote_is_not_given_an_invented_source() -> None:
    records = [SourceText(0, "r", "甲操作完成"), SourceText(1, "d", "乙操作完成")]
    with pytest.raises(ValueError, match="多个可能"):
        locate_quote("操作完成", records)
    assert locate_quote("乙操作完成", records) == (Address(1, "d", 0, 5),)
    with pytest.raises(ValueError):
        locate_quote("…", records)
    compression = ToolCompression(begin=2, through=4, summary="运行通过")
    visible = [s for _, s in window_sources(TIMELINE, 2, 4, DIGESTS, [compression])]
    assert visible == [SourceText(2, "c", "运行通过")]
    with pytest.raises(ValueError, match="不是所示记录"):
        locate_quote("意图c1", visible)
    pointers = locate_quote("通过", visible)
    stores = Stores(merged_file="demo", items=TIMELINE, digests=DIGESTS, compressions=[compression])
    assert stores.resolve(pointers) == "通过"
    with pytest.raises(ValueError, match="no compression"):
        stores.resolve((Address(3, "c", 0, 2),))
    with pytest.raises(ValueError, match="outside"):
        stores.resolve((Address(2, "c", 0, 20),))


@pytest.mark.parametrize(
    "address",
    [
        [-1, "r", 0, 1],
        [0, "q", 0, 1],
        [0, "d", 3, 2],
        [0, "r", 1, 1],
        [0, "r", 0, True],
        [0, "r", 0],
    ],
)
def test_invalid_address_rejected(address: list[object]) -> None:
    with pytest.raises(ValidationError):
        EvidenceEntry.model_validate({"id": "E001", "evidence": [address]})


def test_equal_text_from_different_items_keeps_distinct_ids(tmp_path: Path) -> None:
    stores = Stores(merged_file="demo", items=TIMELINE)
    stores.open_topic("T001")
    stores.register_intent("T001", "I001", "Check", "user", False)
    for i in [0, 4, 0]:
        group = stores.next_aggregate_id()
        stores.register_aggregate("T001", group, "Work")
        stores.add_edges(
            "T001",
            [
                Edge.model_validate(
                    {
                        "from": group,
                        "to": "I001",
                        "relation": "serves",
                        "evidence": [[i, "r", 0, 1]],
                    }
                )
            ],
        )
    path = tmp_path / "evidence.jsonl"
    write_evidence(path, stores)
    assert [json.loads(row) for row in path.read_bytes().splitlines()] == [
        {"id": "E001", "evidence": [[0, "r", 0, 1]]},
        {"id": "E002", "evidence": [[4, "r", 0, 1]]},
    ]
    graph = stores.stores["T001"].meta.graph
    assert [stores.evidence_ids[e.evidence] for e in graph.edges] == ["E001", "E002", "E001"]
    expanded = graph_with_status(graph, stores.evidence_ids, {"E002": 2}, stores.resolve)
    assert [e["evidence"] for e in expanded["edges"]] == ["E001", "第", "E001"]  # type: ignore[attr-defined]
