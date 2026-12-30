"""Parts cut where a round starts, whose window reaches back over the cut, on a real session cut before item 11."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest
import yaml

from intent_aligner.corpus import TOOL_ROOT
from intent_aligner.extract import (
    _cut_index,
    _roll_back,
)
from intent_aligner.parts import part_of, record_line, unit_start, write_part
from intent_aligner.saved_run import (
    load_assignments,
    load_segments,
    walk,
    walk_so_far,
)
from intent_aligner.units import Speech, conversation_units
from intent_aligner.window import PROMPT_BUDGET, load_digests, round_start, window_reach

CORPUS = Path(
    os.environ.get(
        "INTENT_ALIGNER_PARTS_CORPUS", str(TOOL_ROOT / "corpus/merged/claude-demo.jsonl")
    )
)
# Segments of the same session covering the cut.
SEGMENTS = Path(
    os.environ.get(
        "INTENT_ALIGNER_PARTS_SEGMENTS", str(TOOL_ROOT / "corpus/results/demo-part/segments.jsonl")
    )
)
# A whole run of the same session, uncut.
RUN = Path(os.environ.get("INTENT_ALIGNER_PARTS_RUN", str(TOOL_ROOT / "corpus/results/demo-run")))
CUT = 11

needs_corpus = pytest.mark.skipif(
    not (CORPUS.exists() and SEGMENTS.exists()), reason="needs the local corpus and the part-2 run"
)


@needs_corpus
def test_lead_items_are_window_context_not_units(tmp_path: Path) -> None:
    items = list(conversation_units(CORPUS))
    lead = window_reach(items, CUT, 2)
    assert lead < CUT, f"the window of item {CUT} reaches back only to {lead}"
    merged = write_part(
        CORPUS,
        record_line(CORPUS, items[lead].source.uuid),
        None,
        items[CUT].source.uuid,
        tmp_path,
        None,
        "test",
    )
    part = part_of(merged)
    assert part is not None and part.first_unit == items[CUT].source.uuid, part

    part_items = list(conversation_units(merged))
    start = unit_start(merged, part_items)
    assert [i.source.uuid for i in part_items[start:]] == [i.source.uuid for i in items[CUT:]]

    steps = list(walk(part_items, load_segments(SEGMENTS), start))
    assert steps[0].index == start, f"{steps[0].index} vs {start}"
    opening = max(i for i in range(start + 1) if isinstance(part_items[i], Speech))
    assert steps[0].round_start == opening, f"{steps[0].round_start} vs {opening}"


@needs_corpus
def test_cut_moves_back_to_the_start_of_the_round() -> None:
    items = list(conversation_units(CORPUS))
    for index in range(len(items)):
        cut = _cut_index(items, index)
        assert cut <= index, f"item {index} cut at {cut}"
        assert isinstance(items[cut], Speech) or cut == 0, (
            f"item {index} cut at {cut}, not a speech"
        )
        assert cut <= round_start(items, index)


@needs_corpus
def test_a_part_starting_inside_a_round_is_refused(tmp_path: Path) -> None:
    items = list(conversation_units(CORPUS))
    inside = next(i for i in range(CUT + 1, len(items)) if not isinstance(items[i], Speech))
    merged = write_part(
        CORPUS,
        record_line(CORPUS, items[0].source.uuid),
        None,
        items[inside].source.uuid,
        tmp_path,
        None,
        "test",
    )
    with pytest.raises(ValueError, match="where a round starts"):
        unit_start(merged, list(conversation_units(merged)))


@pytest.mark.skipif(not RUN.exists(), reason="needs a whole run of the session")
@needs_corpus
def test_roll_back_moves_the_units_from_the_cut_on(tmp_path: Path) -> None:
    out = tmp_path / "extract"
    out.mkdir()
    for name in ("assignments.jsonl", "tool_compressions.jsonl"):
        if (RUN / "extract" / name).exists():
            shutil.copy(RUN / "extract" / name, out / name)
    items = list(conversation_units(CORPUS))
    segments, digests = load_segments(RUN / "segments.jsonl"), load_digests(RUN / "digests.jsonl")
    before = load_assignments(out / "assignments.jsonl")

    _roll_back(out, items, segments, digests, 0, CUT, CORPUS)

    kept = load_assignments(out / "assignments.jsonl")
    moved = load_assignments(out / "after-cut" / "assignments.jsonl")
    assert kept + moved == before, f"{len(kept)} kept + {len(moved)} moved vs {len(before)}"
    steps = walk_so_far(items, segments, digests)
    assert all(step.index < CUT for step in steps[: len(kept)]), [
        s.index for s in steps[: len(kept)]
    ]
    assert steps[len(kept)].index >= CUT, (
        f"the first moved unit is at item {steps[len(kept)].index}"
    )
    assert (out / "topics.yaml").exists()


def test_cut_rewinds_across_every_overlapping_call_round() -> None:
    from intent_aligner.units import Item, SystemRules
    from tests.test_window import _call, _result, _source, _user

    items: list[Item] = [
        _user("initial", "Start"),
        _user("next", "Check"),
        _call("a"),
        _user("q1", "Wait"),
        _call("b"),
        _result("a"),
        _user("q2", "Go"),
        SystemRules(source=_source("r"), name="Demo", heading="", body="Long"),
        _result("b"),
    ]
    assert [_cut_index(items, index) for index in (6, 7, 8)] == [1, 1, 1]


@pytest.mark.parametrize("rule", [True, False])
def test_cut_requires_a_topic_graph_and_a_nonempty_part(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rule: bool
) -> None:
    from intent_aligner.intent import Intent
    from intent_aligner.window import CallDigest, ResultDigest, WindowError
    from tests.test_claude_capture import _call, _result
    from tests.test_extract import _offline_part
    from tests.test_units import _attachment, _claude_user, _write

    _write(
        tmp_path,
        _call("Read"),
        _attachment("queued_command", "queue", origin={"kind": "human"}, prompt="Wait."),
        _attachment(
            "instructions",
            "huge",
            files=[{"path": "Demo.md", "content": "# " + "x" * 30000 + "\nStop."}],
        )
        if rule
        else _claude_user("huge", "x" * 30000),
        _result("done"),
        name="claude-demo.jsonl",
    )
    call = CallDigest(
        tool_use_id="tx",
        targets="",
        intents=[Intent(text="Read", evidence="Read", explicit=True, note="")],
    )
    result = ResultDigest(tool_use_id="tx", summaries=["done"])
    (tmp_path / "digests.jsonl").write_text(
        call.model_dump_json() + "\n" + result.model_dump_json() + "\n"
    )
    if rule:
        _offline_part(monkeypatch, tmp_path)
        assert load_assignments(tmp_path / "extract/assignments.jsonl")[2].needs_review
    else:
        with pytest.raises(WindowError, match="1-round window"):
            _offline_part(monkeypatch, tmp_path)
    assert not (tmp_path / "extract" / "after-cut").exists()


def test_codex_slice_uses_the_cutters_source_keys(tmp_path: Path) -> None:
    from tests.test_units import _codex, _codex_user, _write

    reason = {"type": "reasoning", "summary": [{"type": "summary_text", "text": "Plan"}]}
    unnumbered = _codex("response_item", reason, 4)
    del unnumbered["ordinal"]
    unnumbered["_merge"].update(file="segment", line=4)
    merged = _write(
        tmp_path,
        _codex_user("one", 0),
        _codex_user("two", 1),
        _codex(
            "response_item",
            {
                "type": "message",
                "role": "assistant",
                "id": "a",
                "content": [{"type": "output_text", "text": "OK"}],
            },
            2,
        ),
        _codex("response_item", reason, 3),
        unnumbered,
        _codex("event_msg", {"type": "turn_aborted", "turn_id": "t", "reason": "interrupted"}, 5),
        _codex(
            "event_msg",
            {"type": "thread_goal_updated", "goal": {"threadId": "g", "objective": "Goal"}},
            6,
        ),
        name="codex-demo.jsonl",
    )
    items = list(conversation_units(merged))
    assert [record_line(merged, item.source.uuid) for item in items] == list(range(7))
    sliced = write_part(
        merged, record_line(merged, "m0"), None, "m1", tmp_path / "part", None, "cut"
    )
    assert unit_start(sliced, list(conversation_units(sliced))) == 1


@pytest.mark.parametrize("kind", ["user", "ai"])
@pytest.mark.parametrize("during_review", [False, True])
def test_cut_in_first_seg_continues_in_the_next_part(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, during_review: bool
) -> None:
    import sys

    from intent_aligner import extract
    from intent_aligner.parts import next_part_dir
    from intent_aligner.saved_run import block_stop
    from intent_aligner.window import PushedDigest
    from tests.test_claude_capture import _assistant, _text
    from tests.test_extract import _offline_answers
    from tests.test_units import _claude_user, _system, _write

    directory = tmp_path / "run"
    directory.mkdir()
    target = {
        "user": _claude_user("u", "Cut."),
        "ai": _assistant(_text("Cut.")),
    }[kind]
    notice = _system("scheduled_task_fire", "notice", content="Ready.")
    merged = _write(
        directory, _claude_user("initial", "First."), notice, target, name="claude-demo.jsonl"
    )
    items = list(conversation_units(merged))
    out = directory / "extract"
    segments = directory / "segments.jsonl"
    digests = directory / "digests.jsonl"
    digests.write_text(PushedDigest(uuid="notice", summaries=["Ready."]).model_dump_json() + "\n")
    _offline_answers(monkeypatch)

    def count(text: str) -> int:
        if (
            "<剩余>\nCut." in text
            and "I001" in text
            and (not during_review or "<目前的回答>" in text)
        ):
            return PROMPT_BUDGET
        return len(text)

    monkeypatch.setattr(extract, "qwen_tokens", count)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "extract",
            str(merged),
            "--digests",
            str(digests),
            "--segments",
            str(segments),
            "--out",
            str(out),
        ],
    )
    for _ in range(2):
        extract.main()
        assert block_stop(out, items) == 2
        assert items[-1].source.uuid not in load_segments(segments)
        later = next_part_dir(directory)
        original = load_assignments(out / "assignments.jsonl")
        continued = load_assignments(later / "extract" / "assignments.jsonl")
        assert [a.unit.uuid for a in original] == ["initial", "notice"]
        assert [a.unit.uuid for a in continued] == [i.source.uuid for i in items[2:]]
        assert list(yaml.safe_load((out / "system_messages.yaml").read_text())["nodes"]) == ["O001"]
        assert yaml.safe_load((later / "extract/system_messages.yaml").read_text()) == {"nodes": {}}
        assert not any(a.needs_review for a in continued)


@pytest.mark.parametrize("empty_speech", [False, True])
@pytest.mark.parametrize("resuming", [False, True])
def test_cut_without_a_preceding_unit_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_speech: bool, resuming: bool
) -> None:
    from unittest.mock import Mock

    from intent_aligner import extract
    from intent_aligner.units import AIThinking, Item, SystemRules
    from intent_aligner.window import ThinkingDigest, WindowError
    from tests.test_extract import _offline_part
    from tests.test_window import _source, _user

    items: list[Item] = [_user("empty", "")] if empty_speech else []
    items.extend([AIThinking(source=_source("t"), text="Plan"), _user("u", "Start.")])
    digest = ThinkingDigest(uuid="t", summaries=["Plan"])
    path = tmp_path / "digests.jsonl"
    path.write_text(digest.model_dump_json() + "\n")
    monkeypatch.setattr(extract, "conversation_units", lambda _: iter(items))
    if resuming:
        _offline_part(monkeypatch, tmp_path)
        items.append(SystemRules(source=_source("r"), name="Demo.md", heading="", body="Rule."))
    before = {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*")}
    full = extract.ContextFull(len(items) - 1, WindowError("full"))
    monkeypatch.setattr(extract, "message_window", Mock(side_effect=full))
    with pytest.raises(WindowError, match="No complete round before the cut"):
        _offline_part(monkeypatch, tmp_path)
    assert {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*")} == before


def test_codex_damage_keeps_the_session_key_through_a_second_cut(tmp_path: Path) -> None:
    import json

    from intent_aligner.compress import compress_conversation
    from intent_aligner.units import Observation
    from intent_aligner.window import Digests, render_items
    from tests.test_segment import _reviewed, _Script
    from tests.test_units import _codex_user, _write

    merged = _write(
        tmp_path, _codex_user("First.", 0), _codex_user("Next.", 1), name="codex-demo.jsonl"
    )
    with merged.open("a") as out:
        out.write('{"type":"torn"\n' + json.dumps(_codex_user("Last.", 3)) + "\n")
    items = list(conversation_units(merged))
    lost = items[2]
    assert isinstance(lost, Observation)
    digests = Digests()
    list(compress_conversation(items, digests, _reviewed(_Script()), _reviewed(_Script()), len, 1))
    first = write_part(merged, 1, None, "m1", tmp_path / "first", None, "cut")
    previous = list(conversation_units(first))
    line = record_line(first, previous[1].source.uuid)
    assert line == 1
    standing = tmp_path / "standing.yaml"
    standing.write_text("graph: {nodes: {}, edges: []}\nspans: []\n")
    second = write_part(
        first, line, None, "m3", tmp_path / "second", first.parent, "cut", standing=standing
    )
    current = list(conversation_units(second))
    assert record_line(second, lost.source.uuid) == 0
    assert previous[1] == current[0] == lost
    assert lost.text in render_items(current, 0, unit_start(second, current), digests, [])


@pytest.mark.parametrize("tool", ["request_user_input_async", "other"])
def test_codex_ack_uses_the_call_before_the_slice(tmp_path: Path, tool: str) -> None:
    from tests.test_units import _codex, _codex_user, _write

    call = {"type": "function_call", "id": "fc", "call_id": "c", "name": tool, "arguments": "{}"}
    ack = {
        "type": "function_call_output",
        "id": "out",
        "call_id": "c",
        "output": '{"accepted":true}',
    }
    merged = _write(
        tmp_path,
        _codex("response_item", call, 0),
        _codex_user("Continue.", 1),
        _codex("response_item", ack, 2),
        name="codex-demo.jsonl",
    )
    part = write_part(merged, 1, None, "m1", tmp_path / "window", None, "cut")
    window = list(conversation_units(part))
    assert window == list(conversation_units(merged))[1:]
    ids = ["m1"] if tool == "request_user_input_async" else ["m1", "out"]
    assert [item.source.uuid for item in window] == ids
    assert [record_line(part, key) for key in ids] == list(range(len(ids)))
    if tool == "request_user_input_async":
        with pytest.raises(ValueError, match="No record out"):
            record_line(part, "out")
