"""Parts cut where a round starts, whose window reaches back over the cut, on a real session cut before item 11."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

from intent_aligner.corpus import TOOL_ROOT
from intent_aligner.extract import (
    _cut_index,
    _roll_back,
    load_assignments,
    load_segments,
    walk,
    walk_so_far,
)
from intent_aligner.parts import part_of, record_line, unit_start, write_part
from intent_aligner.units import Speech, conversation_units
from intent_aligner.window import load_digests, window_reach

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

pytestmark = pytest.mark.skipif(
    not (CORPUS.exists() and SEGMENTS.exists()), reason="needs the local corpus and the part-2 run"
)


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


def test_cut_moves_back_to_the_start_of_the_round() -> None:
    items = list(conversation_units(CORPUS))
    for index in range(len(items)):
        cut = _cut_index(items, index)
        assert cut <= index, f"item {index} cut at {cut}"
        assert isinstance(items[cut], Speech) or cut == 0, (
            f"item {index} cut at {cut}, not a speech"
        )
        between = [i for i in range(cut + 1, index + 1) if isinstance(items[i], Speech)]
        assert not between, f"item {index} cut at {cut}, before the speeches {between}"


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
