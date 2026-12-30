"""Match saved records to the current timeline before any reader uses their positions."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import Literal

import attrs
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from intent_aligner.evidence import Pointers
from intent_aligner.jsonl import checkpoint_lines
from intent_aligner.segment import MessageSegments, Segment
from intent_aligner.store import Edge
from intent_aligner.units import (
    AIThinking,
    Item,
    Observation,
    Segmentable,
    Speech,
    ToolCall,
    UserSignal,
    thinking_before,
)
from intent_aligner.window import Digests, ToolCompression


class SavedRunMismatch(ValueError):
    """The saved prefix cannot be used with this timeline or checkpoint format."""

    def __init__(self, where: str, difference: str, *, segments: bool = False) -> None:
        action = (
            "use a fresh segments file and a fresh --out"
            if segments
            else "start a new --out (a fresh output directory)"
        )
        super().__init__(f"{where}: {difference}. Please {action}.")


def _records[M: BaseModel](path: Path, model: type[M], snapshot: bool) -> Iterator[M]:
    if not path.exists():
        return
    for line_no, line in enumerate(checkpoint_lines(path, snapshot=snapshot), 1):
        try:
            yield model.model_validate_json(line)
        except ValidationError as error:
            raise SavedRunMismatch(
                f"{path} line {line_no}",
                f"expected current {model.__name__} format, got {error}",
                segments=model is MessageSegments,
            ) from error


def load_segments(path: Path, *, snapshot: bool = False) -> dict[str, list[Segment]]:
    """One speech may continue across several checkpoint lines."""
    segments: dict[str, list[Segment]] = {}
    for message in _records(path, MessageSegments, snapshot):
        segments.setdefault(message.uuid, []).extend(message.segments)
    return segments


def load_compressions(path: Path, *, snapshot: bool = False) -> list[ToolCompression]:
    """A live snapshot can end during a write."""
    return list(_records(path, ToolCompression, snapshot))


def check_segments(items: Sequence[Item], segments: dict[str, list[Segment]]) -> None:
    """An interrupted body may end at any segment boundary, without gaps or overlaps."""
    bodies = {
        item.source.uuid: (index, item.body)
        for index, item in enumerate(items)
        if isinstance(item, Segmentable)
    }
    for key, parts in segments.items():
        if key not in bodies:
            raise SavedRunMismatch(
                f"Segments {key}", "no such text item in this timeline", segments=True
            )
        index, body = bodies[key]
        where = f"Segments of item {index} ({key})"
        if not parts and body:
            raise SavedRunMismatch(where, f"empty cache for {len(body)} characters", segments=True)
        start = 0
        for n, part in enumerate(parts):
            if part.start != start or not start < part.end <= len(body):
                raise SavedRunMismatch(
                    f"{where} segment {n}",
                    f"saved [{part.start}, {part.end}), expected start {start} and {start} < end <= {len(body)}",
                    segments=True,
                )
            if part.needs_review != bool(part.review_reason):
                raise SavedRunMismatch(
                    f"{where} segment {n}", "inconsistent segment review reason", segments=True
                )
            if part.text != body[start : part.end]:
                raise SavedRunMismatch(
                    f"{where} segment {n}",
                    f"saved text differs from body[{start}:{part.end}]",
                    segments=True,
                )
            start = part.end


UnitKind = Literal[
    "user_segment", "ai_segment", "system_segment", "user_signal", "tool_call", "observation"
]


@attrs.frozen(slots=True, auto_attribs=True, kw_only=True)
class TextSegment:
    """One segment of a speech or a section of standing rules."""

    item: Segmentable
    segment: Segment


Unit = TextSegment | UserSignal | ToolCall | Observation


class UnitRef(BaseModel):
    """Where a unit sits in the merged conversation; a resumed run checks it still matches."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: UnitKind
    uuid: str
    tool_use_id: str | None = None
    chars: tuple[int, int] | None = None

    @property
    def is_system_message(self) -> bool:
        return self.kind == "observation" and self.tool_use_id is None


class UnitIntent(BaseModel):
    """One intent of a unit under its registry id, with how it shows up in the unit.

    `label` is set when this unit registered the node. `details_of` is the existing
    intent call B found incomplete; this new one serves it. `done_when_said` is what the
    stating call judged; it decides a new node's status, and a tool call's intent never has it. A tool call's intent has its
    own `id` and its `aggregate`; `text` is set when this unit registered it, and `label`
    when it opened that aggregate.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    aggregate: str | None = None
    text: str | None = None
    evidence: Pointers
    explicit: bool
    note: str
    label: str | None = None
    details_of: str | None = None
    done_when_said: bool = False


class NewObservation(BaseModel):
    """A standalone observation created at its source unit."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    label: str


class NewAggregateObservation(BaseModel):
    """The latest text of `aggregate`'s observation node, new or updated by this unit."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    aggregate: str
    label: str


class Assignment(BaseModel):
    """One line of assignments.jsonl. Rules, system messages and failed assignments have no topic.

    `new_title` is set on the unit that opened its topic. `review_reason` says why a
    unit failed. `capped_reviews` records reasons to check a retained answer, including
    thinking caps, round limits and unsuccessful checks or expansion rounds.
    `attempts` counts call T's calls and is 0 when none was made.
    `edges` are the edges this unit set up, their spans filled in when the stores are
    folded. A system message can reach several topics with its edges.
    `observations` holds one node for a system message or a failed tool result.
    `aggregate_observations` update the nodes of a tool result's aggregates,
    and `tool_result` is the text paired with its call. `placeholder` marks a whole
    speech or rule section without intents.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    format: Literal["system-messages-v1"] = "system-messages-v1"
    unit: UnitRef
    topic: str | None
    new_title: str | None = None
    intents: list[UnitIntent] = Field(default_factory=list)
    needs_review: bool = False
    review_reason: str | None = None
    capped_reviews: list[str] = Field(default_factory=list)
    attempts: int
    edges: list[Edge] = Field(default_factory=list)
    observations: list[NewObservation] = Field(default_factory=list)
    aggregate_observations: list[NewAggregateObservation] = Field(default_factory=list)
    tool_result: str | None = None
    placeholder: bool = False


def load_assignments(path: Path, *, snapshot: bool = False) -> list[Assignment]:
    """A run without a checkpoint has no committed units."""
    records = list(_records(path, Assignment, snapshot))
    if any("format" not in record.model_fields_set for record in records):
        raise SavedRunMismatch(str(path), "old run without assignment format system-messages-v1")
    return records


@attrs.frozen(slots=True, auto_attribs=True, kw_only=True)
class _Step:
    """A unit, the timeline index of its item, and where that item's round opens.

    `round_start` is None for tool work before the first speech.
    """

    unit: Unit
    index: int
    round_start: int | None
    thinking: tuple[int, ...] = ()


def walk(
    items: Sequence[Item],
    segments: dict[str, list[Segment]],
    start: int = 0,
    *,
    stop: int | None = None,
) -> Iterator[_Step]:
    """The units in timeline order, from items[start] (parts.unit_start); earlier items only open rounds."""
    check_segments(items, segments)
    round_start: int | None = None
    for index, item in enumerate(items[:stop]):
        if isinstance(item, Speech):
            round_start = index
        if index < start or isinstance(item, AIThinking):
            continue
        if isinstance(item, Segmentable):
            if item.source.uuid not in segments:
                raise SavedRunMismatch(
                    f"Item {index} ({item.source.uuid})", "missing segments", segments=True
                )
            for segment in segments[item.source.uuid]:
                unit = TextSegment(item=item, segment=segment)
                yield _Step(
                    unit=unit,
                    index=index,
                    round_start=round_start,
                    thinking=tuple(thinking_before(items, index)),
                )
        else:
            yield _Step(
                unit=item,
                index=index,
                round_start=round_start,
                thinking=tuple(thinking_before(items, index)),
            )


def walk_so_far(
    items: Sequence[Item], segments: dict[str, list[Segment]], digests: Digests, start: int = 0
) -> list[_Step]:
    """The units a run has reached: those before the first one still lacking its segments or digest."""
    stop = start
    for item in items[start:]:
        if isinstance(item, Segmentable) and item.source.uuid not in segments:
            break
        if isinstance(item, ToolCall) and item.tool_use_id not in digests.calls:
            break
        if isinstance(item, AIThinking) and item.source.uuid not in digests.thinking:
            break
        if isinstance(item, Observation):
            available = digests.pushed if item.is_system_message else digests.results
            if item.digest_key not in available:
                break
        stop += 1
        if isinstance(item, Segmentable) and item.body:
            parts = segments[item.source.uuid]
            if parts and parts[-1].end < len(item.body):
                break
    return list(walk(items, segments, start, stop=stop))


def unit_ref(unit: Unit) -> UnitRef:
    """The UnitRef of `unit`."""
    if isinstance(unit, TextSegment):
        chars = (unit.segment.start, unit.segment.end)
        return UnitRef.model_validate(
            {"kind": f"{unit.item.speaker}_segment", "uuid": unit.item.source.uuid, "chars": chars}
        )
    kind: UnitKind = (
        "user_signal"
        if isinstance(unit, UserSignal)
        else "tool_call"
        if isinstance(unit, ToolCall)
        else "observation"
    )
    return UnitRef(kind=kind, uuid=unit.source.uuid, tool_use_id=unit.tool_use_id)


def _check_observation(record: Assignment, calls: dict[str, Assignment]) -> None:
    failed = record.review_reason is not None
    if record.needs_review != bool(failed or record.capped_reviews):
        raise ValueError(
            f"observation needs_review={record.needs_review} disagrees with its review reasons"
        )
    if record.intents or (failed and record.edges):
        raise ValueError("observation has intents or an invalid failure record")
    groups: list[str] = []
    if record.unit.is_system_message:
        if record.topic is not None or record.new_title is not None or record.attempts:
            raise ValueError("system messages cannot have a topic, title or T attempts")
    else:
        if record.topic is None and not failed:
            raise ValueError("an unassigned observation requires a review reason")
        call_id = record.unit.tool_use_id
        assert call_id is not None
        call = calls.get(call_id)
        if call is None or call.topic != record.topic:
            raise ValueError(f"result topic {record.topic} has no matching call {call_id}")
        groups = sorted({i.aggregate for i in call.intents if i.aggregate is not None})
        if not groups and not failed:
            raise ValueError(f"result without an aggregate for {call_id} must have failed")
    if bool(groups) != (record.tool_result is not None):
        raise ValueError(
            f"tool_result present={record.tool_result is not None} for groups {groups}"
        )
    count = int(record.unit.is_system_message or failed)
    expected = [] if failed else groups
    actual = [obs.aggregate for obs in record.aggregate_observations]
    if len(record.observations) != count or actual != expected:
        raise ValueError(
            f"saved {len(record.observations)} standalone observations and updates {actual}, expected {count} and {expected}"
        )
    ids = {o.id for o in record.observations} | {a.id for a in record.aggregate_observations}
    for edge in record.edges:
        if edge.from_ not in ids or edge.relation not in ("satisfies", "blocks"):
            raise ValueError(f"unexpected outcome {edge} for observations {sorted(ids)}")


def paired(
    steps: Iterable[_Step], assignments: Sequence[Assignment]
) -> list[tuple[_Step, Assignment]]:
    """Only the trailing steps of a live run may lack assignments."""
    remaining = iter(steps)
    pairs: list[tuple[_Step, Assignment]] = []
    calls: dict[str, Assignment] = {}
    topics: set[str] = set()
    for position, record in enumerate(assignments):
        where = f"Unit {position} ({record.unit})"
        step = next(remaining, None)
        if step is None:
            raise SavedRunMismatch(where, f"only {position} steps reached on this timeline")
        ref = unit_ref(step.unit)
        if record.unit != ref:
            raise SavedRunMismatch(where, f"conversation has {ref}")
        try:
            rule = ref.kind == "system_segment"
            if rule and (
                record.topic is not None
                or record.new_title is not None
                or record.attempts
                or record.edges
            ):
                raise ValueError("standing rules cannot have a topic, T attempts or call edges")
            if record.topic is None and not ref.is_system_message and record.edges:
                raise ValueError("unassigned unit cannot have edges")
            sources = {i.aggregate or i.id for i in record.intents}
            for edge in record.edges:
                if edge.from_.startswith("R") or (
                    edge.to.startswith("R")
                    and (edge.relation != "serves" or edge.from_ not in sources)
                ):
                    raise ValueError(f"invalid standing link {edge}")
                if any(a.source == "s" for a in edge.evidence):
                    raise ValueError("assignment evidence must refer to the current timeline")
            if record.new_title is not None:
                expected = f"T{len(topics) + 1:03d}"
                if record.topic != expected:
                    raise ValueError(f"opened {record.topic}, expected {expected}")
                topics.add(expected)
            if record.topic is not None and record.topic not in topics:
                raise ValueError(f"unknown topic {record.topic}, opened {sorted(topics)}")
            if isinstance(step.unit, Observation):
                _check_observation(record, calls)
            else:
                if (
                    record.observations
                    or record.aggregate_observations
                    or record.tool_result is not None
                ):
                    raise ValueError(f"{ref.kind} cannot carry observations or a result")
                if isinstance(step.unit, ToolCall):
                    calls[step.unit.tool_use_id] = record
                if (
                    isinstance(step.unit, TextSegment)
                    and step.unit.segment.needs_review
                    and not (record.needs_review and record.review_reason)
                ):
                    raise ValueError(
                        "unreviewed assignment for a segment that failed to locate its end"
                    )
                allowed = {step.index, *step.thinking}
                for intent in record.intents:
                    if (record.topic is None and not rule) or isinstance(step.unit, ToolCall) != (
                        intent.aggregate is not None
                    ):
                        raise ValueError(
                            f"intent {intent.id} has topic {record.topic} and aggregate {intent.aggregate} for {ref.kind}"
                        )
                    if rule != intent.id.startswith("R") or (
                        intent.details_of
                        and (rule != intent.details_of.startswith("R") or intent.label is None)
                    ):
                        raise ValueError(f"invalid registry reference {intent.id} for {ref.kind}")
                    if rule and intent.done_when_said:
                        raise ValueError(f"system intent {intent.id} has done_when_said")
                    for address in intent.evidence:
                        if (
                            address.source == "s"
                            or address.item not in allowed
                            or (rule and address.item != step.index)
                        ):
                            raise ValueError(
                                f"intent {intent.id} cites item {address.item}, expected {sorted(allowed)}"
                            )
        except ValueError as error:
            raise SavedRunMismatch(where, str(error)) from error
        pairs.append((step, record))
    return pairs


CUT_FILE = Path("after-cut/cut.json")


class Cut(BaseModel):
    """The input still contains the next part, sometimes even in the same JSON record."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    index: int = Field(gt=0)
    uuid: str


def block_stop(out: Path, items: Sequence[Item]) -> int:
    """An automatic cut shortens the logical slice without rewriting the corpus."""
    path = out / CUT_FILE
    if not path.exists():
        return len(items)
    try:
        cut = Cut.model_validate_json(path.read_bytes())
    except ValidationError as error:
        raise SavedRunMismatch(str(path), str(error)) from error
    if (
        cut.index >= len(items)
        or not isinstance(items[cut.index], Speech)
        or items[cut.index].source.uuid != cut.uuid
    ):
        raise SavedRunMismatch(str(path), f"expected speech {cut.uuid} at item {cut.index}")
    return cut.index


def require_complete(
    items: Sequence[Item],
    start: int,
    stop: int,
    segments: dict[str, list[Segment]],
    digests: Digests,
    assignments: Sequence[Assignment],
) -> None:
    """Only a nonempty prefix ending at the declared boundary is a joinable block."""
    if not assignments:
        raise ValueError(f"Empty block, missing assignment for unit 0 starting at item {start}.")
    position = 0
    for index in range(start, stop):
        item = items[index]
        key = item.source.uuid
        where = f"item {index} ({key})"
        if isinstance(item, AIThinking):
            if key not in digests.thinking:
                raise ValueError(f"Block missing thinking digest for {where}.")
            continue
        if isinstance(item, Segmentable):
            parts = segments.get(key, [])
            end = parts[-1].end if parts else 0
            if end != len(item.body):
                raise ValueError(f"Block missing segment at char {end} of {where}.")
            position += len(parts)
        else:
            position += 1
        if position > len(assignments):
            raise ValueError(f"Block missing assignment for unit {len(assignments)} in {where}.")
    if position < len(assignments):
        raise SavedRunMismatch(f"Unit {position}", f"assignment beyond the cut at item {stop}")
