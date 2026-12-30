"""Topic, rule and system message stores built as the pointer walks.

The YAML shape is the one docs/public/storage.md defines; the models below are
that shape, and the synthetic files in examples/ load through them. The builder
is a pure fold over the units and their records, so a resumed run rebuilds the same
stores by replaying assignments.jsonl. System intents are standing rules. Every
pushed observation has a node, including pushes with no edges.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Annotated, Literal

import attrs
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from intent_aligner.evidence import Address, Pointers
from intent_aligner.units import (
    Actor,
    Item,
    Observation,
    PushedOrigin,
    Segmentable,
    Speech,
    SystemRules,
    ToolCall,
    UserSignal,
)
from intent_aligner.window import Digests, ToolCompression, resolve_address

STORE_HEADER = "# 结构和填写规则见 docs/public/storage.md（路径相对于工具根目录）\n"
UNASSIGNED_FILE = "unassigned.yaml"
STANDING_FILE = "standing.yaml"
SYSTEM_MESSAGES_FILE = "system_messages.yaml"
EVIDENCE_FILE = "evidence.jsonl"

Relation = Literal["serves", "satisfies", "blocks", "triggers", "responds"]


class IntentNode(BaseModel):
    """An intent in a topic or the standing registry; `label` is its one standard text.

    `done_when_said` marks an intent that saying it already did, which is done from the start.
    """

    model_config = ConfigDict(frozen=True)

    type: Literal["intent"] = "intent"
    actor: Actor
    label: str = Field(min_length=1)
    done_when_said: Literal[True] | None = None


class AggregateNode(BaseModel):
    """What a run of tool calls is doing, at the level of a speech.

    Tool-call intents are too low-level for the graph; `Meta.tool_intents` lists them
    under their aggregate.
    """

    model_config = ConfigDict(frozen=True)

    type: Literal["aggregate"] = "aggregate"
    label: str = Field(min_length=1)
    approved_tool_use_ids: tuple[str, ...] | None = None


class ObservationSource(BaseModel):
    """The record an observation came from; `tool_use_id` only for tool results."""

    model_config = ConfigDict(frozen=True)

    uuid: str
    tool_use_id: str | None = None


class AggregateObservationNode(BaseModel):
    """How the tool calls of `aggregate` have turned out so far; only the latest state."""

    model_config = ConfigDict(frozen=True)

    type: Literal["aggregate_observation"] = "aggregate_observation"
    aggregate: str
    label: str = Field(min_length=1)


class ObservationNode(BaseModel):
    """A system push, a task notification or a tool result that needs review."""

    model_config = ConfigDict(frozen=True)

    type: Literal["observation"] = "observation"
    origin: PushedOrigin
    label: str
    source: ObservationSource
    needs_review: Literal[True] | None = None

    @model_validator(mode="after")
    def _label_or_review(self) -> ObservationNode:
        if not self.label and not self.needs_review:
            raise ValueError("An empty observation digest requires review.")
        return self


Node = Annotated[
    IntentNode | AggregateNode | AggregateObservationNode | ObservationNode,
    Field(discriminator="type"),
]


class Edge(BaseModel):
    """A topic relation, a link from a system message or a link to a standing rule.

    `span` is the span that set it up; satisfies and blocks come from an observation,
    which has no span, so theirs is None. `via` lists the tool-call intents of the one
    step that set up an edge of an aggregate that already had a node: the edge is about
    that step, not the whole aggregate. A span can merge several steps of one aggregate,
    so `span` alone cannot tell.
    """

    model_config = ConfigDict(frozen=True, populate_by_name=True)

    from_: str = Field(alias="from")
    to: str
    relation: Relation
    span: str | None = None
    via: list[str] | None = None
    evidence: Pointers


class Graph(BaseModel):
    """A set of intents, aggregates and observations with their relations."""

    model_config = ConfigDict(frozen=True)

    nodes: dict[str, Node] = Field(default_factory=dict)
    edges: list[Edge] = Field(default_factory=list)


class ToolPair(BaseModel):
    """A tool call and its result; `result` is the level-1 summary of the result."""

    model_config = ConfigDict(frozen=True)

    tool_use_id: str
    call: str
    result: str


class Meta(BaseModel):
    """`topic` is None for the unassigned file.

    `tool_intents` maps aggregate id -> tool-call intent id -> its text, and `tool_pairs`
    aggregate id -> its calls with their results. Keeping them outside `graph`
    lets calls request just the tool records they need.
    """

    model_config = ConfigDict(frozen=True)

    topic: str | None
    graph: Graph = Field(default_factory=Graph)
    tool_intents: dict[str, dict[str, str]] = Field(default_factory=dict)
    tool_pairs: dict[str, list[ToolPair]] = Field(default_factory=dict)


class SpanSource(BaseModel):
    """Where a span's content is in the merged conversation.

    Text and signals use UUID keys. A rule carries its name and heading path.
    Tool spans and signals about a call identify it by its tool use id.
    """

    model_config = ConfigDict(frozen=True)

    merged_file: str
    session: str
    uuid: str | None = None
    name: str | None = None
    heading: str | None = None
    tool_use_ids: list[str] | None = None
    tool_use_id: str | None = None
    timestamp: str


class SpanIntent(BaseModel):
    """How intent `id` shows up in one span; `note` gives the grounds of an inferred one."""

    model_config = ConfigDict(frozen=True)

    id: str
    evidence: Pointers
    explicit: bool
    note: str | None = None


class Span(BaseModel):
    """A stretch of the timeline over which the intent set does not change."""

    model_config = ConfigDict(frozen=True)

    id: str
    kind: Literal["user_text", "ai_text", "system_text", "tool_calls", "user_signal"]
    source: SpanSource
    chars: tuple[int, int] | None = None
    text: str
    intents: list[SpanIntent]
    note: str | None = None
    needs_review: Literal[True] | None = None


def _check_node(topic: str | None, node_id: str, node: Node, nodes: Mapping[str, Node]) -> None:
    if isinstance(node, IntentNode) and not node_id.startswith("R" if _rule(node) else "I"):
        raise ValueError(f"{topic}: {node_id} has the wrong id for actor {node.actor}.")
    if isinstance(node, IntentNode) and node.actor == "system" and node.done_when_said:
        raise ValueError(f"{topic}: system intent {node_id} cannot have done_when_said.")
    if isinstance(node, AggregateObservationNode) and not isinstance(
        nodes.get(node.aggregate), AggregateNode
    ):
        raise ValueError(f"{topic}: observation {node_id} needs aggregate {node.aggregate}.")


def _rule(node: Node) -> bool:
    return isinstance(node, IntentNode) and node.actor == "system"


def _check_edge(
    meta: Meta,
    edge: Edge,
    standing: Graph | None = None,
    system_messages: Mapping[str, ObservationNode] | None = None,
) -> None:
    source, target = (meta.graph.nodes.get(i) for i in (edge.from_, edge.to))
    if source is None and system_messages is not None:
        source = system_messages.get(edge.from_)
    if target is None and standing is not None:
        target = standing.nodes.get(edge.to)
    where = f"{meta.topic}: {edge.from_} {edge.relation} {edge.to}"
    if source is None or target is None:
        raise ValueError(f"{where} has a missing endpoint.")
    actions = (IntentNode, AggregateNode)
    if not isinstance(target, actions) or isinstance(source, actions) != (
        edge.relation in ("serves", "responds")
    ):
        raise ValueError(f"{where} cannot link {source.type} to {target.type}.")
    if (_rule(source) or _rule(target)) and (edge.relation != "serves" or not _rule(target)):
        raise ValueError(f"{where} cannot involve a standing rule.")
    if edge.relation == "responds" and {
        n.actor if isinstance(n, IntentNode) else "ai" for n in (source, target)
    } != {"user", "ai"}:
        raise ValueError(f"{where} must connect a user and the AI.")
    if (
        edge.relation == "triggers"
        and isinstance(source, AggregateObservationNode)
        and source.aggregate == edge.to
    ):
        raise ValueError(f"{where} links an aggregate to its own result.")


def _check_intents(
    meta: Meta,
    intents: Sequence[SpanIntent],
    actor: Actor | None,
    aggregates: frozenset[str] | None = None,
) -> None:
    for intent in intents:
        if actor is None:
            groups = meta.tool_intents.keys() if aggregates is None else aggregates
            if not any(intent.id in meta.tool_intents.get(group, {}) for group in groups):
                raise ValueError(
                    f"{meta.topic}: unknown tool intent {intent.id} in {sorted(groups)}."
                )
        else:
            node = meta.graph.nodes.get(intent.id)
            if not isinstance(node, IntentNode) or node.actor != actor:
                raise ValueError(
                    f"{meta.topic}: expected {actor} intent {intent.id}, found {node!r}."
                )


class TopicStore(BaseModel):
    """One topic file, or the unassigned file."""

    model_config = ConfigDict(frozen=True)

    meta: Meta
    spans: list[Span] = Field(default_factory=list)

    @model_validator(mode="after")
    def _references(self) -> TopicStore:
        meta = self.meta
        for key, node in meta.graph.nodes.items():
            _check_node(meta.topic, key, node, meta.graph.nodes)
        for group in meta.tool_intents:
            if not isinstance(meta.graph.nodes.get(group), AggregateNode):
                raise ValueError(f"{meta.topic}: tool intents require aggregate {group}.")
        for edge in meta.graph.edges:
            _check_edge(meta, edge)
        rules = {key for key, node in meta.graph.nodes.items() if _rule(node)}
        if rules and _connected_rules(rules, meta.graph.edges) != rules:
            raise ValueError(f"{meta.topic}: unconnected standing rules in topic file.")
        actors: dict[str, Actor | None] = {
            "user_text": "user",
            "user_signal": "user",
            "ai_text": "ai",
            "tool_calls": None,
        }
        for span in self.spans:
            if span.kind == "system_text":
                raise ValueError("Rule spans belong in standing.yaml. Start a fresh run.")
            _check_intents(meta, span.intents, actors[span.kind])
        return self


class StandingStore(BaseModel):
    """The session registry in registration order. All evidence is local to its spans."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    graph: Graph
    spans: list[Span]

    @model_validator(mode="after")
    def _references(self) -> StandingStore:
        nodes = self.graph.nodes
        for number, (key, node) in enumerate(nodes.items(), 1):
            if key != f"R{number:03d}" or not _rule(node):
                raise ValueError(f"Invalid standing rule {key}, expected R{number:03d}.")
            _check_node(None, key, node, nodes)
        registered: dict[str, int] = {}
        ends: dict[str, int] = {}
        for index, span in enumerate(self.spans):
            if (
                span.id != f"RS{index + 1:03d}"
                or span.kind != "system_text"
                or not span.source.uuid
                or span.source.name is None
                or span.source.heading is None
                or span.chars is None
                or span.chars[0] != ends.get(span.source.uuid, 0)
                or span.chars[1] - span.chars[0] != len(span.text)
            ):
                raise ValueError(f"Invalid standing span {span.id}.")
            ends[span.source.uuid] = span.chars[1]
            for intent in span.intents:
                if intent.id not in nodes or any(
                    a.source != "s" or a.item != index or a.end > len(span.text)
                    for a in intent.evidence
                ):
                    raise ValueError(f"Invalid standing reference {intent.id} in {span.id}.")
                registered.setdefault(intent.id, index)
        if list(registered) != list(nodes):
            raise ValueError("Each rule needs a source span in registration order.")
        meta = Meta(topic=None, graph=self.graph)
        refinements: set[str] = set()
        for edge in self.graph.edges:
            _check_edge(meta, edge)
            index = edge.evidence[0].item
            if (
                index != registered[edge.from_]
                or registered[edge.to] >= index
                or edge.from_ in refinements
                or edge.via is not None
                or edge.span != self.spans[index].id
                or not any(
                    i.id == edge.from_ and i.evidence == edge.evidence
                    for i in self.spans[index].intents
                )
            ):
                raise ValueError(f"Invalid standing edge from {edge.from_} to {edge.to}.")
            refinements.add(edge.from_)
        return self

    def sources(self) -> dict[str, SpanSource]:
        """The section that first registered each rule, even if it recurs later."""
        sources: dict[str, SpanSource] = {}
        for span in self.spans:
            for intent in span.intents:
                sources.setdefault(intent.id, span.source)
        return sources

    def excerpt(self, address: Address) -> str:
        if address.item >= len(self.spans) or address.end > len(self.spans[address.item].text):
            raise ValueError(f"Invalid standing address {address}.")
        return self.spans[address.item].text[address.begin : address.end]


def load_standing(path: Path) -> StandingStore:
    return StandingStore.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def _connected_rules(rules: set[str], edges: Sequence[Edge]) -> set[str]:
    reached: set[str] = set()
    neighbors: dict[str, set[str]] = {}
    for edge in edges:
        if edge.to not in rules:
            continue
        if edge.from_ in rules:
            neighbors.setdefault(edge.from_, set()).add(edge.to)
            neighbors.setdefault(edge.to, set()).add(edge.from_)
        else:
            reached.add(edge.to)
    pending = list(reached)
    while pending:
        for other in neighbors.get(pending.pop(), set()) - reached:
            pending.append(other)
            reached.add(other)
    return reached


def result_graph(topic: Graph, standing: Graph) -> Graph:
    """Close the topic's rule links over both directions of the standing graph."""
    if not any(edge.to in standing.nodes for edge in topic.edges):
        return topic
    reached = _connected_rules(set(standing.nodes), [*topic.edges, *standing.edges])
    return Graph(
        nodes={**topic.nodes, **{k: n for k, n in standing.nodes.items() if k in reached}},
        edges=[*topic.edges, *(e for e in standing.edges if e.from_ in reached)],
    )


def load_store(path: Path) -> TopicStore:
    """Read and validate one store file."""
    return TopicStore.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def completed(graph: Graph) -> set[str]:
    """The intents done when said and what a satisfies edge points at, which the header shows as done."""
    satisfied = {edge.to for edge in graph.edges if edge.relation == "satisfies"}
    return {
        node_id
        for node_id, node in graph.nodes.items()
        if (isinstance(node, AggregateNode) and node_id in satisfied)
        or (
            isinstance(node, IntentNode)
            and node.actor != "system"
            and (node.done_when_said or node_id in satisfied)
        )
    }


def graph_with_status(
    graph: Graph,
    evidence_ids: Mapping[Pointers, str],
    expanded: Mapping[str, int],
    resolve: Callable[[Pointers], str],
) -> dict[str, object]:
    """Render a topic's local nodes with completion status and its edges with evidence IDs.

    Each edge's evidence is shown as its id in `evidence_ids`, so the header grows by an
    id per edge instead of an excerpt; the store and the evidence table hold its source ranges.
    An edge whose id is in `expanded` shows its excerpt and the round that expanded it.
    """
    done = completed(graph)
    # Calls are not shown tool-call intents, so `via` would be ids they cannot read.
    data = graph.model_dump(
        by_alias=True, exclude_none=True, exclude={"edges": {"__all__": {"via"}}}
    )
    for node_id, node in data["nodes"].items():
        if node["type"] in ("intent", "aggregate"):
            node["status"] = "已完成" if node_id in done else "待完成"
    for edge, original in zip(data["edges"], graph.edges, strict=True):
        evidence_id = evidence_ids[original.evidence]
        if evidence_id in expanded:
            edge["evidence"] = resolve(original.evidence)
            edge["expanded_round"] = expanded[evidence_id]
        else:
            edge["evidence"] = evidence_id
    return data


class EvidenceEntry(BaseModel):
    """One line of evidence.jsonl: the header ID and the ranges from which to recover its text."""

    model_config = ConfigDict(frozen=True)

    id: str
    evidence: Pointers


class _TopicDumper(yaml.SafeDumper):
    """Keep fixed-column addresses and character ranges compact in the YAML file."""


def _inline_tuple(dumper: yaml.SafeDumper, value: tuple[object, ...]) -> yaml.SequenceNode:
    return dumper.represent_sequence("tag:yaml.org,2002:seq", value, flow_style=True)


_TopicDumper.add_representer(tuple, _inline_tuple)


def dump_store(store: TopicStore) -> str:
    """The store as YAML in the field order of the format, leaving out unset fields."""
    TopicStore.model_validate(store.model_dump(by_alias=True))
    data = store.model_dump(by_alias=True, exclude_none=True)
    # The unassigned file says `topic: null` rather than leaving the key out.
    data["meta"] = {"topic": store.meta.topic, **data["meta"]}
    if not store.meta.tool_intents:
        del data["meta"]["tool_intents"]
    if not store.meta.tool_pairs:
        del data["meta"]["tool_pairs"]
    return STORE_HEADER + yaml.dump(data, Dumper=_TopicDumper, allow_unicode=True, sort_keys=False)


@attrs.frozen(slots=True, auto_attribs=True, kw_only=True)
class _OpenToolSpan:
    """The last tool call span, which the next call may still join."""

    topic: str | None
    position: int
    aggregates: frozenset[str]
    item_index: int


@attrs.frozen(slots=True, auto_attribs=True, kw_only=True)
class _Call:
    """What a tool call's result is paired with: the call's text and its aggregates."""

    text: str
    topic: str | None
    aggregates: frozenset[str]


@attrs.define(slots=True, kw_only=True)
class Stores:
    """Every store of one run, filled unit by unit; ids are global across topics.

    `None` keys the unassigned file. Merging a tool call into the span before it
    needs the timeline, to see that nothing the user or the AI said came between.
    """

    merged_file: str
    items: Sequence[Item]
    standing: StandingStore = attrs.field(factory=lambda: StandingStore(graph=Graph(), spans=[]))
    system_messages: dict[str, ObservationNode] = attrs.field(factory=dict)
    stores: dict[str | None, TopicStore] = attrs.field(factory=dict)
    intents: int = 0
    aggregates: int = 0
    tool_intents: int = 0
    spans: int = 0
    observations: int = 0
    digests: Digests = attrs.field(factory=Digests)
    compressions: Sequence[ToolCompression] = attrs.field(factory=tuple)
    evidence_ids: dict[Pointers, str] = attrs.field(factory=dict)
    _calls: dict[str, _Call] = attrs.field(factory=dict)
    _open_tool_span: _OpenToolSpan | None = None

    def __attrs_post_init__(self) -> None:
        for edge in self.standing.graph.edges:
            self._index_evidence(edge)

    def _index_evidence(self, edge: Edge) -> None:
        self.evidence_ids.setdefault(edge.evidence, f"E{len(self.evidence_ids) + 1:03d}")

    def next_rule_id(self, offset: int = 0) -> str:
        return f"R{len(self.standing.graph.nodes) + offset + 1:03d}"

    def add_rules(
        self,
        message: SystemRules,
        chars: tuple[int, int],
        intents: list[SpanIntent],
        labels: Mapping[str, str],
        details: Mapping[str, str],
        needs_review: bool,
    ) -> None:
        """Rebase raw section offsets onto the span so a cut cannot invalidate evidence."""
        index = len(self.standing.spans)
        span_id = f"RS{index + 1:03d}"
        source = self._source(message.source.session, message.source.timestamp.isoformat())
        start, end = chars
        local = []
        for intent in intents:
            if any(a.source != "r" or a.begin < start or a.end > end for a in intent.evidence):
                raise ValueError(f"Rule {intent.id} cites text outside its segment.")
            addresses = tuple(
                Address(index, "s", a.begin - start, a.end - start) for a in intent.evidence
            )
            local.append(intent.model_copy(update={"evidence": addresses}))
        span = Span(
            id=span_id,
            kind="system_text",
            chars=chars,
            text=message.body[start:end],
            source=source.model_copy(
                update={
                    "uuid": message.source.uuid,
                    "name": message.name,
                    "heading": message.heading,
                }
            ),
            intents=local,
            needs_review=True if needs_review else None,
        )
        graph = self.standing.graph
        if len({i.id for i in intents}) != len(intents):
            raise ValueError(f"Duplicate rule id in {span_id}.")
        nodes = dict(graph.nodes)
        for offset, (key, label) in enumerate(labels.items()):
            if key != self.next_rule_id(offset):
                raise ValueError(f"Unexpected rule {key}, expected {self.next_rule_id(offset)}.")
            nodes[key] = IntentNode(actor="system", label=label)
        edges = [
            Edge.model_validate(
                {
                    "from": i.id,
                    "to": details[i.id],
                    "relation": "serves",
                    "span": span_id,
                    "evidence": i.evidence,
                }
            )
            for i in local
            if i.id in details
        ]
        self.standing = StandingStore(
            graph=Graph(nodes=nodes, edges=[*graph.edges, *edges]),
            spans=[*self.standing.spans, span],
        )
        for edge in edges:
            self._index_evidence(edge)
        self._open_tool_span = None

    def fork(self) -> Stores:
        """Rollback must validate the discarded suffix without publishing its changes.

        Topic values are frozen, so only the mutable indexes need copying.
        """
        return attrs.evolve(
            self,
            stores=self.stores.copy(),
            system_messages=self.system_messages.copy(),
            evidence_ids=self.evidence_ids.copy(),
            calls=self._calls.copy(),
        )

    def next_intent_id(self, offset: int = 0) -> str:
        """The id the intent registered `offset` places after the next one will take."""
        return f"I{self.intents + offset + 1:03d}"

    def topic_nodes(self, topic: str) -> dict[str, Node]:
        """The nodes of `topic`'s graph so far."""
        return self.stores[topic].meta.graph.nodes

    def topic_of(self, node_id: str) -> str:
        for topic, store in self.stores.items():
            if topic is not None and node_id in store.meta.graph.nodes:
                return topic
        raise ValueError(f"No topic contains node {node_id}.")

    def open_topic(self, topic: str) -> None:
        """Start the empty store of a newly opened topic."""
        self.stores[topic] = TopicStore(meta=Meta(topic=topic))

    def next_aggregate_id(self, offset: int = 0) -> str:
        """The id the aggregate registered `offset` places after the next one will take."""
        return f"G{self.aggregates + offset + 1:03d}"

    def next_tool_intent_id(self, offset: int = 0) -> str:
        """The id the tool-call intent registered `offset` places after the next will take."""
        return f"L{self.tool_intents + offset + 1:03d}"

    def next_observation_id(self, offset: int = 0) -> str:
        """The observation id `offset` places after the last one given out."""
        return f"O{self.observations + 1 + offset:03d}"

    def aggregates_of(self, tool_use_id: str) -> list[str]:
        """The aggregates of a tool call in id order; empty when the call has none."""
        call = self._calls.get(tool_use_id)
        return sorted(call.aggregates) if call is not None else []

    def aggregate_observation(self, topic: str, aggregate: str) -> str | None:
        """The id of `aggregate`'s observation node, None before its first result."""
        for node_id, node in self.topic_nodes(topic).items():
            if isinstance(node, AggregateObservationNode) and node.aggregate == aggregate:
                return node_id
        return None

    def add_tool_pair(self, topic: str, tool_use_id: str, result: str) -> None:
        """List the call and its result under each of the call's aggregates."""
        call = self._calls[tool_use_id]
        pair = ToolPair(tool_use_id=tool_use_id, call=call.text, result=result)
        store = self.stores[topic]
        pairs = dict(store.meta.tool_pairs)
        for aggregate in sorted(call.aggregates):
            pairs[aggregate] = [*pairs.get(aggregate, []), pair]
        self.stores[topic] = store.model_copy(
            update={"meta": store.meta.model_copy(update={"tool_pairs": pairs})}
        )

    def set_aggregate_observation(
        self, topic: str, node_id: str, aggregate: str, label: str
    ) -> None:
        """Put the latest text on the node and drop its old satisfies and blocks edges.

        The caller adds the edges of the new text, so an intent the latest text no
        longer satisfies goes back to pending.
        """
        existing = self.aggregate_observation(topic, aggregate)
        if node_id != (existing or self.next_observation_id()):
            raise ValueError(
                f"{topic}: observation {node_id} for {aggregate}, expected {existing or self.next_observation_id()}."
            )
        if existing is None:
            self.observations += 1
        self._add_node(topic, node_id, AggregateObservationNode(aggregate=aggregate, label=label))
        store = self.stores[topic]
        kept = [
            e
            for e in store.meta.graph.edges
            if e.from_ != node_id or e.relation not in ("satisfies", "blocks")
        ]
        graph = store.meta.graph.model_copy(update={"edges": kept})
        self.stores[topic] = store.model_copy(
            update={"meta": store.meta.model_copy(update={"graph": graph})}
        )

    def add_observation(
        self,
        topic: str | None,
        node_id: str,
        label: str,
        unit: Observation,
        *,
        review: bool,
    ) -> None:
        """The unit distinguishes a system message from the result of an unassigned call."""
        if node_id != self.next_observation_id():
            raise ValueError(
                f"{topic}: registering {node_id} when the next id is {self.next_observation_id()}."
            )
        node = ObservationNode(
            label=label,
            source=ObservationSource(uuid=unit.source.uuid, tool_use_id=unit.tool_use_id),
            origin="system" if unit.origin == "tool_result" else unit.origin,
            needs_review=True if review else None,
        )
        if unit.is_system_message:
            if topic is not None:
                raise ValueError(f"System message {node_id} cannot belong to {topic}.")
            self.system_messages[node_id] = node
        else:
            self._add_node(topic, node_id, node)
        self.observations += 1

    def resolve(self, evidence: Pointers) -> str:
        """The text the evidence's ranges cut from the representations the calls were shown."""
        return "…".join(
            self.standing.excerpt(p)
            if p.source == "s"
            else resolve_address(p, self.items, self.digests, self.compressions)
            for p in evidence
        )

    def add_edges(self, topic: str | None, edges: Sequence[Edge]) -> None:
        """Append `edges`, leaving out any whose ends and relation are already recorded.

        An appended edge's evidence gets the next global id the first time its address is
        seen; edges quoting the same ranges share the id.
        """
        store = self._store(topic)
        for edge in edges:
            _check_edge(store.meta, edge, self.standing.graph, self.system_messages)
        kept = list(store.meta.graph.edges)
        seen = {(e.from_, e.to, e.relation) for e in kept}
        for edge in edges:
            if (edge.from_, edge.to, edge.relation) not in seen:
                seen.add((edge.from_, edge.to, edge.relation))
                kept.append(edge)
                self._index_evidence(edge)
        graph = store.meta.graph.model_copy(update={"edges": kept})
        self.stores[topic] = store.model_copy(
            update={"meta": store.meta.model_copy(update={"graph": graph})}
        )

    def register_intent(
        self,
        topic: str,
        node_id: str,
        label: str,
        actor: Actor,
        done_when_said: bool,
    ) -> None:
        """Add speech or signal intent `node_id` to `topic`'s registry; it must be the next global id."""
        if node_id != self.next_intent_id():
            raise ValueError(
                f"{topic}: registering {node_id} when the next id is {self.next_intent_id()}."
            )
        node = IntentNode(
            label=label,
            actor=actor,
            done_when_said=True if done_when_said else None,
        )
        self._add_node(topic, node_id, node)
        self.intents += 1

    def register_aggregate(self, topic: str, node_id: str, label: str) -> None:
        """Add aggregate `node_id` to `topic`'s graph; it must be the next global id."""
        if node_id != self.next_aggregate_id():
            raise ValueError(
                f"{topic}: registering {node_id} when the next id is {self.next_aggregate_id()}."
            )
        self._add_node(topic, node_id, AggregateNode(label=label))
        self.aggregates += 1

    def register_tool_intent(self, topic: str, aggregate: str, intent_id: str, text: str) -> None:
        """List tool-call intent `intent_id` under `aggregate`; it must be the next global id."""
        if intent_id != self.next_tool_intent_id():
            raise ValueError(
                f"{topic}: registering {intent_id} when the next id is {self.next_tool_intent_id()}."
            )
        store = self.stores[topic]
        if not isinstance(store.meta.graph.nodes.get(aggregate), AggregateNode):
            raise ValueError(f"{topic}: tool intent {intent_id} needs aggregate {aggregate}.")
        members = store.meta.tool_intents.get(aggregate, {})
        mapping = {**store.meta.tool_intents, aggregate: {**members, intent_id: text}}
        self.stores[topic] = store.model_copy(
            update={"meta": store.meta.model_copy(update={"tool_intents": mapping})}
        )
        self.tool_intents += 1

    def _store(self, topic: str | None) -> TopicStore:
        return self.stores.get(topic) or TopicStore(meta=Meta(topic=topic))

    def _add_node(self, topic: str | None, node_id: str, node: Node) -> None:
        store = self._store(topic)
        _check_node(topic, node_id, node, store.meta.graph.nodes)
        nodes = {**store.meta.graph.nodes, node_id: node}
        graph = store.meta.graph.model_copy(update={"nodes": nodes})
        self.stores[topic] = store.model_copy(
            update={"meta": store.meta.model_copy(update={"graph": graph})}
        )

    def add_segment(
        self,
        topic: str | None,
        message: Speech,
        chars: tuple[int, int],
        intents: list[SpanIntent],
        needs_review: bool,
    ) -> str:
        """Character coordinates are relative to the source body across all topics."""
        _check_intents(self._store(topic).meta, intents, message.speaker)
        source = self._source(message.source.session, message.source.timestamp.isoformat())
        source = source.model_copy(update={"uuid": message.source.uuid})
        span = self._span(
            kind=f"{message.speaker}_text",
            source=source,
            chars=chars,
            text=message.body[chars[0] : chars[1]],
            intents=intents,
            needs_review=needs_review,
        )
        self._append(topic, span)
        self._open_tool_span = None
        return span.id

    def add_user_signal(
        self, topic: str | None, signal: UserSignal, intents: list[SpanIntent], needs_review: bool
    ) -> str:
        """A user signal always stands alone; returns its span's id."""
        _check_intents(self._store(topic).meta, intents, "user")
        if signal.signal in ("approval", "correction"):
            call = signal.tool_use_id
            assert call is not None
            proposal = self._calls.get(call)
            # Call T can assign a correction to a different topic from the original call.
            if proposal is not None and proposal.topic is not None:
                self._approve(proposal.topic, call, proposal.aggregates)
        source = self._source(signal.source.session, signal.source.timestamp.isoformat())
        update = {"uuid": signal.source.uuid, "tool_use_id": signal.tool_use_id}
        span = self._span(
            kind="user_signal",
            source=source.model_copy(update=update),
            text=signal.text,
            intents=intents,
            needs_review=needs_review,
        )
        self._append(topic, span)
        self._open_tool_span = None
        return span.id

    def _approve(self, topic: str, call: str, aggregates: frozenset[str]) -> None:
        for aggregate in aggregates:
            node = self.topic_nodes(topic)[aggregate]
            assert isinstance(node, AggregateNode)
            approved = node.approved_tool_use_ids or ()
            if call not in approved:
                updated = node.model_copy(update={"approved_tool_use_ids": (*approved, call)})
                self._add_node(topic, aggregate, updated)

    def add_tool_call(
        self,
        topic: str | None,
        call: ToolCall,
        item_index: int,
        intents: list[SpanIntent],
        aggregates: frozenset[str],
        needs_review: bool,
    ) -> str:
        """Join a compatible preceding span, or open a new span for this call.

        The merge compares `aggregates`, the level of what the user says; a joined call
        adds its id, its text and every one of its tool-call intents.
        """
        _check_intents(self._store(topic).meta, intents, None, aggregates)
        self._calls[call.tool_use_id] = _Call(text=call.text, topic=topic, aggregates=aggregates)
        last = self._open_tool_span
        if (
            last is not None
            and not needs_review
            and last.topic == topic
            and last.aggregates == aggregates
            and self._adjacent(last.item_index, item_index)
        ):
            spans = list(self.stores[topic].spans)
            joined = spans[last.position]
            assert joined.source.tool_use_ids is not None
            source = joined.source.model_copy(
                update={"tool_use_ids": [*joined.source.tool_use_ids, call.tool_use_id]}
            )
            spans[last.position] = joined.model_copy(
                update={
                    "source": source,
                    "text": f"{joined.text}\n\n{call.text}",
                    "intents": [*joined.intents, *intents],
                }
            )
            self.stores[topic] = self.stores[topic].model_copy(update={"spans": spans})
            self._open_tool_span = attrs.evolve(last, item_index=item_index)
            return joined.id
        source = self._source(call.source.session, call.source.timestamp.isoformat())
        span = self._span(
            kind="tool_calls",
            source=source.model_copy(update={"tool_use_ids": [call.tool_use_id]}),
            text=call.text,
            intents=intents,
            needs_review=needs_review,
        )
        position = self._append(topic, span)
        self._open_tool_span = (
            None
            if needs_review
            else _OpenToolSpan(
                topic=topic, position=position, aggregates=aggregates, item_index=item_index
            )
        )
        return span.id

    def check_coverage(self, message: Segmentable) -> None:
        """Raise when the message's spans across all stores do not tile its body exactly."""
        chars = sorted(
            span.chars
            for span in (
                self.standing.spans
                if isinstance(message, SystemRules)
                else (s for store in self.stores.values() for s in store.spans)
            )
            if span.kind in ("user_text", "ai_text", "system_text")
            and span.source.uuid == message.source.uuid
            and span.chars is not None
        )
        ends = [0, *(end for _, end in chars)]
        starts = [start for start, _ in chars]
        if starts != ends[:-1] or ends[-1] != len(message.body):
            raise AssertionError(
                f"The spans of message {message.source.uuid} cover {chars}, not [0, "
                f"{len(message.body)}) end to end; this is a bug in the span step."
            )

    def _adjacent(self, before: int, after: int) -> bool:
        """No speech, rule or user signal lies between the two timeline items."""
        return not any(
            isinstance(item, Segmentable | UserSignal) for item in self.items[before + 1 : after]
        )

    def _source(self, session: str, timestamp: str) -> SpanSource:
        return SpanSource(merged_file=self.merged_file, session=session, timestamp=timestamp)

    def _span(self, *, needs_review: bool, **fields: object) -> Span:
        self.spans += 1
        return Span.model_validate(
            {"id": f"S{self.spans:03d}", "needs_review": True if needs_review else None, **fields}
        )

    def _append(self, topic: str | None, span: Span) -> int:
        store = self._store(topic)
        self.stores[topic] = store.model_copy(update={"spans": [*store.spans, span]})
        return len(store.spans)


def write_evidence(path: Path, stores: Stores) -> None:
    """Write the evidence table, one EvidenceEntry per line in id order."""
    lines = [
        EvidenceEntry(id=evidence_id, evidence=address).model_dump_json()
        for address, evidence_id in stores.evidence_ids.items()
    ]
    path.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")


def write_stores(topics_dir: Path, stores: Stores, files: dict[str, Path]) -> None:
    """Project external endpoints only on disk so each topic file can stand alone."""
    topics_dir.mkdir(parents=True, exist_ok=True)
    for topic, store in stores.stores.items():
        path = files[topic] if topic is not None else topics_dir / UNASSIGNED_FILE
        graph = result_graph(store.meta.graph, stores.standing.graph)
        linked = {edge.from_ for edge in graph.edges}
        messages = {k: n for k, n in stores.system_messages.items() if k in linked}
        if messages:
            graph = graph.model_copy(update={"nodes": {**graph.nodes, **messages}})
        meta = store.meta.model_copy(update={"graph": graph})
        path.write_text(dump_store(store.model_copy(update={"meta": meta})), encoding="utf-8")
    nodes = {
        key: node.model_dump(exclude_none=True) for key, node in stores.system_messages.items()
    }
    for name, data in (
        (STANDING_FILE, stores.standing.model_dump(by_alias=True, exclude_none=True)),
        (SYSTEM_MESSAGES_FILE, {"nodes": nodes}),
    ):
        (topics_dir.parent / name).write_text(
            STORE_HEADER
            + yaml.dump(data, Dumper=_TopicDumper, allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )
