"""Replay the join of two consecutive blocks of one session on one page.

Each block keeps its own graph and node ids. Intent match candidates across
blocks share the same actor. The seam shows conversation rounds without rule
text. Item numbers on the page are the session's.
"""

from __future__ import annotations

import argparse
import json
import signal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Literal

import attrs
from pydantic import BaseModel, ConfigDict, computed_field

from intent_aligner.extract import walk_so_far
from intent_aligner.parts import part_of
from intent_aligner.replay import (
    GRAPH_LIBRARIES,
    Conversation,
    graph_changes,
    parse_run,
    write_atomic,
)
from intent_aligner.units import Actor, AIThinking, Speech, SystemRules, conversation_units
from intent_aligner.window import round_entry, round_start

TEMPLATE = Path(__file__).with_name("join.html")


class TopicGraph(BaseModel):
    """A topic's graph at the end of its block, with each edge's evidence text under "quote"."""

    model_config = ConfigDict(frozen=True)

    title: str
    nodes: dict[str, Any]
    edges: list[Any]


class Block(BaseModel):
    """One extracted block: which items of the session it covers and the graphs it ended with.

    `last_item` includes thinking following the last assigned unit, up to the cut.
    The block is the whole session when it covers items
    0 to `session_last_item`.
    """

    model_config = ConfigDict(frozen=True)

    directory: str
    session: str
    first_item: int
    last_item: int
    session_last_item: int
    topics: dict[str, TopicGraph]

    @computed_field  # type: ignore[prop-decorator]
    @property
    def intent_candidates(self) -> dict[Actor, list[str]]:
        """The ids a matching intent from the other block may refer to, by actor."""
        candidates: dict[Actor, list[str]] = {"user": [], "ai": [], "system": []}
        for graph in self.topics.values():
            for node_id, node in graph.nodes.items():
                if node["type"] == "intent":
                    candidates[node["actor"]].append(node_id)
        return candidates

    @property
    def starts_session(self) -> bool:
        """Whether the block starts where its session starts."""
        return self.first_item == 0

    @property
    def ends_session(self) -> bool:
        """Whether the block ends where its session ends."""
        return self.last_item == self.session_last_item


class SeamEntry(BaseModel):
    """One item of the seam window, rendered as the extraction window renders it.

    `topics` are the topics the block's units of this item went to; none for an item
    that is only window context of its block.
    """

    model_config = ConfigDict(frozen=True)

    block: Literal["earlier", "later"]
    item: int
    topics: list[str]
    text: str


class Frame(BaseModel):
    """One join step: what the page says about it, and the seam window when the step shows it."""

    model_config = ConfigDict(frozen=True)

    title: str
    note: str
    seam: list[SeamEntry] = []


class JoinPage(BaseModel):
    """What the page's script reads."""

    model_config = ConfigDict(frozen=True)

    earlier: Block
    later: Block
    frames: list[Frame]


def _edge_key(edge: dict[str, Any]) -> str:
    """An edge's identity; a removed edge comes without the texts the page adds to new ones."""
    return json.dumps(
        {k: v for k, v in edge.items() if k not in ("quote", "via_text")}, sort_keys=True
    )


@attrs.frozen(slots=True, auto_attribs=True, kw_only=True)
class _Loaded:
    """A block with what the seam window needs from its conversation."""

    block: Block
    conversation: Conversation
    offset: int


def _session_span(merged: Path, conversation: Conversation) -> tuple[int, int]:
    """The session index of the block's first item, since a part's slice starts inside its
    session, and the index of the session's last item."""
    part = part_of(merged)
    session = list(conversation_units(Path(part.source) if part is not None else merged))
    first = conversation.items[0]
    offset = next(
        i
        for i, item in enumerate(session)
        if item.source == first.source and item.kind == first.kind
    )
    return offset, len(session) - 1


def _block_end(conversation: Conversation) -> int:
    """Include trailing thinking before the next round or at the end of the session."""
    end = (
        conversation.unit_items[len(conversation.assignments) - 1]
        if conversation.assignments
        else conversation.start - 1
    )
    while end + 1 < len(conversation.items) and isinstance(conversation.items[end + 1], AIThinking):
        end += 1
    return end


def load_block(directory: Path) -> _Loaded:
    """Fold the block's graph changes into the graphs it ended with."""
    run = parse_run(directory)
    conversation = Conversation.load(run)
    offset, session_last_item = _session_span(run.merged, conversation)
    nodes: dict[str, dict[str, Any]] = {}
    edges: dict[str, dict[str, Any]] = {}
    for change in graph_changes(run, conversation):
        key = change.topic or "unassigned"
        topic_nodes = nodes.setdefault(key, {})
        topic_edges = edges.setdefault(key, {})
        topic_nodes.update(change.nodes)
        for node in change.removed:
            del topic_nodes[node]
        for edge in change.removed_edges:
            del topic_edges[_edge_key(edge)]
        for edge in change.edges:
            topic_edges[_edge_key(edge)] = edge
    titles = {a.topic: a.new_title for a in conversation.assignments if a.topic and a.new_title}
    titles["unassigned"] = "未归属"
    block = Block(
        directory=str(directory),
        session=run.merged.stem,
        first_item=offset + conversation.start,
        last_item=offset + _block_end(conversation),
        session_last_item=session_last_item,
        topics={
            topic: TopicGraph(
                title=titles.get(topic, ""), nodes=graph, edges=list(edges[topic].values())
            )
            for topic, graph in nodes.items()
            if graph
        },
    )
    return _Loaded(block=block, conversation=conversation, offset=offset)


def _seam_entries(
    loaded: _Loaded, block: Literal["earlier", "later"], low: int, high: int
) -> list[SeamEntry]:
    """The entries of the block's items[low:high], each tagged with the topics its units went to."""
    conversation = loaded.conversation
    steps = walk_so_far(
        conversation.items, conversation.segments, conversation.digests, conversation.start
    )
    topics: dict[int, list[str]] = {}
    for step, record in zip(steps, conversation.assignments, strict=False):
        if record.topic is not None and record.topic not in topics.setdefault(step.index, []):
            topics[step.index].append(record.topic)
    return [
        SeamEntry(
            block=block,
            item=loaded.offset + index,
            topics=topics.get(index, []),
            text=round_entry(conversation.items[index], conversation.digests),
        )
        for index in range(low, high)
        if not isinstance(conversation.items[index], SystemRules)
    ]


def seam_window(earlier: _Loaded, later: _Loaded) -> list[SeamEntry]:
    """The round before the cut and the round after it: the earlier block's last round and the
    later block's first, since a block starts where a round starts."""
    first = earlier.conversation.items
    end = earlier.block.last_item - earlier.offset + 1
    last_round = round_start(first, end - 1)
    second = later.conversation.items
    start = later.conversation.start
    openings = (i for i in range(start, len(second)) if isinstance(second[i], Speech))
    # A session can start with rules and pushes before its first round.
    next(openings, None)
    next_round = next(openings, len(second))
    return [
        *_seam_entries(earlier, "earlier", last_round, end),
        *_seam_entries(later, "later", start, next_round),
    ]


# design.md names the joins after what joins onto what: (later is a whole session, earlier is one).
_JOIN_KINDS = {
    (True, True): "session 接 session",
    (True, False): "session 接块",
    (False, True): "块接 session",
    (False, False): "块接块（跨 session）",
}


def _join_kind(earlier: Block, later: Block) -> str:
    """Which of design.md's joins this is.

    Raises ValueError when two blocks of one session do not meet at their cut; where one
    session goes on in another is for the join to judge, so blocks of two sessions pass.
    """
    if earlier.session == later.session:
        if later.first_item != earlier.last_item + 1:
            raise ValueError(
                f"{later.directory} ({later.session}, items {later.first_item}-{later.last_item}) "
                f"does not continue {earlier.directory} (items {earlier.first_item}-{earlier.last_item}); "
                "join the blocks of one session in order, each onto the one before it."
            )
        return "块接块（同一个 session）"
    return _JOIN_KINDS[
        (
            later.starts_session and later.ends_session,
            earlier.starts_session and earlier.ends_session,
        )
    ]


def _cut_sentence(earlier: Block, later: Block) -> str:
    if earlier.session == later.session:
        return (
            f"右边是在 {later.session} 的第 {later.first_item} 项前面从左边切开的，这个位置叫切点。"
        )
    return (
        f"左边在 {earlier.session} 的第 {earlier.last_item} 项结束，"
        f"右边从 {later.session} 的第 {later.first_item} 项开始，左边的结尾和右边的开头之间叫切点。"
    )


def _coverage(block: Block) -> str:
    return f"{block.session} 的第 {block.first_item}–{block.last_item} 项"


def _topic_list(block: Block) -> str:
    return "；".join(f"{topic} {graph.title}" for topic, graph in block.topics.items())


def build_join(earlier: Path, later: Path) -> JoinPage:
    """The page of joining `later` onto `earlier`: the later graph is added, then the seam window shown.

    Raises ValueError when items between the two blocks are missing (`_join_kind`).
    """
    loaded_first, loaded_second = load_block(earlier), load_block(later)
    first, second = loaded_first.block, loaded_second.block
    kind = _join_kind(first, second)
    seam = seam_window(loaded_first, loaded_second)
    return JoinPage(
        earlier=first,
        later=second,
        frames=[
            Frame(
                title="已经拼好的地图和要接进来的块",
                note=(
                    f"拼接每次把一块接到已经拼好的地图上，这一次属于“{kind}”。"
                    f"左边是已经拼好的地图（{_coverage(first)}），"
                    f"有 {len(first.topics)} 个 topic：{_topic_list(first)}。"
                    f"右边是要接进来的块（{_coverage(second)}），"
                    f"有 {len(second.topics)} 个 topic：{_topic_list(second)}。每个 topic 一个框。"
                    "拼接要判断右边的每个 topic 接到左边的哪些 topic 上，可以接到几个，也可以一个都不接。"
                    "每一块都是从空图谱开始抽取的，所以 topic 编号和节点编号在每一块里都从头数起："
                    "两边的编号各自独立。点击意图可以查看另一块中同一发出者的匹配候选。"
                ),
            ),
            Frame(
                title="接点窗口",
                note=(
                    _cut_sentence(first, second)
                    + f"接点窗口显示切点前的最后一轮和切点后的第一轮，共 {len(seam)} 项。"
                    "用户或 AI 的一次发言开启一轮。系统规则只在图谱中显示。"
                    "窗口显示发言原文，以及 AI 的思考、工具调用和观测的第一级摘要。"
                ),
                seam=seam,
            ),
        ],
    )


def render(page: JoinPage) -> str:
    """The template with the graph libraries and the page data inlined."""
    data = page.model_dump_json().replace("</", "<\\/")
    libraries = "\n".join(path.read_text(encoding="utf-8") for path in GRAPH_LIBRARIES)
    template = TEMPLATE.read_text(encoding="utf-8").replace("/*GRAPH_LIBRARIES*/", libraries, 1)
    return template.replace("/*PAGE_DATA*/null", data, 1)


def serve(html: str, port: int) -> None:
    """Serve the page on loopback until interrupted."""
    body = html.encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"http://127.0.0.1:{server.server_address[1]}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--earlier", type=Path, required=True, help="run directory of the earlier block"
    )
    parser.add_argument(
        "--later", type=Path, required=True, help="run directory of the later block"
    )
    parser.add_argument("--out", type=Path, required=True, help="HTML page to write")
    parser.add_argument("--serve", type=int, metavar="PORT", help="also serve the page on loopback")
    args = parser.parse_args()
    # kill sends SIGTERM, which ends Python without unwinding; SIGTERM therefore stops the server the way Ctrl-C does.
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    html = render(build_join(args.earlier.resolve(), args.later.resolve()))
    write_atomic(args.out, html)
    print(f"-> {args.out}", flush=True)
    if args.serve is not None:
        serve(html, args.serve)


if __name__ == "__main__":
    main()
