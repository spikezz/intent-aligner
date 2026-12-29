"""Build a synthetic offline replay for timing first and last frames without private run data.

Run scripts/replay_scale.py CALLS OUT with the repository on PYTHONPATH. At 100,000
calls the uncompressed prompts alone exceed the memory budget, so generate them once.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from itertools import islice
from pathlib import Path

from intent_aligner.extract import _spread, header_block
from intent_aligner.packing import pack
from intent_aligner.replay import (
    ASK_RULES,
    Attempt,
    GraphChange,
    GraphView,
    Job,
    Page,
    TimelineEntry,
    TokenUse,
    render,
    window_rules,
    write_atomic,
)

_TOPICS = 24
_CALLS_PER_UNIT = 6
_START = datetime(2026, 1, 1, tzinfo=UTC)
_ASKS = ("call", "segment", "topic", "review_topic", "expand_C", "relation", "review_relation")


def _page(count: int) -> Page:
    units = (count + _CALLS_PER_UNIT - 1) // _CALLS_PER_UNIT
    target = min(units, 2500)
    jobs = []
    timeline = []
    changes = []
    topics = {f"T{i + 1:03}": f"测试主题 {i + 1}" for i in range(_TOPICS)}
    for i in range(units):
        text = f"核对第 {i + 1} 项的测试结果。"
        tool = i % 10 == 0
        label = "AI 的工具调用" if tool else "用户"
        timeline.append(TimelineEntry(label=label, preview=text, thinking=[], evidence=[]))
        jobs.append(
            Job(
                id=f"tool:{i}" if tool else f"message:{i}:0",
                item=i,
                stage="L1" if tool else "SEG",
                label=label,
                speaker=label,
                column=i + 1,
                actor="ai" if tool else "user",
                after=[],
                text=text,
                record={"call": {"targets": text}, "result": None}
                if tool
                else {"start": 0, "end": len(text)},
            )
        )
        n = (i + 1) * target // units
        topic = f"T{max(n - 1, 0) % _TOPICS + 1:03}"
        nodes = {}
        edges = []
        if n > i * target // units:
            key = f"I{n:04}"
            nodes[key] = {"type": "intent", "actor": "ai" if tool else "user", "label": text}
            for gap in (_TOPICS, 2 * _TOPICS):
                if n > gap:
                    edges.append(
                        {
                            "from": key,
                            "to": f"I{n - gap:04}",
                            "relation": "serves",
                            "evidence": f"E{n:04}-{gap}",
                            "quote": text,
                        }
                    )
        changes.append(
            GraphChange(topic=topic, nodes=nodes, edges=edges, removed=[], removed_edges=[])
        )
        jobs.append(
            Job(
                id=f"unit:{i}",
                item=i,
                stage="LOOP",
                label=text,
                column=i + 1,
                actor="ai" if tool else "user",
                after=[f"unit:{i - 1}"] if i else [],
                text=f"<当前单元>\n{text}\n</当前单元>",
                record={
                    "assignment": {
                        "unit": {"kind": "tool_call" if tool else "user_segment"},
                        "topic": topic,
                        "intents": list(nodes),
                        "edges": edges,
                    },
                    "compressions": [],
                },
            )
        )
    return Page(
        directory=f"synthetic-{count}",
        merged="synthetic.jsonl",
        backend="codex",
        model="demo",
        systems={ask: f"合成测试任务 {ask}" for ask in _ASKS},
        schemas=dict.fromkeys(_ASKS),
        rules={ask: ASK_RULES[ask] for ask in _ASKS},
        window=window_rules(2),
        window_rounds=2,
        calls=[],
        jobs=jobs,
        log=[],
        timeline=timeline,
        empty_relays={},
        standing=GraphView(nodes={}, edges=[]),
        graphs=changes,
        finished=True,
        next_part=None,
        topics=topics,
        files={"L1": "digests.jsonl", "SEG": "segments.jsonl", "LOOP": "assignments.jsonl"},
        attempts={"L1": 3, "SEG": 4, "LOOP": 3, "topic": 2, "expand": 3},
    )


def _attempt(
    index: int,
    job: Job,
    ask: str,
    question: int,
    header: str = "",
    size: int | None = None,
    *,
    retry: bool = False,
    rejected: bool = False,
    review: int | None = None,
) -> Attempt:
    started = _START + timedelta(seconds=index)
    prompt = job.text
    span = None
    if header:
        start = len(prompt) + len("\n\n<header>\n")
        prompt += "\n\n" + header
        span = start, len(prompt) - len("\n</header>")
    expansion = ask == "expand_C"
    if expansion:
        prompt += "\n\n这是第 1 轮。上一轮展开的编号：无。"
    feedback = "\n\n请重新回答，上一条回答不是合法 JSON。" if retry else ""
    prompt += feedback
    if rejected:
        reply = "invalid"
    elif review:
        reply = '{"problems":[],"answer":null}'
    elif expansion:
        reply = '{"need":[]}'
    elif ask == "topic":
        reply = json.dumps({"topic": job.record["assignment"]["topic"]})
    elif ask == "segment":
        reply = json.dumps({"segment_end": job.text, "intents": []}, ensure_ascii=False)
    else:
        reply = '{"edges":[]}' if ask == "relation" else '{"targets":"tests"}'
    tokens = TokenUse(prompt=len(prompt) // 3, thinking=100 + index % 1000, answer=len(reply))
    return Attempt(
        stage=job.stage,
        ask=ask,
        subject=job.id,
        committed_before=0 if job.stage == "L1" else job.item,
        aggregate=None,
        question=question,
        review_round=review,
        problems=[],
        problem_count=0,
        attempt=2 if retry else 1,
        verdict="rejected" if rejected else "confirmed" if review else "accepted",
        reason="回答不是合法 JSON" if rejected else "",
        started=started,
        ended=started + timedelta(seconds=1),
        transcript=f"synthetic/{index}.jsonl",
        request={"model": "demo"},
        prompt=prompt,
        header_range=span,
        feedback_length=len(feedback),
        window_seen=None,
        window_limit=0,
        reply=reply,
        reasoning=None,
        usage=tokens.model_dump(),
        finish="stop",
        origin=None,
        tokens=tokens,
        thinking_budget=4096,
        thinking_capped=False,
        answer_conforms=not rejected,
        superseded=rejected,
        graph_size=size,
        expansion_round=1 if expansion else None,
    )


def _calls(page: Page) -> Iterator[Attempt]:
    index = 0
    for job in page.jobs:
        if job.stage == "L1":
            yield _attempt(index, job, "call", index + 1)
            index += 1
    graphs: dict[str, GraphView] = {}
    members: dict[str, str] = {}
    size = 0
    header = header_block({"graphs": {}})
    for i, change in enumerate(page.graphs):
        source, unit = page.jobs[2 * i : 2 * i + 2]
        if source.stage == "SEG":
            yield _attempt(index, source, "segment", index + 1, header, size)
            index += 1
        retry = i % 13 == 0
        expand = i % 5 == 0 and size > 0
        yield _attempt(index, unit, "topic", index + 1, header, size, rejected=retry)
        if retry:
            yield _attempt(index + 1, unit, "topic", index + 1, header, size, retry=True)
        else:
            yield _attempt(index + 1, unit, "review_topic", index + 1, header, size, review=1)
        index += 2
        if expand:
            yield _attempt(index, unit, "expand_C", index + 1, header, size)
            index += 1
        yield _attempt(index, unit, "relation", index + 1, header, size)
        for r in range(1, 3 - int(expand)):
            yield _attempt(index + r, unit, "review_relation", index + 1, header, size, review=r)
        index += 3 - int(expand)
        if change.nodes:
            assert change.topic is not None
            graph = graphs.get(change.topic, GraphView(nodes={}, edges=[]))
            graphs[change.topic] = GraphView(
                nodes=graph.nodes | change.nodes, edges=graph.edges + change.edges
            )
            size += len(change.nodes) + len(change.edges)
            # Only one of the 24 topic graphs changes at a time.
            value = _spread(graphs[change.topic].model_dump(), "graph")
            members[change.topic] = f'"{change.topic}":{value}'
            header = (
                '<header>\n{\n"graphs":{\n' + ",\n".join(members.values()) + "\n}\n}\n</header>"
            )


def main() -> None:
    """Keep the scale run on the production packing and publication path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("calls", type=int, metavar="CALLS")
    parser.add_argument("out", type=Path, metavar="OUT")
    args = parser.parse_args()
    if args.calls < 0:
        parser.error("CALLS must be nonnegative")
    page = _page(args.calls)
    chunks = pack(page, calls=islice(_calls(page), args.calls))
    write_atomic(args.out, render(chunks, None))
    print(f"{args.calls} calls, {len(chunks)} chunks, {args.out.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
