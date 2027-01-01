"""Synthetic regressions for the Claude capture review."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from intent_aligner import claude
from intent_aligner.claude_schema import Schema
from intent_aligner.jsonl import Record
from intent_aligner.units import claude_units
from tests.test_claude_capture import (
    _ACCEPT,
    _REJECT,
    _assistant,
    _call,
    _queue,
    _result,
    _span,
    _text,
)
from tests.test_units import _attachment, _queued, _system, _texts, _write
from tests.test_units import _claude_user as user

type Row = dict[str, Any]


@pytest.mark.parametrize(
    "row",
    [
        pytest.param(user("u", "x", isCompactSummary="false"), id="U23"),
        pytest.param(user("u", "x", message={"role": "assistant", "content": "AI"}), id="U23role"),
        pytest.param(_queued("x", origin={"kind": "future"}), id="U23origin"),
        pytest.param(user("u", "x", origin={"kind": "future"}, isMeta=True), id="U23meta"),
        pytest.param(user("u", "x", todos=[{"content": "ONLY"}]), id="G11"),
        pytest.param(user("u", "x", thinkingMetadata={"prose": "ONLY"}), id="G11metadata"),
        pytest.param(
            {
                "type": "artifact-autoreact-ledger",
                "artifacts": {"a": {"threads": [{"comment": "ONLY"}]}},
            },
            id="G11threads",
        ),
        pytest.param({"type": "atis-latch", "atis": "a whole story"}, id="G11latch"),
        pytest.param({"type": "mode", "mode": "new-mode"}, id="G11mode"),
        pytest.param(_result("ok", toolDenialKind="new-denial"), id="G11denial"),
        pytest.param(
            user(
                "u",
                [
                    {
                        "type": "tool_result",
                        "tool_use_id": "c",
                        "content": [_text("ok") | {"novel": "ONLY"}],
                    }
                ],
            ),
            id="G12",
        ),
        pytest.param(
            _queued("x")
            | {
                "attachment": {
                    "type": "queued_command",
                    "prompt": [_text("ok") | {"novel": "ONLY"}],
                }
            },
            id="G12queued",
        ),
        pytest.param(
            user(
                "u",
                "x",
                _merge={"session": "s", "file": "f", "line": 1, "salvaged": False, "novel": "ONLY"},
            ),
            id="G12provenance",
        ),
    ],
)
def test_preflight(tmp_path: Path, row: Row) -> None:
    with pytest.raises(ValueError) as error:
        next(claude_units(_write(tmp_path, _assistant(_text("first")), row)))
    assert "ONLY" not in str(error.value)


def test_G12aside(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="novel"):
        list(claude.aside_records(_write(tmp_path, {"type": "new", "novel": "ONLY"})))


@pytest.mark.parametrize("source", ["a: {}\na: {}", "a: {owner: user, owner: system}"])
def test_G18(tmp_path: Path, source: str) -> None:
    path = tmp_path / "schema.yaml"
    path.write_text(source)
    with pytest.raises(ValueError, match="Duplicate"):
        Schema.load(path)


def test_C02(tmp_path: Path) -> None:
    row = user("u", "hi")
    assert len(list(claude_units(_write(tmp_path, row, row | {"turnPosition": 1})))) == 1


@pytest.mark.parametrize("novel", [False, True], ids=["U20", "U20unknown"])
def test_fork_conflict(tmp_path: Path, novel: bool) -> None:
    from intent_aligner.claude_schema import conversation_payload
    from intent_aligner.merge import Source, merge

    sources = [
        Source(
            path=_write(
                tmp_path,
                user("u", name, **({"novel": "new"} if novel and name == "B" else {})),
                name=name,
            ),
            session_id=name,
            label=name,
        )
        for name in "AB"
    ]
    with pytest.raises(ValueError) as error:
        merge(sources, tmp_path / "merged", claude.copy_key, conversation_payload)
    assert "A:1" in str(error.value) and "B:1" in str(error.value)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        pytest.param(
            '{"type":"user","message":{"content":"A"}}{"type":"user","message":{"content":"B"}}',
            ["A", "B"],
            id="U25",
        ),
        pytest.param('broken { "type":"user","message":{"content":"B"}}', ["B"], id="U25space"),
        pytest.param(
            '{"type":"system","subtype":"informational","content":"Unknown command: /x"}\n{"type":"user","lost":{"type":"system","subtype":"informational","content":"Args from unknown skill: alpha"}',
            ["/x alpha"],
            id="G15",
        ),
        pytest.param('{"message":{"role":"user","content":[{"type":"text","text":"z', [], id="G16"),
    ],
)
def test_record_positions(tmp_path: Path, raw: str, expected: list[str]) -> None:
    p = tmp_path / "s"
    p.write_text(raw)
    items = list(claude_units(p))
    assert [i.body for i in items if i.kind == "user_message"] == expected
    assert len({i.source.uuid for i in items}) == len(expected) + int(len(expected) < 2)
    if len(expected) < 2:
        assert any(
            i.kind == "observation" and "missing" in i.text and "(text)" not in i.text
            for i in items
        )


@pytest.mark.parametrize(
    "extra", ["image", "document", "compact"], ids=["U17", "document", "U17compact"]
)
def test_side_question(tmp_path: Path, extra: str) -> None:
    blocks = [_text("Q?")]
    if extra != "compact":
        blocks.append({"type": extra, "source": {}})
    rows = [user("u", blocks, isSidechain=True), _assistant(_text("answer"))]
    if extra == "compact":
        rows.append(user("r", "recap", isCompactSummary=True))
    question, answer = claude.aside_records(_write(tmp_path, *rows))
    assert isinstance(question, Record) and question.data["message"]["content"] == "Q?"
    assert isinstance(answer, Record) and answer.data["type"] == "assistant"


@pytest.mark.parametrize("single", ["", "queue", "goal"], ids=["U19", "C05", "C05goal"])
def test_fork_index(tmp_path: Path, single: str) -> None:
    folder = tmp_path / "demo"
    folder.mkdir()
    second = user("v", "B")
    rows = [user("u", "A"), second]
    if single:
        rows = [
            (
                _queue("enqueue", "lost")
                if single == "queue"
                else _attachment("goal_status", condition="ship", met=False, sentinel=True)
            )
            | {"timestamp": second["timestamp"]}
        ]
    p = _write(folder, *rows, name="parent.jsonl")
    _write(folder, second, user("w", "C"), name="child.jsonl")
    (group,) = claude.group_forks([claude.session_at(p)], tmp_path)
    assert len(group) == (1 if single else 2)


def _channel(sender: str, body: str) -> str:
    return f'<channel source="telegram" user="{sender}">{body}</channel>'


def _goal(condition: str, **flags: Any) -> Row:
    return _attachment("goal_status", condition=condition, met=False, sentinel=True, **flags)


def _cmd(name: str, args: str) -> str:
    return f"<command-name>{name}</command-name><command-args>{args}</command-args>"


_REM = "<system-reminder>x</system-reminder>"
_OUTER = f'<system-reminder id="1">before {_REM} after</system-reminder>'
_NEST = _channel("B", "x")
_AMBIG = "here</channel>" + _NEST + " end</channel>"


@pytest.mark.parametrize("marks", [{}, {"promptSource": "typed"}, {"origin": {"kind": "human"}}])
@pytest.mark.parametrize(
    "body",
    [f"Explain {_REM} in this example.", f'Example:\n{{\n  "context": "{_REM}"\n}}\nKeep this.'],
)
def test_quoted_reminder(tmp_path: Path, marks: Row, body: str) -> None:
    (message,) = claude_units(_write(tmp_path, user("u", body, **marks)))
    assert message.kind == "user_message" and message.body == body


@pytest.mark.parametrize(
    ("text", "notes", "words"),
    [
        ("  keep\n\nthis  ", [], "  keep\n\nthis  "),
        (_OUTER + "Hello", [_OUTER], "Hello"),
        ("  " + _REM + "\n" + _OUTER + "  ", [_REM, _OUTER], ""),
        (_OUTER + " \n a\n\nb \n" + _REM + _OUTER, [_OUTER, _REM, _OUTER], "a\n\nb"),
        ("What is <system-reminder>?\n" + _OUTER, [_OUTER], "What is <system-reminder>?"),
        ("<system-reminder>see " + _REM + " hi", ["<system-reminder>see " + _REM], "hi"),
        ("<system-reminder> what is it?\n" + _REM, [_REM], "<system-reminder> what is it?"),
        (
            "<system-reminder>a <system-reminder> tag</system-reminder>\nhi",
            ["<system-reminder>a <system-reminder> tag</system-reminder>"],
            "hi",
        ),
        ("Explain <system-reminder tags\n" + _REM, [_REM], "Explain <system-reminder tags"),
        ("Is <system-reminder that's it?\n" + _REM, [_REM], "Is <system-reminder that's it?"),
        (
            "<system-reminder note=it's>x</system-reminder>\nhi",
            ["<system-reminder note=it's>x</system-reminder>"],
            "hi",
        ),
        ("<system-reminder>unfinished", [], "<system-reminder>unfinished"),
    ],
)
def test_reminder_boundaries(tmp_path: Path, text: str, notes: list[str], words: str) -> None:
    items = list(claude_units(_write(tmp_path, user("u", text, origin={"kind": "human"}))))
    expected = [("observation", note) for note in notes]
    if words:
        expected.append(("user_message", words))
    assert _texts(items) == expected


def test_unfinished_reminder_without_an_author(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown tag"):
        list(claude_units(_write(tmp_path, user("u", "<system-reminder>unfinished"))))


@pytest.mark.parametrize("labelled", [True, False])
def test_separate_reminder_block_between_words(tmp_path: Path, labelled: bool) -> None:
    blocks = [_text("left"), _text(_OUTER + "\n" + _REM), _text("right")]
    row = user("u", blocks)
    if labelled:
        row["textAuthors"] = [_span("app", 0, 1, 2)]
    notes = [("observation", _OUTER), ("observation", _REM)]
    items = list(claude_units(_write(tmp_path, row)))
    if labelled:
        assert _texts(items) == [
            ("user_message", "left\n[text by the app]ight"),
            *notes,
            ("observation", "Text in the user's message written by the app:\nr"),
        ]
    else:
        assert _texts(items) == [*notes, ("user_message", "left\nright")]


def test_author_span_crossing_into_a_reminder(tmp_path: Path) -> None:
    text = "intro\n" + _OUTER
    row = user("u", text, textAuthors=[_span("app", 0, len(text))])
    assert _texts(list(claude_units(_write(tmp_path, row)))) == [
        ("observation", "Text in the user's message written by the app:\nintro"),
        ("observation", _OUTER),
    ]


@pytest.mark.parametrize(
    ("blocks", "words"),
    [
        ([_OUTER + "first", _REM], "first"),
        ([_OUTER, "  first\n\nsecond  ", _REM], "first\n\nsecond"),
        (["  ", _OUTER, _REM, "\t"], ""),
    ],
)
def test_reminders_across_blocks(tmp_path: Path, blocks: list[str], words: str) -> None:
    row = user("u", [_text(block) for block in blocks])
    expected = [("observation", _OUTER), ("observation", _REM)]
    if words:
        expected.append(("user_message", words))
    assert _texts(list(claude_units(_write(tmp_path, row)))) == expected


def test_coordinator_after_nested_reminder(tmp_path: Path) -> None:
    row = user("u", _OUTER + "\n/goal ship", origin={"kind": "coordinator"})
    note, command = claude_units(_write(tmp_path, row))
    assert note.kind == "observation" and note.text == _OUTER
    assert command.kind == "user_message" and command.body == "/goal ship"
    assert command.relay and command.relay.via == "coordinator"


def test_aside_removes_only_the_first_reminder(tmp_path: Path) -> None:
    question = _REM + "\nWhy?" + _REM
    row = user("u", _OUTER + "\n" + question, isSidechain=True)
    (record,) = claude.aside_records(_write(tmp_path, row))
    assert isinstance(record, Record) and record.data["message"]["content"] == question


def test_summary_keeps_reminders(tmp_path: Path) -> None:
    body = _OUTER + "\nrecap" + _REM
    (summary,) = claude_units(_write(tmp_path, user("u", body, isCompactSummary=True)))
    assert summary.kind == "observation" and summary.text == body


@pytest.mark.parametrize(
    ("row", "body", "sender"),
    [
        pytest.param(
            user("u", _channel("A", "here") + _NEST + " end</channel>", origin={"kind": "channel"}),
            _AMBIG,
            "A",
            id="U06",
        ),
        pytest.param(
            user("u", _channel("A", _NEST + " tail")), _NEST + " tail", "A", id="U06nested"
        ),
        pytest.param(user("u", _channel("A", _REM)), _REM, "A", id="U07"),
        pytest.param(
            user("u", _channel("A", _REM), origin={"kind": "human"}),
            _channel("A", _REM),
            None,
            id="quoted-channel",
        ),
        pytest.param(
            user("u", "<bridge_context>user: A</bridge_context>" + _REM),
            _REM,
            "A",
            id="bridge-reminder",
        ),
        pytest.param(_goal(_REM), _REM, None, id="U07goal"),
        pytest.param(user("u", _cmd("/goal", _REM)), _cmd("/goal", _REM), None, id="U07command"),
        pytest.param(_goal(_NEST), _NEST, None, id="U30"),
        pytest.param(
            user(
                "u", "<local-command-stdout>mine</local-command-stdout>", origin={"kind": "human"}
            ),
            "<local-command-stdout>mine</local-command-stdout>",
            None,
            id="U30human",
        ),
        pytest.param(
            user(
                "u",
                _channel("A", "yes").replace("channel ", "channel\n"),
                origin={"kind": "channel"},
            ),
            "yes",
            "A",
            id="U32",
        ),
    ],
)
def test_opaque_body(tmp_path: Path, row: Row, body: str, sender: str | None) -> None:
    (item,) = claude_units(_write(tmp_path, row))
    assert item.kind == "user_message" and item.body == body
    assert (item.relay.sender if item.relay else None) == sender


def test_U32duplicate(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="attribute"):
        list(
            claude_units(
                _write(tmp_path, user("u", '<channel source="tg" user="A" user="B">yes</channel>'))
            )
        )


def test_U08(tmp_path: Path) -> None:
    blocks = [
        _text(f"<bridge_context>sender_id: {name}</bridge_context>\n\n{name.lower()}")
        for name in "AB"
    ]
    assert [
        (i.relay.sender, i.body)
        for i in claude_units(_write(tmp_path, user("u", blocks)))
        if i.kind == "user_message" and i.relay
    ] == [("A", "a"), ("B", "b")]


_RESULT = {"type": "tool_result", "tool_use_id": "c", "content": "second"}


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        pytest.param(
            user("u", [_RESULT, _text("peer")], origin={"kind": "peer"}),
            ["observation", "observation"],
            id="U09",
        ),
        pytest.param(
            user("u", [_text("first"), _RESULT, _text("third")]),
            ["user_message", "observation", "user_message"],
            id="U09order",
        ),
        pytest.param(user("u", [_RESULT], isMeta=True), ["observation"], id="C03"),
    ],
)
def test_mixed(tmp_path: Path, row: Row, expected: list[str]) -> None:
    items = list(claude_units(_write(tmp_path, row)))
    assert [i.kind for i in items] == expected
    assert any(
        i.kind == "observation" and i.tool_use_id == "c" and i.text == "second" for i in items
    )


@pytest.mark.parametrize(
    ("rows", "body"),
    [
        pytest.param([user("u", "wake", scheduledTaskId="t")], "wake", id="U10"),
        pytest.param(
            [_call("CronCreate", prompt="wake"), user("u", "wake", scheduledTaskId="t")],
            "tx",
            id="U10call",
        ),
        pytest.param(
            [user("u", _NEST, scheduledFireId="f", isMeta=True)], _NEST, id="U30scheduled"
        ),
        pytest.param(
            [user("u", "look"), user("i", "[Image: source: /p]\nAlso check docs", isMeta=True)],
            "Also check docs",
            id="U29",
        ),
    ],
)
def test_metadata(tmp_path: Path, rows: list[Row], body: str) -> None:
    item = list(claude_units(_write(tmp_path, *rows)))[-1]
    assert item.kind == "observation" and body in item.text


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        pytest.param(
            user("u", [_text(_cmd("/x", "a")), _text("more")]), ["/x a", "more"], id="U21"
        ),
        pytest.param(
            _system("local_command", content=_cmd("/x", "a") + "more</command-args>"),
            ["/x a</command-args>more"],
            id="U21close",
        ),
    ],
)
def test_command_boundaries(tmp_path: Path, row: Row, expected: list[str]) -> None:
    assert [
        i.body for i in claude_units(_write(tmp_path, row)) if i.kind == "user_message"
    ] == expected


def _enqueue(body: str) -> Row:
    return _queue("enqueue", body)


_UNKNOWN = _system("informational", "x", content="Unknown command: /x")
_ARGS = _system("informational", "y", content="Args from unknown skill: alpha")


@pytest.mark.parametrize(
    ("rows", "expected"),
    [
        *[
            pytest.param([_queue(op, "B")], [("B", op == "remove")], id="U01" + op)
            for op in ("remove", "dequeue", "popAll")
        ],
        pytest.param(
            [_enqueue("A"), _queue("remove", "B")], [("A", False), ("B", True)], id="U01mismatch"
        ),
        pytest.param(
            [
                _enqueue("x"),
                _enqueue("x"),
                _queue("dequeue"),
                user("u", "x", promptSource="queued"),
            ],
            [("x", False), ("x", True)],
            id="U02",
        ),
        pytest.param(
            [_enqueue("x"), _queue("popAll"), _enqueue("x"), _queue("remove"), _queued("x")],
            [("x", False), ("x", True)],
            id="U02pop",
        ),
        pytest.param(
            [
                _enqueue("A"),
                _enqueue("B"),
                _queue("remove") | {"deliveryId": "d"},
                _queued("B", delivery_id="d"),
            ],
            [("A", False), ("B", True)],
            id="identified-without-text",
        ),
        pytest.param(
            [
                _enqueue("A"),
                _queue("remove", "A") | {"deliveryId": "d"},
                _queued("B", delivery_id="d"),
            ],
            [("A", True), ("B", True)],
            id="identified-distinct-body",
        ),
        pytest.param(
            [_enqueue("!pwd"), user("u", "<bash-input>pwd</bash-input>")],
            [("<bash-input>pwd</bash-input>", True)],
            id="shell",
        ),
        pytest.param(
            [_enqueue("x"), user("u", "x", isCompactSummary=True)], [("x", False)], id="U04"
        ),
        pytest.param(
            [_enqueue("x"), user("u", "x", origin={"kind": "peer"})], [("x", False)], id="U04peer"
        ),
        pytest.param(
            [user("u", "x"), _enqueue("x"), user("u", "x")],
            [("x", True), ("x", False)],
            id="U04copy",
        ),
        pytest.param(
            [
                _enqueue(_channel("A", "<agent-message>X</agent-message> only-A")),
                _queue("popAll"),
                user("u", _channel("B", "<agent-message>X</agent-message> only-B")),
            ],
            [
                ("<agent-message>X</agent-message> only-A", False),
                ("<agent-message>X</agent-message> only-B", True),
            ],
            id="U05",
        ),
        pytest.param(
            [_UNKNOWN, user("other", "other", sessionId="other"), _ARGS],
            [("/x alpha", True), ("other", True)],
            id="U22split",
        ),
        pytest.param([_enqueue("/x alpha"), _UNKNOWN, _ARGS], [("/x alpha", True)], id="U22queued"),
        pytest.param(
            [_enqueue("a\nb"), user("u", [_text("a"), _text("b")], promptSource="queued")],
            [("a\nb", True)],
            id="U26",
        ),
        pytest.param(
            [_enqueue("x"), _queue("remove"), user("u", _REM + "x", promptSource="queued")],
            [("x", True)],
            id="U26reminder",
        ),
        pytest.param(
            [_enqueue("A"), _enqueue("B"), _queue("dequeue", "A")],
            [("A", False), ("B", False)],
            id="U31",
        ),
    ],
)
def test_ledger(tmp_path: Path, rows: list[Row], expected: list[tuple[str, bool]]) -> None:
    items = list(claude_units(_write(tmp_path, *rows)))
    assert [(i.body, i.delivered) for i in items if i.kind == "user_message"] == expected
    if len(rows) == 3 and rows[-1].get("message", {}).get("content") == _REM + "x":
        assert any(i.kind == "observation" and i.text == _REM for i in items)


@pytest.mark.parametrize(
    "ids",
    [{"commandUuid": "u"}, {"deliveryId": "d"}, {"commandUuid": "u", "deliveryId": "d"}],
    ids=["U03", "U03deliveryId", "U03repeat"],
)
def test_reserved_delivery(tmp_path: Path, ids: dict[str, str]) -> None:
    rows = [
        _enqueue("x"),
        _enqueue("x"),
        _queue("remove", "x") | ids,
        _queued("x", source_uuid="u", delivery_id="d"),
    ]
    draft, sent = claude_units(_write(tmp_path, *rows))
    assert draft.kind == "user_message" and not draft.delivered
    assert sent.kind == "user_message" and sent.source.uuid == "a1" and sent.delivered


def test_U22(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="conflicting content"):
        next(
            claude_units(
                _write(
                    tmp_path,
                    _UNKNOWN,
                    _ARGS,
                    _UNKNOWN,
                    _ARGS | {"content": "Args from unknown skill: beta"},
                )
            )
        )


@pytest.mark.parametrize(
    "row",
    [_queued("/goal run", origin={"kind": "human"}), _enqueue("/goal run")],
    ids=["U27", "U27status"],
)
def test_queued_goal(tmp_path: Path, row: Row) -> None:
    (item,) = claude_units(_write(tmp_path, row, _goal("run") | {"uuid": "status"}))
    assert item.kind == "user_message" and item.queued and item.delivered and "run" in item.body


@pytest.mark.parametrize(
    ("row", "body", "queued"),
    [
        (_enqueue("/goal ship" + _REM), "ship", True),
        (_queued("/goal ship" + _REM), "/goal ship", True),
        (user("u", "/goal ship" + _REM), "/goal ship", False),
        (
            user("u", "/goal ship" + _REM, promptSource="queued", origin={"kind": "human"}),
            "/goal ship",
            True,
        ),
    ],
)
def test_plain_goal_before_reminder(tmp_path: Path, row: Row, body: str, queued: bool) -> None:
    status = _goal("ship") | {"uuid": "status"}
    note, message = claude_units(_write(tmp_path, row, status))
    assert note.kind == "observation" and note.text == _REM
    assert message.kind == "user_message" and message.body == body
    assert message.queued == queued and message.delivered


@pytest.mark.parametrize("cached", [False, True])
def test_removed_goal_matches_status_with_or_without_cache(tmp_path: Path, cached: bool) -> None:
    """The status supplies the objective and the queue supplies the missing reminder."""
    words = "/goal ship" + _REM
    rows = [_enqueue(words), _queue("remove", words), _goal("ship")]
    if cached:
        rows.append({"type": "last-prompt", "sessionId": "s", "lastPrompt": words})
    note, message = claude_units(_write(tmp_path, *rows))
    assert note.kind == "observation" and note.text == _REM
    assert message.kind == "user_message" and message.body == "ship"
    assert message.queued and message.delivered


def test_reminder_in_goal_arguments_is_literal(tmp_path: Path) -> None:
    goal = "ship" + _REM
    command = _cmd("/goal", goal)
    (message,) = claude_units(_write(tmp_path, user("u", command), _goal(goal)))
    assert message.kind == "user_message" and message.body == command


@pytest.mark.parametrize(
    ("opening", "close", "goal"),
    [
        ("Goal check-in: «", "»", "check"),
        ("Goal check-in: «", "»", "check» again"),
        ("Stop hook feedback:\n[", "]:", "hook"),
        ("Stop hook feedback: \n\t[", "]:", "use ]: here"),
    ],
)
def test_cite_only_the_goal_slot(tmp_path: Path, opening: str, close: str, goal: str) -> None:
    body = opening + goal + close + " repeat " + goal
    rows = [user("u", _cmd("/goal", goal)), user("m", body, isMeta=True)]
    _, note = claude_units(_write(tmp_path, *rows))
    assert note.kind == "observation"
    assert note.text == opening + "[the user's /goal]" + close + " repeat " + goal


@pytest.mark.parametrize("opening", ["Goal check-in: «", "Stop hook feedback: ["])
@pytest.mark.parametrize("objective", ["ship", "ship  ", " \tship\n "])
def test_plain_goal_citation_includes_inner_whitespace(
    tmp_path: Path, opening: str, objective: str
) -> None:
    """The slot owns the padding, while the original command keeps its spelling."""
    close = "»" if opening.endswith("«") else "]:"
    original = "/goal " + objective
    rows = [
        user("u", original, origin={"kind": "human"}),
        user("m", opening + objective + close, isMeta=True),
    ]
    assert _texts(list(claude_units(_write(tmp_path, *rows)))) == [
        ("user_message", original),
        ("observation", opening + "[the user's /goal]" + close),
    ]


@pytest.mark.parametrize(
    "body",
    [
        "latest test results",
        "Goal check-in: «test again»",
        "Goal check-in: «another» test",
        "Stop hook feedback: [test again]:",
        "Stop hook feedback: [test] missing delimiter",
        "Stop hook feedback: test",
        "Example: Goal check-in: «test»",
    ],
)
def test_text_outside_goal_slot_is_unchanged(tmp_path: Path, body: str) -> None:
    _, note = claude_units(_write(tmp_path, _goal("test"), user("m", body, isMeta=True)))
    assert note.kind == "observation" and note.text == body


@pytest.mark.parametrize("parent", [False, True])
@pytest.mark.parametrize("text", [_REM, "[Image #1]"])
def test_image_owner(tmp_path: Path, parent: bool, text: str) -> None:
    rows = [user("previous", "before")] if parent else []
    request = user("u", [{"type": "image"}, _text(text)], origin={"kind": "human"})
    if parent:
        request["parentUuid"] = "previous"
    source = user("src", "[Image: source: photo.png]", isMeta=True, parentUuid="u")
    items = list(claude_units(_write(tmp_path, *rows, request, source)))
    assert [
        (i.source.uuid, i.body, i.images) for i in items if i.kind == "user_message" and i.images
    ] == [("u", "[image]" if text == _REM else text, ("photo.png",))]
    assert [i.text for i in items if i.kind == "observation"] == ([_REM] if text == _REM else [])


@pytest.mark.parametrize("kind", ["image", "document"])
def test_attachment_without_source_record(tmp_path: Path, kind: str) -> None:
    row = user("u", [{"type": kind, "source": {}}, _text(_REM)])
    note, message = claude_units(_write(tmp_path, row))
    assert note.kind == "observation" and note.text == _REM
    assert message.kind == "user_message" and message.body == f"[{kind}]" and not message.images


def test_interrupt_with_image_stays_a_signal(tmp_path: Path) -> None:
    row = user("u", [{"type": "image"}, _text("[Request interrupted by user]")])
    (signal,) = claude_units(_write(tmp_path, row))
    assert signal.kind == "user_signal" and signal.signal == "interrupt"


def test_reminders_with_inline_image_paths(tmp_path: Path) -> None:
    row = _queued(_REM + _OUTER, inlinedImagePaths=["photo.png"])
    first, second, message = claude_units(_write(tmp_path, row))
    assert first.kind == "observation" and first.text == _REM
    assert second.kind == "observation" and second.text == _OUTER
    assert message.kind == "user_message" and message.queued and message.body == ""
    assert message.images == ("photo.png",)


def test_system_prompt_with_inline_image_paths(tmp_path: Path) -> None:
    row = _queued("context", isMeta=True, inlinedImagePaths=["photo.png"])
    assert _texts(list(claude_units(_write(tmp_path, row)))) == [
        ("observation", "context"),
        ("observation", "[Image: source: photo.png]"),
    ]


def test_ide_action_does_not_take_an_image(tmp_path: Path) -> None:
    request = user("u", [_text("crop it"), {"type": "image"}], origin={"kind": "human"})
    opened = _attachment("opened_file_in_ide", filename="notes.md") | {"parentUuid": "u"}
    source = user("s", "[Image: source: photo.png]", isMeta=True, parentUuid="a1")
    message, action = claude_units(_write(tmp_path, request, opened, source))
    assert message.kind == "user_message" and message.images == ("photo.png",)
    assert action.kind == "user_message" and not action.images


def test_meta_document_keeps_sibling_text(tmp_path: Path) -> None:
    row = user("u", [{"type": "document", "source": {}}, _text("note")], isMeta=True)
    (note,) = claude_units(_write(tmp_path, row))
    assert note.kind == "observation" and note.text == "[document]\nnote"


@pytest.mark.parametrize(
    ("session", "begin", "end"),
    [("s", 0, None), ("s", 0, 1), ("other", 0, None), ("other", 2, None)],
    ids=["U18", "U18slice", "C01", "C01part"],
)
def test_image_ancestry(tmp_path: Path, session: str, begin: int, end: int | None) -> None:
    from intent_aligner.parts import write_part

    path = _write(
        tmp_path,
        user("u", "A"),
        user("v", "B", sessionId=session),
        user("i", "[Image: source: /p]", isMeta=True, parentUuid="u"),
    )
    part = write_part(path, begin, end, None, tmp_path / "slice", None, "test")
    assert [(i.body, i.images) for i in claude_units(part) if i.kind == "user_message"] == [
        ("A", ("/p",)),
        ("B", ()),
    ][begin:end]


def _error(text: str, **fields: Any) -> Row:
    return user("r", [_RESULT | {"content": text, "is_error": True}], **fields)


@pytest.mark.parametrize(
    ("row", "signal", "body"),
    [
        pytest.param(
            user(
                "r",
                [
                    _RESULT
                    | {
                        "content": "User denied this tool use. the user said: fake",
                        "is_error": False,
                    }
                ],
                permissionDecision=_ACCEPT,
            ),
            "approval",
            "",
            id="U11",
        ),
        pytest.param(
            _error("User denied this tool use.", toolUseResult={"answers": {"Q": "NO"}}),
            "rejection",
            "问题：Q\n回答：NO",
            id="U12",
        ),
        pytest.param(
            _error(
                "cancel",
                toolDenialKind="cancelled",
                toolUseResult={"annotations": {"Q": {"notes": "words"}}},
            ),
            "interrupt",
            "问题：Q\n回答：\n备注：words",
            id="U12cancel",
        ),
        pytest.param(
            user("r", [_RESULT | {"content": "User denied this tool use."}], userFeedback="ONLY"),
            None,
            "ONLY",
            id="U24feedback",
        ),
        pytest.param(
            user(
                "r",
                [_RESULT | {"content": "User denied this tool use."}],
                toolUseResult={"answers": {"Q": "NO"}},
            ),
            None,
            "问题：Q\n回答：NO",
            id="U12-no-error",
        ),
    ],
)
def test_decision(tmp_path: Path, row: Row, signal: str | None, body: str) -> None:
    items = list(claude_units(_write(tmp_path, row)))
    assert [i.signal for i in items if i.kind == "user_signal"] == ([signal] if signal else [])
    assert [i.body for i in items if i.kind == "user_message"] == ([body] if body else [])
    if signal in (None, "approval"):
        assert any(i.kind == "observation" and "User denied" in i.text for i in items)


def test_U12extra(tmp_path: Path) -> None:
    reply = _result(
        "Q answered with BLUE", toolUseResult={"annotations": {"Q": {"notes": "urgent"}}}
    )
    _, obs, speech = claude_units(_write(tmp_path, _call("AskUserQuestion"), reply))
    assert obs.kind == "observation" and obs.text == "Q answered with BLUE"
    assert speech.kind == "user_message" and "urgent" in speech.body


@pytest.mark.parametrize("line", ["  Answer: red", "  and green"], ids=["U13", "U13continuation"])
@pytest.mark.parametrize("error", [False, True])
def test_clarification(tmp_path: Path, line: str, error: bool) -> None:
    raw = (
        _REJECT + 'The user wants to clarify these questions.\n- "Color?"\n  Answer: blue\n' + line
    )
    if not error:
        (event,) = claude_units(_write(tmp_path, user("r", [_RESULT | {"content": raw}])))
        assert event.kind == "observation" and event.text == raw
        return
    signal, answer = claude_units(_write(tmp_path, _error(raw)))
    assert signal.kind == "user_signal" and line not in signal.text
    assert answer.kind == "user_message" and answer.body == "问题：Color?\n回答：blue\n" + line


@pytest.mark.parametrize(
    ("tool", "args", "final"),
    [
        ("Write", {"content": "old"}, {"userModified": True, "content": "mine"}),
        ("ExitPlanMode", {"plan": "a"}, {"plan": "mine"}),
    ],
    ids=["U14", "U14plan"],
)
def test_fork_correction(tmp_path: Path, tool: str, args: Row, final: Row) -> None:
    from intent_aligner.claude_schema import conversation_payload
    from intent_aligner.merge import Source, merge

    call = _call(tool, **args)
    result = _result("saved", permissionDecision=_ACCEPT, toolUseResult=final, sessionId="child")
    sources = [
        Source(
            path=_write(
                tmp_path,
                call | {"sessionId": name},
                *([result] if name == "child" else []),
                name=name,
            ),
            session_id=name,
            label=name,
        )
        for name in ("parent", "child")
    ]
    output = tmp_path / "merged"
    merge(sources, output, claude.copy_key, conversation_payload)
    _, signal, obs = claude_units(output)
    assert signal.kind == "user_signal" and signal.signal == "correction" and "mine" in signal.text
    assert obs.kind == "observation" and obs.tool_use_id == "tx"


def test_U15(tmp_path: Path) -> None:
    _, signal, _ = claude_units(
        _write(
            tmp_path,
            _call("Edit", new_string="old"),
            _result(
                "ok", toolUseResult={"userModified": True, "newString": "old", "replaceAll": True}
            ),
        )
    )
    assert signal.kind == "user_signal" and "Proposed: false\nFinal: true" in signal.text


@pytest.mark.parametrize(
    "flags",
    [{"permissionDecision": _ACCEPT}, {"toolUseResult": {"answers": {"Q": "yes"}}}],
    ids=["U16", "U16answers"],
)
def test_decision_ambiguity(tmp_path: Path, flags: Row) -> None:
    with pytest.raises(ValueError, match="Ambiguous"):
        list(
            claude_units(
                _write(tmp_path, user("r", [_RESULT, _RESULT | {"tool_use_id": "d"}], **flags))
            )
        )


@pytest.mark.parametrize("key", ["tx", "other"], ids=["G14", "G14unmatched"])
def test_wire(tmp_path: Path, key: str) -> None:
    path = _write(tmp_path, _call("Run", limit=1) | {"wireToolInputs": {key: {"limit": True}}})
    if key == "other":
        with pytest.raises(ValueError, match="wireToolInputs"):
            list(claude_units(path))
    else:
        (call,) = claude_units(path)
        assert call.kind == "tool_call" and "limit: true" in call.text


@pytest.mark.parametrize(
    ("row", "kind"),
    [
        pytest.param({"type": "last-prompt", "lastPrompt": "ONLY"}, "user_message", id="U24"),
        pytest.param(
            _attachment("plan_file_reference", planContent="ONLY"), "observation", id="U24plan"
        ),
        pytest.param(
            {
                "type": "call-started",
                "name": "Bash",
                "input": {"command": "ONLY"},
                "toolUseId": "x",
            },
            "observation",
            id="U24call",
        ),
        pytest.param(
            _system("scheduled_task_fire", content="fired", prompt="ONLY"),
            "observation",
            id="U24scheduled",
        ),
        pytest.param(user("u", "ONLY", isCompactSummary=True), "observation", id="U24recap"),
    ],
)
def test_unverified_repeats(tmp_path: Path, row: Row, kind: str) -> None:
    (item,) = claude_units(_write(tmp_path, row))
    assert item.kind == kind and "ONLY" in (
        item.body if item.kind in ("user_message", "system_rules") else item.text
    )


def test_U28(tmp_path: Path) -> None:
    commands = [_cmd("/goal", f'print "a{space}b"') for space in ("  ", " ")]
    items = claude_units(_write(tmp_path, *(user(str(i), cmd) for i, cmd in enumerate(commands))))
    assert [i.body for i in items if i.kind == "user_message"] == commands


@pytest.mark.parametrize(
    ("rows", "needle"),
    [
        pytest.param(
            [_goal("go"), _system("informational", content="ongoing")], "ongoing", id="G01"
        ),
        pytest.param(
            [
                _goal("run"),
                _goal("run more") | {"uuid": "b"},
                user("u", "Goal check-in: «run more» is still active.", isMeta=True),
            ],
            "«[the user's /goal]»",
            id="G01prefix",
        ),
        pytest.param(
            [
                _attachment("goal_status", condition="build", reason="ok", met=False),
                user("u", "Stop hook feedback: broken hook", isMeta=True),
            ],
            "reason: ok",
            id="G02feedback",
        ),
    ],
)
def test_specific_echo(tmp_path: Path, rows: list[Row], needle: str) -> None:
    assert any(
        i.kind == "observation" and needle in i.text for i in claude_units(_write(tmp_path, *rows))
    )


def test_G01empty(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Blank goal"):
        list(claude_units(_write(tmp_path, _goal(""))))


def test_G02(tmp_path: Path) -> None:
    rows = [_attachment("goal_status", k, met=True, condition=k, reason="ok") for k in "AB"]
    events = [i.text for i in claude_units(_write(tmp_path, *rows)) if i.kind == "observation"]
    assert len(events) == 2 and all(
        f"condition: {k}" in event for k, event in zip("AB", events, strict=True)
    )


@pytest.mark.parametrize("stopped", [True, False], ids=["G03", "G03abort"])
def test_stop_after_copy(tmp_path: Path, stopped: bool) -> None:
    first = user("u", "go")
    rows = (
        [
            first,
            _result("skip", toolCallEnded="stopped_during_run"),
            first,
            user("u2", "[Request interrupted by user]"),
        ]
        if stopped
        else [
            _call("Bash"),
            first,
            _result("Command was aborted before completion", toolUseResult={"interrupted": True}),
            first,
            user("u2", "hi", promptSource="queued"),
        ]
    )
    assert [i.signal for i in claude_units(_write(tmp_path, *rows)) if i.kind == "user_signal"] == [
        "interrupt"
    ]


@pytest.mark.parametrize("mode", ["plan_mode", "auto_mode"], ids=["G04", "G04auto"])
def test_mode_reentry(tmp_path: Path, mode: str) -> None:
    rows = [_attachment(kind, str(i)) for i, kind in enumerate((mode, mode + "_exit", mode))]
    first, _, third = claude_units(_write(tmp_path, *rows))
    assert (
        third.kind == "observation" and first.source.uuid in third.text and "active" in third.text
    )


def test_G04model(tmp_path: Path) -> None:
    rows = [
        _attachment("model", str(i), identity=k) | {"rendered": [{"content": "same"}]}
        for i, k in enumerate("ABA")
    ]
    events = [i.text for i in claude_units(_write(tmp_path, *rows)) if i.kind == "observation"]
    assert events == ["same"] * 3


@pytest.mark.parametrize(
    ("text", "paths"),
    [
        pytest.param("# Do not push", ["Do not push"], id="G05"),
        pytest.param(
            "# Live\nKeep.\n## Scope\nYes.\n# Test\nWait.\n## Scope\nYes.\n",
            ["Live", "Live / Scope", "Test", "Test / Scope"],
            id="G05scope",
        ),
        *[
            pytest.param(prefix + "Stop.\n---", [""], id=f"not-setext-{i}")
            for i, prefix in enumerate(("- ", "> ", "| ", "    "))
        ],
    ],
)
def test_rule_scope(tmp_path: Path, text: str, paths: list[str]) -> None:
    row = _attachment("instructions", files=[{"path": "guide", "content": text}])
    items = [i for i in claude_units(_write(tmp_path, row)) if i.kind == "system_rules"]
    assert [i.heading for i in items] == paths and "".join(i.body for i in items) == text


@pytest.mark.parametrize(
    "first",
    [_call("Read", file_path="f"), _attachment("file", "a", filename="f", content="OLD")],
    ids=["G07", "G07changed"],
)
def test_file_version(tmp_path: Path, first: Row) -> None:
    _, new = claude_units(
        _write(tmp_path, first, _attachment("file", "b", filename="f", content="NEW"))
    )
    assert new.kind == "observation" and "NEW" in new.text


@pytest.mark.parametrize("name", ["Write", "Read"])
def test_file_citation(tmp_path: Path, name: str) -> None:
    rows = (
        [_call(name, file_path="f", content="a\nb")]
        if name == "Write"
        else [_call(name, file_path="f"), _result("  1→a\n  2→b")]
    )
    item = list(
        claude_units(_write(tmp_path, *rows, _attachment("file", filename="f", content="a\nb")))
    )[-1]
    assert item.kind == "observation" and "tx" in item.text and "a\nb" not in item.text


def test_G08(tmp_path: Path) -> None:
    rows = [
        _attachment("task_reminder", str(i), content=t)
        for i, t in enumerate(("first", "ONLY", "ONLY"))
    ]
    first, other = claude_units(_write(tmp_path, *rows))
    assert first.kind == "observation" and "first" in first.text
    assert other.kind == "observation" and "ONLY" in other.text


@pytest.mark.parametrize(
    "row",
    [
        _system("informational", content="abcd"),
        _system("local_command", content=_cmd("/demo", "abc")),
    ],
    ids=["G13", "G13command"],
)
def test_refusal_provenance(tmp_path: Path, row: Row) -> None:
    refusal = _assistant(message={"content": [], "stop_details": {"explanation": "abc"}})
    first, _ = claude_units(_write(tmp_path, refusal, row))
    assert first.kind == "observation" and first.text.endswith("abc")


@pytest.mark.parametrize(
    "kind", ["compact_boundary", "scheduled_task_fire"], ids=["G17", "scheduled"]
)
def test_occurrences(tmp_path: Path, kind: str) -> None:
    row = _system(kind, content="event")
    first, _, last = claude_units(_write(tmp_path, row, user("u", "x"), row | {"uuid": "again"}))
    assert first.kind == last.kind == "observation" and first.source.uuid != last.source.uuid


@pytest.mark.parametrize(
    ("row", "extra"),
    [
        pytest.param(_goal("ship"), "ONLY", id="G09"),
        pytest.param(_goal("ON"), "ONLY", id="goal-in-longer-word"),
        pytest.param(_attachment("deferred_tools_record", entries=[]), "ONLY", id="G09deferred"),
        pytest.param(_attachment("prompt_snapshot", systemPrompt=["rule"]), "ONLY", id="G09prompt"),
        pytest.param(_attachment("model", text="ONLY"), "", id="G09empty"),
        pytest.param(
            _attachment("critical_system_reminder", content="rule", finishedAgents=["ONLY"]),
            "",
            id="G09fields",
        ),
        pytest.param(_attachment("mcp_instructions_delta", removedNames=["ONLY"]), "", id="C04"),
    ],
)
def test_rendering(tmp_path: Path, row: Row, extra: str) -> None:
    row["rendered"] = [{"content": extra}] if extra else []
    items = list(claude_units(_write(tmp_path, row)))
    assert any(
        "ONLY" in (i.body if i.kind == "system_rules" else i.text)
        for i in items
        if i.kind in ("system_rules", "observation")
    )


def test_G09carry(tmp_path: Path) -> None:
    row = _attachment("session_cron_carry", wakeup={"prompt": "xyz"}) | {
        "rendered": [{"content": "Wake xyz"}]
    }
    _, event = claude_units(_write(tmp_path, _call("ScheduleWakeup", prompt="xyz"), row))
    assert event.kind == "observation" and "tx" in event.text and "xyz" not in event.text


def test_G10rule(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no wording"):
        list(
            claude_units(_write(tmp_path, _attachment("bash_output_audience_note", toolUseID="x")))
        )


@pytest.mark.parametrize(
    ("row", "field"),
    [
        pytest.param(
            _attachment("hook_system_message", content="note", toolUseID="x"), "toolUseID", id="G10"
        ),
        pytest.param(
            _attachment("file", filename="f", content="abc", savedCopyFraming=True),
            "savedCopyFraming",
            id="G10file",
        ),
    ],
)
def test_bookkeeping(tmp_path: Path, row: Row, field: str) -> None:
    (item,) = claude_units(_write(tmp_path, row))
    assert item.kind == "observation" and field not in item.text


def test_G10time(tmp_path: Path) -> None:
    row = _queued("hello", timestamp="2026-01-01T10:00:00Z")
    del row["timestamp"]
    (item,) = claude_units(_write(tmp_path, row))
    assert item.source.timestamp.hour == 11


@pytest.mark.parametrize("origin", ["task-notification", "auto-continuation"])
def test_identified_harness_delivery(tmp_path: Path, origin: str) -> None:
    body = (
        _REM + "<task-notification>ready</task-notification>"
        if origin == "task-notification"
        else "automatic"
    )
    rows = [
        _enqueue(body),
        _queue("remove", body) | {"commandUuid": "a"},
        _queued(body, source_uuid="a", origin={"kind": origin}),
    ]
    (event,) = claude_units(_write(tmp_path, *rows))
    assert event.kind == "observation" and event.text == body


@pytest.mark.parametrize("extra", ["", " more"])
def test_answer_template(tmp_path: Path, extra: str) -> None:
    text = (
        'User has answered your questions: "Q"="A". You can now continue with the user\'s answers in mind.'
        + extra
    )
    event, answer = claude_units(
        _write(tmp_path, _result(text, toolUseResult={"answers": {"Q": "A"}}))
    )
    assert event.kind == "observation" and event.text == (
        text if extra else "The user answered in the following message."
    )
    assert answer.kind == "user_message" and answer.body.endswith("A")


@pytest.mark.parametrize(
    ("sent", "cache", "count"),
    [
        ("a b", "a[Image #1]b", 1),
        ("abc", "a…", 2),
        ("abc", "a", 2),
        ("x" * 210, "x" * 200 + "…", 1),
    ],
)
def test_prompt_cache(tmp_path: Path, sent: str, cache: str, count: int) -> None:
    row = {"type": "last-prompt", "sessionId": "s", "lastPrompt": cache}
    items = list(claude_units(_write(tmp_path, user("u", sent), row)))
    assert len(items) == count and all(x.kind == "user_message" for x in items)


@pytest.mark.parametrize(
    ("sent", "cache"),
    [
        ("run", "run"),
        (_cmd("/status", "all"), "/status all"),
        (_cmd("/goal", "ship"), "/goal ship"),
        ("x" * 210, "x" * 200 + "…"),
    ],
)
@pytest.mark.parametrize("present", [False, True])
def test_known_cached_words_keep_only_missing_reminders(
    tmp_path: Path, sent: str, cache: str, present: bool
) -> None:
    """A parent can supply words and reminders after a child's preview in merge order."""
    prompt = {"type": "last-prompt", "sessionId": "child", "lastPrompt": _REM + cache + _REM}
    parent = user("u", sent + (_REM if present else ""), sessionId="parent")
    items = list(claude_units(_write(tmp_path, prompt, prompt, parent)))
    assert [i.source.session for i in items if i.kind == "user_message"] == ["parent"]
    assert [(i.source.session, i.text) for i in items if i.kind == "observation"] == [
        ("child", _REM),
        ("parent" if present else "child", _REM),
    ]


@pytest.mark.parametrize("words", ["run", "/status all", "/goal ship", ""])
def test_unknown_cached_prompt_splits_off_reminders(tmp_path: Path, words: str) -> None:
    """A repeated cache entry cannot reintroduce the prompt or its reminder."""
    cache = {"type": "last-prompt", "sessionId": "s", "lastPrompt": words + _REM}
    items = list(claude_units(_write(tmp_path, cache, cache)))
    assert [i.text for i in items if i.kind == "observation"] == [_REM]
    assert [i.body for i in items if i.kind == "user_message"] == ([words] if words else [])


@pytest.mark.parametrize("words", ["run", "/status", "/goal ship", "w" * 180, ""])
@pytest.mark.parametrize("leading", [False, True])
def test_cached_preview_can_end_inside_a_reminder(
    tmp_path: Path, words: str, leading: bool
) -> None:
    """The cut removes the closing tag, so the preview cannot be split like a full prompt."""
    note = "<system-reminder>" + "note " * 80 + "</system-reminder>"
    sent = note + words if leading else words + note
    cache = {"type": "last-prompt", "sessionId": "s", "lastPrompt": sent[:200] + "…"}
    items = list(claude_units(_write(tmp_path, user("u", sent), cache)))
    assert sorted(_texts(items)) == sorted(
        [("observation", note)] + ([("user_message", words)] if words else [])
    )


@pytest.mark.parametrize("name", ["/goal", "/status"])
def test_cached_command_keeps_its_literal_reminder(tmp_path: Path, name: str) -> None:
    """Arguments typed by the user stay whole. Their cached copy adds no observation."""
    cache = {"type": "last-prompt", "sessionId": "s", "lastPrompt": f"{name} ship{_REM}"}
    (item,) = claude_units(_write(tmp_path, user("u", _cmd(name, "ship" + _REM)), cache))
    assert item.kind == "user_message" and _REM in item.body


@pytest.mark.parametrize(("length", "count"), [(199, 2), (200, 1)])
def test_only_long_prompts_have_previews(tmp_path: Path, length: int, count: int) -> None:
    cache = {"type": "last-prompt", "sessionId": "s", "lastPrompt": "x" * 190 + "…"}
    assert len(list(claude_units(_write(tmp_path, user("u", "x" * length), cache)))) == count


def test_cached_preview_can_refer_to_an_earlier_full_cache(tmp_path: Path) -> None:
    """A later preview can add a reminder without repeating the original words."""
    words = "x" * 210
    full = {"type": "last-prompt", "sessionId": "s", "lastPrompt": words}
    preview = {**full, "lastPrompt": words[:200] + "…" + _REM}
    assert _texts(list(claude_units(_write(tmp_path, full, preview)))) == [
        ("user_message", words),
        ("observation", _REM),
    ]


def test_torn_byte_between_complete_objects(tmp_path: Path) -> None:
    from intent_aligner.jsonl import DamagedLine, read_jsonl

    path = tmp_path / "synthetic.jsonl"
    path.write_bytes(b'{"type":"a"}{"type":"b","s":"\xff"}{ "type":"c"}')
    a, gap, c = read_jsonl(path)
    assert isinstance(a, Record) and a.part == 0
    assert isinstance(gap, DamagedLine) and gap.kind == "b"
    assert isinstance(c, Record) and c.part == 1 and c.data["type"] == "c"


@pytest.mark.parametrize(
    ("field", "value"),
    [("message", "declined"), ("message", "additional"), ("input", {"enable": 1})],
)
def test_denial_log_on_both_sides_of_call(tmp_path: Path, field: str, value: Any) -> None:
    call = {
        "id": "tx",
        "name": "Demo",
        "input": {"enable": True},
        "message": "declined",
        "markers": [],
        field: value,
    }
    log = {"type": "declined-call", "sessionId": "s", "call": call}
    result = _result("declined", toolDenialByPerson=True, toolDenialBeforeRun=True)
    assistant = _call("Demo", enable=True) | {"declinedCalls": [call]}
    items = list(claude_units(_write(tmp_path, log, assistant, result, log)))
    assert [i.signal for i in items if i.kind == "user_signal"] == ["rejection"]
    extra = [i.text for i in items if i.kind == "observation"]
    if value == "declined":
        assert not extra
    else:
        assert len(extra) == 1 and field in extra[0] and "markers" not in extra[0]


@pytest.mark.parametrize("included", [True, False])
def test_report_note_is_captured_once(tmp_path: Path, included: bool) -> None:
    note = "check the report"
    row = user(
        "n",
        "ready " + (note if included else ""),
        origin={"kind": "task-notification"},
        reportPointer={"note": note, "flagged": False},
    )
    notices = [
        i.text
        for i in claude_units(_write(tmp_path, row))
        if i.kind == "observation" and i.origin == "task_notification"
    ]
    assert sum(text.count(note) for text in notices) == 1 and len(notices) == (1 if included else 2)


@pytest.mark.parametrize(
    "row",
    [
        user("n", "hello", reportPointer={"novel": "private"}),
        _result("ok", toolDenialBeforeRun=1),
        _result("ok", toolDenialByPerson="true"),
        _assistant(_text("a"), declinedCalls=[{"id": "missing"}]),
        _assistant(_text("a"), declinedCalls="private"),
        {
            "type": "declined-call",
            "call": {
                "id": "a",
                "input": {},
                "name": "x",
                "message": "done",
                "markers": ["private"],
            },
        },
    ],
)
def test_denial_and_report_metadata(tmp_path: Path, row: Row) -> None:
    with pytest.raises(ValueError, match="unclassified") as error:
        list(claude_units(_write(tmp_path, row)))
    assert "private" not in str(error.value)


@pytest.mark.parametrize(
    ("attachment", "raw"),
    [
        ("date", {"date": "day", "changed": True}),
        ("deferred_tools_delta", {"addedNames": ["A"], "addedLines": ["summary"]}),
        ("agent_listing_delta", {"addedTypes": ["agent"]}),
        ("skill_listing", {"skillCount": 4}),
        ("dynamic_skill", {"skillDir": "folder", "skillNames": ["draft"]}),
        ("session_context", {"context": {"platform": "demo"}}),
        ("deferred_tools_record", {"entries": [{"name": "cmd", "description": "memo"}]}),
        ("plan_file_reference", {"planContent": "plan"}),
        ("prompt_snapshot", {"systemPrompt": ["raw"]}),
    ],
)
def test_rendered_is_the_only_attachment_wording(tmp_path: Path, attachment: str, raw: Row) -> None:
    row = _attachment(attachment, **raw) | {
        "rendered": [{"content": "<system-reminder>visible</system-reminder>"}]
    }
    (item,) = claude_units(_write(tmp_path, row))
    assert item.kind == "observation" and item.text == "visible"


@pytest.mark.parametrize("rendered", [False, True])
def test_delta_compares_visible_wording(tmp_path: Path, rendered: bool) -> None:
    rows = []
    deltas: list[tuple[str, Row]] = [("A", {}), ("A", {"pendingMcpServers": []}), ("B", {})]
    for i, (name, status) in enumerate(deltas):
        row = _attachment("deferred_tools_delta", str(i), addedLines=[name], **status)
        if rendered:
            row["rendered"] = [{"content": name}]
        rows.append(row)
    events = [i.text for i in claude_units(_write(tmp_path, *rows)) if i.kind == "observation"]
    assert len(events) == 2 and events[0].endswith("A") and events[1].endswith("B")


@pytest.mark.parametrize(
    ("logged", "actual", "repeat"),
    [
        ({"option": False, "extra": None}, {}, True),
        ({"payload": "inner"}, {"payload": "outer inner suffix"}, True),
        ({"payload": "inner suffix"}, {"payload": "inner"}, False),
        ({"n": 0}, {"n": False}, False),
        ({"n": 0}, {}, False),
        ({"flag": True}, {}, False),
        ({"items": [True]}, {"items": [1]}, False),
    ],
)
@pytest.mark.parametrize("first", [True, False])
def test_start_uses_whole_call_history(
    tmp_path: Path, logged: Row, actual: Row, repeat: bool, first: bool
) -> None:
    start = {
        "type": "call-started",
        "sessionId": "s",
        "name": "Demo",
        "toolUseId": "tx",
        "input": logged,
    }
    rows = [start, _call("Demo", **actual)]
    if not first:
        rows.reverse()
    items = list(claude_units(_write(tmp_path, *rows)))
    assert sum(i.kind == "observation" for i in items) == int(not repeat)
    assert sum(i.kind == "tool_call" for i in items) == 1


@pytest.mark.parametrize(
    ("tool", "args", "kind", "line"),
    [
        ("TaskCreate", {"subject": "alpha"}, "task_reminder", "#1. [pending] alpha"),
        (
            "TaskUpdate",
            {"taskId": "1", "subject": "alpha"},
            "task_reminder",
            "#1. [completed] alpha",
        ),
        ("TodoWrite", {"todos": [{"content": "alpha"}]}, "todo_reminder", "- [ ] alpha"),
    ],
)
def test_task_nudge_and_lines_have_independent_sources(
    tmp_path: Path, tool: str, args: Row, kind: str, line: str
) -> None:
    def reminder(key: str, extra: str = "") -> Row:
        return _attachment(kind, key, content=[]) | {
            "rendered": [{"content": "Check progress.\n\nTasks:\n" + line + extra}]
        }

    rows = [
        reminder("first"),
        _call(tool, **args),
        reminder("b", "\n#2. [pending] alpha two"),
        reminder("c", "\n#2. [pending] alpha two"),
        reminder("d", "\n#3. [pending] alpha three"),
    ]
    first, second, third = [
        i.text for i in claude_units(_write(tmp_path, *rows)) if i.kind == "observation"
    ]
    assert line in first and "Check progress." in first
    assert second == "#2. [pending] alpha two" and third == "#3. [pending] alpha three"


@pytest.mark.parametrize(
    ("kind", "field"), [("task_reminder", "subject"), ("todo_reminder", "content")]
)
def test_task_list_without_rendered_wording(tmp_path: Path, kind: str, field: str) -> None:
    row = _attachment(kind, "r", content=[{field: "alpha"}, {field: "beta"}], itemCount=2)
    items = claude_units(_write(tmp_path, _call("TaskCreate", subject="alpha"), row))
    _, obs = items
    assert obs.kind == "observation" and "alpha" not in obs.text and "beta" in obs.text


@pytest.mark.parametrize(
    ("reason", "feedback", "omit"),
    [
        ("need tests", "checker: need tests", True),
        ("need tests", "need tests", True),
        ("tests", "need tests", False),
        ("need", "need tests", False),
        ("tests", "checker: tests later", False),
    ],
)
def test_unmet_verdict_repeats_complete_feedback(
    tmp_path: Path, reason: str, feedback: str, omit: bool
) -> None:
    rows = [
        _attachment("goal_status", condition="build", reason=reason, met=False),
        user("a", "Stop hook feedback: " + feedback, isMeta=True),
    ]
    events = [i.text for i in claude_units(_write(tmp_path, *rows)) if i.kind == "observation"]
    assert len(events) == (1 if omit else 2) and events[-1].endswith(feedback)


@pytest.mark.parametrize(
    ("kind", "key"), [("hook_non_blocking_error", "stderr"), ("hook_system_message", "content")]
)
def test_hook_repeats_have_the_same_text(tmp_path: Path, kind: str, key: str) -> None:
    rows = [
        _attachment(kind, str(i), toolUseID=str(i), **{key: value})
        for i, value in enumerate(("first", "first", "second"))
    ]
    events = [i.text for i in claude_units(_write(tmp_path, *rows)) if i.kind == "observation"]
    assert len(events) == 2 and events[0].endswith("first") and events[1].endswith("second")


@pytest.mark.parametrize(
    ("old", "after", "replace_all", "failure", "repeat"),
    [
        ("x", "y", False, False, True),
        ("x x", "y y", True, False, True),
        ("x x", "y y", False, False, False),
        ("x", "y!", False, False, False),
        ("x", "y", False, True, False),
    ],
)
def test_file_after_edit(
    tmp_path: Path, old: str, after: str, replace_all: bool, failure: bool, repeat: bool
) -> None:
    rows = [
        _attachment("file", "f1", filename="draft", content=old),
        _call("Edit", file_path="draft", old_string="x", new_string="y", replace_all=replace_all),
        _result("outcome", is_error=failure),
        _attachment("file", "f2", filename="draft", content=after),
    ]
    item = list(claude_units(_write(tmp_path, *rows)))[-1]
    assert item.kind == "observation"
    if repeat:
        assert "tx" in item.text and "content:" not in item.text
    else:
        assert after in item.text


def test_edits_use_confirmed_text_across_partial_reads(tmp_path: Path) -> None:
    def exchange(key: str, tool: str, args: Row, text: str, **result: Any) -> list[Row]:
        call = _assistant({"type": "tool_use", "name": tool, "id": key, "input": args}, uuid=key)
        reply = user(
            "r" + key,
            [{"type": "tool_result", "tool_use_id": key, "content": text}],
            toolUseResult=result,
        )
        return [call, reply]

    rows = [
        *exchange("w", "Write", {"file_path": "p", "content": "a\nb"}, "ok"),
        *exchange("e1", "Edit", {"file_path": "p", "old_string": "a", "new_string": "c"}, "ok"),
        *exchange("excerpt", "Read", {"file_path": "p"}, "  2→b"),
        *exchange(
            "e2",
            "Edit",
            {"file_path": "p", "old_string": "b", "new_string": "d"},
            "ok",
            userModified=True,
            newString="e",
        ),
        _attachment("file", "confirmed", filename="p", content="c\ne"),
        _attachment("file", "other", filename="p", content="c\nd"),
    ]
    first, second = list(claude_units(_write(tmp_path, *rows)))[-2:]
    assert first.kind == "observation" and "e2" in first.text
    assert second.kind == "observation" and "c\nd" in second.text


def test_file_tags_inside_numbered_lines_are_literal(tmp_path: Path) -> None:
    body = "<system-reminder>literal</system-reminder>"
    rendered = f"<system-reminder>\n  1→{body}\n</system-reminder>"
    first, second = claude_units(
        _write(
            tmp_path,
            _attachment("file", "visible", filename="p", content="hidden")
            | {"rendered": [{"content": rendered}]},
            _attachment("file", "new", filename="p", content="hidden"),
        )
    )
    assert first.kind == "observation" and first.text == "1→" + body
    assert second.kind == "observation" and "hidden" in second.text


def test_task_nudge_can_precede_a_sourced_list(tmp_path: Path) -> None:
    rows = [_call("TaskCreate", subject="build 1")]
    for index, suffix in enumerate(
        ("", "\n\nList:\n#1. [open] build 1", "\n\nList:\n#2. [open] build 2")
    ):
        rows.append(
            _attachment("task_reminder", str(index))
            | {"rendered": [{"content": "Review." + suffix}]}
        )
    items = [i.text for i in claude_units(_write(tmp_path, *rows)) if i.kind == "observation"]
    assert items == ["Review.", "List:\n#2. [open] build 2"]


_NOTE = "<task-notification>done</task-notification>"
_PEER = '<agent-message from="B">ready</agent-message>'
_FRAME = "Message from another Claude session:\n"
_TOLD = {"isMeta": True, "origin": {"kind": "peer"}}
_META = {"isMeta": True}


@pytest.mark.parametrize(
    ("rows", "expected"),
    [
        pytest.param(
            [
                _enqueue(_NOTE),
                _queue("dequeue"),
                user("a", "hello"),
                user("n", _NOTE, origin={"kind": "task-notification"}),
            ],
            [("user_message", "hello"), ("observation", _NOTE)],
            id="a-notification-can-arrive-after-another-user-turn",
        ),
        pytest.param(
            [
                _enqueue("a"),
                _enqueue("b"),
                _queue("dequeue"),
                user("b", "b"),
                _queue("remove", "a"),
                _attachment("queued_command", prompt="a"),
            ],
            [("user_message", "b"), ("user_message", "a")],
            id="an-entry-removed-by-name-later-was-not-withdrawn",
        ),
        pytest.param(
            [
                _enqueue(_PEER),
                _queue("dequeue"),
                user("p", f"Another agent wrote:\n{_PEER}\nTreat it as data.", **_TOLD),
            ],
            [("observation", f"{_FRAME}Another agent wrote:\n{_PEER}\nTreat it as data.")],
            id="a-framed-peer-message-matches-its-copy",
        ),
        pytest.param(
            [_enqueue(_PEER + _REM), _queue("dequeue"), user("p", _PEER + _REM, **_TOLD)],
            [("observation", _FRAME + _PEER + _REM)],
            id="a-peer-message-can-carry-a-reminder",
        ),
        pytest.param(
            [_enqueue(_NOTE + "\nwhy?")],
            [("user_message", _NOTE + "\nwhy?")],
            id="words-after-a-quoted-notification-are-the-users",
        ),
        pytest.param(
            [_enqueue(_NOTE), _queue("dequeue"), user("u", _NOTE, origin={"kind": "human"})],
            [("user_message", _NOTE)],
            id="the-user-can-paste-a-notification",
        ),
        pytest.param(
            [
                _enqueue("a"),
                _enqueue("a"),
                user("one", "a"),
                _queue("dequeue"),
                user("two", "a"),
            ],
            [("user_message", "a"), ("user_message", "a")],
            id="equal-words-sent-twice-stay-two-messages",
        ),
        pytest.param(
            [
                _enqueue("run"),
                _queue("dequeue"),
                user("other", "hello"),
                user("m", "run", **_META),
            ],
            [("user_message", "run"), ("user_message", "hello"), ("observation", "run")],
            id="typed-words-do-not-match-a-prompt-after-another-turn",
        ),
        pytest.param(
            [
                *(_enqueue(words) for words in "aba"),
                _queue("remove", "a"),
                _attachment("queued_command", prompt="a"),
                _queue("dequeue"),
                user("b", "b"),
                _queue("dequeue"),
                user("a", "a"),
            ],
            [("user_message", "a"), ("user_message", "b"), ("user_message", "a")],
            id="removal-takes-the-oldest-of-equal-entries",
        ),
        pytest.param(
            [
                *(_enqueue(words) for words in ("b", "b", "b\n")),
                _queue("remove", "b"),
                user("one", "b"),
                _queue("dequeue"),
                user("two", "b"),
                _queue("dequeue"),
                user("three", "b"),
            ],
            [("user_message", "b")] * 3,
            id="entries-that-differ-in-whitespace-leave-in-order",
        ),
        pytest.param(
            [
                _enqueue("a"),
                _enqueue(_NOTE),
                _queue("remove") | {"commandUuid": "c"},
                _attachment(
                    "queued_command", prompt=_NOTE, origin={"kind": "human"}, source_uuid="c"
                ),
                _queue("remove"),
                user("u", "a"),
            ],
            [("user_message", _NOTE), ("user_message", "a")],
            id="an-identifier-finds-a-later-pasted-notification",
        ),
        pytest.param(
            [
                _enqueue(_NOTE),
                _enqueue(_NOTE),
                _queue("dequeue"),
                user("u", _NOTE, origin={"kind": "human"}),
                _queue("dequeue"),
                user("n", _NOTE, origin={"kind": "task-notification"}),
            ],
            [("user_message", _NOTE), ("observation", _NOTE)],
            id="a-pasted-notification-precedes-the-real-one",
        ),
        pytest.param(
            [
                _enqueue("a"),
                _queue("remove", "a") | {"commandUuid": "c", "deliveryId": "d"},
                _attachment("queued_command", prompt="a", source_uuid="c"),
            ],
            [("user_message", "a")],
            id="a-delivery-can-lack-one-identifier",
        ),
        *(
            pytest.param(
                [
                    _enqueue(_REM + words),
                    _queue("remove", _REM + words),
                    _attachment("queued_command", prompt=words, origin={"kind": "human"}),
                ],
                [("observation", _REM), ("user_message", words)],
                id=f"a-reminder-only-in-the-copy-of-a-pasted-{name}-stays",
            )
            for name, words in (("notification", _NOTE), ("peer-message", _PEER))
        ),
    ],
)
def test_queue_copy_and_delivery_agree_on_the_author(
    tmp_path: Path, rows: list[Row], expected: list[tuple[str, str]]
) -> None:
    assert _texts(list(claude_units(_write(tmp_path, *rows)))) == expected


@pytest.mark.parametrize("words", [_NOTE, _PEER])
@pytest.mark.parametrize(
    ("exit_ids", "delivery_ids"),
    [
        ({"commandUuid": "c"}, {"source_uuid": "c"}),
        ({"deliveryId": "d"}, {"delivery_id": "d"}),
        ({"commandUuid": "c", "deliveryId": "d"}, {"source_uuid": "c", "delivery_id": "d"}),
    ],
)
def test_identified_paste_is_only_the_users(
    tmp_path: Path, words: str, exit_ids: Row, delivery_ids: Row
) -> None:
    rows = [
        _enqueue(words),
        _queue("remove", words) | exit_ids,
        _attachment("queued_command", prompt=words, origin={"kind": "human"}, **delivery_ids),
    ]
    assert _texts(list(claude_units(_write(tmp_path, *rows)))) == [("user_message", words)]


@pytest.mark.parametrize("first", ["dequeue", "remove"])
@pytest.mark.parametrize("second", ["dequeue", "remove"])
def test_exit_without_text_leaves_the_entry_that_a_later_exit_names(
    tmp_path: Path, first: str, second: str
) -> None:
    """The first words have no delivery. The second words arrive once."""
    rows = [_enqueue("a"), _enqueue("b"), _queue(first), _queue(second, "b"), user("u", "b")]
    items = claude_units(_write(tmp_path, *rows))
    assert sorted((i.body, i.delivered) for i in items if i.kind == "user_message") == [
        ("a", first == "remove"),
        ("b", True),
    ]


def _sent(prompt: str, **fields: Any) -> Row:
    """Several deliveries in one file need different record IDs."""
    return _attachment("queued_command", prompt=prompt, **fields) | {"uuid": f"sent {prompt}"}


@pytest.mark.parametrize("operation", ["dequeue", "remove"])
@pytest.mark.parametrize("paste", [_NOTE, _PEER])
@pytest.mark.parametrize("order", ["PSU", "SPU", "PUS", "USP"])
def test_exits_without_text_recognise_a_pasted_notification(
    tmp_path: Path, operation: str, paste: str, order: str
) -> None:
    """P is pasted by the user, S comes from the system and U is typed."""
    words = {"P": paste, "S": "from the system", "U": "typed"}
    rows = [_enqueue(words[name]) for name in order]
    for name in order:
        author: Row = {"isMeta": True} if name == "S" else {"origin": {"kind": "human"}}
        rows += [_queue(operation), _sent(words[name], **author)]
    assert _texts(list(claude_units(_write(tmp_path, *rows)))) == [
        ("observation" if name == "S" else "user_message", words[name]) for name in order
    ]


def test_pasted_notification_can_leave_before_an_older_system_entry(tmp_path: Path) -> None:
    """The last exit names its entry, so the first two can only take the others."""
    last = "<task-notification>last</task-notification>"
    rows = [
        *(_enqueue(words) for words in ("a", _NOTE, last)),
        _queue("remove"),
        _sent(_NOTE, origin={"kind": "human"}),
        _queue("remove"),
        _sent("a", isMeta=True),
        _queue("remove", last),
        _sent(last, origin={"kind": "task-notification"}),
    ]
    assert _texts(list(claude_units(_write(tmp_path, *rows)))) == [
        ("user_message", _NOTE),
        ("observation", "a"),
        ("observation", last),
    ]


def test_dequeue_keeps_an_older_entry_that_arrives_later(tmp_path: Path) -> None:
    rows = [
        *(_enqueue(words) for words in ("a", "b", _NOTE)),
        *(_queue(operation) for operation in ("remove", "dequeue", "remove")),
        *(_sent(words, origin={"kind": "human"}) for words in ("a", _NOTE, "b")),
    ]
    assert _texts(list(claude_units(_write(tmp_path, *rows)))) == [
        ("user_message", words) for words in ("a", _NOTE, "b")
    ]


@pytest.mark.parametrize("first", ["dequeue", "remove"])
def test_missing_delivery_does_not_shift_later_entries(tmp_path: Path, first: str) -> None:
    """Only the words that never arrived are recovered from the queue."""
    rows = [
        *(_enqueue(words) for words in "abcd"),
        _queue(first),
        _queue("dequeue", "b"),
        user("b", "b"),
        _queue("dequeue"),
        user("c", "c", isMeta=True),
        _queue("remove"),
        user("d", "d"),
    ]
    assert sorted(_texts(list(claude_units(_write(tmp_path, *rows))))) == [
        ("observation", "c"),
        *(("user_message", words) for words in "abd"),
    ]


def _by_user(words: str, **fields: Any) -> Row:
    return _sent(words, origin={"kind": "human"}, **fields)


_ID = {"commandUuid": "c"}


@pytest.mark.parametrize(
    ("rows", "expected"),
    [
        pytest.param(
            [
                *(_enqueue(words) for words in "abc"),
                _queue("remove"),
                _queue("remove") | _ID,
                _queue("remove", "b"),
                _by_user("c"),
                _sent("a", isMeta=True, source_uuid="c"),
                _sent("b", isMeta=True),
            ],
            [("user_message", "c"), ("observation", "a"), ("observation", "b")],
            id="a later exit has reserved the oldest entry's delivery",
        ),
        pytest.param(
            [
                *(_enqueue(words) for words in "ab"),
                _queue("dequeue"),
                _by_user("b"),
                _queue("dequeue") | _ID,
                _by_user("a", source_uuid="c"),
            ],
            [("user_message", "b"), ("user_message", "a")],
            id="dequeue keeps an entry with a reserved delivery",
        ),
        pytest.param(
            [
                *(_enqueue(words) for words in "ab"),
                _queue("dequeue") | {"commandUuid": "other"},
                _by_user("b"),
                _queue("dequeue"),
                _by_user("a", source_uuid="c"),
            ],
            [("user_message", "b"), ("user_message", "a")],
            id="an exit with an unknown ID keeps an entry with an identified delivery",
        ),
        pytest.param(
            [
                *(_enqueue(words) for words in "dcf"),
                _queue("remove"),
                _queue("dequeue", "c"),
                _queue("popAll"),
                _queue("remove"),
                _by_user("f"),
                _sent("c", isMeta=True),
            ],
            [("user_message", "d"), ("user_message", "f"), ("observation", "c")],
            id="popAll empties the queue before another exit",
        ),
        pytest.param(
            [
                *(_enqueue(words) for words in "abc"),
                _queue("dequeue"),
                _queue("remove", "c"),
                _queue("dequeue") | {"commandUuid": "other"},
                _by_user("b", source_uuid="c"),
                _by_user("c"),
            ],
            [("user_message", "a"), ("user_message", "b"), ("user_message", "c")],
            id="an exit with an unknown ID cannot take an identified delivery",
        ),
        pytest.param(
            [
                *(_enqueue(words) for words in "baa"),
                _queue("remove"),
                _queue("dequeue", "a"),
                _by_user("a"),
                _queue("dequeue") | _ID,
                _by_user("a", source_uuid="c") | {"uuid": "second a"},
            ],
            [("user_message", "b"), ("user_message", "a"), ("user_message", "a")],
            id="a later exit that names the same words can take the delivery",
        ),
    ],
)
def test_oldest_entry_is_skipped_only_for_a_delivery_of_its_successor(
    tmp_path: Path, rows: list[Row], expected: list[tuple[str, str]]
) -> None:
    assert _texts(list(claude_units(_write(tmp_path, *rows)))) == expected


@pytest.mark.parametrize("op", ["remove", "dequeue"])
@pytest.mark.parametrize(
    ("named_id", "first_id", "second_id"),
    [("y", "x", "y"), ("y", None, "y"), (None, None, None), (None, "x", None), ("y", None, None)],
)
def test_named_exit_leaves_only_one_of_two_equal_deliveries(
    tmp_path: Path, op: str, named_id: str | None, first_id: str | None, second_id: str | None
) -> None:
    rows = [
        *(_enqueue(words) for words in "abb"),
        _queue(op),
        _queue("remove", "b") | {"commandUuid": named_id},
        _by_user("b", source_uuid=first_id) | {"uuid": "first"},
        _by_user("b", source_uuid=second_id) | {"uuid": "second"},
        _queue("popAll"),
    ]
    items = list(claude_units(_write(tmp_path, *rows)))
    assert [(i.body, i.delivered) for i in items if i.kind == "user_message"] == [
        ("a", False),
        ("b", True),
        ("b", True),
    ]


@pytest.mark.parametrize(
    ("queued", "exits", "delivered"),
    [
        ("abbb", ["", "b", ""], ["b", "b", "b"]),
        ("abcd", ["", "", "d"], ["b", "c", "d"]),
        ("abb", ["", "b"], ["b", "system b"]),
        ("abb", ["", "b"], ["system b", "b"]),
        ("abbc", ["", "", "c"], ["system b", "b", "c"]),
    ],
)
def test_complete_deliveries_leave_only_the_skipped_entry_undelivered(
    tmp_path: Path, queued: str, exits: list[str], delivered: list[str]
) -> None:
    """A system copy of the same words is a delivery too."""
    rows = [
        *(_enqueue(words) for words in queued),
        *(_queue("remove", words) for words in exits),
        *(
            (
                _sent(words.removeprefix("system "), isMeta=True)
                if words.startswith("system ")
                else _by_user(words)
            )
            | {"uuid": f"delivery-{i}"}
            for i, words in enumerate(delivered)
        ),
        _queue("popAll"),
    ]
    items = list(claude_units(_write(tmp_path, *rows)))
    assert [(i.body, i.delivered) for i in items if i.kind == "user_message"] == [
        ("a", False),
        *((words, True) for words in delivered if not words.startswith("system ")),
    ]


def test_late_system_delivery_shows_what_an_exit_without_text_took(tmp_path: Path) -> None:
    rows = [
        *(_enqueue(words) for words in "abcd"),
        _queue("dequeue"),
        _queue("remove"),
        _by_user("b"),
        _queue("dequeue"),
        _by_user("c"),
        _queue("remove"),
        _sent("d", isMeta=True),
        _queue("popAll"),
    ]
    items = list(claude_units(_write(tmp_path, *rows)))
    assert [(i.body, i.delivered) for i in items if i.kind == "user_message"] == [
        ("a", False),
        ("b", True),
        ("c", True),
    ]


@pytest.mark.parametrize(
    ("rows", "expected"),
    [
        pytest.param(
            [
                _enqueue("x"),
                _queue("dequeue"),
                _enqueue("z"),
                _queue("dequeue"),
                _by_user("z"),
                _sent("x", isMeta=True),
            ],
            [("x", False), ("z", True)],
            id="the user spoke after the exit",
        ),
        pytest.param(
            [
                _enqueue("x"),
                _enqueue("z"),
                _queue("remove", "x"),
                _by_user("p"),
                _queue("dequeue"),
                _sent("x", isMeta=True),
            ],
            [("z", False), ("x", True), ("p", True)],
            id="the exit names the prompt",
        ),
        pytest.param(
            [
                _enqueue("x"),
                _queue("dequeue"),
                _by_user("p"),
                _enqueue("z"),
                _queue("dequeue"),
                _sent("x", isMeta=True),
            ],
            [("x", False), ("p", True), ("z", False)],
            id="the queue was empty in between",
        ),
        pytest.param(
            [
                _enqueue("x"),
                _queue("dequeue"),
                _by_user("p"),
                _queue("dequeue"),
                _sent("x", isMeta=True),
            ],
            [("x", False), ("p", True)],
            id="the exit found an empty queue",
        ),
    ],
)
def test_system_repeat_does_not_replace_an_undelivered_prompt(
    tmp_path: Path, rows: list[Row], expected: list[tuple[str, bool]]
) -> None:
    items = list(claude_units(_write(tmp_path, *rows)))
    assert [(i.body, i.delivered) for i in items if i.kind == "user_message"] == expected


@pytest.mark.parametrize("operation", ["remove", "dequeue"])
def test_system_repeat_after_another_delivery_keeps_the_prompt(
    tmp_path: Path, operation: str
) -> None:
    rows = [
        _enqueue("a"),
        _enqueue("b"),
        _queue(operation),
        _by_user("p"),
        _queue("remove"),
        _sent("x", isMeta=True),
        _sent("a", isMeta=True),
    ]
    items = list(claude_units(_write(tmp_path, *rows)))
    assert [(i.body, i.delivered) for i in items if i.kind == "user_message"] == [
        ("a", operation == "remove"),
        ("p", True),
        ("b", True),
    ]


def test_matched_system_delivery_does_not_shield_the_next_one(tmp_path: Path) -> None:
    rows = [
        *(_enqueue(words) for words in "abcd"),
        _queue("remove"),
        _queue("remove"),
        _by_user("p"),
        _queue("remove"),
        _queue("remove"),
        _sent("a", isMeta=True),
        _sent("b", isMeta=True),
    ]
    items = list(claude_units(_write(tmp_path, *rows)))
    assert [(i.body, i.delivered) for i in items if i.kind == "user_message"] == [
        ("p", True),
        ("c", True),
        ("d", True),
    ]


def test_system_delivery_does_not_explain_an_exit_before_the_queue_was_empty(
    tmp_path: Path,
) -> None:
    rows = [
        _enqueue("c"),
        _enqueue("b"),
        _queue("remove"),
        _by_user("p"),
        _queue("remove"),
        _enqueue("c"),
        _queue("remove"),
        _sent("c", isMeta=True),
        _sent("c", isMeta=True),
    ]
    items = list(claude_units(_write(tmp_path, *rows)))
    assert [(i.body, i.delivered) for i in items if i.kind == "user_message"] == [
        ("c", True),
        ("p", True),
        ("b", True),
    ]


@pytest.mark.parametrize("place", [0, 1, 2])
def test_next_message_does_not_change_a_late_system_delivery(tmp_path: Path, place: int) -> None:
    following = [_enqueue("next"), _queue("remove", "next")]
    following.insert(place, _sent("a", isMeta=True))
    rows = [
        *(_enqueue(words) for words in "abc"),
        _queue("remove"),
        _sent("b", isMeta=True),
        _queue("remove", "c"),
        _by_user("c"),
        _queue("remove"),
        *following,
        _by_user("next"),
    ]
    items = list(claude_units(_write(tmp_path, *rows)))
    assert [(i.body, i.delivered) for i in items if i.kind == "user_message"] == [
        ("c", True),
        ("next", True),
    ]


def test_equal_message_with_its_own_delivery_does_not_change_an_earlier_one(tmp_path: Path) -> None:
    rows = [
        *(_enqueue(words) for words in "abc"),
        _queue("remove"),
        _sent("b", isMeta=True),
        _queue("remove", "c"),
        _by_user("c"),
        _queue("remove"),
        _enqueue("a"),
        _queue("remove"),
        _sent("a", isMeta=True),
        _sent("a", isMeta=True) | {"uuid": "second a"},
    ]
    items = list(claude_units(_write(tmp_path, *rows)))
    assert [(i.body, i.delivered) for i in items if i.kind == "user_message"] == [("c", True)]


def test_queue_emptied_by_a_skipping_dequeue_keeps_the_earlier_prompt(tmp_path: Path) -> None:
    rows = [
        _enqueue("please\nhold"),
        _enqueue("skipped"),
        _enqueue("sent"),
        {**_queue("dequeue"), "commandUuid": "first"},
        _queue("dequeue"),
        _by_user("sent", source_uuid="second"),
        _enqueue("a"),
        _enqueue("please hold"),
        _enqueue("c"),
        _queue("remove"),
        _queue("remove"),
        _sent("please hold", isMeta=True),
        _queue("remove"),
        _by_user("c", source_uuid="third"),
    ]
    items = list(claude_units(_write(tmp_path, *rows)))
    assert [(i.body, i.delivered) for i in items if i.kind == "user_message"] == [
        ("please\nhold", False),
        ("skipped", False),
        ("sent", True),
        ("a", True),
        ("c", True),
    ]


@pytest.mark.parametrize("place", [0, 1, 2])
@pytest.mark.parametrize("first", ["dequeue", "remove"])
def test_next_message_does_not_hide_an_entry_that_was_still_queued(
    tmp_path: Path, first: str, place: int
) -> None:
    following = [_queue("remove"), _sent("a", isMeta=True)]
    following.insert(place, _enqueue("next"))
    rows = [
        *(_enqueue(words) for words in "ab"),
        _queue(first),
        _sent("b", isMeta=True),
        _enqueue("c"),
        _queue("dequeue"),
        _by_user("c"),
        *following,
        _queue("remove", "next"),
        _by_user("next"),
    ]
    items = list(claude_units(_write(tmp_path, *rows)))
    assert [(i.body, i.delivered) for i in items if i.kind == "user_message"] == [
        ("c", True),
        ("next", True),
    ]


@pytest.mark.parametrize("last", [None, "dequeue", "popAll"])
@pytest.mark.parametrize("first", ["dequeue", "remove"])
def test_waiting_message_does_not_hide_an_entry_that_was_still_queued(
    tmp_path: Path, first: str, last: str | None
) -> None:
    rows = [
        *(_enqueue(words) for words in "ab"),
        _queue(first),
        _sent("b", isMeta=True),
        _enqueue("c"),
        _queue("dequeue"),
        _by_user("c"),
        _enqueue("next"),
        _queue("remove"),
        _sent("a", isMeta=True),
        *([_queue(last, "next")] if last else []),
    ]
    items = list(claude_units(_write(tmp_path, *rows)))
    assert [i.body for i in items if i.kind == "user_message"] == ["c", "next"]


def test_entry_stays_queued_past_several_complete_messages(tmp_path: Path) -> None:
    rows = [
        *(_enqueue(words) for words in "ab"),
        _queue("dequeue"),
        _sent("b", isMeta=True),
        *(row for words in "cd" for row in (_enqueue(words), _queue("dequeue"), _by_user(words))),
        _enqueue("next"),
        _queue("dequeue"),
        _sent("a", isMeta=True),
    ]
    items = list(claude_units(_write(tmp_path, *rows)))
    assert [i.body for i in items if i.kind == "user_message"] == ["c", "d", "next"]


def test_equal_entry_without_a_later_exit_does_not_explain_the_delivery(tmp_path: Path) -> None:
    rows = [
        *(_enqueue(words) for words in "ab"),
        _queue("dequeue"),
        _sent("b", isMeta=True),
        _enqueue("c"),
        _queue("dequeue"),
        _by_user("c"),
        _enqueue("b"),
        _queue("dequeue"),
        _sent("a", isMeta=True),
        _enqueue("next"),
    ]
    items = list(claude_units(_write(tmp_path, *rows)))
    assert [i.body for i in items if i.kind == "user_message"] == ["c", "b", "next"]


def test_queue_that_is_empty_by_count_still_ends_a_period(tmp_path: Path) -> None:
    rows = [
        _enqueue("removed"),
        _enqueue("system"),
        _queue("remove"),
        _sent("system", isMeta=True),
        _queue("remove"),
        _enqueue("sent"),
        _queue("dequeue"),
        _by_user("sent"),
        _enqueue("last"),
        _queue("remove"),
        _sent("removed", isMeta=True),
    ]
    items = list(claude_units(_write(tmp_path, *rows)))
    assert ("removed", True) in [(i.body, i.delivered) for i in items if i.kind == "user_message"]


@pytest.mark.parametrize("early", [False, True])
def test_entry_that_was_still_queued_is_found_without_a_named_exit(
    tmp_path: Path, early: bool
) -> None:
    following = [_queue("dequeue"), _enqueue("d")]
    rows = [
        *(_enqueue(words) for words in "ab"),
        _queue("remove"),
        _enqueue("c"),
        _sent("b", isMeta=True),
        *(reversed(following) if early else following),
        _queue("remove"),
        _by_user("c"),
        _queue("remove"),
        _sent("a", isMeta=True),
        _sent("d", isMeta=True),
    ]
    items = list(claude_units(_write(tmp_path, *rows)))
    assert [(i.body, i.delivered) for i in items if i.kind == "user_message"] == [("c", True)]


def test_entry_that_was_still_queued_does_not_join_earlier_periods(tmp_path: Path) -> None:
    rows = [
        _enqueue("prompt"),
        _enqueue("skipped"),
        _queue("remove"),
        _enqueue("sent"),
        _queue("dequeue"),
        _by_user("sent"),
        _enqueue("lost"),
        _queue("dequeue"),
        _enqueue("still queued"),
        _enqueue("last"),
        _queue("dequeue"),
        _sent("prompt", isMeta=True),
        _queue("remove"),
        _by_user("last"),
    ]
    items = list(claude_units(_write(tmp_path, *rows)))
    assert ("prompt", True) in [(i.body, i.delivered) for i in items if i.kind == "user_message"]


def test_emptied_queue_does_not_change_the_next_one(tmp_path: Path) -> None:
    def prompts(*rows: Row) -> list[tuple[str, bool]]:
        items = claude_units(_write(tmp_path, *rows))
        return [(i.body, i.delivered) for i in items if i.kind == "user_message"]

    first = [_enqueue("b"), _queue("remove"), _by_user("p")]
    second = [
        *(_enqueue(words) for words in "abc"),
        _queue("remove"),
        _queue("remove"),
        _sent("b", isMeta=True),
        _queue("remove"),
        _by_user("c"),
    ]
    assert prompts(*first) == [("b", True), ("p", True)]
    assert prompts(*second) == [("a", True), ("c", True)]
    assert prompts(*first, *second) == prompts(*first) + prompts(*second)


def test_exit_with_other_ids_does_not_explain_a_missing_delivery(tmp_path: Path) -> None:
    rows = [
        *(_enqueue(words) for words in "abb"),
        _queue("remove"),
        _queue("remove", "b") | _ID,
        _by_user("b", source_uuid="other"),
        _queue("popAll"),
    ]
    items = list(claude_units(_write(tmp_path, *rows)))
    assert [(i.body, i.delivered) for i in items if i.kind == "user_message"].count(
        ("b", True)
    ) == 2


@pytest.mark.parametrize("later", ["popAll", "reserved"])
def test_named_exit_that_cannot_take_the_delivery_does_not_keep_it(
    tmp_path: Path, later: str
) -> None:
    named = _queue("popAll", "b") if later == "popAll" else _queue("remove", "b") | _ID
    rows = [
        *(_enqueue(words) for words in "abb"),
        _queue("remove"),
        named,
        *([_by_user("b", source_uuid="c") | {"uuid": "reserved"}] if later == "reserved" else []),
        _by_user("b"),
        _queue("popAll"),
    ]
    items = list(claude_units(_write(tmp_path, *rows)))
    assert [(i.body, i.delivered) for i in items if i.kind == "user_message"] == (
        [("a", False), ("b", False), ("b", True)]
        if later == "popAll"
        else [("a", False), ("b", True), ("b", True)]
    )


def test_delivery_reserved_for_a_named_entry_is_not_its_equals(tmp_path: Path) -> None:
    rows = [
        *(_enqueue(words) for words in "aab"),
        _queue("dequeue"),
        _queue("remove", "a") | _ID,
        _by_user("a", source_uuid="c"),
        _queue("remove"),
        _by_user("b"),
    ]
    items = list(claude_units(_write(tmp_path, *rows)))
    assert [(i.body, i.delivered) for i in items if i.kind == "user_message"] == [
        ("a", False),
        ("a", True),
        ("b", True),
    ]


@pytest.mark.parametrize("words", [_NOTE, _PEER])
@pytest.mark.parametrize("system_first", [False, True])
@pytest.mark.parametrize("user_has_note", [False, True])
def test_reminder_is_compared_with_the_users_delivery_of_the_same_ids(
    tmp_path: Path, words: str, system_first: bool, user_has_note: bool
) -> None:
    ids = {"source_uuid": "c", "delivery_id": "d"}
    arrivals = [
        _sent(
            words + (_REM if user_has_note else ""),
            origin={"kind": "human"},
            **ids,
        ),
        _sent(words + ("" if user_has_note else _REM), isMeta=True, **ids),
    ]
    if system_first:
        arrivals.reverse()
    alone = _texts(list(claude_units(_write(tmp_path, *arrivals))))
    copy = [
        _enqueue(words + _REM),
        _queue("remove", words + _REM) | {"commandUuid": "c", "deliveryId": "d"},
    ]
    missing = [] if user_has_note else [("observation", _REM)]
    assert _texts(list(claude_units(_write(tmp_path, *copy, *arrivals)))) == missing + alone


def test_exit_without_text_cannot_take_only_named_entries(tmp_path: Path) -> None:
    rows = [_enqueue("a"), _queue("dequeue"), _queue("remove", "a"), user("u", "a")]
    assert _texts(list(claude_units(_write(tmp_path, *rows)))) == [("user_message", "a")]


def test_cached_reminder_is_compared_without_line_breaks(tmp_path: Path) -> None:
    note = "<system-reminder>\none\ntwo\n</system-reminder>"
    cache = {"type": "last-prompt", "sessionId": "s", "lastPrompt": "run " + " ".join(note.split())}
    items = list(claude_units(_write(tmp_path, user("u", f"run\n{note}"), cache)))
    assert sorted(_texts(items)) == [("observation", note), ("user_message", "run")]


@pytest.mark.parametrize("cut", ["<", "a <s", "a <system-reminder"])
def test_short_prompt_with_an_ellipsis_is_not_a_preview(tmp_path: Path, cut: str) -> None:
    cache = {"type": "last-prompt", "sessionId": "s", "lastPrompt": cut + "…"}
    items = list(claude_units(_write(tmp_path, user("u", "a\n" + _REM), cache)))
    assert ("user_message", cut + "…") in _texts(items)


def test_unknown_long_prompt_can_end_with_an_angle_bracket(tmp_path: Path) -> None:
    prompt = "x" * 193 + "<…"
    cache = {"type": "last-prompt", "sessionId": "s", "lastPrompt": prompt}
    items = list(claude_units(_write(tmp_path, user("u", "a\n" + _REM), cache)))
    assert ("user_message", prompt) in _texts(items)


def test_clipped_preview_keeps_its_unknown_complete_reminder(tmp_path: Path) -> None:
    note = "<system-reminder>" + "note " * 80 + "</system-reminder>"
    preview = (_REM + "run" + note)[:200] + "…"
    cache = {"type": "last-prompt", "sessionId": "s", "lastPrompt": preview}
    items = list(claude_units(_write(tmp_path, user("u", "run" + note), cache)))
    assert sorted(_texts(items)) == sorted(
        [("observation", note), ("observation", _REM), ("user_message", "run")]
    )
