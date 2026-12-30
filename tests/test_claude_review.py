"""Synthetic regressions for subagent provenance and transcript repeats."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Any

import pytest

from intent_aligner.claude_queue import Ledger
from intent_aligner.claude_schema import conversation_payload, unclassified
from intent_aligner.claude_speech import Kind, Part
from intent_aligner.units import claude_units
from tests.test_claude_capture import _REJECT, _assistant, _call, _queue, _result, _text
from tests.test_units import _attachment, _queued, _system, _texts, _write
from tests.test_units import _claude_user as user

type Row = dict[str, Any]


@pytest.mark.parametrize(
    "record",
    [
        user("u", "ask"),
        _assistant(_text("reply")),
        _attachment("date", date="today"),
        _system("compact_boundary", content="summary"),
    ],
)
def test_subagent_tool_limits(record: Row) -> None:
    assert conversation_payload(record | {"toolLimits": {"tools": ["*"]}}) == conversation_payload(
        record
    )


@pytest.mark.parametrize(
    ("record", "field", "value"),
    [(user("u", "task"), "brief", "other"), ({"type": "data-flow-records"}, "agentId", "worker")],
)
def test_subagent_labels(record: Row, field: str, value: str) -> None:
    assert conversation_payload(record | {field: value}) == conversation_payload(record)
    if field == "brief":
        assert unclassified(record | {field: "future"})


def _forward(key: str, source: str, prompt: str = "hello", lineage: str = "chain") -> Row:
    return _queued(
        prompt,
        origin={"kind": "unclassified"},
        forwardedIntent={"source": source, "lineage": lineage},
    ) | {
        "uuid": key,
        "rendered": [
            {"content": "<system-reminder>Unknown author. " + prompt + "</system-reminder>"}
        ],
    }


@pytest.mark.parametrize("source", ["typed", "unattributed"])
def test_forwarded_prompt(tmp_path: Path, source: str) -> None:
    prompt = "<command-args>quoted"
    rows = [
        _forward("a", source, prompt),
        _system("compact_boundary", content="boundary"),
        _forward("b", "unattributed", prompt),
        _forward("c", "typed", "new"),
        _forward("d", "typed", prompt, "else"),
        _forward("e", "typed", "new"),
    ]
    first, boundary, changed, other = claude_units(_write(tmp_path, *rows))
    if source == "typed":
        assert first.kind == "user_message" and first.body == prompt and first.queued
        assert first.relay and first.relay.via == "coordinator" and not first.relay.sender
    else:
        assert (
            first.kind == "observation"
            and first.origin == "system"
            and first.text == "Unknown author. " + prompt
        )
    assert boundary.kind == "observation" and boundary.text == "boundary"
    assert changed.kind == "user_message" and changed.body == "new"
    assert other.kind == "user_message" and other.body == prompt


@pytest.mark.parametrize(
    "row",
    [
        _queued("hello", origin={"kind": "unclassified"}),
        _forward("a", "future"),
        _forward("a", "typed", lineage=""),
        _queued("hello", origin={"kind": "unclassified"}, forwardedIntent={"lineage": "l"}),
    ],
)
def test_unresolved_forwarding(tmp_path: Path, row: Row) -> None:
    with pytest.raises(ValueError, match="forwardedIntent"):
        list(claude_units(_write(tmp_path, row)))


def test_coordinator_reminder(tmp_path: Path) -> None:
    row = _queued("note", origin={"kind": "coordinator"}, isMeta=True, reminderId="r") | {
        "rendered": [{"content": "Reminder. note"}]
    }
    (item,) = claude_units(_write(tmp_path, row))
    assert item.kind == "observation" and item.origin == "system" and item.text == "Reminder. note"


@pytest.mark.parametrize("ids", [{}, {"deliveryId": "absent"}])
@pytest.mark.parametrize("body", ["", "Continue"])
@pytest.mark.parametrize("automatic", [True, False])
def test_queue_exit_text_fallback(tmp_path: Path, ids: Row, body: str, automatic: bool) -> None:
    delivery = user("d", "Continue", origin={"kind": "auto-continuation" if automatic else "human"})
    rows = [_queue("enqueue", "Continue"), _queue("dequeue", body) | ids, delivery]
    (item,) = claude_units(_write(tmp_path, *rows))
    assert item.source.uuid == "d"
    assert item.kind == ("observation" if automatic else "user_message")


_REM = "<system-reminder>x</system-reminder>"
_EXIT_IDS = {"commandUuid": "c", "deliveryId": "d"}
_DELIVERY_IDS = {"source_uuid": "c", "delivery_id": "d"}
_SYSTEM_KINDS = ["meta", "skill", "scheduled", "task_notification", "peer"]
_COMMAND = "<command-name>/status</command-name>"
_SHELL = "<bash-input>other</bash-input>"


@pytest.mark.parametrize("op", ["remove", "dequeue"])
@pytest.mark.parametrize("ids", [{}, _EXIT_IDS])
@pytest.mark.parametrize(
    ("marks", "kind"),
    [
        ({"isMeta": True, "commandMode": "prompt"}, "observation"),
        ({"commandMode": "task-notification"}, "observation"),
        ({"origin": {"kind": "auto-continuation"}, "isMeta": True}, "observation"),
        ({"origin": {"kind": "peer"}}, "observation"),
        ({"origin": {"kind": "human"}}, "user_message"),
    ],
)
def test_delivery_decides_the_author(
    tmp_path: Path, op: str, ids: Row, marks: Row, kind: str
) -> None:
    text = "Run periodic checks."
    delivery = _queued(text, **marks, **(_DELIVERY_IDS if ids else {}))
    rows = [_queue("enqueue", text), _queue(op, text) | ids, delivery]
    (item,) = claude_units(_write(tmp_path, *rows))
    assert item.kind == kind and item.source.uuid == delivery["uuid"]


@pytest.mark.parametrize(
    "delivery",
    [
        user("u", "run", isMeta=True, sourceToolUseID="t"),
        user("u", "run", hookTextLead="run", hookText=True),
        _forward("u", "unattributed", "run"),
    ],
)
def test_delivery_matches_original_prompt(tmp_path: Path, delivery: Row) -> None:
    rows = [_queue("enqueue", "run"), _queue("remove"), delivery]
    (item,) = claude_units(_write(tmp_path, *rows))
    if "sourceToolUseID" in delivery:
        assert item.kind == "system_rules" and item.source.uuid == "u#rule-1"
    else:
        assert item.kind == "observation" and item.source.uuid == "u"


@pytest.mark.parametrize("op", ["remove", "dequeue"])
@pytest.mark.parametrize("ids", [{}, _EXIT_IDS])
@pytest.mark.parametrize("kind", _SYSTEM_KINDS)
@pytest.mark.parametrize("user_first", [False, True])
def test_identified_user_delivery_is_preferred(
    op: str, ids: Row, kind: Kind, user_first: bool
) -> None:
    ledger = Ledger()
    ledger.operation((0, 0), _queue("enqueue", "run"))
    ledger.operation((1, 0), _queue(op, "run") | ids)
    human = Part(kind="speech", body="run", raw="run")
    system = Part(kind=kind, body="run", raw="run")
    for i, part in enumerate([human, system] if user_first else [system, human], 2):
        ledger.delivery((i, 0), part, _DELIVERY_IDS if ids else {})
    ledger.resolve()
    # Without identifiers the nearest delivery is the only evidence.
    assert ledger.matched == {(3 if ids and not user_first else 2, 0)} and not ledger.fallback


@pytest.mark.parametrize("op", ["remove", "dequeue"])
@pytest.mark.parametrize("identified", [False, True])
@pytest.mark.parametrize("user_first", [False, True])
def test_repeated_exits_consume_distinct_deliveries(
    op: str, identified: bool, user_first: bool
) -> None:
    ledger = Ledger()
    for i in range(3):
        ledger.operation((i, 0), _queue("enqueue", "run"))
    for i in range(3):
        row = _queue(op, "run")
        if identified:
            row["deliveryId"] = str(i)
        ledger.operation((i + 3, 0), row)
    kinds: list[Kind] = ["speech", "meta"] if user_first else ["meta", "speech"]
    for i, kind in enumerate(kinds):
        ids = {"delivery_id": str(2 - i)} if identified else {}
        ledger.delivery((i + 6, 0), Part(kind=kind, raw="run", body="run"), ids)
    ledger.resolve()
    assert ledger.matched == {(6, 0), (7, 0)}
    leftover = (0 if identified else 2) + (3 if op == "remove" else 0)
    assert set(ledger.fallback) == {(leftover, 0)}


@pytest.mark.parametrize("op", ["remove", "dequeue"])
@pytest.mark.parametrize("ids", [{}, _EXIT_IDS])
@pytest.mark.parametrize("kind", _SYSTEM_KINDS)
def test_system_delivery_matches_one_exit_and_no_draft(op: str, ids: Row, kind: Kind) -> None:
    ledger = Ledger()
    for i, operation in enumerate(["enqueue", "popAll", "enqueue", "enqueue"]):
        ledger.operation((i, 0), _queue(operation, "run"))
    ledger.operation((4, 0), _queue(op) | ids)
    body = "rendered" if kind in ("meta", "skill") else "run"
    for i in (5, 6):
        ledger.delivery((i, 0), Part(kind=kind, body=body, raw="run"), _DELIVERY_IDS if ids else {})
    ledger.resolve()
    assert ledger.matched == {(5, 0)}
    assert set(ledger.fallback) == {(0, 0), (3, 0)}
    for draft in ledger.fallback.values():
        ((piece, delivered),) = draft
        assert piece.kind == "speech" and piece.body == "run" and not delivered


@pytest.mark.parametrize("op", ["remove", "dequeue"])
@pytest.mark.parametrize("ids", [{}, _EXIT_IDS])
@pytest.mark.parametrize(
    ("text", "marks"),
    [
        ("<task-notification>ready</task-notification>", {"commandMode": "task-notification"}),
        ("<agent-message>ready</agent-message>", {"origin": {"kind": "peer"}}),
    ],
)
def test_typed_system_copy_needs_an_exit(
    tmp_path: Path, op: str, ids: Row, text: str, marks: Row
) -> None:
    delivery = _queued(text, **marks, **(_DELIVERY_IDS if ids else {}))
    rows = [_queue("enqueue", text), _queue(op, text) | ids, _queue("enqueue", text), delivery]
    draft, sent = claude_units(_write(tmp_path, *rows))
    assert draft.kind == "observation" and draft.source.uuid == "queue-operation:s:2"
    assert sent.kind == "observation" and sent.source.uuid == delivery["uuid"]


@pytest.mark.parametrize("op", ["remove", "dequeue"])
@pytest.mark.parametrize("system", [False, True])
@pytest.mark.parametrize(
    ("ids", "delivered_ids", "words"),
    [
        (_EXIT_IDS, {**_DELIVERY_IDS, "source_uuid": "other"}, "run"),
        (_EXIT_IDS, {**_DELIVERY_IDS, "delivery_id": "other"}, "run"),
        (_EXIT_IDS, _DELIVERY_IDS, "rerun"),
        ({}, {}, "rerun"),
    ],
)
def test_unrelated_delivery_does_not_consume_exit(
    tmp_path: Path, op: str, system: bool, ids: Row, delivered_ids: Row, words: str
) -> None:
    delivery = _queued(words, isMeta=system, **delivered_ids)
    rows = [_queue("enqueue", "run"), _queue(op, "run") | ids, delivery]
    copy, other = claude_units(_write(tmp_path, *rows))
    assert copy.kind == "user_message" and copy.body == "run" and copy.delivered == (op == "remove")
    assert other.source.uuid == delivery["uuid"]
    assert other.kind == ("observation" if system else "user_message")


def _sent(tmp_path: Path, *rows: Row) -> list[tuple[str, str]]:
    return _texts(list(claude_units(_write(tmp_path, *rows))))


@pytest.mark.parametrize("op", ["remove", "dequeue"])
@pytest.mark.parametrize("ids", [{}, _EXIT_IDS])
@pytest.mark.parametrize(
    ("copy", "system"),
    [
        ("run", _COMMAND + "\nrun"),
        ("run", _SHELL + "\nrun"),
        ("run", "unrelated\nrun"),
        ("run", "run\nunrelated"),
        ("run", "run\n[image]"),
        ("/status", _COMMAND + "\nrun"),
        ("!other", _SHELL + "\nrun"),
        ("run", '<channel source="demo" user="A">run</channel>'),
        ("run", "<agent-message>run</agent-message>"),
    ],
)
def test_system_fragments_cannot_consume_a_copy(
    tmp_path: Path, op: str, ids: Row, copy: str, system: str
) -> None:
    """Even matching identifiers cannot attribute a fragment to the system."""
    delivery = _queued(system, isMeta=True, **(_DELIVERY_IDS if ids else {}))
    rows = [_queue("enqueue", copy), _queue(op, copy) | ids, delivery]
    original, note = claude_units(_write(tmp_path, *rows))
    assert original.kind == "user_message" and original.body == copy
    assert original.delivered == (op == "remove")
    assert note.kind == "observation" and note.text == system


@pytest.mark.parametrize("ids", [{}, _EXIT_IDS])
@pytest.mark.parametrize("system", [_COMMAND + "\nrun", _SHELL + "\nrun", "run"])
def test_whole_system_text_has_no_user_fragments(tmp_path: Path, ids: Row, system: str) -> None:
    """The queue parser can split a single system observation into several parts."""
    delivery = _queued(system, isMeta=True, **(_DELIVERY_IDS if ids else {}))
    rows = [_queue("enqueue", system), _queue("remove", system) | ids, delivery]
    assert _sent(tmp_path, *rows) == [("observation", system)]


def test_reserved_batch_does_not_search_for_unidentified_siblings(tmp_path: Path) -> None:
    """Once identified, the exit cannot borrow another record for the missing sender."""
    first = '<channel source="demo" user="A">first</channel>'
    second = '<channel source="demo" user="B">second</channel>'
    rows = [
        _queue("enqueue", first + second),
        _queue("dequeue", first + second) | _EXIT_IDS,
        _queued(first, **_DELIVERY_IDS),
        user("b", second),
    ]
    assert [
        (item.body, item.delivered)
        for item in claude_units(_write(tmp_path, *rows))
        if item.kind == "user_message"
    ] == [("second", False), ("first", True), ("second", True)]


@pytest.mark.parametrize("ids", [{}, _EXIT_IDS])
def test_system_prompt_after_another_turn_keeps_the_queued_message(
    tmp_path: Path, ids: Row
) -> None:
    copy = [_queue("enqueue", "continue"), _queue("remove", "continue") | ids]
    later = user("m", "continue", isMeta=True)
    assert _sent(tmp_path, *copy, user("u", "next"), later) == [
        ("user_message", "continue"),
        ("user_message", "next"),
        ("observation", "continue"),
    ]


@pytest.mark.parametrize("op", ["remove", "dequeue"])
def test_system_prompt_does_not_overtake_an_older_entry(tmp_path: Path, op: str) -> None:
    rows = [_queue("enqueue", "fix"), _queue("enqueue", "continue"), _queue(op)]
    rows += [user("m", "continue", isMeta=True), user("u", "fix"), _queue("popAll")]
    assert _sent(tmp_path, *rows) == [
        ("user_message", "continue"),
        ("observation", "continue"),
        ("user_message", "fix"),
    ]
    draft, _, sent = claude_units(_write(tmp_path, *rows))
    assert draft.kind == "user_message" and not draft.delivered
    assert sent.kind == "user_message" and sent.delivered


@pytest.mark.parametrize("op", ["remove", "dequeue"])
def test_textless_exit_keeps_the_oldest_entry_without_a_user_delivery(
    tmp_path: Path, op: str
) -> None:
    """The oldest entry retains the exit's delivery state even without a later user turn."""
    rows = [_queue("enqueue", "first"), _queue("enqueue", "second"), _queue(op)]
    rows += [user("m", "second", isMeta=True), _queue("popAll")]
    assert sorted(
        (item.body, item.delivered)
        for item in claude_units(_write(tmp_path, *rows))
        if item.kind == "user_message"
    ) == [("first", op == "remove"), ("second", False)]


def test_notification_can_overtake_an_older_entry(tmp_path: Path) -> None:
    note = "<task-notification>ready</task-notification>"
    rows = [_queue("enqueue", "fix"), _queue("enqueue", note), _queue("remove"), _queue("remove")]
    rows += [_queued(note, commandMode="task-notification"), user("u", "fix")]
    assert _sent(tmp_path, *rows) == [("observation", note), ("user_message", "fix")]


@pytest.mark.parametrize("words", ["run", None])
def test_user_repeats_a_system_prompt(tmp_path: Path, words: str | None) -> None:
    leave = _queue("dequeue", words) if words else _queue("dequeue")
    rows = [_queue("enqueue", "run"), leave, user("m", "run", isMeta=True)]
    rows += [_queue("enqueue", "run"), leave, user("u", "run")]
    assert _sent(tmp_path, *rows) == [("observation", "run"), ("user_message", "run")]


@pytest.mark.parametrize("words", [f"run{_REM}", f"{_REM}run", "!ls -l"])
@pytest.mark.parametrize("marks", [{"isMeta": True}, {"origin": {"kind": "auto-continuation"}}])
def test_system_delivery_owns_its_whole_copy(tmp_path: Path, words: str, marks: Row) -> None:
    rows = [_queue("enqueue", words), _queue("remove", words), _queued(words, **marks)]
    assert _sent(tmp_path, *rows) == [("observation", words)]


@pytest.mark.parametrize("image_first", [False, True])
def test_system_delivery_with_an_image(tmp_path: Path, image_first: bool) -> None:
    content = [_text("look"), {"type": "image"}]
    if image_first:
        content.reverse()
    rows = [_queue("enqueue", "look"), _queue("remove", "look"), _queued(content, isMeta=True)]
    ((kind, body),) = _sent(tmp_path, *rows)
    assert kind == "observation" and sorted(body.splitlines()) == ["[image]", "look"]


def test_system_reminder_beside_an_attachment_is_already_present(tmp_path: Path) -> None:
    """A placeholder added to the observation can follow the last text block."""
    words = "look" + _REM
    content = [_text(words), {"type": "document"}]
    rows = [_queue("enqueue", words), _queue("remove", words), _queued(content, isMeta=True)]
    assert _sent(tmp_path, *rows) == [("observation", words + "\n[document]")]


@pytest.mark.parametrize("op", ["remove", "dequeue"])
def test_named_sender_needs_a_named_delivery(tmp_path: Path, op: str) -> None:
    words = '<channel source="telegram" user="ann">deploy it</channel>'
    rows = [_queue("enqueue", words), _queue(op), user("m", words, isMeta=True)]
    assert sorted(_sent(tmp_path, *rows)) == [("observation", words), ("user_message", "deploy it")]


@pytest.mark.parametrize("delivered", [f"run{_REM}", "run"])
def test_queued_reminder_appears_once(tmp_path: Path, delivered: str) -> None:
    rows = [_queue("enqueue", f"run{_REM}"), _queue("remove", f"run{_REM}")]
    sent = _sent(tmp_path, *rows, _queued(delivered, origin={"kind": "human"}))
    assert sorted(sent) == [("observation", _REM), ("user_message", "run")]


@pytest.mark.parametrize(
    ("copy", "prompt", "sources"),
    [
        (_REM + "\nrun", _REM + "\nrun", ["a1"]),
        ("run\n" + _REM, [_text("run"), _text(_REM)], ["a1"]),
        ("run\n" + _REM, "run\n" + _REM, ["a1"]),
        ("run\n" + _REM, "run", ["queue-operation:s:1"]),
        ("run" + _REM * 2, "run" + _REM, ["queue-operation:s:1", "a1"]),
        (_REM + "run" + _REM, [_text(_REM), _text("run")], ["queue-operation:s:1", "a1"]),
    ],
)
def test_identified_delivery_counts_each_reminder_once(
    tmp_path: Path, copy: str, prompt: str | list[Row], sources: list[str]
) -> None:
    """A split-off reminder can still occur in the raw text of the speech part."""
    rows = [_queue("enqueue", copy), _queue("remove", copy) | _EXIT_IDS]
    rows.append(_queued(prompt, origin={"kind": "human"}, **_DELIVERY_IDS))
    items = list(claude_units(_write(tmp_path, *rows)))
    assert [i.body for i in items if i.kind == "user_message"] == ["run"]
    assert [(i.source.uuid, i.text) for i in items if i.kind == "observation"] == [
        (source, _REM) for source in sources
    ]


@pytest.mark.parametrize("ids", [{}, _EXIT_IDS])
@pytest.mark.parametrize("copy", ["run now", _COMMAND + "\nrun", _SHELL + "\nrun"])
def test_whole_system_match_retains_missing_reminders(tmp_path: Path, ids: Row, copy: str) -> None:
    """A system observation accounts only for the occurrences it contains."""
    queued = _REM + copy + _REM
    for suffix in ("", _REM):
        body = "  ".join(copy.split()) + suffix
        rows = [_queue("enqueue", queued), _queue("remove", queued) | ids]
        rows.append(_queued(body, isMeta=True, **(_DELIVERY_IDS if ids else {})))
        assert _sent(tmp_path, *rows) == [
            *[("observation", _REM)] * (1 if suffix else 2),
            ("observation", body),
        ]


def test_batch_shares_one_reminder_across_senders(tmp_path: Path) -> None:
    """Two copies may claim the same record, but only one can claim its reminder."""
    first = '<channel source="demo" user="A">first</channel>'
    second = '<channel source="demo" user="B">second</channel>'
    rows = [
        _queue("enqueue", _REM + first),
        _queue("enqueue", _REM + second),
        _queue("dequeue"),
        _queue("dequeue"),
        _queued([_text(_REM), _text(first + second)], origin={"kind": "channel"}),
    ]
    items = list(claude_units(_write(tmp_path, *rows)))
    assert [i.body for i in items if i.kind == "user_message"] == ["first", "second"]
    assert [(i.source.uuid, i.text) for i in items if i.kind == "observation"] == [
        ("queue-operation:s:1", _REM),
        ("a1", _REM),
    ]


@pytest.mark.parametrize("ids", [{}, _EXIT_IDS])
@pytest.mark.parametrize("system", [False, True])
def test_reminder_only_copy_needs_the_entire_delivery(
    tmp_path: Path, ids: Row, system: bool
) -> None:
    """Separate text blocks may carry the complete sequence of reminders."""
    notes = _REM * 2
    rows = [_queue("enqueue", notes), _queue("remove", notes) | ids]
    delivery = _queued([_text(_REM), _text(_REM)], isMeta=system, **(_DELIVERY_IDS if ids else {}))
    expected = [_REM + "\n" + _REM] if system else [_REM, _REM]
    assert _sent(tmp_path, *rows, delivery) == [("observation", note) for note in expected]


@pytest.mark.parametrize(
    "delivery",
    [_queued(_REM, delivery_id="other"), _queued(_REM + "run"), _queued(_REM * 2)],
)
def test_unmatched_reminder_only_copy_survives(tmp_path: Path, delivery: Row) -> None:
    """Neither a conflicting identifier nor a partial text match explains the copy."""
    rows = [_queue("enqueue", _REM), _queue("remove", _REM) | _EXIT_IDS, delivery]
    first = next(claude_units(_write(tmp_path, *rows)))
    assert first.kind == "observation" and first.source.uuid == "queue-operation:s:1"
    assert first.text == _REM


@pytest.mark.parametrize("system", [False, True])
def test_earlier_reminder_cannot_explain_a_later_copy(tmp_path: Path, system: bool) -> None:
    """Reminder-only copies need a later record even with the same identifiers."""
    rows = [
        _queued(_REM, isMeta=system, **_DELIVERY_IDS),
        _queue("enqueue", _REM),
        _queue("remove", _REM) | _EXIT_IDS,
    ]
    assert _sent(tmp_path, *rows) == [("observation", _REM)] * 2


def test_reminders_from_another_record_cannot_cancel_a_queue_note(tmp_path: Path) -> None:
    """The repeated reminder belongs to two different submissions."""
    rows = [
        _queue("enqueue", "run" + _REM),
        _queue("remove"),
        _queued("run"),
        user("b", _REM + "next"),
    ]
    items = list(claude_units(_write(tmp_path, *rows)))
    assert [i.source.uuid for i in items if i.kind == "observation"] == ["queue-operation:s:1", "b"]


def test_last_prompt_across_forks(tmp_path: Path) -> None:
    def prompt(session: str, text: str) -> Row:
        return {"type": "last-prompt", "sessionId": session, "lastPrompt": text}

    rows = [
        prompt("child", "a b"),
        prompt("parent", "novel"),
        prompt("child", "novel"),
        user("u", "ab", sessionId="parent"),
    ]
    assert [
        (i.source.session, i.body)
        for i in claude_units(_write(tmp_path, *rows))
        if i.kind == "user_message"
    ] == [("parent", "novel"), ("parent", "ab")]


@pytest.mark.parametrize(
    "text",
    [
        "<div>x</div> fix this",
        "<command-args>foo",
        "<task-notification> is this a marker?",
        "<bash-input> is what tag?",
        "<command-name>/one</command-name><command-name>/two</command-name>",
        '<channel source="a" source="b">quoted</channel>',
        "fix <system-reminder>middle</system-reminder> now",
    ],
)
@pytest.mark.parametrize("source", ["queue", "human", "attachment", "queued-user"])
def test_typed_markup_is_literal(tmp_path: Path, source: str, text: str) -> None:
    row = {
        "queue": _queue("enqueue", text),
        "human": user("u", text, origin={"kind": "human"}),
        "attachment": _queued(text),
        "queued-user": user("u", text, promptSource="queued"),
    }[source]
    (item,) = claude_units(_write(tmp_path, row))
    assert item.kind == "user_message" and item.body == text
    if "middle" not in text:
        with pytest.raises(ValueError):
            list(claude_units(_write(tmp_path, user("u", text))))


def test_ambiguous_channel_in_queue_is_literal(tmp_path: Path) -> None:
    text = '<channel source="a">is this complete?'
    (item,) = claude_units(_write(tmp_path, _queue("enqueue", text)))
    assert item.kind == "user_message" and item.body == text and item.relay is None


def test_only_outer_reminders_are_extracted(tmp_path: Path) -> None:
    def reminder(s: str) -> str:
        return f"<system-reminder>{s}</system-reminder>"

    body = "check " + reminder("inline") + " now"
    row = _queued(reminder("before") + body + reminder("after"))
    items = list(claude_units(_write(tmp_path, row)))
    assert [i.body for i in items if i.kind == "user_message"] == [body]
    assert [i.text for i in items if i.kind == "observation"] == [
        reminder("before"),
        reminder("after"),
    ]


@pytest.mark.parametrize(
    "row",
    [
        _attachment("nested_memory", displayPath="two words"),
        _attachment("edited_text_file", displayPath="two words", filename="two words"),
        {"type": "frame-link", "path": "two words"},
        user("u", "x", permissionMode="dontAsk"),
        {"type": "permission-mode", "permissionMode": "dontAsk"},
        _assistant(_text("abc"), attributionAgent="two words"),
    ],
)
def test_labels_and_permission_modes(row: Row) -> None:
    assert not unclassified(row)


def test_missing_environment_snapshot(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"attachment:environment\.snapshot"):
        list(claude_units(_write(tmp_path, _attachment("environment"))))


@pytest.mark.parametrize(
    "summary",
    [
        user("summary", "recap", isCompactSummary=True),
        _system("away_summary", "summary", content="recap"),
    ],
)
@pytest.mark.parametrize(
    "prior", [None, user("u", "hello"), _assistant(_text("reply")), _call("Read", file_path="p")]
)
def test_history_requires_speech_or_call(tmp_path: Path, summary: Row, prior: Row | None) -> None:
    rows = [
        _system("compact_boundary", content="boundary"),
        _attachment("date", date="today"),
        _attachment("plan_mode", "m"),
        {"type": "permission-mode", "sessionId": "s", "permissionMode": "auto"},
    ]
    if prior:
        rows.append(prior)
    items = claude_units(_write(tmp_path, *rows, summary))
    assert any(i.source.uuid == "summary" for i in items) == (prior is None)


@pytest.mark.parametrize(
    ("text", "feedback", "answers", "expected"),
    [
        ("output includes retry", "retry", {}, ["retry"]),
        (_REJECT + "retry", "retry", {}, ["retry"]),
        ("output", "retry", {"Q": "retry"}, ["问题：Q\n回答：retry"]),
        (
            _REJECT + 'The user wants to clarify this.\n- "Q"\n  (No answer provided)',
            'The user wants to clarify this.\n- "Q"\n  (No answer provided)',
            {},
            [],
        ),
    ],
)
def test_feedback_is_independent_of_tool_output(
    tmp_path: Path, text: str, feedback: str, answers: Row, expected: list[str]
) -> None:
    row = _result(
        text,
        is_error=text.startswith(_REJECT),
        userFeedback=feedback,
        toolUseResult={"answers": answers},
    )
    assert [
        i.body for i in claude_units(_write(tmp_path, row)) if i.kind == "user_message"
    ] == expected


@pytest.mark.parametrize(
    "tail", ["", "\n\nNote: The user's next message may contain a correction or preference."]
)
def test_user_note_survives_rejection(tmp_path: Path, tail: str) -> None:
    body = "wait\n\nNote: keep this"
    signal, words = claude_units(_write(tmp_path, _result(_REJECT + body + tail, is_error=True)))
    assert words.kind == "user_message" and words.body == body
    assert (
        signal.kind == "user_signal"
        and "keep this" not in signal.text
        and signal.text.endswith(tail)
    )


@pytest.mark.parametrize("body", ["", "alpha\nbeta"])
def test_file_framing_has_its_own_history(tmp_path: Path, body: str) -> None:
    def file(key: str, path: str, intro: str) -> Row:
        numbered = "\n  1→alpha\n  2→beta" if body else ""
        return _attachment("file", key, filename=path, content=body) | {
            "rendered": [{"content": intro + " " + path + numbered}]
        }

    rows = [
        file("one", "x", "Opened 1"),
        file("two", "x", "Opened 2"),
        file("three", "x", "Updated 3"),
        file("four", "x", "Updated 4"),
    ]
    events = [i.text for i in claude_units(_write(tmp_path, *rows)) if i.kind == "observation"]
    assert len(events) == 4 and "Opened" not in events[1]
    assert "Updated 3" in events[2] and "Updated" not in events[3]
    assert all("one" in t and "alpha" not in t for t in events[1:])


def test_environment_new_lines_and_headings(tmp_path: Path) -> None:
    def env(key: str, text: str) -> Row:
        return _attachment(
            "environment", key, snapshot={"cwd": "/" + key, "workingDirectory": "/" + key}
        ) | {"rendered": [{"content": text}]}

    rows = [
        env("a", "## Host\nPath /a\nLinux"),
        env("b", "## Host\nPath /b\nLinux\nExtra"),
        env("c", "## New heading\nPath /c\nExtra"),
    ]
    assert [i.text for i in claude_units(_write(tmp_path, *rows)) if i.kind == "observation"] == [
        "## Host\nPath /a\nLinux",
        "Extra",
    ]


def test_environment_masks_both_directories_in_a_move(tmp_path: Path) -> None:
    def move(previous: str, current: str) -> Row:
        return _attachment(
            "environment",
            current,
            snapshot={"workingDirectory": current},
            changes=[{"field": "workingDirectory", "from": previous}],
        ) | {"cwd": current, "rendered": [{"content": f"Moved from {previous} to {current}"}]}

    (item,) = claude_units(_write(tmp_path, move("/a", "/b"), move("/b", "/c")))
    assert item.kind == "observation" and item.text == "Moved from /a to /b"


@pytest.mark.parametrize("field", ["description", "activeForm"])
def test_task_details_are_checked_without_rendering(tmp_path: Path, field: str) -> None:
    task = {"subject": "alpha", "description": "details", "activeForm": "busy"}
    rows = [
        _call("TaskCreate", **task),
        _attachment("task_reminder", "first", content=[task]),
        _attachment("task_reminder", "second", content=[task | {field: "new wording"}]),
        _attachment("task_reminder", "third", content=[task | {field: "new wording"}]),
    ]
    _, item = claude_units(_write(tmp_path, *rows))
    assert item.kind == "observation" and "new wording" in item.text


@pytest.mark.parametrize("included", [True, False])
def test_report_note_on_queued_notification(tmp_path: Path, included: bool) -> None:
    body = "ready" + (" with note" if included else "")
    row = _queued(
        body, origin={"kind": "task-notification"}, reportPointer={"note": "note", "flagged": False}
    )
    notices = [
        i.text
        for i in claude_units(_write(tmp_path, row))
        if i.kind == "observation" and i.origin == "task_notification"
    ]
    assert notices == ([body] if included else [body, "note"])


@pytest.mark.parametrize(
    ("order", "ids"),
    [("tt", ["0", "1"]), ("stt", ["0", "2"]), ("tst", ["0", "2"]), ("sstt", ["0", "3"])],
)
def test_status_only_excuses_one_typed_goal(tmp_path: Path, order: str, ids: list[str]) -> None:
    rows = [
        user(str(i), "<command-name>/goal</command-name><command-args>ship</command-args>")
        if k == "t"
        else _attachment("goal_status", str(i), condition="ship", met=False, sentinel=True)
        for i, k in enumerate(order)
    ]
    assert [
        i.source.uuid
        for i in claude_units(_write(tmp_path, *rows, rows[-1]))
        if i.kind == "user_message"
    ] == ids


def test_many_pending_identical_texts() -> None:
    ledger = Ledger()
    n = 2000
    speech = Part(kind="speech", body="next", raw="next")
    start = perf_counter()
    for i in range(n):
        ledger.operation((i, 0), _queue("enqueue", "next"))
    for i in range(n):
        ledger.operation((i + n, 0), _queue("dequeue"))
        ledger.delivery((i + 2 * n, 0), speech, {})
    ledger.resolve()
    assert len(ledger.matched) == n and not ledger.fallback
    assert perf_counter() - start < 2


@pytest.mark.parametrize("identified", [False, True])
def test_many_distinct_pending_texts(identified: bool) -> None:
    """Reverse order forces positional exits to look beyond the oldest entry."""
    ledger = Ledger()
    n = 3000
    for i in range(n):
        ledger.operation((i, 0), _queue("enqueue", str(i)))
    for i in range(n):
        words = str(n - i - 1)
        ids = {"deliveryId": words} if identified else {}
        ledger.operation((n + i, 0), _queue("remove") | ids)
        delivery = Part(kind="speech", raw=words, body=words)
        ledger.delivery((2 * n + i, 0), delivery, {"delivery_id": words})
    start = perf_counter()
    ledger.resolve()
    assert len(ledger.matched) == n and not ledger.fallback
    assert perf_counter() - start < 2


def test_repeated_conflicting_identifiers() -> None:
    """Unrelated deliveries with identical words must not be rescanned at every exit."""
    ledger = Ledger()
    n = 3000
    speech = Part(kind="speech", raw="run", body="run")
    for i in range(n):
        ledger.operation((i, 0), _queue("remove", "run") | {"deliveryId": "missing"})
        ledger.delivery((n + i, 0), speech, {"delivery_id": "other"})
    start = perf_counter()
    ledger.resolve()
    assert len(ledger.fallback) == n and not ledger.matched
    assert perf_counter() - start < 2
