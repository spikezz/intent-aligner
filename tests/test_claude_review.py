"""Synthetic regressions for subagent provenance and transcript repeats."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Any

import pytest

from intent_aligner.claude_queue import Ledger
from intent_aligner.claude_schema import conversation_payload, unclassified
from intent_aligner.claude_speech import Part
from intent_aligner.units import claude_units
from tests.test_claude_capture import _REJECT, _assistant, _call, _queue, _result, _text
from tests.test_units import _attachment, _queued, _system, _write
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


def test_later_user_delivery_has_priority() -> None:
    ledger = Ledger()
    ledger.operation((0, 0), _queue("enqueue", "run"))
    ledger.operation((1, 0), _queue("dequeue"))
    ledger.delivery((2, 0), Part(kind="scheduled", body="run", raw="run"), {})
    ledger.delivery((3, 0), Part(kind="speech", body="run", raw="run"), {})
    ledger.resolve()
    assert ledger.matched == {(3, 0)} and not ledger.fallback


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
