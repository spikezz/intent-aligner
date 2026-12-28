"""Synthetic Claude transcripts covering attribution, lookahead and preservation."""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from intent_aligner import claude, corpus, turns
from intent_aligner.claude_schema import conversation_payload, unclassified
from intent_aligner.jsonl import Record, read_jsonl
from intent_aligner.merge import Source, merge
from intent_aligner.parts import record_line, write_part
from intent_aligner.seeds import SessionSeed
from intent_aligner.units import (
    AIText,
    AIThinking,
    Observation,
    Relay,
    SystemRules,
    ToolCall,
    UserMessage,
    UserSignal,
    claude_units,
    speaker_label,
    thinking_before,
)
from intent_aligner.window import Digests, raw_text, round_entry
from tests.test_units import _attachment, _claude_user, _queued, _system, _texts, _write

type Row = dict[str, Any]


def _assistant(*blocks: Row, uuid: str = "a", model: str = "demo", **fields: Any) -> Row:
    return {
        **_claude_user(uuid, ""),
        "type": "assistant",
        "message": {"model": model, "content": list(blocks)},
        **fields,
    }


def _call(name: str, **args: Any) -> Row:
    return _assistant({"type": "tool_use", "id": "tx", "name": name, "input": args})


def _result(text: str, *, is_error: bool = False, **fields: Any) -> Row:
    return _claude_user(
        "r",
        [
            {
                "type": "tool_result",
                "tool_use_id": "tx",
                "content": text,
                "is_error": is_error,
            }
        ],
        **fields,
    )


def _text(text: str) -> Row:
    return {"type": "text", "text": text}


def _thinking(text: str) -> Row:
    return {"type": "thinking", "thinking": text, "signature": "opaque"}


def _queue(op: str, text: str = "") -> Row:
    return {"type": "queue-operation", "sessionId": "s", "operation": op, "content": text}


_ACCEPT = {"source": "user_temporary", "decision": "accept"}


def test_answers_are_verbatim_and_the_result_stays_paired(tmp_path: Path) -> None:
    reply = _result(
        "rendered answers",
        toolUseResult={"answers": {"A?": 'X\n"Y"', "B?": "Z"}},
        permissionDecision=_ACCEPT,
    )
    _, ack, answer = claude_units(_write(tmp_path, _call("AskUserQuestion"), reply))
    assert isinstance(ack, Observation) and ack.tool_use_id == "tx"
    assert ack.text == "rendered answers"
    assert (
        isinstance(answer, UserMessage)
        and answer.body == '问题：A?\n回答：X\n"Y"\n\n问题：B?\n回答：Z'
    )


def test_legacy_question_without_answers_preserves_result(tmp_path: Path) -> None:
    _, reply = claude_units(
        _write(
            tmp_path, _call("AskUserQuestion"), _result("incomplete", permissionDecision=_ACCEPT)
        )
    )
    assert isinstance(reply, Observation) and reply.text == "incomplete"


_REJECT = (
    "The user doesn't want to proceed with this tool use. The following is what the user said:\n"
)


@pytest.mark.parametrize(
    "suffix", ["", "\n\nNote: The user's next message may contain a correction or preference."]
)
def test_rejection_words_leave_the_template(tmp_path: Path, suffix: str) -> None:
    signal, words = claude_units(
        _write(tmp_path, _result(_REJECT + "wait\nhere" + suffix, is_error=True))
    )
    assert isinstance(signal, UserSignal) and signal.signal == "rejection"
    assert "wait" not in signal.text and suffix.strip() in signal.text
    assert isinstance(words, UserMessage) and words.body == "wait\nhere"


def test_partial_clarification_only_moves_supplied_answers(tmp_path: Path) -> None:
    template = 'The user wants to clarify these questions.\n- "Color?"\n  Answer: blue\n- "Shape?"\n  (No answer provided)'
    signal, words = claude_units(_write(tmp_path, _result(_REJECT + template, is_error=True)))
    assert isinstance(signal, UserSignal) and "blue" not in signal.text
    assert isinstance(words, UserMessage) and words.body == "问题：Color?\n回答：blue"


@pytest.mark.parametrize(
    ("text", "flags", "signal"),
    [
        ("User denied this tool use.", {}, "rejection"),
        (_REJECT, {"toolDenialKind": "cancelled"}, "interrupt"),
        (_REJECT, {"interruptedBySendNow": True}, "interrupt"),
        ("Claude in Chrome tool call aborted", {"toolDenialKind": "interrupted"}, "interrupt"),
        ("Interrupted by classifier", {"toolDenialKind": "interrupted"}, None),
        ("Claude in Chrome tool call aborted", {}, None),
    ],
)
def test_interrupt_conditions(tmp_path: Path, text: str, flags: Row, signal: str | None) -> None:
    (item,) = claude_units(_write(tmp_path, _result(text, is_error=True, **flags)))
    if signal:
        assert isinstance(item, UserSignal) and item.signal == signal and item.tool_use_id == "tx"
    else:
        assert isinstance(item, Observation)


@pytest.mark.parametrize("queued", [True, False])
def test_bash_abort_depends_on_next_user_input(tmp_path: Path, queued: bool) -> None:
    abort = _result(
        "Error: Command was aborted before completion", toolUseResult={"interrupted": True}
    )
    prompt = _claude_user("next", "go", promptSource="queued" if queued else "typed")
    _, item, _, speech = claude_units(
        _write(tmp_path, _call("Bash"), abort, _attachment("date", date="Monday"), prompt)
    )
    assert isinstance(item, UserSignal if queued else Observation)
    assert isinstance(speech, UserMessage) and speech.queued == queued


def test_stopped_call_and_harness_marker_are_one_interrupt(tmp_path: Path) -> None:
    result = _result(_REJECT, toolCallEnded="stopped_during_run")
    marker = _claude_user("m", [_text("[Request interrupted by user]")])
    (signal,) = claude_units(_write(tmp_path, result, marker))
    assert (
        isinstance(signal, UserSignal)
        and signal.signal == "interrupt"
        and signal.tool_use_id == "tx"
    )


@pytest.mark.parametrize("plan", [False, True])
def test_explicit_approval_is_alongside_the_tool_result(tmp_path: Path, plan: bool) -> None:
    call = _call("ExitPlanMode", plan="build") if plan else _call("Write")
    result = (
        _result("User has approved your plan.", toolUseResult={"plan": "build"})
        if plan
        else _result("saved", permissionDecision=_ACCEPT)
    )
    _, signal, obs = claude_units(_write(tmp_path, call, result))
    assert (
        isinstance(signal, UserSignal)
        and signal.signal == "approval"
        and signal.tool_use_id == "tx"
    )
    assert isinstance(obs, Observation) and obs.tool_use_id == "tx"


def test_config_accept_is_automatic(tmp_path: Path) -> None:
    (obs,) = claude_units(
        _write(
            tmp_path, _result("ok", permissionDecision={"source": "config", "decision": "accept"})
        )
    )
    assert isinstance(obs, Observation)


@pytest.mark.parametrize("system", [False, True])
def test_command_and_clean_output(tmp_path: Path, system: bool) -> None:
    def command(key: str, text: str) -> Row:
        return _system("local_command", key, content=text) if system else _claude_user(key, text)

    path = _write(
        tmp_path,
        command("a", "<command-name>/style</command-name><command-args>small</command-args>"),
        command("b", "<local-command-stdout>\x1b[31mred\x1b[0m</local-command-stdout>"),
        command("c", "<local-command-stdout> </local-command-stdout>"),
    )
    assert _texts(list(claude_units(path))) == [
        ("user_message", "/style small"),
        ("observation", "red"),
    ]


def test_unknown_command_and_last_prompt(tmp_path: Path) -> None:
    shell = {"type": "last-prompt", "sessionId": "s", "lastPrompt": "! whoami"}
    path = _write(
        tmp_path,
        _system("informational", "a", content="Unknown command: /demo"),
        _system("informational", "b", content="Args from unknown skill: hi"),
        shell,
        shell,
        {**shell, "lastPrompt": "! pwd"},
        _claude_user("c", "<bash-input>pwd</bash-input>"),
    )
    assert _texts(list(claude_units(path))) == [
        ("user_message", "/demo hi"),
        ("user_message", "! whoami"),
        ("user_message", "<bash-input>pwd</bash-input>"),
    ]


@pytest.mark.parametrize("op", ["remove", "dequeue", "popAll"])
def test_queue_fallback_is_addressable_across_parts(tmp_path: Path, op: str) -> None:
    path = _write(tmp_path, _queue("enqueue", "line"), _queue(op), name="claude-demo.jsonl")
    (item,) = claude_units(path)
    assert isinstance(item, UserMessage) and item.queued and item.delivered == (op == "remove")
    assert ("AI 未收到" in round_entry(item, Digests())) == (op != "remove")
    assert record_line(path, item.source.uuid) == (1 if op == "remove" else 0)
    part = write_part(
        path, 1 if op == "remove" else 0, None, item.source.uuid, tmp_path / "part", None, "test"
    )
    assert list(claude_units(part)) == [item] and record_line(part, item.source.uuid) == 0


def test_host_prompt_preserves_all_text_in_one_system_observation(tmp_path: Path) -> None:
    reminder = "<system-reminder>context</system-reminder>"
    prompt = _claude_user("h", [_text(reminder), _text("resume")], hostSaysNotTyped=True)

    (item,) = claude_units(_write(tmp_path, prompt))

    assert isinstance(item, Observation) and item.origin == "system"
    assert (
        item.text
        == f"Message from the host application, not typed by a person:\n{reminder}\nresume"
    )


@pytest.mark.parametrize(
    "fields",
    [
        {"hostSaysNotTyped": True, "origin": {"kind": "human"}},
        {"hostSaysNotTyped": True, "origin": {"kind": "channel"}},
        {"hostSaysNotTyped": False},
    ],
)
def test_host_flag_preserves_user_authorship(tmp_path: Path, fields: Row) -> None:
    (item,) = claude_units(_write(tmp_path, _claude_user("u", "hello", **fields)))

    assert isinstance(item, UserMessage) and item.body == "hello"


@pytest.mark.parametrize("operations", [("enqueue", "dequeue"), ("enqueue",)])
def test_host_delivery_consumes_the_enqueue(tmp_path: Path, operations: tuple[str, ...]) -> None:
    path = _write(
        tmp_path,
        *(_queue(op, "resume") for op in operations),
        _claude_user("h", "resume", hostSaysNotTyped=True),
    )

    (item,) = claude_units(path)

    assert isinstance(item, Observation) and item.origin == "system"
    assert item.source.uuid == "h"
    assert item.text == "Message from the host application, not typed by a person:\nresume"


_COMMAND_ROW = "<command-name>/foo</command-name><command-args>a</command-args>"


@pytest.mark.parametrize(
    ("typed", "recorded"),
    [
        ("resume", "resume"),
        ("/compact", "/compact"),
        ("/foo a", _COMMAND_ROW),
        ("!ls", "<bash-input>ls</bash-input>"),
        ("resume", "<system-reminder>ctx</system-reminder>\nresume"),
        ("resume", "resume\n<system-reminder>ctx</system-reminder>"),
        ("<task>go</task>", "<task>go</task>"),
        ("/goal ship it", "/goal ship it"),
    ],
)
def test_echoes_of_a_host_prompt_are_not_the_users(
    tmp_path: Path, typed: str, recorded: str
) -> None:
    path = _write(
        tmp_path,
        _queue("enqueue", typed),
        _queue("dequeue"),
        _claude_user("h", recorded, hostSaysNotTyped=True),
        {"type": "last-prompt", "sessionId": "s", "lastPrompt": typed},
    )

    (item,) = claude_units(path)

    assert isinstance(item, Observation) and item.source.uuid == "h"


@pytest.mark.parametrize("status_first", [True, False])
def test_the_status_of_a_host_goal_is_not_the_users(tmp_path: Path, status_first: bool) -> None:
    goal = _claude_user("h", "/goal ship it", hostSaysNotTyped=True)
    status = _attachment("goal_status", uuid="g", condition="ship it", met=False, sentinel=True)

    rows = (status, goal) if status_first else (goal, status)

    items = list(claude_units(_write(tmp_path, *rows)))

    assert [item.source.uuid for item in items] == ["h"] and isinstance(items[0], Observation)


def test_image_source_after_a_host_prompt_raises(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        _claude_user("u", "look"),
        _claude_user("h", "resume", hostSaysNotTyped=True, parentUuid="u"),
        _claude_user("i", "[Image: source: /demo.png]", isMeta=True, parentUuid="h"),
    )

    with pytest.raises(ValueError, match="follows no user message"):
        list(claude_units(path))


@pytest.mark.parametrize("origin", [None, "human", "channel"])
@pytest.mark.parametrize(
    ("marks", "host"),
    [
        ("hostSaysNotTyped", True),
        ("appContinue", True),
        ("textNotTyped", True),
        ("mayNotBeTyped", False),
        ("mayBeFromLink", False),
        ("textNotTyped mayNotBeTyped", False),
        ("appContinue hostSaysNotTyped", True),
    ],
)
def test_prompt_marks(tmp_path: Path, marks: str, host: bool, origin: str | None) -> None:
    """Explicit senders take precedence over the app's input flags."""
    row = _claude_user("u", "go", **dict.fromkeys(marks.split(), True))
    if origin:
        row["origin"] = {"kind": origin}
    path = _write(tmp_path, _queue("enqueue", "go"), _queue("dequeue"), row)
    (item,) = claude_units(path)
    if host and not origin:
        assert isinstance(item, Observation) and item.origin == "system"
        assert item.text == "Message from the host application, not typed by a person:\ngo"
    else:
        assert isinstance(item, UserMessage) and item.body == "go"


def _span(author: str, start: int, end: int, block: int = 0) -> Row:
    return {"author": author, "block": block, "from": start, "to": end, "sum": "hash"}


_APP = "Text in the user's message written by the app:\n"
_OTHER = "Text in the user's message written by someone else:\n"


@pytest.mark.parametrize("author, prefix", [("app", _APP), ("other", _OTHER), ("pressed", "")])
def test_author_whole_block(tmp_path: Path, author: str, prefix: str) -> None:
    """Surrounding spaces alone do not leave a user message behind."""
    row = _claude_user("u", [_text(" go ")], textAuthors=[_span(author, 1, 3)])
    (item,) = claude_units(_write(tmp_path, row))
    if prefix:
        assert isinstance(item, Observation) and item.origin == "system"
        assert item.text == prefix + "go"
    else:
        assert isinstance(item, UserMessage) and item.body == " go "


def test_author_spans_in_reading_order(tmp_path: Path) -> None:
    """Block numbers include images and spans may arrive out of order."""
    reminder = "<system-reminder>ctx</system-reminder>"
    blocks = [_text(reminder), _text("intro"), {"type": "image"}, _text("see A and B.")]
    spans = [_span("other", 10, 11, 3), _span("app", 0, 5, 1), _span("app", 4, 5, 3)]
    row = _claude_user("u", blocks, origin={"kind": "human"}, textAuthors=spans)
    assert _texts(list(claude_units(_write(tmp_path, row)))) == [
        ("observation", reminder),
        ("observation", _APP + "intro"),
        ("user_message", "see [text by the app] and [text by someone else]."),
        ("observation", _APP + "A"),
        ("observation", _OTHER + "B"),
    ]


@pytest.mark.parametrize("queued", [False, True])
def test_author_delivery_and_echoes(tmp_path: Path, queued: bool) -> None:
    """Only the full submission consumes a queue entry, and both readings are known."""
    full, kept = "read this now", "read [text by someone else] now"
    spans = [_span("other", 5, 9)]
    row = _queued(full, textAuthors=spans) if queued else _claude_user("u", full, textAuthors=spans)
    path = _write(
        tmp_path,
        _queue("enqueue", full),
        _queue("dequeue"),
        row,
        *({"type": "last-prompt", "sessionId": "s", "lastPrompt": s} for s in (full, kept)),
    )
    message, note = claude_units(path)
    assert isinstance(message, UserMessage) and message.body == kept and message.queued == queued
    assert (
        isinstance(note, Observation) and note.origin == "system" and note.text == _OTHER + "this"
    )
    assert list(turns.human_prompts(path)) == [message]


def test_author_delivery_consumed_once(tmp_path: Path) -> None:
    """A separate enqueue matching the placeholder is still undelivered."""
    full, kept = "see it", "see [text by the app]"
    row = _claude_user("u", full, textAuthors=[_span("app", 4, 6)])
    path = _write(tmp_path, _queue("enqueue", full), _queue("enqueue", kept), row)
    draft, message, _ = claude_units(path)
    assert isinstance(draft, UserMessage) and draft.body == kept and not draft.delivered
    assert isinstance(message, UserMessage) and message.body == kept and message.delivered


@pytest.mark.parametrize("first", [True, False])
def test_author_goal_status(tmp_path: Path, first: bool) -> None:
    """The status can repeat the goal on either side without consuming another draft."""
    full = "/goal ship it"
    goal = _claude_user("u", full, textAuthors=[_span("app", 11, 13)])
    status = _attachment("goal_status", condition="ship it", met=False, sentinel=True)
    rows = (status, goal) if first else (goal, status)
    path = _write(tmp_path, _queue("enqueue", full), _queue("enqueue", full), *rows)
    draft, *items = claude_units(path)
    assert isinstance(draft, UserMessage) and draft.body == full and not draft.delivered
    assert _texts(items) == [
        ("user_message", "/goal ship [text by the app]"),
        ("observation", _APP + "it"),
    ]


def test_author_image_source(tmp_path: Path) -> None:
    """The remaining user text owns the pasted image."""
    row = _claude_user("u", "see it", textAuthors=[_span("app", 4, 6)])
    image = _claude_user("i", "[Image: source: /demo.png]", isMeta=True, parentUuid="u")
    message, _ = claude_units(_write(tmp_path, row, image))
    assert isinstance(message, UserMessage) and message.images == ("/demo.png",)


@pytest.mark.parametrize(
    "text, end, expected",
    [
        ("你好世界", 12, "你好世界"),
        ("你好世界", 4, "你好世界"),
        ("你好啊", 3, "你好啊"),
        ("😀!", 2, "😀"),
    ],
)
def test_author_offsets(tmp_path: Path, text: str, end: int, expected: str) -> None:
    """A full block resolves conflicting valid readings. A split character rules one out."""
    row = _claude_user("u", text, textAuthors=[_span("app", 0, end)])
    items = _texts(list(claude_units(_write(tmp_path, row))))
    assert items == [("observation", _APP + expected)] + (
        [] if text == expected else [("user_message", "[text by the app]!")]
    )


def test_author_unit_across_tool_results(tmp_path: Path) -> None:
    """An unambiguous later block determines the unit for the entire record."""
    row = _result("output", textAuthors=[_span("other", 0, 3), _span("app", 0, 6, 2)])
    content = row["message"]["content"]
    content.insert(0, _text("你好世界"))
    content.append(_text("再见"))
    assert _texts(list(claude_units(_write(tmp_path, row)))) == [
        ("observation", _OTHER + "你"),
        ("user_message", "[text by someone else]好世界"),
        ("observation", "output"),
        ("observation", _APP + "再见"),
    ]


def test_author_inconsistent_units(tmp_path: Path) -> None:
    """The first block requires bytes and the second requires UTF-16."""
    spans = [_span("app", 0, 6), _span("other", 0, 2, 1)]
    row = _attachment("queued_command", prompt=[_text("再见"), _text("😀")], textAuthors=spans)
    with pytest.raises(ValueError, match=r"out of range|offset unit"):
        list(claude_units(_write(tmp_path, row)))


@pytest.mark.parametrize(
    "spans, error",
    [
        ([_span("app", 0, 3)], "ambiguous"),
        ([_span("other", 0, 2), _span("app", 1, 3)], "overlap"),
        ([_span("app", 0, 13)], "range"),
        ([_span("app", 0, 1, 1)], "block"),
        ([_span("unknown", 0, 1)], "author.*outside enumeration"),
        ([_span("app", 0, 1), _span("other", 1, 2) | {"future": 1}], "future.*unknown field"),
    ],
)
def test_author_invalid_spans(tmp_path: Path, spans: list[Row], error: str) -> None:
    """Reject invalid labels before attributing any words."""
    with pytest.raises(ValueError, match=error):
        list(claude_units(_write(tmp_path, _claude_user("u", "你好世界", textAuthors=spans))))


@pytest.mark.parametrize("text", [_COMMAND_ROW, "<system-reminder>ctx</system-reminder>\ngo"])
def test_author_markup(tmp_path: Path, text: str) -> None:
    """The application also labels wrappers around human input."""
    row = _claude_user("u", text)
    expected = list(claude_units(_write(tmp_path, row)))
    row["textAuthors"] = [_span("app", 0, len(text))]
    assert list(claude_units(_write(tmp_path, row))) == expected


@pytest.mark.parametrize("marked", ["host", "span"])
@pytest.mark.parametrize("order", ["esxg", "sexg", "exsg", "esg"])
@pytest.mark.parametrize("exit_op", ["dequeue", "remove"])
def test_goal_status_before_a_marked_goal(
    tmp_path: Path, marked: str, order: str, exit_op: str
) -> None:
    """The prompt takes over the delivery that its status stood in for."""
    full = "/goal ship it"
    marks = (
        {"hostSaysNotTyped": True} if marked == "host" else {"textAuthors": [_span("app", 11, 13)]}
    )
    rows = {
        "e": _queue("enqueue", full),
        "s": _attachment("goal_status", condition="ship it", met=False, sentinel=True),
        "x": _queue(exit_op),
        "g": _claude_user("u", full, **marks),
    }
    kinds = [k for k, _ in _texts(list(claude_units(_write(tmp_path, *(rows[o] for o in order)))))]
    assert kinds == (["observation"] if marked == "host" else ["user_message", "observation"])


def test_author_text_keeps_the_users_image(tmp_path: Path) -> None:
    """An image is the user's even when the app wrote all the text."""
    row = _claude_user("u", [_text("intro"), {"type": "image"}], textAuthors=[_span("app", 0, 5)])
    image = _claude_user("i", "[Image: source: /demo.png]", isMeta=True, parentUuid="u")
    note, message = claude_units(_write(tmp_path, row, image))
    assert isinstance(note, Observation) and note.text == _APP + "intro"
    assert isinstance(message, UserMessage) and message.images == ("/demo.png",)


@pytest.mark.parametrize(
    "blocks, spans",
    [
        (["A B"], [_span("app", 0, 1), _span("other", 2, 3)]),
        (["A", " \n", "B"], [_span("app", 0, 1), _span("other", 0, 1, 2)]),
        ([" \n", "A", "B"], [_span("app", 0, 1, 1), _span("other", 0, 1, 2)]),
    ],
)
def test_authors_covering_everything_leave_no_message(
    tmp_path: Path, blocks: list[str], spans: list[Row]
) -> None:
    """Placeholders and blank text are not something the user said."""
    row = _claude_user("u", [_text(b) for b in blocks], textAuthors=spans)
    assert _texts(list(claude_units(_write(tmp_path, row)))) == [
        ("observation", _APP + "A"),
        ("observation", _OTHER + "B"),
    ]


def test_adjacent_authors_before_user_text(tmp_path: Path) -> None:
    """Text by others stays ahead of the words that follow it."""
    spans = [_span("app", 0, 1), _span("other", 1, 2)]
    row = _claude_user("u", [_text("AB"), _text("go")], textAuthors=spans)
    assert _texts(list(claude_units(_write(tmp_path, row)))) == [
        ("observation", _APP + "A"),
        ("observation", _OTHER + "B"),
        ("user_message", "go"),
    ]


@pytest.mark.parametrize(
    "blocks, start, message, note",
    [
        (["/goal ship it"], 11, "/goal ship [text by the app]", "it"),
        (["ctx", "/goal ship it"], 0, "/goal ship it", "ctx"),
    ],
)
def test_author_goal_feedback_is_not_repeated(
    tmp_path: Path, blocks: list[str], start: int, message: str, note: str
) -> None:
    """Stop hook feedback names the goal without placeholders."""
    spans = [_span("app", start, start + len(note))]
    goal = _claude_user("u", [_text(b) for b in blocks], textAuthors=spans)
    status = _attachment("goal_status", condition="ship it", met=False, reason="tests fail")
    feedback = _claude_user("f", "Stop hook feedback:\n[ship it]: tests fail", isMeta=True)
    items = _texts(list(claude_units(_write(tmp_path, goal, feedback, status))))
    assert sorted(items[:2]) == [("observation", _APP + note), ("user_message", message)]
    (last,) = items[2:]
    assert last[0] == "observation" and last[1].startswith("Stop hook feedback")


@pytest.mark.parametrize("marks", [{"textNotTyped": True}, {"textAuthors": [_span("app", 0, 5)]}])
def test_marked_interrupt_is_still_a_signal(tmp_path: Path, marks: Row) -> None:
    """Claude Code writes the marker, but the person stopped the turn."""
    row = _claude_user("u", "[Request interrupted by user]", **marks)
    (item,) = claude_units(_write(tmp_path, row))
    assert isinstance(item, UserSignal) and item.signal == "interrupt"


def test_author_marks_on_a_trailing_reminder(tmp_path: Path) -> None:
    """The reminder keeps its own rule wherever it stands in the block."""
    text = "go\n<system-reminder>ctx</system-reminder>"
    row = _claude_user("u", text)
    expected = list(claude_units(_write(tmp_path, row)))
    row["textAuthors"] = [_span("app", 3, len(text))]
    assert list(claude_units(_write(tmp_path, row))) == expected


def test_app_reminder_inside_a_sentence(tmp_path: Path) -> None:
    """Only a trailing reminder has its own rule. Elsewhere the label decides."""
    reminder = "<system-reminder>c</system-reminder>"
    spans = [_span("app", 3, 3 + len(reminder))]
    row = _claude_user("u", f"go {reminder} more", origin={"kind": "human"}, textAuthors=spans)
    assert _texts(list(claude_units(_write(tmp_path, row)))) == [
        ("user_message", "go [text by the app] more"),
        ("observation", _APP + reminder),
    ]


def test_author_text_before_a_reminder(tmp_path: Path) -> None:
    """The user said nothing here, but attached an image."""
    reminder = "<system-reminder>c</system-reminder>"
    blocks = [_text(f"A\n{reminder}"), {"type": "image"}]
    row = _claude_user("u", blocks, textAuthors=[_span("app", 0, 1)])
    assert _texts(list(claude_units(_write(tmp_path, row)))) == [
        ("observation", _APP + "A"),
        ("observation", reminder),
        ("user_message", "[image]"),
    ]


@pytest.mark.parametrize("mark", ["hostSaysNotTyped", "appContinue", "textNotTyped"])
def test_host_text_after_a_tool_result(tmp_path: Path, mark: str) -> None:
    """The result is not the host's message."""
    row = _result("output", **{mark: True})
    row["message"]["content"].append(_text("go"))
    assert _texts(list(claude_units(_write(tmp_path, row)))) == [
        ("observation", "output"),
        ("observation", "Message from the host application, not typed by a person:\ngo"),
    ]


def test_ambiguous_button_text_is_harmless(tmp_path: Path) -> None:
    """Button text is the user's under either offset unit."""
    row = _claude_user("u", "你好世界", textAuthors=[_span("pressed", 0, 3)])
    (item,) = claude_units(_write(tmp_path, row))
    assert isinstance(item, UserMessage) and item.body == "你好世界"


def test_author_spans_do_not_apply_to_channel_messages(tmp_path: Path) -> None:
    """A channel wraps the sender's words itself."""
    row = _claude_user("u", "go", origin={"kind": "channel"}, textAuthors=[_span("app", 0, 2)])
    (item,) = claude_units(_write(tmp_path, row))
    assert isinstance(item, UserMessage) and item.body == "go"


def test_fifo_distinct_queued_deliveries_and_notifications(tmp_path: Path) -> None:
    task = "<task-notification>finished</task-notification>"
    path = _write(
        tmp_path,
        _queue("enqueue", "one"),
        _queue("enqueue", "two"),
        _queue("dequeue"),
        _claude_user("u", "one", promptSource="queued"),
        _queue("remove"),
        _queue("enqueue", task),
        _queue("remove"),
    )
    first, second, notification = claude_units(path)
    assert isinstance(first, UserMessage) and first.body == "one" and first.queued
    assert isinstance(second, UserMessage) and second.body == "two" and second.delivered
    assert isinstance(notification, Observation) and notification.origin == "task_notification"


def test_later_attachment_takes_priority_over_queue_copy(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        _queue("enqueue", "hi there"),
        _queue("remove"),
        _queued("hi\nthere") | {"rendered": [{"content": "harness"}]},
    )
    (item,) = claude_units(path)
    assert isinstance(item, UserMessage) and item.body == "hi\nthere" and item.queued


@pytest.mark.parametrize("as_blocks", [False, True])
def test_aside_only_merges_the_question_and_answer_in_time_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, as_blocks: bool
) -> None:
    projects = tmp_path / "projects"
    folder = projects / "sample"
    aside = folder / "demo" / "subagents"
    aside.mkdir(parents=True)

    def at(row: Row, second: int) -> Row:
        return {**row, "timestamp": f"2026-01-01T00:00:0{second}Z", "sessionId": "demo"}

    _write(
        folder,
        at(_claude_user("a", "start"), 1),
        at(_claude_user("b", "middle"), 3),
        name="demo.jsonl",
    )
    question = "<system-reminder>aside</system-reminder>Question?"
    _write(
        aside,
        at(_claude_user("old", "copy", isSidechain=True), 1),
        at(
            _claude_user("u", [_text(question)] if as_blocks else question, isSidechain=True),
            2,
        ),
        at(_assistant(_thinking("Check."), _text("Answer."), uuid="r", isSidechain=True), 4),
        at(_result("no tool"), 5),
        name="agent-aside_question-demo.jsonl",
    )
    monkeypatch.setattr(claude, "CLAUDE_PROJECTS", projects)
    monkeypatch.setattr(corpus, "TOOL_ROOT", tmp_path)
    index = corpus.build(
        [SessionSeed(platform="claude", session="demo", intent_start=datetime(2026, 1, 1))],
        tmp_path / "corpus",
    )
    assert _texts(list(claude_units(tmp_path / index.conversations[0].merged_file))) == [
        ("user_message", "start"),
        ("user_message", "Question?"),
        ("user_message", "middle"),
        ("ai_thinking", "Check."),
        ("ai_text", "Answer."),
    ]


def test_synthetic_replies_errors_and_filler(tmp_path: Path) -> None:
    replies = [
        _assistant(_text(t), uuid=str(i), model="<synthetic>", isApiErrorMessage=i == 2)
        for i, t in enumerate(("fragment", "No response requested.", "error"))
    ]
    partial, filler, error = claude_units(_write(tmp_path, *replies))
    assert (
        isinstance(partial, AIText)
        and isinstance(filler, Observation)
        and isinstance(error, Observation)
    )


@pytest.mark.parametrize("tool", ["CronCreate", "ScheduleWakeup"])
def test_only_a_preceding_matching_schedule_is_cited(tmp_path: Path, tool: str) -> None:
    path = _write(
        tmp_path,
        _claude_user("u", "wake", isMeta=True),
        _call(tool, prompt="wake"),
        _claude_user("v", "wake", isMeta=True),
    )
    before, _, after = claude_units(path)
    assert isinstance(before, Observation) and before.text == "wake"
    assert isinstance(after, Observation) and "tx" in after.text and "wake" not in after.text


def test_compaction_carries_a_scheduled_reference(tmp_path: Path) -> None:
    carry = _attachment("session_cron_carry", "b", tasks=[], wakeup={"prompt": "make tea"})
    _, note = claude_units(_write(tmp_path, _call("ScheduleWakeup", prompt="make tea"), carry))
    assert isinstance(note, Observation) and "tx" in note.text and "make tea" not in note.text


def test_thinking_in_place_and_parallel_calls_across_message_fragments(tmp_path: Path) -> None:
    records = [
        _assistant(
            _thinking(""),
            _thinking(" \n"),
            {"type": "redacted_thinking", "data": "opaque"},
            _thinking(" first "),
            _thinking("second"),
        ),
        *[
            _assistant({"type": "tool_use", "name": "Read", "input": {}, "id": key}, uuid=key)
            for key in ("b", "c", "d")
        ],
        _assistant(_thinking("explain"), _text("done"), _thinking("last"), uuid="e"),
    ]
    for row in records[1:3]:
        row["message"]["id"] = "parallel"
    path = _write(tmp_path, *records)
    items = list(claude_units(path))
    assert [i.kind for i in items] == [
        "ai_thinking",
        "ai_thinking",
        "tool_call",
        "tool_call",
        "tool_call",
        "ai_thinking",
        "ai_text",
        "ai_thinking",
    ]
    assert [(i.source.uuid, i.text) for i in items if isinstance(i, AIThinking)] == [
        ("a", " first "),
        ("a#thinking-2", "second"),
        ("e", "explain"),
        ("e#thinking-2", "last"),
    ]
    assert record_line(path, "e#thinking-2") == 4
    assert thinking_before(items, 2) == thinking_before(items, 3) == [0, 1]
    assert thinking_before(items, 4) == []
    assert thinking_before(items, 6) == [5]


@pytest.mark.parametrize("result_id", ["tx", "other"])
def test_parallel_calls_share_thinking_only_across_their_own_results(
    tmp_path: Path, result_id: str
) -> None:
    other = _assistant({"type": "tool_use", "name": "Read", "input": {}, "id": "other"}, uuid="o")
    other["message"]["id"] = "previous"
    thought = _assistant(_thinking("check both files"), uuid="t")
    first = _call("Read")
    second = _assistant({"type": "tool_use", "name": "Read", "input": {}, "id": "ty"}, uuid="b")
    for row in (thought, first, second):
        row["message"]["id"] = "parallel"
    result = _claude_user("r", [{"type": "tool_result", "tool_use_id": result_id, "content": "ok"}])
    items = list(claude_units(_write(tmp_path, other, thought, first, result, second)))
    assert thinking_before(items, 2) == [1]
    assert thinking_before(items, 4) == ([1] if result_id == "tx" else [])
    assert isinstance(items[1], AIThinking) and items[1].message_id == "parallel"


@pytest.mark.parametrize(
    "partial",
    ["  middle  ", "start middle end", "second\n\nthird"],
)
def test_synthetic_thinking_can_repeat_part_of_the_session(tmp_path: Path, partial: str) -> None:
    path = _write(
        tmp_path,
        _assistant(_thinking("start middle end\n"), _thinking("second"), _thinking("third")),
        _assistant(_thinking(partial), model="<synthetic>", uuid="b"),
        _assistant(_thinking(partial), uuid="c"),
    )
    assert [i.text for i in claude_units(path) if isinstance(i, AIThinking)] == [
        "start middle end\n",
        "second",
        "third",
        partial,
    ]


@pytest.mark.parametrize(
    "intervening",
    [
        [_claude_user("u", "next", promptSource="queued")],
        [_call("AskUserQuestion"), _result("answered", toolUseResult={"answers": {"Go?": "Yes"}})],
    ],
)
def test_synthetic_repeat_after_delivered_user_input(
    tmp_path: Path, intervening: list[Row]
) -> None:
    path = _write(
        tmp_path,
        _assistant(_thinking("same"), uuid="initial"),
        *intervening,
        _assistant(_thinking("same"), model="<synthetic>", uuid="repeat"),
    )
    items = list(claude_units(path))
    assert any(isinstance(i, UserMessage) and i.delivered for i in items)
    assert [i.source.uuid for i in items if isinstance(i, AIThinking)] == ["initial"]


def test_synthetic_thinking_deduplicates_across_turns_within_one_session(tmp_path: Path) -> None:
    repeated = _thinking("same")
    path = _write(
        tmp_path,
        _assistant(repeated, repeated, _thinking("different")),
        _assistant(repeated, _thinking("partial"), model="<synthetic>", uuid="b"),
        _assistant(repeated, model="<synthetic>", uuid="c", sessionId="other"),
        _claude_user("u", "again"),
        _assistant(repeated, model="<synthetic>", uuid="d"),
        _system("turn_duration", "end", durationMs=5),
        _assistant(repeated, model="<synthetic>", uuid="e"),
    )
    items = list(claude_units(path))
    assert [i.text for i in items if isinstance(i, AIThinking)] == [
        "same",
        "same",
        "different",
        "partial",
        "same",
    ]
    part = write_part(path, 1, None, None, tmp_path / "slice", None, "test")
    assert list(claude_units(part)) == items[3:]


def test_repeated_summaries_and_read_metadata(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        _claude_user("u", "summary", isCompactSummary=True),
        _system("away_summary", content="summary"),
        _attachment("plan_file_reference", planContent="plan"),
        _claude_user("i", [{"type": "image", "source": {}}], isMeta=True),
        _claude_user("d", [{"type": "document", "source": {}}], isMeta=True),
        _claude_user("n", "[Image: original 1x1]", isMeta=True),
        _claude_user("c", "<local-command-caveat>fixed</local-command-caveat>", isMeta=True),
    )
    assert [i.text for i in claude_units(path) if isinstance(i, Observation)] == [
        "summary",
        "plan_file_reference:\nplanContent: plan",
        "[Image: original 1x1]",
        "<local-command-caveat>fixed</local-command-caveat>",
    ]


def test_peer_sender_comes_from_origin(tmp_path: Path) -> None:
    origin = {"kind": "peer", "name": "Other"}
    items = list(
        claude_units(
            _write(
                tmp_path,
                _claude_user("u", "hi", origin=origin, isMeta=True),
                _queued("hello", origin=origin),
            )
        )
    )
    assert len(items) == 2 and all(isinstance(i, Observation) and "Other" in i.text for i in items)


@pytest.mark.parametrize(
    "kind",
    [
        "auto_mode",
        "auto_mode_exit",
        "auto_mode_rules",
        "plan_mode",
        "plan_mode_exit",
        "plan_mode_reentry",
        "remote_session_change",
        "critical_system_reminder",
        "bash_output_audience_note",
        "mcp_instructions_delta",
    ],
)
def test_rules_use_every_rendered_block(tmp_path: Path, kind: str) -> None:
    row = _attachment(kind) | {
        "rendered": [
            {"content": '<system-reminder id="abc"># Demo\nFirst'},
            {"content": [_text("Second</system-reminder>")]},
        ]
    }
    (rule,) = claude_units(_write(tmp_path, row))
    assert (
        isinstance(rule, SystemRules)
        and rule.heading == "Demo"
        and rule.body == "# Demo\nFirst\nSecond"
    )


def test_verbatim_rule_and_only_new_framing(tmp_path: Path) -> None:
    def rule(key: str) -> Row:
        return _attachment(
            "instructions", key, files=[{"path": "guide", "content": "# Priority\nCheck.\n"}]
        ) | {
            "rendered": [
                {
                    "content": [
                        _text("<system-reminder>Read first."),
                        _text("# Priority\nCheck.\n"),
                        _text("End.</system-reminder>"),
                    ]
                }
            ]
        }

    items = list(claude_units(_write(tmp_path, rule("a"), rule("b"))))
    assert _texts(items) == [
        ("system_rules", "# Priority\nCheck.\n"),
        ("observation", "Read first."),
        ("observation", "End."),
    ]


def test_cross_source_rule_deduplication(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        _call("Skill", skill="demo"),
        _claude_user("u", "# Rules\nOne.", isMeta=True, sourceToolUseID="tx"),
        _attachment("invoked_skills", "b", skills=[{"name": "other", "content": "# Rules\nOne."}]),
        _attachment("prompt_snapshot", "c", systemPrompt=["# Rules\nOne.", "# More\nTwo."]),
    )
    rules = [i for i in claude_units(path) if isinstance(i, SystemRules)]
    assert [(r.name, r.heading, r.body) for r in rules] == [
        ("demo", "Rules", "# Rules\nOne."),
        ("systemPrompt", "More", "# More\nTwo."),
    ]
    assert rules[-1].source.uuid == "c#rule-2"


def test_prompt_prefix_and_request_shape_share_sections(tmp_path: Path) -> None:
    snapshot = _attachment("prompt_snapshot", cliPrefix="Help.", systemPrompt=["Be clear."])
    request = {
        "type": "api-request-shape",
        "sessionId": snapshot["sessionId"],
        "shape": {"system": [_text("Help."), _text("Be precise.")]},
    }
    assert _texts(list(claude_units(_write(tmp_path, snapshot, request)))) == [
        ("system_rules", "Help."),
        ("system_rules", "Be clear."),
        ("system_rules", "Be precise."),
    ]


def test_companion_keeps_distinct_names(tmp_path: Path) -> None:
    counts: Counter[str] = Counter()
    path = _write(
        tmp_path,
        _attachment("companion_intro", "a", name="A"),
        _attachment("companion_intro", "b", name="B"),
    )
    first, second = claude_units(path, counts)
    assert isinstance(first, Observation) and "name: A" in first.text
    assert isinstance(second, Observation) and "name: B" in second.text and not counts


def test_environment_compares_snapshots_without_directory_or_delta(tmp_path: Path) -> None:
    def env(key: str, scratchpad: str) -> Row:
        return _attachment(
            "environment",
            key,
            snapshot={"workingDirectory": key, "cwd": key, "scratchpadDirectory": scratchpad},
            changes=[key],
        ) | {"rendered": [{"content": "rendered " + key + " " + scratchpad}]}

    events = list(claude_units(_write(tmp_path, env("A", "x"), env("B", "x"), env("C", "y"))))
    assert _texts(events) == [("observation", "rendered A x"), ("observation", "rendered C y")]


def test_file_first_content_and_prior_call_citations(tmp_path: Path) -> None:
    def file(key: str, path: str) -> Row:
        return _attachment("file", key, filename=path, content="old") | {
            "rendered": [{"content": "header"}, {"content": "body"}]
        }

    path = _write(
        tmp_path,
        _call("Read", file_path="a.md"),
        file("x", "a.md"),
        file("y", "b.md"),
        file("z", "b.md"),
    )
    _, a, b, c = claude_units(path)
    for item in (a, b):
        assert isinstance(item, Observation) and item.text == "header\nbody"
    assert (
        isinstance(c, Observation) and "b.md" in c.text and "y." in c.text and "body" not in c.text
    )


@pytest.mark.parametrize("kind", ["compact_file_reference", "task_status", "edited_text_file"])
def test_nonconsecutive_event_repeats(tmp_path: Path, kind: str) -> None:
    def event(key: str, text: str) -> Row:
        return _attachment(kind, key) | {"rendered": [{"content": text}]}

    assert _texts(
        list(
            claude_units(
                _write(tmp_path, event("a", "first"), event("b", "next"), event("c", "first"))
            )
        )
    ) == [("observation", "first"), ("observation", "next")]


def test_deferred_tools_incrementally(tmp_path: Path) -> None:
    def tools(key: str, names: str) -> Row:
        return _attachment(
            "deferred_tools_record",
            key,
            entries=[{"name": n, "description": "demo"} for n in names],
        )

    _, second = claude_units(_write(tmp_path, tools("x", "ab"), tools("y", "bc"), tools("z", "ac")))
    assert (
        isinstance(second, Observation)
        and "c: demo" in second.text
        and "b: demo" not in second.text
    )


@pytest.mark.parametrize("met", [False, True])
def test_goal_verdict_looks_ahead(tmp_path: Path, met: bool) -> None:
    verdict = _attachment("goal_status", condition="build", reason="result", met=met)
    feedback = _claude_user("f", "Stop hook feedback: result", isMeta=True)
    items = list(claude_units(_write(tmp_path, verdict, feedback)))
    assert sum(isinstance(i, Observation) and "reason: result" in i.text for i in items) == int(met)


def test_notices_hook_errors_and_untimed_state(tmp_path: Path) -> None:
    mode = {"type": "permission-mode", "sessionId": "s", "permissionMode": "default"}
    title = {"type": "custom-title", "sessionId": "s", "customTitle": "Example"}
    path = _write(
        tmp_path,
        mode,
        mode,
        {**mode, "permissionMode": "plan"},
        title,
        title,
        _system("informational", "n", content="notice"),
        _system("stop_hook_summary", "h", hookErrors=["error A", "error B"]),
        _attachment("hook_system_message", content="hint"),
    )
    items = list(claude_units(path))
    assert len(items) == 7 and len({i.source.uuid for i in items}) == 7
    assert all(isinstance(i, Observation) and "Not seen by the AI" in i.text for i in items)
    assert [record_line(path, i.source.uuid) for i in items] == [0, 2, 3, 5, 6, 6, 7]


def test_unique_refusal_explanation(tmp_path: Path) -> None:
    def refusal(key: str, reason: str) -> Row:
        row = _assistant(uuid=key)
        row["message"]["stop_details"] = {"explanation": reason}
        return row

    path = _write(
        tmp_path,
        refusal("a", "one"),
        refusal("b", "two"),
        _system("model_refusal_no_fallback", content="", apiRefusalExplanation="two"),
    )
    assert _texts(list(claude_units(path))) == [
        ("observation", "[Not seen by the AI] one"),
        ("observation", "two"),
    ]


def test_damage_and_nul_salvage_survive_merge(tmp_path: Path) -> None:
    raw = tmp_path / "s.jsonl"
    raw.write_bytes(
        b"\x00\x00"
        + json.dumps(_claude_user("a", "first")).encode()
        + b'\n{"type":"assistant","message":\n{"type":"user","lost":'
        + json.dumps(_claude_user("b", "last")).encode()
        + b"\n"
    )
    first = next(read_jsonl(raw))
    assert isinstance(first, Record) and first.salvaged
    merged = tmp_path / "claude-demo.jsonl"
    result = merge(
        [Source(session_id="s", path=raw, label=raw.name)],
        merged,
        claude.copy_key,
        conversation_payload,
    )
    assert result.records == 4 and result.salvaged == 2 and len(result.damage) == 2
    items = list(claude_units(raw))
    assert list(claude_units(merged)) == items
    assert len({i.source.uuid for i in items}) == 4
    for i, kind in enumerate(("assistant", "user"), 1):
        item = items[i]
        assert isinstance(item, Observation) and "missing" in item.text and kind in item.text
        assert record_line(merged, item.source.uuid) == i


def test_images_follow_parent_across_meta_and_local_output(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        _attachment("goal_status", condition="draft", met=False, sentinel=True),
        _claude_user("o", "<local-command-stdout>ok</local-command-stdout>"),
        _claude_user("m", "context", isMeta=True),
        _claude_user("i", "[Image: source: /demo.png]", isMeta=True, parentUuid="a1"),
    )
    message, _, _ = claude_units(path)
    assert isinstance(message, UserMessage) and message.images == ("/demo.png",)


def test_mixed_result_precedes_queued_input(tmp_path: Path) -> None:
    row = _result("output")
    row["message"]["content"].append(_text("new input"))
    result, message = claude_units(_write(tmp_path, row))
    assert isinstance(result, Observation) and result.text == "output"
    assert isinstance(message, UserMessage) and message.queued and message.body == "new input"


def test_unknown_fields_reported_together_before_first_yield(tmp_path: Path) -> None:
    user = _claude_user("u", [{"type": "novel", "new": 1}], mystery=True)
    user["message"]["extra"] = 0
    unknown = _attachment("future", example="unused")
    with pytest.raises(ValueError) as caught:
        next(claude_units(_write(tmp_path, _claude_user("first", "hello"), user, unknown)))
    assert all(
        k in str(caught.value)
        for k in [*unclassified(user), *unclassified(unknown), "docs/public/architecture.md"]
    )
    assert "block:user:novel.new" in str(caught.value)


def test_new_authorship_requires_classification(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="madeBy"):
        list(claude_units(_write(tmp_path, _assistant(_text("reply"), madeBy="other"))))


def test_quoted_rule_does_not_repeat_as_an_observation(tmp_path: Path) -> None:
    rule = _attachment("instructions", files=[{"path": "guide", "content": "# Demo\n\nCheck."}])
    rule["rendered"] = [{"content": "Intro\n> # Demo\n> \n> Check."}]
    assert _texts(list(claude_units(_write(tmp_path, rule)))) == [
        ("system_rules", "# Demo\n\nCheck."),
        ("observation", "Intro"),
    ]


def test_stale_draft_does_not_consume_a_later_removal(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        _queue("enqueue", "old"),
        _queue("enqueue", "new"),
        _queue("dequeue"),
        _claude_user("u", "new"),
        _queue("enqueue", "mid-turn"),
        _queue("remove"),
    )
    old, _, latest = claude_units(path)
    assert isinstance(old, UserMessage) and old.body == "old" and not old.delivered
    assert isinstance(latest, UserMessage) and latest.body == "mid-turn" and latest.delivered


def test_repeated_uuid_requires_matching_content(tmp_path: Path) -> None:
    row = _claude_user("u", "one")
    assert len(list(claude_units(_write(tmp_path, row, {**row, "cwd": "/demo"})))) == 1
    with pytest.raises(ValueError, match="conflicting content"):
        list(claude_units(_write(tmp_path, row, _claude_user("u", "two"))))


def test_changed_wire_argument_is_retained(tmp_path: Path) -> None:
    row = _call("Bash", command="normalized")
    row["wireToolInputs"] = {"tx": {"command": "original"}}
    (call,) = claude_units(_write(tmp_path, row))
    assert isinstance(call, ToolCall) and "original" in call.text and "normalized" in call.text


def test_damage_without_any_timestamp_cannot_be_placed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    projects = tmp_path / "projects"
    folder = projects / "demo"
    folder.mkdir(parents=True)
    (folder / "broken.jsonl").write_bytes(b'{"type":"assistant",')
    monkeypatch.setattr(claude, "CLAUDE_PROJECTS", projects)
    monkeypatch.setattr(corpus, "TOOL_ROOT", tmp_path)
    with pytest.raises(ValueError, match="No timestamped record"):
        corpus.build(
            [SessionSeed(platform="claude", session="broken", intent_start=datetime(2026, 1, 1))],
            tmp_path / "corpus",
        )


def test_queue_respects_word_boundaries(tmp_path: Path) -> None:
    path = _write(tmp_path, _queue("enqueue", "a b"), _queue("popAll"), _claude_user("u", "ab"))
    draft, sent = claude_units(path)
    assert isinstance(draft, UserMessage) and not draft.delivered
    assert isinstance(sent, UserMessage) and sent.delivered


def test_merged_queue_without_session_field_uses_provenance(tmp_path: Path) -> None:
    enqueue = _queue("enqueue", "hello")
    removal = _queue("remove")
    for row in (enqueue, removal):
        del row["sessionId"]
    raw = _write(tmp_path, _claude_user("u", "start"), enqueue, removal)
    merged = tmp_path / "claude-merged.jsonl"
    merge(
        [Source(session_id="s", path=raw, label=raw.name)],
        merged,
        claude.copy_key,
        conversation_payload,
    )
    _, message = claude_units(merged)
    assert isinstance(message, UserMessage) and message.body == "hello"
    assert message.source.session == "s" and message.source.uuid == "queue-operation:s:2"


def test_notes_belong_to_their_questions_and_previews_stay_out(tmp_path: Path) -> None:
    result = {
        "answers": {"First?": "Yes", "Next?": "No"},
        "annotations": {
            "First?": {"notes": "line 1\nline 2", "preview": "sample"},
            "Other?": {"notes": "unsure"},
            "Next?": {"preview": "again"},
        },
    }
    reply = _result("all answers", toolUseResult=result, permissionDecision=_ACCEPT)
    _, obs, user = claude_units(_write(tmp_path, _call("AskUserQuestion"), reply))
    assert isinstance(obs, Observation) and obs.text == "all answers"
    assert isinstance(user, UserMessage)
    assert user.body == (
        "问题：First?\n回答：Yes\n备注：line 1\nline 2\n\n问题：Next?\n回答：No"
        "\n\n问题：Other?\n回答：\n备注：unsure"
    )


def test_notes_without_an_answers_field_still_reach_the_user_message(tmp_path: Path) -> None:
    reply = _result("done", toolUseResult={"annotations": {"Q": {"notes": "Later"}}})
    _, _, answer = claude_units(_write(tmp_path, _call("AskUserQuestion"), reply))
    assert isinstance(answer, UserMessage) and answer.body == "问题：Q\n回答：\n备注：Later"


@pytest.mark.parametrize(
    ("name", "arg", "field"),
    [
        ("Edit", "new_string", "newString"),
        ("Write", "content", "content"),
        ("NotebookEdit", "new_source", "new_source"),
    ],
)
def test_user_edits_are_one_correction_and_one_result(
    tmp_path: Path, name: str, arg: str, field: str
) -> None:
    proposed = _call(name, **{arg: "draft", "file_path": "same"})
    final = {"userModified": True, field: "final\ntext", "filePath": "same", "originalFile": "old"}
    reply = _result("saved", toolUseResult=final, permissionDecision=_ACCEPT)
    _, change, obs = claude_units(_write(tmp_path, proposed, reply))
    assert isinstance(change, UserSignal) and change.signal == "correction"
    assert change.tool_use_id == "tx" and field in change.text
    assert "Proposed: draft\nFinal: final\ntext" in change.text
    assert "same" not in change.text and "old" not in change.text
    assert round_entry(change, Digests()) == "【用户修改】\n" + change.text
    assert isinstance(obs, Observation) and obs.tool_use_id == "tx" and obs.text == "saved"


def test_all_changed_fields_are_shown_without_a_separate_approval(tmp_path: Path) -> None:
    proposed = _call("Edit", old_string="first", new_string="second", replace_all=True)
    final = {"userModified": True, "oldString": "third", "newString": "", "replaceAll": False}
    _, change, _ = claude_units(_write(tmp_path, proposed, _result("done", toolUseResult=final)))
    assert isinstance(change, UserSignal) and change.signal == "correction"
    assert "oldString:\nProposed: first\nFinal: third" in change.text
    assert "newString:\nProposed: second\nFinal: \n" in change.text
    assert "replaceAll:\nProposed: true\nFinal: false" in change.text


def test_user_modified_without_a_visible_field_change_shows_the_patch(tmp_path: Path) -> None:
    final = {"userModified": True, "content": "same", "structuredPatch": [{"lines": ["+more"]}]}
    reply = _result("ok", toolUseResult=final)
    _, change, _ = claude_units(_write(tmp_path, _call("Write", content="same"), reply))
    assert isinstance(change, UserSignal) and change.signal == "correction"
    assert "changed the proposal" in change.text
    assert 'structuredPatch: [{"lines": ["+more"]}]' in change.text


def test_approved_plan_change_is_a_correction(tmp_path: Path) -> None:
    reply = _result("User has approved your plan.", toolUseResult={"plan": "changed\nplan"})
    _, change, result = claude_units(_write(tmp_path, _call("ExitPlanMode", plan="first"), reply))
    assert isinstance(change, UserSignal) and change.signal == "correction"
    assert change.tool_use_id == "tx" and "changed\nplan" in change.text
    assert isinstance(result, Observation) and result.tool_use_id == "tx"


@pytest.mark.parametrize("already_present", [True, False])
def test_file_based_plan_approval_retains_the_plan_once(
    tmp_path: Path, already_present: bool
) -> None:
    text = "User has approved your plan." + ("\nFinal text" if already_present else "")
    reply = _result(text, toolUseResult={"plan": "Final text"})
    _, signal, result = claude_units(_write(tmp_path, _call("ExitPlanMode"), reply))
    assert isinstance(signal, UserSignal) and signal.signal == "approval"
    assert isinstance(result, Observation) and result.text.count("Final text") == 1


def test_bridge_context_is_separate_from_user_evidence(tmp_path: Path) -> None:
    envelope = "<bridge_context>\nchat_id: 15\nchat_type: group\nsender_id: 7\n</bridge_context>"
    (user,) = claude_units(_write(tmp_path, _claude_user("u", envelope + "\n\n  words ")))
    assert isinstance(user, UserMessage) and user.speaker == "user"
    assert user.relay == Relay(via="bridge", sender="7", envelope=envelope)
    assert user.body == raw_text(user) == "  words "
    assert speaker_label(user) == "用户，经 bridge 转达，发送者 7"


def test_queued_photo_is_matched_with_its_delivery_and_keeps_both_paths(tmp_path: Path) -> None:
    envelope = '<channel source="telegram" user_id="21" ts="7" image_path="/tmp/image one.png">'
    text = envelope + "\n(photo)\n</channel>"
    path = _write(
        tmp_path,
        _queue("enqueue", text),
        _queue("remove"),
        _queued(text, isMeta=True, origin={"kind": "channel"}),
        _claude_user("path", "[Image: source: /tmp/two.png]", isMeta=True, parentUuid="a1"),
    )
    (user,) = claude_units(path)
    assert isinstance(user, UserMessage) and user.body == "\n(photo)\n" and user.queued
    assert user.relay == Relay(via="telegram", sender="21", envelope=envelope)
    assert user.images == ("/tmp/image one.png", "/tmp/two.png")
    assert round_entry(user, Digests()) == (
        "【用户，经 telegram 转达，发送者 21】\n\n(photo)\n\n[图片] /tmp/image one.png\n[图片] /tmp/two.png"
    )


def test_group_deliveries_split_by_sender_and_match_individual_enqueues(tmp_path: Path) -> None:
    first = '<channel source="telegram" user="A" user_id="9">\n  hi\n</channel>'
    second = '<channel source="telegram" sender_id="B">there</channel>'
    path = _write(
        tmp_path,
        _queue("enqueue", first),
        _queue("enqueue", second),
        _queue("dequeue"),
        _queue("dequeue"),
        _claude_user(
            "u", first + "\n\n" + second, origin={"kind": "channel"}, promptSource="queued"
        ),
    )
    a, b = claude_units(path)
    assert isinstance(a, UserMessage) and isinstance(b, UserMessage) and a.queued and b.queued
    assert (a.body, b.body) == ("\n  hi\n", "there")
    assert [speaker_label(i) for i in (a, b)] == [
        "用户，经 telegram 转达，发送者 A",
        "用户，经 telegram 转达，发送者 B",
    ]
    assert a.source.uuid == "u" and b.source.uuid == "u#speech-2"
    assert record_line(path, b.source.uuid) == 4


def test_same_words_from_another_sender_do_not_erase_a_draft(tmp_path: Path) -> None:
    first = '<channel source="demo" user="A">yes</channel>'
    second = '<channel source="demo" user="B">yes</channel>'
    draft, sent = claude_units(
        _write(
            tmp_path,
            _queue("enqueue", first),
            _queue("popAll"),
            _claude_user("b", second),
        )
    )
    assert isinstance(draft, UserMessage) and not draft.delivered and draft.body == "yes"
    assert isinstance(sent, UserMessage) and sent.delivered and sent.body == "yes"
    assert "发送者 A" in speaker_label(draft) and "AI 未收到" in speaker_label(draft)
    assert "发送者 B" in speaker_label(sent)
