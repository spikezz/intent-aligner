"""Synthetic Claude transcripts covering attribution, lookahead and preservation."""

from __future__ import annotations

import json
from collections import Counter
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from intent_aligner import claude, corpus, turns
from intent_aligner.claude_schema import SCHEMA, conversation_payload, unclassified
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
_ABORT = {"source": "user_abort", "decision": "reject"}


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


def test_unavailable_auto_mode_preserves_tool_error(tmp_path: Path) -> None:
    text = "User denied this tool use."
    row = _result(text, is_error=True, toolDenialKind="automode-unavailable")
    (item,) = claude_units(_write(tmp_path, row))
    assert item.kind == "observation" and item.origin == "tool_result"
    assert item.is_error and item.tool_use_id == "tx" and item.text == text


@pytest.mark.parametrize("cancelled", [False, True])
def test_cancel_flag_on_tool_result(tmp_path: Path, cancelled: bool) -> None:
    row = _result("Stopped", is_error=True, interruptedByCancel=cancelled)
    (item,) = claude_units(_write(tmp_path, row))
    if cancelled:
        assert item.kind == "user_signal" and item.signal == "interrupt"
        assert item.interrupted_by_cancel
    else:
        assert item.kind == "observation" and item.origin == "tool_result"
    assert item.text == "Stopped" and item.tool_use_id == "tx"


@pytest.mark.parametrize("flag_on", ["result", "marker", "mixed"])
def test_cancel_and_stop_marker_share_one_signal(tmp_path: Path, flag_on: str) -> None:
    marker = _text("[Request interrupted by user for tool use]")
    if flag_on == "marker":
        rows = [
            _result("Stopped", toolCallEnded="stopped_during_run"),
            _claude_user("m", [marker], interruptedByCancel=True),
        ]
    else:
        rows = [_result("Stopped", interruptedByCancel=True)]
        if flag_on == "mixed":
            rows[0]["message"]["content"].append(marker)
        else:
            rows.append(_claude_user("m", [marker]))
    (signal,) = claude_units(_write(tmp_path, *rows))
    assert signal.kind == "user_signal" and signal.signal == "interrupt"
    assert signal.interrupted_by_cancel and signal.tool_use_id == "tx" and signal.text == "Stopped"


def test_cancel_after_new_reply_is_another_interrupt(tmp_path: Path) -> None:
    rows = [
        _result("Stopped", interruptedByCancel=True),
        _assistant(_text("Another reply")),
        _claude_user("m", "[Request interrupted by user]", isMeta=True, interruptedByCancel=True),
    ]
    first, reply, second = claude_units(_write(tmp_path, *rows))
    assert first.kind == "user_signal" and first.tool_use_id == "tx"
    assert reply.kind == "ai_text"
    assert second.kind == "user_signal" and second.interrupted_by_cancel
    assert second.tool_use_id is None and second.text == "[Request interrupted by user]"


def test_cancel_keeps_accompanying_user_words(tmp_path: Path) -> None:
    row = _claude_user("u", "Change course", interruptedByCancel=True)
    signal, message = claude_units(_write(tmp_path, row))
    assert signal.kind == "user_signal" and signal.signal == "interrupt"
    assert signal.interrupted_by_cancel and signal.tool_use_id is None
    assert message.kind == "user_message" and message.body == "Change course"


def test_cancel_with_multiple_results_is_ambiguous(tmp_path: Path) -> None:
    row = _result("Stopped", interruptedByCancel=True)
    row["message"]["content"].append({"type": "tool_result", "tool_use_id": "ty", "content": "ok"})
    with pytest.raises(ValueError, match="Ambiguous decision"):
        list(claude_units(_write(tmp_path, row)))


@pytest.mark.parametrize("own_note", [False, True])
def test_note_flag_preserves_relay_authorship(tmp_path: Path, own_note: bool) -> None:
    envelope = '<channel source="telegram" user="Sam">'
    row = _claude_user(
        "u", envelope + "Keep this note</channel>", origin={"kind": "channel"}, ownNote=own_note
    )
    (item,) = claude_units(_write(tmp_path, row))
    assert item.kind == "user_message" and item.body == "Keep this note"
    assert item.relay == Relay(via="telegram", sender="Sam", envelope=envelope)
    assert item.source.own_note is own_note


def test_joined_notice_metadata_stays_with_the_notification(tmp_path: Path) -> None:
    row = _claude_user(
        "n",
        "Done",
        origin={"kind": "task-notification"},
        joinedNoticeLengths=[4],
        joinedNoticeOwn=[False],
        joinedNoticeRunIds=["run-1"],
    )
    (item,) = claude_units(_write(tmp_path, row))
    assert item.kind == "observation" and item.origin == "task_notification"
    assert item.text == "Done"
    assert item.source.joined_notice_lengths == (4,)
    assert item.source.joined_notice_own == (False,)
    assert item.source.joined_notice_run_ids == ("run-1",)


@pytest.mark.parametrize(
    ("fields", "problem"),
    [
        ({"joinedNoticeLengths": [True]}, "unexpected list or element type"),
        ({"joinedNoticeLengths": None}, "unexpected list or element type"),
        ({"joinedNoticeOwn": ["yes"]}, "unexpected list or element type"),
        ({"joinedNoticeRunIds": "run-1"}, "unexpected list or element type"),
        ({"joinedNoticeLengths": [-1]}, "negative length"),
        ({"joinedNoticeOwn": [True, False]}, "lists differ in length"),
        ({"origin": {"kind": "channel"}}, "message is not a task notification"),
    ],
)
def test_unexpected_joined_notices_are_errors(tmp_path: Path, fields: Row, problem: str) -> None:
    row = _claude_user(
        "n",
        "Done",
        origin={"kind": "task-notification"},
        joinedNoticeLengths=[4],
        joinedNoticeRunIds=["run-1"],
    )
    with pytest.raises(ValueError, match=problem):
        list(claude_units(_write(tmp_path, row | fields)))


@pytest.mark.parametrize("field", ["interruptedByCancel", "ownNote"])
def test_user_flags_require_booleans(tmp_path: Path, field: str) -> None:
    row = _claude_user("u", "text", **{field: 1})
    with pytest.raises(ValueError, match=rf"record:user\.{field}: expected boolean"):
        list(claude_units(_write(tmp_path, row)))


@pytest.mark.parametrize("accepted", [False, True])
def test_suggestion_acceptance_preserves_the_submitted_prompt(
    tmp_path: Path, accepted: bool
) -> None:
    row = _claude_user("u", "Check the draft", acceptedSuggestion=accepted)
    (item,) = claude_units(_write(tmp_path, row))
    assert item.kind == "user_message" and item.body == "Check the draft"
    assert item.source.accepted_suggestion is accepted


@pytest.mark.parametrize("after_run", [False, True])
def test_denial_phase_does_not_identify_a_person(tmp_path: Path, after_run: bool) -> None:
    row = _result("Blocked by policy", is_error=True, toolDenialAfterRun=after_run)
    (item,) = claude_units(_write(tmp_path, row))
    assert item.kind == "observation" and item.origin == "tool_result" and item.is_error
    assert item.text == "Blocked by policy" and item.tool_use_id == "tx"
    assert conversation_payload(row) == conversation_payload(
        _result("Blocked by policy", is_error=True)
    )


@pytest.mark.parametrize("field", ["acceptedSuggestion", "toolDenialAfterRun"])
def test_suggestion_and_phase_require_booleans(tmp_path: Path, field: str) -> None:
    with pytest.raises(ValueError, match=rf"record:user\.{field}: expected boolean"):
        list(claude_units(_write(tmp_path, _claude_user("u", "input", **{field: 1}))))


def test_mcp_classification_stays_with_the_tool_output(tmp_path: Path) -> None:
    row = _result("Finished", mcpCallNotReadOnly="possible write")
    (result,) = claude_units(_write(tmp_path, row))
    assert result.kind == "observation" and result.tool_use_id == "tx"
    assert result.text == "Finished\nmcpCallNotReadOnly: possible write"


def test_file_refusal_keeps_the_reason_out_of_user_speech(tmp_path: Path) -> None:
    row = _result("Blocked", is_error=True, toolResultFileRefusal={"reason": "File too large"})
    (result,) = claude_units(_write(tmp_path, row))
    assert result.kind == "observation" and result.is_error and result.tool_use_id == "tx"
    assert result.text == "Blocked\ntoolResultFileRefusal.reason: File too large"


def test_tool_parts_add_only_distinct_output_in_order(tmp_path: Path) -> None:
    row = _result(
        "Primary output", toolResultParts=["Primary output", {"note": "補足"}, "Last part"]
    )
    (result,) = claude_units(_write(tmp_path, row))
    assert result.kind == "observation" and result.origin == "tool_result"
    assert (
        result.text
        == "Primary output\ntoolResultParts[1].note: 補足\ntoolResultParts[2]: Last part"
    )


def test_tool_details_do_not_become_a_rejection_reason(tmp_path: Path) -> None:
    row = _result(
        "Declined", toolDenialByPerson=True, toolDenialAfterRun=True, toolResultParts=["Tool note"]
    )
    row["message"]["content"].append(_text("Try again"))
    signal, details, message = claude_units(_write(tmp_path, row))
    assert (
        signal.kind == "user_signal" and signal.signal == "rejection" and signal.text == "Declined"
    )
    assert details.kind == "observation" and details.origin == "system"
    assert details.text == "toolResultParts[0]: Tool note"
    assert message.kind == "user_message" and message.body == "Try again"


def test_parallel_results_keep_unassigned_details_once(tmp_path: Path) -> None:
    row = _result("First", toolResultParts=["First", "Second", "Other details"])
    row["message"]["content"].append(
        {"type": "tool_result", "tool_use_id": "ty", "content": "Second"}
    )
    first, second, extra = claude_units(_write(tmp_path, row))
    assert first.kind == "observation" and first.tool_use_id == "tx" and first.text == "First"
    assert second.kind == "observation" and second.tool_use_id == "ty" and second.text == "Second"
    assert extra.kind == "observation" and extra.origin == "system" and extra.tool_use_id is None
    assert extra.text == "toolResultParts[2]: Other details"


def test_tool_details_without_a_result_stay_separate_from_user_words(tmp_path: Path) -> None:
    row = _claude_user("u", "Please continue", toolResultParts=["Additional context"])
    message, details = claude_units(_write(tmp_path, row))
    assert message.kind == "user_message" and message.body == "Please continue"
    assert details.kind == "observation" and details.origin == "system"
    assert details.tool_use_id is None and details.text == "toolResultParts[0]: Additional context"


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


def _batch(message: str, *calls: str) -> Row:
    row = _assistant(
        *({"type": "tool_use", "name": "Bash", "input": {}, "id": call} for call in calls),
        uuid=f"call-{calls[0]}",
    )
    row["message"]["id"] = message
    return row


def _denied(call: str, text: str = "User denied this tool use.", **fields: Any) -> Row:
    row = _result(text, is_error=True, toolDenialKind="user-rejected", **fields)
    row["message"]["content"][0]["tool_use_id"] = call
    row["uuid"] = f"result-{call}"
    return row


def _marker(call: str, **fields: Any) -> Row:
    return _claude_user(
        f"marker-{call}",
        [_text("[Request interrupted by user for tool use]")],
        parentUuid=f"result-{call}",
        **fields,
    )


def test_one_stop_of_parallel_calls_belongs_to_the_running_call(tmp_path: Path) -> None:
    rows = [
        _batch("parallel", "first"),
        _denied("first", _REJECT, toolCallEnded="stopped_before_run", permissionDecision=_ACCEPT),
        _batch("parallel", "running", "last"),
        _denied("running", "Stopped", toolCallEnded="stopped_during_run"),
        _denied("last", "Closed", toolCallEnded="stopped_before_run", toolDenialBeforeRun=True),
        _marker("last", interruptedByCancel=True),
    ]
    _, first, _, _, signal, last = claude_units(_write(tmp_path, *rows))
    assert signal.kind == "user_signal" and signal.signal == "interrupt"
    assert signal.tool_use_id == "running" and signal.text == "Stopped"
    assert signal.interrupted_by_cancel and signal.source.tool_call_ended == "stopped_during_run"
    for item, call, text in [(first, "first", _REJECT), (last, "last", "Closed")]:
        assert item.kind == "observation" and item.origin == "tool_result" and item.is_error
        assert item.tool_use_id == call and item.text == text
        assert item.source.tool_call_ended == "stopped_before_run"


def test_stop_before_any_call_runs_uses_first_result_in_record_order(tmp_path: Path) -> None:
    rows = [
        _batch("parallel", "a", "b"),
        _denied("b", toolCallEnded="stopped_before_run"),
        _denied("a", toolCallEnded="stopped_before_run"),
        _marker("a"),
    ]
    _, _, signal, result = claude_units(_write(tmp_path, *rows))
    assert (
        signal.kind == "user_signal" and signal.signal == "interrupt" and signal.tool_use_id == "b"
    )
    assert result.kind == "observation" and result.tool_use_id == "a"
    assert result.source.tool_call_ended == "stopped_before_run"


def test_marker_after_an_ordinary_sibling_result_still_identifies_the_stop(tmp_path: Path) -> None:
    rows = [
        _batch("parallel", "a", "tx"),
        _denied("a", toolCallEnded="stopped_during_run"),
        _result("Sibling error", is_error=True, toolCallEnded="stopped_before_run"),
        _claude_user(
            "m", "[Request interrupted by user]", parentUuid="r", interruptedByCancel=True
        ),
    ]
    _, _, signal, result = claude_units(_write(tmp_path, *rows))
    assert signal.kind == "user_signal" and signal.signal == "interrupt"
    assert signal.tool_use_id == "a" and signal.interrupted_by_cancel
    assert result.kind == "observation" and result.origin == "tool_result"
    assert result.text == "Sibling error" and result.tool_use_id == "tx"


@pytest.mark.parametrize("identified", [True, False])
def test_adjacent_results_need_a_shared_message_to_count_as_one_stop(
    tmp_path: Path, identified: bool
) -> None:
    calls = [_batch("one", "a"), _batch("two", "b")]
    if not identified:
        for row in calls:
            del row["message"]["id"]
    rows = [
        *calls,
        _denied("a", toolCallEnded="stopped_during_run"),
        _denied("b", toolCallEnded="stopped_before_run"),
    ]
    _, _, first, second = claude_units(_write(tmp_path, *rows))
    assert first.kind == "user_signal" and first.signal == "interrupt" and first.tool_use_id == "a"
    assert second.kind == "user_signal" and second.signal == "interrupt"
    assert second.tool_use_id == "b"


@pytest.mark.parametrize("calls", [("a",), ("a", "b")])
def test_wordless_rejection_ends_the_batch(tmp_path: Path, calls: tuple[str, ...]) -> None:
    rows = [
        _batch("parallel", *calls),
        *(_denied(call) for call in calls),
        _marker(calls[-1], interruptedByCancel=True),
    ]
    items = list(claude_units(_write(tmp_path, *rows)))
    signal, *results = items[len(calls) :]
    assert signal.kind == "user_signal" and signal.signal == "rejection"
    assert signal.tool_use_id == "a" and signal.interrupted_by_cancel
    assert len(results) == len(calls) - 1
    for result in results:
        assert result.kind == "observation" and result.origin == "tool_result" and result.is_error
        assert result.tool_use_id == "b" and result.text == "User denied this tool use."


def test_user_abort_and_send_now_are_one_batch_interrupt(tmp_path: Path) -> None:
    rows = [
        _batch("parallel", "a", "b"),
        _denied("a", permissionDecision=_ABORT),
        _denied("b", "Stopped", interruptedBySendNow=True) | {"toolDenialKind": "cancelled"},
        _claude_user("u", "Change course", promptSource="queued"),
    ]
    _, _, result, signal, message = claude_units(_write(tmp_path, *rows))
    assert result.kind == "observation" and result.origin == "tool_result" and result.is_error
    assert result.tool_use_id == "a" and result.text == "User denied this tool use."
    assert signal.kind == "user_signal" and signal.signal == "interrupt"
    assert signal.tool_use_id == "b"
    assert message.kind == "user_message" and message.queued and message.body == "Change course"


@pytest.mark.parametrize(
    "fields",
    [
        {},
        {"toolDenialKind": "user-rejected"},
        {"toolDenialKind": "user-rejected", "toolDenialByPerson": False},
    ],
)
def test_user_abort_alone_before_queued_input_is_a_rejection(tmp_path: Path, fields: Row) -> None:
    rows = [
        _call("Bash"),
        _result("User denied this tool use.", is_error=True, permissionDecision=_ABORT, **fields),
        _claude_user("u", "Change course", promptSource="queued"),
    ]
    _, signal, message = claude_units(_write(tmp_path, *rows))
    assert signal.kind == "user_signal" and signal.signal == "rejection"
    assert signal.tool_use_id == "tx"
    assert message.kind == "user_message" and message.queued and message.body == "Change course"


_CLARIFICATION = 'The user wants to clarify these questions.\n- "Color?"\n  (No answer provided)'


@pytest.mark.parametrize(
    "reply",
    [_denied("tx", _REJECT + _CLARIFICATION), _denied("tx", userFeedback=_CLARIFICATION)],
)
def test_marker_after_unanswered_clarification_is_a_new_interrupt(
    tmp_path: Path, reply: Row
) -> None:
    rows = [_call("AskUserQuestion"), reply, _marker("tx")]
    _, rejection, marker = claude_units(_write(tmp_path, *rows))
    assert rejection.kind == "user_signal" and rejection.signal == "rejection"
    assert rejection.tool_use_id == "tx"
    assert marker.kind == "user_signal" and marker.signal == "interrupt"
    assert marker.tool_use_id is None


def test_batch_stop_keeps_unanswered_clarification(tmp_path: Path) -> None:
    calls = _batch("parallel", "a", "b")
    calls["message"]["content"][0]["name"] = "AskUserQuestion"
    rows = [
        calls,
        _denied("a", _REJECT + _CLARIFICATION),
        _denied("b", toolCallEnded="stopped_during_run"),
        _marker("b"),
    ]
    _, _, rejection, stop = claude_units(_write(tmp_path, *rows))
    assert rejection.kind == "user_signal" and rejection.signal == "rejection"
    assert rejection.tool_use_id == "a"
    assert stop.kind == "user_signal" and stop.signal == "interrupt" and stop.tool_use_id == "b"


@pytest.mark.parametrize(
    "reply",
    [_denied("a", _REJECT + "Wait here"), _denied("a", userFeedback="Wait here")],
)
def test_marker_after_rejection_with_words_is_a_new_interrupt(tmp_path: Path, reply: Row) -> None:
    rows = [_batch("m", "a"), reply, _marker("a", interruptedByCancel=True)]
    _, rejection, words, marker = claude_units(_write(tmp_path, *rows))
    assert rejection.kind == "user_signal" and rejection.signal == "rejection"
    assert rejection.tool_use_id == "a" and not rejection.interrupted_by_cancel
    assert words.kind == "user_message" and words.body == "Wait here"
    assert marker.kind == "user_signal" and marker.signal == "interrupt"
    assert marker.tool_use_id is None and marker.interrupted_by_cancel


@pytest.mark.parametrize(
    "personal",
    [
        _denied("b", toolDenialByPerson=True),
        _denied("b", permissionDecision={"source": "user_reject", "decision": "reject"}),
        _denied("b", _REJECT + "Wait here", toolCallEnded="stopped_before_run"),
    ],
)
def test_batch_stop_keeps_independent_rejections(tmp_path: Path, personal: Row) -> None:
    rows = [
        _batch("parallel", "a", "b", "c"),
        _denied("a"),
        personal,
        _denied("c", toolCallEnded="stopped_during_run"),
    ]
    _, _, _, result, *items = claude_units(_write(tmp_path, *rows))
    assert result.kind == "observation" and result.tool_use_id == "a"
    assert [(i.signal, i.tool_use_id) for i in items if i.kind == "user_signal"] == [
        ("rejection", "b"),
        ("interrupt", "c"),
    ]


def test_explicit_wordless_rejection_takes_precedence_over_batch_closures(tmp_path: Path) -> None:
    rows = [
        _batch("parallel", "a", "b"),
        _denied("a"),
        _denied("b", toolDenialByPerson=True),
        _marker("b"),
    ]
    _, _, result, signal = claude_units(_write(tmp_path, *rows))
    assert result.kind == "observation" and result.tool_use_id == "a"
    assert signal.kind == "user_signal" and signal.signal == "rejection"
    assert signal.tool_use_id == "b"


def test_two_turns_have_separate_stops(tmp_path: Path) -> None:
    rows = [
        _batch("one", "a"),
        _denied("a", toolCallEnded="stopped_during_run"),
        _marker("a"),
        _claude_user("u", "Try again"),
        _batch("two", "b"),
        _denied("b", toolCallEnded="stopped_before_run"),
        _marker("b", interruptedByCancel=True),
    ]
    _, first, message, _, second = claude_units(_write(tmp_path, *rows))
    assert message.kind == "user_message" and message.body == "Try again"
    assert first.kind == "user_signal" and first.signal == "interrupt" and first.tool_use_id == "a"
    assert not first.interrupted_by_cancel
    assert (
        second.kind == "user_signal" and second.signal == "interrupt" and second.tool_use_id == "b"
    )
    assert second.interrupted_by_cancel


def test_stop_before_execution_needs_evidence_of_the_user(tmp_path: Path) -> None:
    row = _result("Sibling error", is_error=True, toolCallEnded="stopped_before_run")
    (item,) = claude_units(_write(tmp_path, row))
    assert item.kind == "observation" and item.origin == "tool_result"
    assert item.source.tool_call_ended == "stopped_before_run"

    marker = _claude_user("m", "[Request interrupted by user]", interruptedByCancel=True)
    result, signal = claude_units(_write(tmp_path, row, marker))
    assert result.kind == "observation"
    assert signal.kind == "user_signal" and signal.signal == "interrupt"

    with pytest.raises(ValueError, match=r"record:user\.toolCallEnded: outside enumeration"):
        list(claude_units(_write(tmp_path, row | {"toolCallEnded": "unexpected"})))


@pytest.mark.parametrize("source", ["hook", "config", "classifier", "user_temporary"])
def test_accepted_call_can_still_be_stopped_before_it_runs(tmp_path: Path, source: str) -> None:
    row = _result(
        "Stopped",
        is_error=True,
        toolCallEnded="stopped_before_run",
        toolDenialKind="user-rejected",
        permissionDecision={"source": source, "decision": "accept"},
    )
    (signal,) = claude_units(_write(tmp_path, row))
    assert signal.kind == "user_signal" and signal.signal == "interrupt"


@pytest.mark.parametrize("ended", [None, "stopped_before_run"])
@pytest.mark.parametrize("source", [None, "hook", "config", "classifier", "user_temporary"])
def test_flag_against_a_personal_denial_keeps_the_result(
    tmp_path: Path, source: str | None, ended: str | None
) -> None:
    row = _result(
        _REJECT + "Template tail",
        is_error=True,
        toolDenialKind="user-rejected",
        toolDenialByPerson=False,
    )
    if ended:
        row["toolCallEnded"] = ended
    if source:
        row["permissionDecision"] = {"source": source, "decision": "accept"}
    (result,) = claude_units(_write(tmp_path, row))
    assert result.kind == "observation" and result.origin == "tool_result"
    assert result.text == _REJECT + "Template tail"

    row["permissionDecision"] = {"source": "user_reject", "decision": "reject"}
    signal, words = claude_units(_write(tmp_path, row))
    assert signal.kind == "user_signal" and signal.signal == "rejection"
    assert words.kind == "user_message" and words.body == "Template tail"


def test_stop_before_execution_preserves_the_denial_source(tmp_path: Path) -> None:
    row = _result(_REJECT + "Wait here", is_error=True, toolCallEnded="stopped_before_run")
    row["permissionDecision"] = {"source": "user_reject", "decision": "reject"}
    signal, words = claude_units(_write(tmp_path, row))
    assert signal.kind == "user_signal" and signal.signal == "rejection"
    assert signal.source.tool_call_ended == "stopped_before_run"
    assert words.kind == "user_message" and words.body == "Wait here"

    row["permissionDecision"] = {"source": "hook", "decision": "reject"}
    (result,) = claude_units(_write(tmp_path, row))
    assert result.kind == "observation" and result.origin == "tool_result"
    assert result.source.tool_call_ended == "stopped_before_run"
    assert result.text == _REJECT + "Wait here"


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


def test_plugin_details_share_one_informational_notice(tmp_path: Path) -> None:
    plugin = {"name": "Demo plugin", "status": "Ready", "details": {"label": "説明"}}
    row = _system("informational", content="Ready", pluginRow=plugin)
    (item,) = claude_units(_write(tmp_path, row))
    assert item.kind == "observation" and item.origin == "system"
    assert (
        item.text
        == "[Not seen by the AI] Ready\npluginRow.name: Demo plugin\npluginRow.details.label: 説明"
    )
    assert "system:bridge_status.pluginRow: unknown field" in unclassified(
        _system("bridge_status", content="Ready", pluginRow=plugin)
    )


def test_plugin_details_survive_command_recovery(tmp_path: Path) -> None:
    rows = [
        _system("informational", "a", content="Unknown command: /demo", pluginRow={"name": "Demo"}),
        _system(
            "informational",
            "b",
            content="Args from unknown skill: hi",
            pluginRow={"hint": "Reload it"},
        ),
    ]
    assert _texts(list(claude_units(_write(tmp_path, *rows)))) == [
        ("user_message", "/demo hi"),
        ("observation", "[Not seen by the AI] pluginRow.name: Demo"),
        ("observation", "[Not seen by the AI] pluginRow.hint: Reload it"),
    ]


def test_coordinator_context_in_a_user_record(tmp_path: Path) -> None:
    row = _claude_user("u", "Review window open", origin={"kind": "coordinator"})
    (item,) = claude_units(_write(tmp_path, row))
    assert (
        item.kind == "observation" and item.origin == "system" and item.text == "Review window open"
    )
    for origin in ({"kind": "future"}, {"kind": "coordinator", "extra": "value"}):
        with pytest.raises(ValueError, match=r"record:user\.origin\."):
            list(claude_units(_write(tmp_path, row | {"origin": origin})))


@pytest.mark.parametrize("flags", [{}, {"isMeta": True}, {"scheduledTaskId": "task"}])
def test_unhandled_origin_cannot_inherit_an_author(flags: Row) -> None:
    from intent_aligner.claude_speech import parts

    # Check attribution independently of the schema's vocabulary check.
    row = _claude_user("u", "Some words", origin={"kind": "future"}, **flags)
    with pytest.raises(ValueError, match=r"Unknown origin\.kind"):
        parts(row)


def test_coordinator_cancel_marker_keeps_one_user_signal(tmp_path: Path) -> None:
    row = _claude_user(
        "u",
        "[Request interrupted by user]",
        origin={"kind": "coordinator"},
        interruptedByCancel=True,
    )
    (signal,) = claude_units(_write(tmp_path, row))
    assert signal.kind == "user_signal" and signal.signal == "interrupt"
    assert signal.interrupted_by_cancel and signal.text == "[Request interrupted by user]"


def test_coordinator_keeps_user_relays(tmp_path: Path) -> None:
    origin = {"kind": "coordinator"}
    header = '<channel source="telegram" user="Sam">'
    rows = [
        _claude_user("t", header + "Check this</channel>", origin=origin, isMeta=True),
        _claude_user("g", "/goal finish this", origin=origin),
        _queue("enqueue", "One more step"),
        _queue("dequeue"),
        _claude_user("q", "One more step", origin=origin, promptSource="queued"),
        _claude_user("u", "<example>quoted", origin=origin, promptSource="typed"),
    ]
    channel, goal, queued, typed = claude_units(_write(tmp_path, *rows))
    assert channel.kind == "user_message" and channel.body == "Check this"
    assert channel.relay == Relay(via="telegram", sender="Sam", envelope=header)
    assert goal.kind == "user_message" and goal.body == "/goal finish this"
    assert queued.kind == "user_message" and queued.queued and queued.body == "One more step"
    assert queued.relay == Relay(via="coordinator", sender=None, envelope="")
    assert typed.kind == "user_message" and typed.body == "<example>quoted" and not typed.queued


def test_queue_delivery_to_agent_keeps_the_user_message(tmp_path: Path) -> None:
    exit_row = _queue("remove", "Check the draft")
    row = exit_row | {"reason": "delivered_to_agent"}
    (item,) = claude_units(_write(tmp_path, row))
    assert item.kind == "user_message" and item.queued and item.delivered
    assert item.body == "Check the draft"
    assert conversation_payload(row) == conversation_payload(exit_row)
    with pytest.raises(ValueError, match=r"record:queue-operation\.reason: outside enumeration"):
        list(claude_units(_write(tmp_path, exit_row | {"reason": "unexpected"})))


def test_agent_delivery_matches_the_queue_copy_of_a_relay(tmp_path: Path) -> None:
    envelope = '<channel source="telegram" user="Sam">'
    text = envelope + "Done\nReady</channel>"
    delivery = _claude_user(
        "u",
        text,
        origin={"kind": "channel"},
        promptSource="queued",
    )
    rows = [_queue("enqueue", text), _queue("remove") | {"reason": "delivered_to_agent"}, delivery]
    (item,) = claude_units(_write(tmp_path, *rows))
    assert item.kind == "user_message" and item.queued and item.delivered
    assert item.body == "Done\nReady" and item.source.uuid == "u"
    assert item.relay == Relay(via="telegram", sender="Sam", envelope=envelope)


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


@pytest.mark.parametrize("beside", [False, True])
def test_instruction_placement_preserves_rules_and_framing(tmp_path: Path, beside: bool) -> None:
    row = _attachment(
        "instructions",
        besideToolResults=beside,
        files=[{"path": "guide", "content": "Check the output."}],
    )
    row["rendered"] = [{"content": "Read this first.\nCheck the output."}]
    rule, framing = claude_units(_write(tmp_path, row))
    assert rule.kind == "system_rules" and rule.name == "guide" and rule.body == "Check the output."
    assert framing.kind == "observation" and framing.origin == "system"
    assert framing.text == "Read this first."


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


def test_hook_success_preserves_distinct_output(tmp_path: Path) -> None:
    row = _attachment(
        "hook_success",
        hookName="Project context",
        toolUseID="run-1",
        hookEvent="UserPromptSubmit",
        content="Use the new template.",
        stdout="Template loaded",
        stderr="Optional file missing",
        exitCode=0,
        command="load template",
        durationMs=15,
        hookKinds=["command"],
    )
    (item,) = claude_units(_write(tmp_path, row))
    assert item.kind == "observation" and item.origin == "system" and item.tool_use_id is None
    assert item.text == (
        "hook_success:\nhookName: Project context\nhookEvent: UserPromptSubmit\n"
        "content: Use the new template.\nstdout: Template loaded\nstderr: Optional file missing\n"
        'exitCode: 0\ncommand: load template\nhookKinds: ["command"]'
    )


@pytest.mark.parametrize("ending", ["\n", "\r\n"])
def test_hook_success_removes_only_matching_output(tmp_path: Path, ending: str) -> None:
    first = _attachment(
        "hook_success", "first", content="Ready", stdout="Ready" + ending, stderr=""
    )
    again = _attachment("hook_success", "again", content="Ready", stdout="Ready")
    changed = _attachment("hook_success", "changed", content="Ready", stdout="Ready now")
    items = list(claude_units(_write(tmp_path, first, again, changed)))
    assert [item.source.uuid for item in items] == ["first", "changed"]
    assert _texts(items) == [
        ("observation", "hook_success:\ncontent: Ready"),
        ("observation", "hook_success:\ncontent: Ready\nstdout: Ready now"),
    ]


@pytest.mark.parametrize("field", ["durationMs", "exitCode"])
def test_hook_success_requires_integer_fields(tmp_path: Path, field: str) -> None:
    row = _attachment("hook_success", "hook", **{field: True})
    with pytest.raises(ValueError, match=rf"attachment:hook_success\.{field}: expected integer"):
        list(claude_units(_write(tmp_path, row)))


def test_rendered_hook_success_before_cancel(tmp_path: Path) -> None:
    hook = _attachment("hook_success", content="Raw output") | {
        "rendered": [{"content": "<system-reminder>Project rules loaded</system-reminder>"}]
    }
    cancel = _claude_user("u", "[Request interrupted by user]", interruptedByCancel=True)
    event, signal = claude_units(_write(tmp_path, hook, cancel))
    assert event.kind == "observation" and event.origin == "system"
    assert event.text == "Project rules loaded"
    assert signal.kind == "user_signal" and signal.signal == "interrupt"
    assert signal.interrupted_by_cancel and signal.text == "[Request interrupted by user]"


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


def test_queued_inline_images_stay_out_of_the_prompt(tmp_path: Path) -> None:
    row = _queued("Describe this", inlinedImagePaths=["photo one.png"])
    (message,) = claude_units(_write(tmp_path, row))
    assert message.kind == "user_message" and message.queued and message.body == "Describe this"
    assert message.images == ("photo one.png",)


def test_inline_images_survive_a_goal_echo(tmp_path: Path) -> None:
    status = _attachment("goal_status", "goal", condition="draw", met=False, sentinel=True)
    row = _queued("/goal draw", inlinedImagePaths=["drawing.png"])
    (message,) = claude_units(_write(tmp_path, status, row))
    assert message.kind == "user_message" and message.body == "draw"
    assert message.queued and message.images == ("drawing.png",)


def test_coordinator_goal_retains_the_original_status_and_delivery(tmp_path: Path) -> None:
    status = _attachment("goal_status", "goal", condition="draw", met=False, sentinel=True)
    row = _claude_user("u", "/goal draw", origin={"kind": "coordinator"}, promptSource="queued")
    (message,) = claude_units(_write(tmp_path, status, row))
    assert message.kind == "user_message" and message.body == "draw" and message.queued
    assert message.source.uuid == "goal" and message.relay and message.relay.via == "coordinator"


def test_forwarded_prompts_with_different_inline_images_are_distinct(tmp_path: Path) -> None:
    rows = [
        _queued(
            "Compare",
            origin={"kind": "unclassified"},
            forwardedIntent={"lineage": "chain", "source": "typed"},
            inlinedImagePaths=[path],
        )
        | {"uuid": str(index)}
        for index, path in enumerate(["first.png", "next.png", "first.png"])
    ]
    first, second = claude_units(_write(tmp_path, *rows))
    assert first.kind == "user_message" and first.images == ("first.png",)
    assert second.kind == "user_message" and second.images == ("next.png",)


def test_inline_images_keep_channel_ownership_and_merge_meta_paths(tmp_path: Path) -> None:
    prompt = (
        '<channel source="telegram" user="A" image_path="first.png">A</channel>'
        '<channel source="telegram" user="B" image_path="second.png">B</channel>'
    )
    row = _queued(prompt, origin={"kind": "channel"}, inlinedImagePaths=["second.png", "extra.png"])
    meta = _claude_user("m", "[Image: source: extra.png]", isMeta=True, parentUuid="a1")
    first, second = claude_units(_write(tmp_path, row, meta))
    assert (
        first.kind == "user_message"
        and first.body == "A"
        and first.images == ("first.png", "extra.png")
    )
    assert second.kind == "user_message" and second.body == "B" and second.images == ("second.png",)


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


def _blocking_error(error: str, call: str = "tx") -> Row:
    return _attachment(
        "hook_blocking_error",
        hookEvent="Stop",
        hookName="Review",
        toolUseID=call,
        durationMs=15,
        command="check draft",
        blockingError={"blockingError": error, "command": "check draft"},
    )


@pytest.mark.parametrize(
    "kind",
    [
        "hook_additional_context",
        "hook_cancelled",
        "hook_non_blocking_error",
        "hook_success",
        "hook_system_message",
        "hook_blocking_error",
    ],
)
def test_hook_attachment_fields(tmp_path: Path, kind: str) -> None:
    """False is an observed flag and must survive rendering."""
    row = _blocking_error("Needs edits") if kind == "hook_blocking_error" else _attachment(kind)
    if kind == "hook_additional_context":
        row["attachment"]["content"] = ["Setup"]
    row["attachment"].update(hookKinds=["review"], accountMemoryBatch=True, isStartup=False)
    (item,) = claude_units(_write(tmp_path, row))
    assert item.kind == "observation" and item.origin == "system"
    assert 'hookKinds: ["review"]' in item.text
    assert "accountMemoryBatch: true" in item.text and "isStartup: false" in item.text
    for field in ("accountMemoryBatch", "isStartup"):
        row["attachment"][field] = 1
        assert any(f"{field}: expected boolean" in error for error in unclassified(row))


@pytest.mark.parametrize("rendered", [True, False])
def test_blocking_hook_visibility(tmp_path: Path, rendered: bool) -> None:
    """Only the rendering is directly visible to the model."""
    row = _blocking_error("Needs edits")
    if rendered:
        row["rendered"] = [{"content": "<system-reminder>Review required</system-reminder>"}]
    (item,) = claude_units(_write(tmp_path, row))
    assert item.kind == "observation" and item.origin == "system"
    if rendered:
        assert item.text == "Review required\n[Not seen by the AI] blockingError: Needs edits"
    else:
        assert item.text.startswith("[Not seen by the AI] ")
        assert item.text.count("check draft") == item.text.count("Needs edits") == 1


@pytest.mark.parametrize(
    ("row", "field"),
    [
        (_attachment("hook_blocking_error", blockingError={"extra": 1}), "blockingError.extra"),
        (_claude_user("u", "text", hookFeedback={"extra": 1}), "hookFeedback.extra"),
        (
            _result("no", permissionDecision={**_ACCEPT, "hookFraming": {"extra": 1}}),
            "permissionDecision.hookFraming.extra",
        ),
    ],
)
def test_closed_hook_objects(tmp_path: Path, row: Row, field: str) -> None:
    """Nested additions require classification even when they look harmless."""
    with pytest.raises(ValueError, match=field + ": unknown field"):
        next(claude_units(_write(tmp_path, _call("Bash"), row)))


@pytest.mark.parametrize("first", [True, False])
@pytest.mark.parametrize(
    "delivery",
    [
        _claude_user("f", "Stop hook feedback: Missing tests\nMore", isMeta=True),
        _claude_user("f", "Review\nMissing tests", hookText=True),
        _result("Denied: Missing tests", is_error=True),
        None,
    ],
    ids=["stop", "hook", "denial", "unseen"],
)
def test_hook_error_once(tmp_path: Path, first: bool, delivery: Row | None) -> None:
    """The delivered wording wins regardless of record order."""
    rows = [
        _blocking_error("Missing tests"),
        _system("stop_hook_summary", hookErrors=["Missing tests"]),
    ]
    if delivery:
        rows.append(delivery)
    items = list(claude_units(_write(tmp_path, *(rows if first else reversed(rows)))))
    texts = [i.text for i in items if i.kind == "observation"]
    assert len(texts) == len(items)
    assert sum(t.count("Missing tests") for t in texts) == 1
    assert any("check draft" in t for t in texts)
    if delivery:
        assert "Missing tests" in texts[-1 if first else 0]
        assert "Not seen" not in texts[-1 if first else 0]


@pytest.mark.parametrize(
    ("text", "call"), [("unblocked", "tx"), ("blocked here", "tx"), ("blocked", "other")]
)
def test_unrelated_error_is_kept(tmp_path: Path, text: str, call: str) -> None:
    """Substrings and errors from another tool do not establish delivery."""
    hook, _ = claude_units(
        _write(tmp_path, _blocking_error("blocked", call), _result(text, is_error=True))
    )
    assert hook.kind == "observation" and "blocked" in hook.text


def test_rendered_hook_preserves_longer_words(tmp_path: Path) -> None:
    """Only the complete delivered line is redundant."""
    row = _blocking_error("blocked") | {"rendered": [{"content": "unblocked\nblocked"}]}
    assert _texts(list(claude_units(_write(tmp_path, row, _result("blocked", is_error=True))))) == [
        ("observation", "unblocked"),
        ("observation", "blocked"),
    ]


@pytest.mark.parametrize("in_body", [True, False])
def test_hook_lead_and_goal(tmp_path: Path, in_body: bool) -> None:
    """The harness lead has one event and cannot hide the goal or its verdict."""
    lead = "A hook supplied feedback."
    body = "Stop hook feedback:\n[ship it]: Missing tests"
    text = lead + "\n" + body if in_body else body
    fields = {
        "hookText": True,
        "hookTextLead": lead,
        "hookKinds": ["Stop", "lint"],
        "hookFeedback": {"event": "Review", "text_at": 3},
    }
    status = _attachment("goal_status", condition="ship it", reason="Missing tests", met=False)
    goal, intro, feedback, again = claude_units(
        _write(
            tmp_path,
            status,
            _claude_user("f", text, **fields),
            _claude_user("g", text, isMeta=True, sourceToolUseID="tx", **fields),
        )
    )
    assert goal.kind == "user_message" and goal.body == "ship it"
    assert intro.kind == "observation" and intro.text == lead
    for item in (feedback, again):
        assert item.kind == "observation" and item.origin == "system"
        assert item.text.startswith("Stop hook feedback:\n[[the user's /goal]]: Missing tests\n")
        assert item.text.count("Stop") == 1 and "text_at" not in item.text
        assert "Review" in item.text and "lint" in item.text


def test_hook_text_respects_authorship(tmp_path: Path) -> None:
    """A human origin is authoritative even when hook flags are present."""
    row = _claude_user("u", "My words", origin={"kind": "human"}, hookText=True)
    (item,) = claude_units(_write(tmp_path, row))
    assert item.kind == "user_message" and item.body == "My words"


@pytest.mark.parametrize(
    ("fields", "problem"),
    [
        ({"hookText": 1}, "hookText: expected boolean"),
        ({"hookFeedback": {"text_at": False}}, "text_at: expected integer"),
        (
            {"permissionDecision": {**_ACCEPT, "textBesideOwnRows": 1}},
            "textBesideOwnRows: expected boolean",
        ),
    ],
)
def test_hook_field_types(fields: Row, problem: str) -> None:
    """Offsets are integers and flags require JSON booleans."""
    assert any(problem in error for error in unclassified(_result("ok", **fields)))


def test_summary_without_attachment(tmp_path: Path) -> None:
    """Delivery can explain a summary even if the attachment is absent."""
    summary = _system("stop_hook_summary", toolUseID="tx", hookErrors=["Try later", "Other"])
    result = _result("Denied: Try later", is_error=True)
    assert _texts(list(claude_units(_write(tmp_path, summary, result)))) == [
        ("observation", "[Not seen by the AI] Other"),
        ("observation", "Denied: Try later"),
    ]


@pytest.mark.parametrize(
    ("source", "approval", "rejection"),
    [
        ("user_temporary", True, True),
        ("user_permanent", True, False),
        ("user_abort", False, True),
        ("user_reject", False, True),
        ("config", False, False),
        ("hook", False, False),
        ("classifier", False, False),
    ],
)
@pytest.mark.parametrize("decision", ["accept", "reject"])
def test_permission_sources(
    tmp_path: Path, source: str, approval: bool, rejection: bool, decision: str
) -> None:
    """An automatic denial can carry the same wording as a personal one."""
    reject = decision == "reject"
    row = _result(
        "User denied this tool use." if reject else "ok",
        is_error=reject,
        permissionDecision={"source": source, "decision": decision},
    )
    items = list(claude_units(_write(tmp_path, row)))
    expected = []
    if reject and rejection:
        expected.append("rejection")
    elif not reject and approval:
        expected.append("approval")
    assert [i.signal for i in items if i.kind == "user_signal"] == expected
    assert any(i.kind == "observation" for i in items) == ("rejection" not in expected)


@pytest.mark.parametrize("included", [True, False])
def test_hook_denial_framing(tmp_path: Path, included: bool) -> None:
    """The denial and its framing stay on the tool result."""
    lead = "Blocked by the hook."
    decision = {
        "source": "hook",
        "decision": "reject",
        "hookFraming": {"lead": lead},
        "textBesideOwnRows": True,
    }
    row = _result(
        (lead + " " if included else "") + "Try later",
        is_error=True,
        permissionDecision=decision,
        toolDenialKind="user-rejected",
    )
    (result,) = claude_units(_write(tmp_path, row))
    assert result.kind == "observation" and result.origin == "tool_result" and result.is_error
    assert result.text.count(lead) == 1 and "Try later" in result.text
    assert "textBesideOwnRows" not in result.text


def _bash_diff() -> Row:
    hunk = {
        "oldStart": 1,
        "oldLines": 1,
        "newStart": 1,
        "newLines": 2,
        "lines": ["-old", "+one", "+two"],
    }
    return {
        "changedFiles": ["a", "b", "c"],
        "changedLines": {"added": 2, "removed": 1},
        "createdFiles": ["b", "d"],
        "deletedFiles": ["e", "f"],
        "files": [
            {"filePath": "a", "hunks": [hunk]},
            {"filePath": "b", "created": True},
            {"filePath": "e", "deleted": True},
        ],
        "moreFiles": 2,
        "shared": True,
        "skipped": "large file",
        "screened": False,
    }


@pytest.mark.parametrize("failed", [True, False])
def test_command_file_changes(tmp_path: Path, failed: bool) -> None:
    """Failed and successful commands carry their diffs at different levels."""
    fields = {"bashEditDiff": _bash_diff()}
    row = _result(
        "output",
        is_error=failed,
        **(fields if failed else {"toolUseResult": {"stdout": "output", **fields}}),
    )
    _, result = claude_units(_write(tmp_path, _call("Bash", command="run"), row))
    assert (
        result.kind == "observation"
        and result.origin == "tool_result"
        and result.is_error == failed
    )
    assert result.text == (
        "output\na\n@@ -1,1 +1,2 @@\n-old\n+one\n+two\nb (created)\ne (deleted)\nc\nd (created)\nf (deleted)"
        "\n2 more files\nshared: true\nskipped: large file"
    )


@pytest.mark.parametrize(
    ("command", "omit"),
    [
        ("one\ntwo", True),
        ("one\nextra\ntwo", False),
        ("two\none", False),
        ("someone\ntwo", False),
        ("one\ntwosome", False),
    ],
)
def test_command_contains_added_lines(tmp_path: Path, command: str, omit: bool) -> None:
    """Whole adjacent lines can account for additions, never deletions or ranges."""
    row = _result("done", toolUseResult={"bashEditDiff": _bash_diff()})
    _, result = claude_units(
        _write(tmp_path, _call("Bash", command=f"cat >a <<EOF\n{command}\nEOF"), row)
    )
    assert result.kind == "observation" and "\na\n" in result.text
    assert "@@ -1,1 +1,2 @@\n-old" in result.text
    assert result.text.count("(added lines as in the command)") == int(omit)
    assert ("+one" not in result.text) == omit


@pytest.mark.parametrize(
    ("diff", "extra"),
    [
        ({}, ""),
        ({"moreFiles": 3}, "\n3 more files"),
        ({"unavailable": True}, "\ndiff unavailable"),
        ({"shared": [], "skipped": None, "screened": "secret"}, "\nscreened: secret"),
    ],
)
def test_partial_diff(tmp_path: Path, diff: Row, extra: str) -> None:
    """A diff can report only the reason details are missing."""
    (item,) = claude_units(_write(tmp_path, _result("done", bashEditDiff=diff)))
    assert item.kind == "observation" and item.text == "done" + extra


@pytest.mark.parametrize(
    "diff",
    [
        {"newKey": 1},
        {"changedLines": {"newKey": 1}},
        {"files": [{"newKey": 1}]},
        {"files": [{"hunks": [{"newKey": 1}]}]},
    ],
)
def test_closed_diff_objects(tmp_path: Path, diff: Row) -> None:
    """The enclosing tool payload remains open, even though its diff is closed."""
    row = _result("done", toolUseResult={"bashEditDiff": diff})
    with pytest.raises(ValueError, match="newKey"):
        next(claude_units(_write(tmp_path, _call("Bash"), row)))


def test_subagent_file_changes(tmp_path: Path) -> None:
    """Subagent changes are a UI notice, independent of the issuing tool."""
    row = _system("subagent_file_changes", content="Updates", bashEditDiff=_bash_diff())
    (item,) = claude_units(_write(tmp_path, row))
    assert item.kind == "observation" and item.origin == "system"
    assert item.text.startswith("[Not seen by the AI] Updates\na\n@@ -1,1 +1,2 @@\n")


@pytest.mark.parametrize(
    ("content", "meta", "expected"),
    [
        ('{ "n": 2 }', {"structuredContent": {"n": 2}}, '{ "n": 2 }'),
        ([_text("Report"), _text('{"n":2}')], {"structuredContent": {"n": 2}}, 'Report\n{"n":2}'),
        (
            [_text('{"n":2}'), _text("false")],
            {"structuredContent": {"result": [{"n": 2}, False]}, "_meta": {"count": 2}},
            '{"n":2}\nfalse\nmcpMeta._meta.count: 2',
        ),
        (
            [_text("part\none"), _text("part two")],
            {"structuredContent": {"result": ["part\none", "part two"]}},
            "part\none\npart two",
        ),
        (
            "shown",
            {"structuredContent": {"a": "shown", "b": "new words"}, "extra": "more words"},
            "shown\nmcpMeta.structuredContent.b: new words\nmcpMeta.extra: more words",
        ),
        ("ok", {"_meta": {"note": "server warning"}}, "ok\nmcpMeta._meta.note: server warning"),
    ],
)
def test_mcp_payload(tmp_path: Path, content: str | list[Row], meta: Row, expected: str) -> None:
    """Structured output can repeat one JSON block of a longer response."""
    row = _result("", mcpMeta=meta)
    row["message"]["content"][0]["content"] = content
    if isinstance(content, list):
        row["toolResultParts"] = content
    (item,) = claude_units(_write(tmp_path, row))
    assert item.kind == "observation" and item.tool_use_id == "tx" and item.text == expected


@pytest.mark.parametrize("rendered", [True, False])
@pytest.mark.parametrize(
    "instructions", ["Keep this rule", "New rule", ["Keep this rule", "New rule"]]
)
def test_server_instructions(tmp_path: Path, rendered: bool, instructions: str | list[str]) -> None:
    """New server wording can supplement a rendered rule or its raw blocks."""
    row = _attachment(
        "mcp_instructions_delta",
        addedBlocks=[] if rendered else ["Keep this rule"],
        addedServerInstructions=instructions,
    )
    if rendered:
        row["rendered"] = [{"content": "Keep this rule"}]
    items = list(claude_units(_write(tmp_path, row)))
    assert all(i.kind == "system_rules" for i in items)
    text = "\n".join(i.body for i in items if i.kind == "system_rules")
    assert text.count("Keep this rule") == 1
    assert text.count("New rule") == int("New rule" in instructions)
    if rendered and "New rule" in instructions:
        assert len(items) == 2


def test_executed_input_changes(tmp_path: Path) -> None:
    """A tool outside the edit family can also have its input changed."""
    call = _call("Search", pattern="old", path="same", flag=False)
    row = _result(
        "new", executedInput={"sources": ["hook"], "pattern": "new", "path": "same", "flag": 0}
    )
    _, result = claude_units(_write(tmp_path, call, row))
    assert result.kind == "observation" and result.tool_use_id == "tx"
    assert result.text == 'new\nInput that ran:\nsources: ["hook"]\npattern: new\nflag: 0'


@pytest.mark.parametrize("rendered", [True, False])
def test_memory_notice(tmp_path: Path, rendered: bool) -> None:
    """The reason can already be in the notice."""
    row = _attachment("memory_location_notice", lines=["First", "Second"], reason="New location")
    if rendered:
        row["rendered"] = [{"content": "New location here"}]
    (item,) = claude_units(_write(tmp_path, row))
    assert item.kind == "observation" and item.origin == "system"
    assert item.text == ("New location here" if rendered else "First\nSecond\nreason: New location")


@pytest.mark.parametrize(
    ("row", "field"),
    [
        (_attachment("credential_org"), "attachment.accountUuid"),
        (_assistant(_text("text")), "entrypointInherited"),
        (_attachment("date", date="today"), "entrypointInherited"),
        *[
            (_claude_user("u", "text"), key)
            for key in (
                "entrypointInherited",
                "clientPlatform",
                "turnAttributionKey",
                "senderMarks",
            )
        ],
        *[
            (row, prefix + key)
            for row, prefix in [
                (_queued("text", origin={"kind": "human"}), "attachment.origin."),
                (_claude_user("u", "text", origin={"kind": "human"}), "origin."),
            ]
            for key in ("subkind", "fireReason")
        ],
    ],
)
def test_bookkeeping_rejects_prose(row: Row, field: str) -> None:
    """Unconfirmed fields may contain identifiers and must fail closed on prose."""
    baseline = conversation_payload(row)
    row = deepcopy(row)
    parent = row
    *path, key = field.split(".")
    for step in path:
        parent = parent[step]
    parent[key] = "label"
    assert conversation_payload(row) == baseline
    parent[key] = "A new sentence."
    with pytest.raises(ValueError, match=key + ": unexpected whitespace"):
        conversation_payload(row)


@pytest.mark.parametrize("queued", [True, False])
def test_host_injected_preserves_origin(tmp_path: Path, queued: bool) -> None:
    """The host injection flag does not change the explicitly named author."""
    origin = {"kind": "human", "hostInjected": True}
    row = _queued("text", origin=origin) if queued else _claude_user("u", "text", origin=origin)
    (item,) = claude_units(_write(tmp_path, row))
    assert item.kind == "user_message" and item.body == "text"
    origin["hostInjected"] = 1
    assert any("hostInjected: expected boolean" in error for error in unclassified(row))


@pytest.mark.parametrize("field", ["entrypointInherited", "source"])
def test_system_bookkeeping(field: str) -> None:
    """The same row passes through both the record and subtype schemas."""
    for name in SCHEMA.root:
        if name.startswith("system:"):
            row = _system(name.removeprefix("system:"))
            assert conversation_payload(row | {field: "label"}) == conversation_payload(row)
            errors = unclassified(row | {field: "A new sentence."})
            for shape in ("record:system", name):
                assert f"{shape}.{field}: unexpected whitespace in bookkeeping" in errors


@pytest.mark.parametrize("source", ["config", "hook", "classifier"])
@pytest.mark.parametrize("decision", ["accept", "reject"])
def test_personal_denial_survives_automation(tmp_path: Path, source: str, decision: str) -> None:
    """An earlier accept or an automatic denial cannot erase a person's explicit refusal."""
    row = _result(
        _REJECT + "Wait here",
        is_error=True,
        permissionDecision={"source": source, "decision": decision},
        toolDenialKind="user-rejected",
    )
    if decision == "reject":
        row["toolDenialByPerson"] = True
    signal, message = claude_units(_write(tmp_path, row))
    assert signal.kind == "user_signal" and signal.signal == "rejection"
    assert "Wait here" not in signal.text
    assert message.kind == "user_message" and message.body == "Wait here"


@pytest.mark.parametrize("blank", [False, True])
def test_command_diff_multiple_hunks(tmp_path: Path, blank: bool) -> None:
    """One citation covers the file, including hunks that keep their context lines."""
    diff = _bash_diff()
    hunks = diff["files"][0]["hunks"]
    additions = ["  ", " "] if blank else ["one", "two"]
    hunks[0]["lines"] = ["-old", "+" + additions[0], " context"]
    hunks.append({**hunks[0], "oldStart": 7, "lines": ["-other", "+" + additions[1]]})
    _, item = claude_units(
        _write(
            tmp_path,
            _call("Bash", command="\n".join(additions)),
            _result("done", bashEditDiff=diff),
        )
    )
    assert item.kind == "observation"
    assert item.text.count("(added lines as in the command)") == int(not blank)
    assert item.text.count("@@ -") == 2 and "-other" in item.text and " context" in item.text
    assert [s[1:] for s in item.text.splitlines() if s.startswith("+")] == (
        additions if blank else []
    )


def test_stop_feedback_lead_keeps_goal_citation(tmp_path: Path) -> None:
    """The Stop prefix belongs to the verdict itself."""
    lead = "Stop hook feedback:"
    status = _attachment("goal_status", condition="ship it", reason="Try again", met=False)
    row = _claude_user("f", lead + " [ship it]: Try again", hookText=True, hookTextLead=lead)
    _, item = claude_units(_write(tmp_path, status, row))
    assert (
        item.kind == "observation"
        and item.text == "Stop hook feedback: [[the user's /goal]]: Try again"
    )


@pytest.mark.parametrize(
    "fields", [{"hookTextLead": "From hook"}, {"hookFeedback": {"event": "Review"}}]
)
def test_feedback_across_parts(tmp_path: Path, fields: Row) -> None:
    """A later delivery also accounts for the error when cutting just the first slice."""
    feedback = _claude_user("f", "Error text", sourceToolUseID="tx", **fields)
    path = _write(tmp_path, _blocking_error("Error text"), feedback, name="claude-demo.jsonl")
    first = write_part(path, 0, 1, None, tmp_path / "first", None, "test")
    second = write_part(path, 1, None, None, tmp_path / "second", None, "test")
    (notice,) = claude_units(first)
    assert (
        notice.kind == "observation"
        and "check draft" in notice.text
        and "Error text" not in notice.text
    )
    rest = list(claude_units(second))
    assert [notice, *rest] == list(claude_units(path))
    assert all(i.kind == "observation" and i.origin == "system" for i in rest)
    assert sum(i.text.count("Error text") for i in rest if i.kind == "observation") == 1


def test_hook_labels_only_supplement_the_body(tmp_path: Path) -> None:
    """A kind alone cannot change authorship. Duplicate labels add no wording."""
    human = _claude_user("u", "A request", hookKinds=["request"])
    hook = _claude_user(
        "h", "Review now", hookFeedback={"event": " Review "}, hookKinds=["lint", "lint ", "Review"]
    )
    assert _texts(list(claude_units(_write(tmp_path, human, hook)))) == [
        ("user_message", "A request"),
        ("observation", "Review now\nhookKinds[0]: lint"),
    ]


def test_empty_meta_is_independent_of_hook_framing(tmp_path: Path) -> None:
    """An empty meta record survives. A lead-only message has no second body."""
    rows = [
        _claude_user("m", "", isMeta=True),
        _claude_user("h", "Intro", hookText=True, hookTextLead="Intro"),
    ]
    assert _texts(list(claude_units(_write(tmp_path, *rows)))) == [
        ("observation", ""),
        ("observation", "Intro"),
    ]


@pytest.mark.parametrize("rendered", [True, False])
def test_distinct_blocking_command(tmp_path: Path, rendered: bool) -> None:
    """The nested invocation can differ from the configured command."""
    row = _blocking_error("  Needs edits\n")
    row["attachment"]["blockingError"]["command"] = "run checker"
    if rendered:
        row["rendered"] = [{"content": "Review: Needs edits"}]
    (item,) = claude_units(_write(tmp_path, row))
    assert item.kind == "observation" and item.text.count("Needs edits") == 1
    assert item.text.count("run checker") == 1
    if rendered:
        assert item.text.startswith("Review: Needs edits\n[Not seen by the AI] ")
    else:
        assert "check draft" in item.text


@pytest.mark.parametrize("delivered", [False, True])
def test_hook_error_whitespace_and_denial_lead(tmp_path: Path, delivered: bool) -> None:
    """A denial lead need not end in a colon or newline."""
    summary = _system("stop_hook_summary", hookErrors=[" Issue found\n"])
    rows = [summary, _blocking_error("\nIssue found  ")]
    if delivered:
        decision = {"decision": "reject", "source": "hook", "hookFraming": {"lead": " Refused — "}}
        rows.append(_result("Refused — Issue found", is_error=True, permissionDecision=decision))
    items = list(claude_units(_write(tmp_path, *rows)))
    assert len(items) == 1 + int(delivered)
    assert sum(i.text.count("Issue found") for i in items if i.kind == "observation") == 1


@pytest.mark.parametrize("rendered", [True, False])
def test_named_server_instructions_match_whole_lines(tmp_path: Path, rendered: bool) -> None:
    """Server names identify the extra sections. A short rule can occur inside a different word."""
    text = "unblocked\nKeep this rule"
    row = _attachment(
        "mcp_instructions_delta",
        addedBlocks=[] if rendered else [text],
        addedServerInstructions={"alpha": "blocked", "beta": "  Keep this rule\n"},
    )
    if rendered:
        row["rendered"] = [{"content": text}]
    original, extra = claude_units(_write(tmp_path, row))
    assert original.kind == "system_rules" and text in original.body
    assert extra.kind == "system_rules" and extra.name == "alpha" and extra.body == "blocked"


@pytest.mark.parametrize("value", [None, 42, [42], [["nested"]], {"demo": ["nested"]}])
def test_server_instructions_require_strings(value: object) -> None:
    """Only flat collections have a defined server attribution."""
    row = _attachment("mcp_instructions_delta", addedServerInstructions=value)
    assert any("addedServerInstructions" in error for error in unclassified(row))


@pytest.mark.parametrize("proposed", [{"plan": "draft"}, {}])
def test_executed_plan_already_given(tmp_path: Path, proposed: Row) -> None:
    """The accepted plan is in the correction or the result, including file-based approvals."""
    row = _result(
        "approved",
        permissionDecision=_ACCEPT,
        toolUseResult={"plan": "Final plan"},
        executedInput={"plan": "Final plan", "sources": ["review"]},
    )
    _, signal, result = claude_units(_write(tmp_path, _call("ExitPlanMode", **proposed), row))
    assert signal.kind == "user_signal" and result.kind == "observation"
    assert (signal.text + result.text).count("Final plan") == 1
    assert 'Input that ran:\nsources: ["review"]' in result.text


def test_shortened_executed_plan_is_shown(tmp_path: Path) -> None:
    """A plan that ran can be a part of the plan that the result quotes."""
    plan = "step one\nstep two"
    row = _result(
        f"User has approved your plan.\n{plan}",
        permissionDecision=_ACCEPT,
        toolUseResult={"plan": plan},
        executedInput={"plan": "step one", "sources": ["hook"]},
    )
    *_, result = claude_units(_write(tmp_path, _call("ExitPlanMode", plan=plan), row))
    assert result.kind == "observation"
    assert "plan: step one" in result.text.partition("Input that ran:")[2]


def test_known_brief_values() -> None:
    """Both values occur in recorded sessions."""
    for brief in ("other", "asked"):
        assert not unclassified(_claude_user("u", "go", brief=brief))
    assert unclassified(_claude_user("u", "go", brief="new"))


def test_subagent_notices_are_events(tmp_path: Path) -> None:
    """Two distinct changes may have identical summaries."""
    rows = [
        _system("subagent_file_changes", key, content=None, bashEditDiff={"changedFiles": ["a"]})
        for key in ("first", "next")
    ]
    assert (
        _texts(list(claude_units(_write(tmp_path, *rows))))
        == [("observation", "[Not seen by the AI] a")] * 2
    )


def test_conflicting_diff_locations() -> None:
    """Both representations may be present only when their payloads agree."""
    row = _result(
        "ok", bashEditDiff={"moreFiles": 1}, toolUseResult={"bashEditDiff": {"moreFiles": 2}}
    )
    assert any("bashEditDiff" in error for error in unclassified(row))


def test_same_diff_across_forks(tmp_path: Path) -> None:
    """A null outer diff cannot shadow the same successful command on a fork."""
    diff = _bash_diff()
    row = _result("ok", bashEditDiff=None, toolUseResult={"bashEditDiff": diff})
    assert not unclassified(row | {"bashEditDiff": diff})
    sources = [
        Source(
            path=_write(tmp_path, record | {"sessionId": name}, name=name),
            session_id=name,
            label=name,
        )
        for name, record in (("parent", row), ("child", row | {"bashEditDiff": diff}))
    ]
    output = tmp_path / "merged"
    result = merge(sources, output, claude.copy_key, conversation_payload)
    assert result.records == result.copies_dropped == 1
    (item,) = claude_units(output)
    assert item.kind == "observation" and item.text.count("+one") == 1


def test_null_hook_and_result_fields(tmp_path: Path) -> None:
    """Optional nulls have the same effect as omitted fields."""
    hook = _attachment("hook_blocking_error", command="check", blockingError=None)
    message = _claude_user("u", "go", hookFeedback=None)
    decision = {"decision": "reject", "source": "hook", "hookFraming": None}
    result = _result(
        "denied",
        is_error=True,
        permissionDecision=decision,
        executedInput=None,
        bashEditDiff=None,
        mcpMeta=None,
    )
    assert conversation_payload(hook) == conversation_payload(
        _attachment("hook_blocking_error", command="check")
    )
    assert conversation_payload(message) == conversation_payload(_claude_user("u", "go"))
    assert conversation_payload(result) == conversation_payload(
        _result(
            "denied", is_error=True, permissionDecision={"decision": "reject", "source": "hook"}
        )
    )
    assert _texts(list(claude_units(_write(tmp_path, hook, message, result)))) == [
        ("observation", "[Not seen by the AI] hook_blocking_error:\ncommand: check"),
        ("user_message", "go"),
        ("observation", "denied"),
    ]


@pytest.mark.parametrize(
    ("diff", "expected"),
    [
        ({"files": None, "moreFiles": None, "changedLines": None}, "done"),
        (
            {
                "files": [{"filePath": "a", "hunks": None}],
                "changedLines": {"added": None, "removed": None},
                "createdFiles": None,
                "changedFiles": None,
                "deletedFiles": None,
            },
            "done\na",
        ),
    ],
)
def test_nullable_diff_collections(tmp_path: Path, diff: Row, expected: str) -> None:
    """A missing hunk list still leaves its file path."""
    row = _result("done", bashEditDiff=diff, toolUseResult={"bashEditDiff": None})
    assert _texts(list(claude_units(_write(tmp_path, row)))) == [("observation", expected)]


@pytest.mark.parametrize(
    ("row", "field"),
    [
        (_system("subagent_file_changes", content=["text"]), "content"),
        (_claude_user("u", "body", hookTextLead=1), "hookTextLead"),
        (_claude_user("u", "body", hookFeedback={"event": 1}), "hookFeedback.event"),
        (_claude_user("u", "body", hookKinds="Stop"), "hookKinds"),
        (_result("no", permissionDecision={**_ACCEPT, "hookFraming": "bad"}), "hookFraming"),
        (
            _result("no", permissionDecision={**_ACCEPT, "hookFraming": {"lead": []}}),
            "hookFraming.lead",
        ),
        (_result("ok", executedInput="bad"), "executedInput"),
        (_result("ok", executedInput={"sources": "bad"}), "executedInput.sources"),
        (
            _attachment("hook_blocking_error", blockingError={"blockingError": []}),
            "blockingError.blockingError",
        ),
        (
            _attachment("hook_blocking_error", blockingError={"blockingError": "no", "command": 1}),
            "blockingError.command",
        ),
        (_attachment("hook_additional_context"), "content"),
        (_attachment("hook_additional_context", content="hello"), "content"),
        (_attachment("hook_blocking_error", command=1), "command"),
        (_attachment("memory_location_notice", lines="hello"), "lines"),
        (_attachment("mcp_instructions_delta", addedBlocks="hello"), "addedBlocks"),
        (_system("stop_hook_summary", hookErrors="oops"), "hookErrors"),
        (_system("stop_hook_summary", hookAdditionalContext="bad"), "hookAdditionalContext"),
    ],
)
def test_malformed_reported_values(row: Row, field: str) -> None:
    """Report malformed fields during preflight, before any text is emitted."""
    assert any(field in error for error in unclassified(row))


@pytest.mark.parametrize(
    ("diff", "field"),
    [
        ({"changedFiles": "a"}, "changedFiles"),
        ({"createdFiles": [1]}, "createdFiles"),
        ({"deletedFiles": [{}]}, "deletedFiles"),
        ({"changedLines": "one"}, "changedLines"),
        ({"files": [{}]}, "filePath"),
        ({"files": [{"filePath": ["a"]}]}, "filePath"),
        ({"files": [{"filePath": "a", "hunks": [{}]}]}, "hunk"),
        ({"files": [{"filePath": "a", "hunks": [{"lines": []}]}]}, "hunk"),
    ],
)
def test_malformed_diff_entries(diff: Row, field: str) -> None:
    """Paths and hunk ranges cannot be inferred from a partial file entry."""
    row = _result("ok", toolUseResult={"bashEditDiff": diff})
    assert any(field in error for error in unclassified(row))


@pytest.mark.parametrize("lines", ["+new", [False], None])
def test_malformed_hunk_lines(lines: object) -> None:
    """A hunk requires a list of complete text lines."""
    diff = _bash_diff()
    diff["files"][0]["hunks"][0]["lines"] = lines
    assert any("lines" in error for error in unclassified(_result("ok", bashEditDiff=diff)))


def test_counters_added_late_in_a_session() -> None:
    """Only long sessions write these fields. Prose in them must still fail."""
    position = {"after": {"tool_name": "Bash", "tool_use_id": "call-1"}, "total": 3}
    tracking = {"type": "data-flow-records", "v": 1, "sessionId": "s", "records": []}
    cost = {"type": "cost-state", "sessionId": "s"}
    assert not unclassified(tracking | {"delta": position})
    assert not unclassified(cost | {"modelCallCostUSD": 0.25})
    assert unclassified(tracking | {"delta": {"after": "words that nobody captured"}})
    assert unclassified(cost | {"modelCallCostUSD": "words that nobody captured"})


def test_the_session_of_a_request_is_an_identifier() -> None:
    """A session started from another one names the session that sent the request."""
    row = _assistant(_text("Done."))
    assert not unclassified(row | {"requestSessionId": "another-session"})
    assert unclassified(row | {"requestSessionId": "words that nobody captured"})


def test_a_rewound_prompt_keeps_both_messages(tmp_path: Path) -> None:
    """The cache names the replaced message but adds no words of its own."""
    cache: dict[str, Any] = {"type": "last-prompt", "sessionId": "s", "lastPrompt": "second"}
    cache |= {"leafUuid": "a", "explicit": True, "rewound": True, "cutUuid": "a"}
    rows = [
        _claude_user("a", "first", parentUuid="p"),
        cache,
        _claude_user("b", "second", parentUuid="p"),
    ]
    items = list(claude_units(_write(tmp_path, *rows)))
    assert [getattr(item, "body", None) for item in items] == ["first", "second"]
    assert unclassified(cache | {"rewound": "words that nobody captured"})
    assert unclassified(cache | {"cutUuid": "words that nobody captured"})
