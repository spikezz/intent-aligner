"""Offline transcript evidence and the public diagnostic boundary."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from cli_tracking import candidate, captured
from cli_tracking.cuts import cut_errors, diagnostic
from intent_aligner.claude_schema import SCHEMA
from intent_aligner.units import claude_units
from tests.test_claude_capture import _call, _result
from tests.test_units import _attachment, _claude_user, _system, _write


def test_comparison_preserves_the_original_and_retries_without_rendered(tmp_path: Path) -> None:
    row = _attachment("date", date="today", changed=False)
    row["rendered"] = [{"content": "fixed text"}]
    path = _write(tmp_path, row, _attachment("task_reminder", "b", itemCount=2))
    original = path.read_bytes()
    fields = {
        "attachment:date.date",
        "attachment:date.changed",
        "attachment:task_reminder.itemCount",
        "record:attachment.rendered",
    }
    assert captured.check([path], [], fields, set()).captured == dict.fromkeys(fields, "proven")
    assert path.read_bytes() == original


def test_mutate_one_leaf_and_preserve_its_type() -> None:
    raw = {"parts": [None, {}, {"type": "text", "body": "words"}]}
    changed = captured._change(raw, ("parts", 2, "body"), "marker")
    assert changed["parts"][2]["body"].startswith("words") and changed != raw
    assert raw["parts"][2] == {"type": "text", "body": "words"}
    message = {"role": "user", "content": "hello"}
    modified = captured._change(message, ("content",), "marker")
    assert modified["role"] == "user" and modified["content"] != "hello"
    assert (
        captured._change(True, (), "marker") is False
        and captured._change(False, (), "marker") is True
    )
    assert captured._change([[], 2], (1,), "marker") == [[], 3]
    assert captured._change(-1.5, (), "marker") == -0.5
    assert not list(captured._leaves({"empty": [None]}))


def test_ignored_fields_and_missing_occurrences_are_distinct(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        {"type": "user", "message": {"content": "hello", "role": "user"}, "cwd": "one word"},
        {"type": "user", "message": {"content": "again"}, "toolUseResult": {"notes": ["a\nb"]}},
    )
    fields = {"record:user.cwd", "message:user.role", "message:user.content", "record:user.origin"}
    bookkeeping = {"record:user.toolUseResult", "record:user.type"}
    result = captured.check((), [path], fields, bookkeeping)
    assert result.captured == {
        "message:user.content": "proven",
        "message:user.role": "proven",
        "record:user.cwd": "not proven",
        "record:user.origin": "no occurrence",
    }
    assert result.free_text == ("record:user.toolUseResult",)
    assert "hello" not in result.model_dump_json()


def test_original_must_cut_even_without_rendered(tmp_path: Path) -> None:
    row = _attachment("date_change", newDate="now")
    del row["attachment"]["newDate"]
    row["rendered"] = [{"content": "unchanged"}]
    row["cwd"] = "unused"
    bad = _write(tmp_path, row, name="rendered.jsonl")
    broken = _write(tmp_path, _claude_user("u", "<unknown>"), name="broken.jsonl")
    fields = {"record:attachment.cwd", "message:user.content"}
    assert captured.check([bad], [broken], fields, set()).captured == dict.fromkeys(
        fields, "not proven"
    )


def test_change_alone_may_raise(tmp_path: Path) -> None:
    row = {"type": "queue-operation", "operation": "dequeue"}
    path = _write(tmp_path, row)
    field = "record:queue-operation.operation"
    assert captured.check([path], [], {field}, set()).captured == {field: "proven"}


def test_retry_hidden_then_visible_content_and_each_block(tmp_path: Path) -> None:
    hidden = _claude_user("a", "ignored", isCompactSummary=True)
    visible = _claude_user("b", [{"type": "text", "text": "visible"}])
    first = _write(tmp_path, hidden, name="first.jsonl")
    second = _write(tmp_path, hidden, visible, name="second.jsonl")
    field = "message:user.content"
    assert captured.check([first], [second], {field}, set()).captured == {field: "proven"}
    assert captured.check([second], [], {field}, set()).captured == {field: "proven"}
    row = _claude_user(
        "c",
        [{"type": "text", "text": "one"}, {"type": "text", "text": "two"}],
    )
    block = "block:user:text.text"
    assert captured.check([], [_write(tmp_path, row)], {block}, set()).captured[block] == "proven"


def test_probe_proof_precedes_local_access(tmp_path: Path) -> None:
    path = _write(tmp_path, _system("informational", content="example"))
    fields = {"record:system.content", "system:informational.content"}
    assert captured.check(
        [path], [tmp_path / "never-open"], fields, set()
    ).captured == dict.fromkeys(fields, "proven")


def test_command_checks_every_captured_field_without_session_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _write(tmp_path, _claude_user("u", "unpublished words"), name="private.jsonl")
    monkeypatch.setattr(sys, "argv", ["captured", str(path)])
    captured.main()
    output = capsys.readouterr().out
    assert (
        "message:user.content: proven" in output and "record:user.origin: no occurrence" in output
    )
    assert "unpublished" not in output and "private.jsonl" not in output
    assert len(output.splitlines()) == sum(
        field.handling == "captured"
        for shape in SCHEMA.root.values()
        for field in shape.fields.values()
    )


@pytest.mark.parametrize(
    "row",
    [
        _claude_user("confidential", "hi", origin={"kind": "new_peer"}),
        _claude_user("confidential", "hi", origin={"kind": "a 'confidential' note"}),
        _claude_user("confidential", "<confidential> hello"),
        _claude_user("confidential", "<command-message>"),
        {"type": "queue-operation", "operation": "unhandled"},
        {"type": "queue-operation", "operation": "confidential message"},
        _result("no", toolDenialKind="invalid"),
    ],
)
def test_cut_exceptions_expose_only_location(tmp_path: Path, row: dict[str, Any]) -> None:
    path = _write(tmp_path, row, name="private.jsonl")
    (failure,) = cut_errors((path,), keep_private=True)
    with pytest.raises(ValueError) as error:
        list(claude_units(path))
    assert failure.private == f"{path} ValueError: {error.value}"
    assert re.fullmatch(r"ValueError in intent_aligner\.\w+\.\w+:\d+", failure.public)
    (filtered,) = cut_errors((path,))
    assert filtered.public == failure.public and filtered.private is None
    with pytest.raises(ValidationError):
        candidate.Result(
            errors=(failure.public + " arbitrary exception text",), strict=True, findings=None
        )


def test_validation_and_external_value_errors_expose_location_only(tmp_path: Path) -> None:
    path = _write(tmp_path, _claude_user("u", "hi", sessionId=123))
    (error,) = cut_errors((path,), keep_private=True)
    assert error.public.startswith("ValidationError in ")
    assert (
        error.private and "input_value=123" in error.private and "input_value" not in error.public
    )
    try:
        raise ValueError("confidential")
    except ValueError as exc:
        public = diagnostic(exc)
    assert "confidential" not in public and "test_validation_and_external" in public
    assert public.rsplit(":", 1)[-1].isdigit()


def test_all_distinct_free_text_paths_need_markers(tmp_path: Path) -> None:
    name = "attachment:instructions.files"
    first = _attachment("instructions", files=[{"path": "guide", "content": "a first rule"}])
    second = _attachment(
        "instructions",
        files=[
            {"path": "guide", "content": "other rule"},
            {"path": "guide", "content": "other rule", "ignored": "dropped words"},
        ],
    )
    probe = _write(tmp_path, first, name="probe.jsonl")
    local = _write(tmp_path, second)
    assert captured.check([probe], [], {name}, set()).captured[name] == "proven"
    assert captured.check([probe], [local], {name}, set()).captured[name] == "not proven"


def test_free_text_cannot_be_proven_by_a_changed_id_or_exception(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    record = _claude_user("u", "visible text", cwd="private words")
    path = _write(tmp_path, record)
    name = "record:user.cwd"
    real = claude_units

    def changed_only(path: Path) -> Any:
        if "capture-" in path.read_text():
            return iter(())
        return real(path)

    monkeypatch.setattr(captured, "claude_units", changed_only)
    assert captured.check([path], [], {name}, set()).captured[name] == "not proven"

    def rejects(path: Path) -> Any:
        if "capture-" in path.read_text():
            raise ValueError
        return real(path)

    monkeypatch.setattr(captured, "claude_units", rejects)
    assert captured.check([path], [], {name}, set()).captured[name] == "not proven"


def test_repeats_requires_every_text_in_the_same_session(tmp_path: Path) -> None:
    name = "record:user.toolUseResult"
    valid = _write(
        tmp_path,
        _claude_user("u", "one two three", toolUseResult={"lines": ["one\ntwo", "two   three"]}),
        name="valid.jsonl",
    )
    missing = _write(
        tmp_path, _claude_user("u", "one two", toolUseResult={"lines": ["one two", "two three"]})
    )
    empty = _write(
        tmp_path,
        _claude_user("u", "one two", toolUseResult={"lines": ["word"]}),
        name="empty.jsonl",
    )

    def check(*paths: Path) -> str:
        return captured.check([], paths, set(), set(), frozenset({name})).repeats[name]

    assert check(valid) == "proven"
    assert check(valid, missing) == "not proven"
    assert check(empty) == "no occurrence"


def test_nested_enumeration_is_mutated_at_the_leaf(tmp_path: Path) -> None:
    path = _write(tmp_path, _claude_user("u", "hello", origin={"kind": "human"}))
    fields = {"record:user.origin.kind", "record:user.origin.producer"}
    assert captured.check([path], [], fields, set()).captured == {
        "record:user.origin.kind": "proven",
        "record:user.origin.producer": "no occurrence",
    }


def test_nested_proof_and_controls_preserve_adjacent_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = {"type": "user", "message": {"content": "first"}}
    last = _claude_user("u", "second", origin={"kind": "human"})
    path = tmp_path / "pair.jsonl"
    original = json.dumps(first) + json.dumps(last) + "\n"
    path.write_text(original)
    name = "record:user.origin.kind"
    assert captured.check([path], [], {name}, set()).captured[name] == "proven"

    def cut(copy: Path) -> Any:
        assert "first" in copy.read_text() and "second" in copy.read_text()
        return claude_units(copy)

    monkeypatch.setattr(candidate, "claude_units", cut)
    assert candidate._unknown(path)
    assert path.read_text() == original


def test_wildcard_resolves_annotation_notes_and_collapses_keys(tmp_path: Path) -> None:
    annotations = {
        "First?": {"notes": "first answer", "preview": "first preview"},
        "Next?": {"notes": "second answer", "preview": "second preview"},
    }
    reply = _result("done", toolUseResult={"annotations": annotations})
    path = _write(tmp_path, _call("AskUserQuestion"), reply)
    original = path.read_bytes()
    notes = "record:user.toolUseResult.annotations.*.notes"
    previews = "record:user.toolUseResult.annotations.*.preview"
    samples = captured._Evidence({notes}, set(), set()).sample([path], set())
    assert len(samples[notes]) == 1
    assert captured.check([path], [], {notes, previews}, set()).captured == {
        notes: "proven",
        previews: "not proven",
    }
    assert (
        captured.check([path], [], set(), {previews}, frozenset({notes})).repeats[notes] == "proven"
    )
    assert captured.check([path], [], set(), {previews}).free_text == (previews,)
    assert path.read_bytes() == original
