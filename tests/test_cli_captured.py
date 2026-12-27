"""Offline transcript evidence and the public diagnostic boundary."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

from cli_tracking import captured
from cli_tracking.cuts import cut_errors, diagnostic
from intent_aligner.claude_schema import SCHEMA
from intent_aligner.units import claude_units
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
    fields = {"message:user.role", "message:user.content", "record:user.origin"}
    bookkeeping = {"record:user.cwd", "record:user.toolUseResult", "record:user.type"}
    result = captured.check((), [path], fields, bookkeeping)
    assert result.captured == {
        "message:user.content": "proven",
        "message:user.role": "not proven",
        "record:user.origin": "no occurrence",
    }
    assert result.free_text == ("record:user.cwd", "record:user.toolUseResult")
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
    ("row", "expected"),
    [
        (_claude_user("confidential", "hi", origin={"kind": "new_peer"}), "'new_peer'"),
        (_claude_user("confidential", "hi", origin={"kind": "a 'confidential' note"}), "<private>"),
        (_claude_user("confidential", "<confidential> hello"), "unknown tag"),
        (_claude_user("confidential", "<command-message>"), "Unrecognized local command"),
        ({"type": "queue-operation", "operation": "unhandled"}, "'unhandled'"),
        ({"type": "queue-operation", "operation": "confidential message"}, "<private>"),
        (
            _claude_user(
                "u",
                [{"type": "tool_result", "tool_use_id": "confidential", "content": "no"}],
                toolDenialKind="user-rejected",
            ),
            "Unrecognized rejection",
        ),
    ],
)
def test_only_public_values_in_cut_errors(
    tmp_path: Path, row: dict[str, Any], expected: str
) -> None:
    path = _write(tmp_path, row, name="private.jsonl")
    (failure,) = cut_errors((path,), keep_private=True)
    assert failure.private and str(path) in failure.private
    assert "ValueError" in failure.public and expected in failure.public
    assert "private.jsonl" not in failure.public and "confidential" not in failure.public
    (filtered,) = cut_errors((path,))
    assert filtered.public == failure.public and filtered.private is None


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
        public = diagnostic(path, exc)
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
