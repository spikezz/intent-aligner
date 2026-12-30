"""The unit cutters: error paths offline, record coverage on the built corpus."""

from __future__ import annotations

import doctest
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from intent_aligner import claude_cut, turns, units
from intent_aligner.claude_schema import SCHEMA
from intent_aligner.corpus import TOOL_ROOT
from intent_aligner.parts import record_line, unit_start, write_part
from intent_aligner.units import (
    Observation,
    SystemRules,
    ToolCall,
    UserMessage,
    UserSignal,
    claude_units,
    codex_units,
    conversation_units,
    rule_sections,
)

MERGED = sorted((TOOL_ROOT / "corpus" / "merged").glob("claude-*.jsonl"))
CODEX_MERGED = sorted((TOOL_ROOT / "corpus" / "merged").glob("codex-*.jsonl"))
needs_corpus = pytest.mark.skipif(not MERGED, reason="corpus not built")


def test_docstring_examples_hold() -> None:
    result = doctest.testmod(units)

    assert result.failed == 0 and result.attempted > 0, result


def _write(tmp_path: Path, *records: dict[str, Any], name: str = "merged.jsonl") -> Path:
    path = tmp_path / name
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    return path


def test_unknown_record_type_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="record:brand-new"):
        list(claude_units(_write(tmp_path, {"type": "brand-new"})))


@pytest.mark.parametrize("record", [{"sessionId": "s"}, {"type": None}, {"type": []}])
def test_a_record_without_a_string_type_raises(tmp_path: Path, record: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="has no record type"):
        list(claude_units(_write(tmp_path, record)))


def _claude_user(uuid: str, content: str | list[dict[str, Any]], **extra: Any) -> dict[str, Any]:
    return {
        "type": "user",
        "uuid": uuid,
        "sessionId": "s",
        "timestamp": "2026-01-01T00:00:00Z",
        "message": {"role": "user", "content": content},
        **extra,
    }


def test_trailing_system_reminder_moves_from_a_human_message_into_an_observation(
    tmp_path: Path,
) -> None:
    text = "fix the bug\nplease<system-reminder>\nbe brief\n</system-reminder>"
    path = _write(tmp_path, _claude_user("u1", text, origin={"kind": "human"}))

    reminder, message = claude_units(path)

    assert isinstance(reminder, Observation), reminder
    assert reminder.origin == "system", reminder
    assert reminder.text == "<system-reminder>\nbe brief\n</system-reminder>", reminder.text
    assert isinstance(message, UserMessage), message
    assert message.body == "fix the bug\nplease", message.body


@pytest.mark.parametrize("origin", [None, {"kind": "human"}])
def test_a_user_record_holding_only_system_reminders_is_a_system_observation(
    tmp_path: Path, origin: dict[str, str] | None
) -> None:
    record = _claude_user("u1", "<system-reminder>ctx</system-reminder>\n", origin=origin)

    (item,) = claude_units(_write(tmp_path, record))

    assert isinstance(item, Observation), item
    assert item.origin == "system", item
    assert item.text.strip() == "<system-reminder>ctx</system-reminder>", item.text


def test_a_queued_message_holding_only_system_reminders_is_a_system_observation(
    tmp_path: Path,
) -> None:
    queued = {
        "type": "attachment",
        "uuid": "a1",
        "sessionId": "s",
        "timestamp": "2026-01-01T00:00:00Z",
        "attachment": {
            "type": "queued_command",
            "prompt": "<system-reminder>ctx</system-reminder>",
            "origin": {"kind": "human"},
        },
    }

    (item,) = claude_units(_write(tmp_path, queued))

    assert isinstance(item, Observation), item
    assert item.text == "<system-reminder>ctx</system-reminder>", item.text


def test_relocated_between_messages_emits_no_unit(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        _claude_user("u1", "before"),
        {"type": "relocated", "relocatedCwd": "/new project", "sessionId": "s"},
        _claude_user("u2", "after"),
    )

    assert _texts(list(claude_units(path))) == [
        ("user_message", "before"),
        ("user_message", "after"),
    ]


def test_new_cli_state_records_are_known(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        {"type": "bridge-session", "sessionId": "s"},
        {"type": "api-request-blob", "sessionId": "s", "message": {"content": "x"}},
        {"type": "call-started", "sessionId": "s", "toolUseId": "t", "input": {}},
        _claude_user("u1", "hi", origin={"kind": "human"}),
    )

    items = list(claude_units(path))

    assert [type(i) for i in items] == [Observation, UserMessage], items


def test_an_observation_keeps_its_system_reminders(tmp_path: Path) -> None:
    text = "<system-reminder>ctx</system-reminder>\ntask done"
    record = _claude_user("u1", text, origin={"kind": "task-notification"})

    (item,) = claude_units(_write(tmp_path, record))

    assert isinstance(item, Observation), item
    assert item.text == text, item.text


def test_system_reminders_beside_an_interrupt_become_an_observation(tmp_path: Path) -> None:
    text = f"{units.INTERRUPT_MARKERS[0]}<system-reminder>ctx</system-reminder>"

    reminder, signal = claude_units(_write(tmp_path, _claude_user("u1", text)))

    assert isinstance(reminder, Observation), reminder
    assert reminder.text == "<system-reminder>ctx</system-reminder>", reminder.text
    assert isinstance(signal, UserSignal), signal
    assert signal.text == units.INTERRUPT_MARKERS[0], signal.text


def test_image_source_without_a_message_raises(tmp_path: Path) -> None:
    orphan = {
        "type": "user",
        "isMeta": True,
        "uuid": "u",
        "message": {"content": [{"type": "text", "text": "[Image: source: /a.png]"}]},
    }

    with pytest.raises(ValueError, match="follows no user message"):
        list(claude_units(_write(tmp_path, orphan)))


def _queued(prompt: str | list[dict[str, Any]], **extra: Any) -> dict[str, Any]:
    return {
        "type": "attachment",
        "uuid": "a1",
        "sessionId": "s",
        "timestamp": "2026-01-01T00:00:00Z",
        "attachment": {"type": "queued_command", "prompt": prompt, **extra},
    }


@pytest.fixture
def prompt_session(tmp_path: Path) -> Path:
    human = {"kind": "human"}
    return _write(
        tmp_path,
        _claude_user("u1", "<system-reminder>ctx</system-reminder>", origin=human),
        _claude_user("u2", "SDK prompt"),
        _queued("queued prompt", origin=human),
        _claude_user("u3", "host prompt", hostSaysNotTyped=True),
        _claude_user("u4", "labelled prompt", origin=human),
    )


def test_human_prompts_follows_the_units_file(prompt_session: Path) -> None:
    messages = list(turns.human_prompts(prompt_session))

    assert messages == [
        item for item in claude_units(prompt_session) if isinstance(item, UserMessage)
    ]
    assert [message.body for message in messages] == [
        "SDK prompt",
        "queued prompt",
        "labelled prompt",
    ]


def test_turns_writes_the_indexed_user_message(
    prompt_session: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "turn.json"
    monkeypatch.setattr(
        sys, "argv", ["turns", str(prompt_session), "--index", "1", "--out", str(out)]
    )

    turns.main()

    messages = [item for item in claude_units(prompt_session) if isinstance(item, UserMessage)]
    assert messages[1].queued and messages[1].body == "queued prompt"
    assert out.read_text() == messages[1].model_dump_json(indent=2) + "\n"


def test_turns_reports_the_user_message_count_for_an_invalid_index(
    prompt_session: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "turn.json"
    monkeypatch.setattr(
        sys, "argv", ["turns", str(prompt_session), "--index", "3", "--out", str(out)]
    )

    with pytest.raises(SystemExit) as error:
        turns.main()

    assert error.value.code == f"{prompt_session} has 3 human prompts; --index 3 is out of range."
    assert not out.exists()


# Shapes seen in local sessions from CLI 2.0-2.1.358: -p and VS Code prompts, typed
# text starting with "/", and the wrappers around a user's action.
@pytest.mark.parametrize(
    ("content", "body"),
    [
        ("hey", "hey"),
        ("/notes.md\nread this", "/notes.md\nread this"),
        (
            "<command-message>grill-me</command-message>\n<command-name>/grill-me</command-name>"
            "\n<command-args>the plan</command-args>",
            "/grill-me the plan",
        ),
        ("<bash-input>git status</bash-input>", "<bash-input>git status</bash-input>"),
        (
            [
                {"type": "text", "text": "<ide_opened_file>a.py</ide_opened_file>"},
                {"type": "text", "text": "fix it"},
            ],
            "<ide_opened_file>a.py</ide_opened_file>\nfix it",
        ),
        (
            "<bridge_context>\nchat_type: p2p\n</bridge_context>\n\nleona?",
            "leona?",
        ),
    ],
)
def test_unlabelled_text_is_the_users(
    tmp_path: Path, content: str | list[dict[str, Any]], body: str
) -> None:
    (item,) = claude_units(_write(tmp_path, _claude_user("u1", content)))

    assert isinstance(item, UserMessage), item
    assert (item.body, item.queued) == (body, False), item


def test_unlabelled_shell_output_is_a_system_observation(tmp_path: Path) -> None:
    text = "<bash-stdout>On branch main</bash-stdout><bash-stderr></bash-stderr>"

    (item,) = claude_units(_write(tmp_path, _claude_user("u1", text)))

    assert isinstance(item, Observation), item
    assert (item.origin, item.text) == ("system", text), item


@pytest.mark.parametrize(
    "record",
    [
        _claude_user("u1", "Continue from where you left off.", isMeta=True),
        _claude_user("u1", "summary", isCompactSummary=True),
    ],
)
def test_unlabelled_cli_text_is_not_a_message(tmp_path: Path, record: dict[str, Any]) -> None:
    items = list(claude_units(_write(tmp_path, record)))

    assert not any(isinstance(i, UserMessage) for i in items), items


def test_an_unknown_leading_tag_raises(tmp_path: Path) -> None:
    record = _claude_user("u1", "<brand-new-wrapper>x</brand-new-wrapper>")

    with pytest.raises(ValueError, match="unknown tag"):
        list(claude_units(_write(tmp_path, record)))


def test_a_subagent_prompt_raises(tmp_path: Path) -> None:
    record = _claude_user("u1", "Warmup", isSidechain=True)

    with pytest.raises(ValueError, match="subagent prompt"):
        list(claude_units(_write(tmp_path, record)))


def test_a_telegram_message_is_the_users(tmp_path: Path) -> None:
    text = '<channel source="plugin:telegram:telegram">hi</channel>'
    channel = {"kind": "channel", "server": "plugin:telegram:telegram"}
    path = _write(
        tmp_path,
        _claude_user("u1", text, isMeta=True, origin=channel),
        _queued(text, isMeta=True, origin=channel),
    )

    first, second = claude_units(path)

    assert isinstance(first, UserMessage) and isinstance(second, UserMessage), (first, second)
    assert (first.body, first.queued, second.body, second.queued) == ("hi", False, "hi", True)
    assert first.relay == second.relay and first.relay is not None
    assert first.relay.via == "plugin:telegram:telegram" and first.relay.sender is None


@pytest.mark.parametrize(
    ("prompt", "kind"),
    [
        ("change the plan", UserMessage),
        ("<task-notification>done</task-notification>", Observation),
    ],
)
def test_an_unlabelled_queued_message(tmp_path: Path, prompt: str, kind: type) -> None:
    (item,) = claude_units(_write(tmp_path, _queued(prompt, commandMode="prompt")))

    assert isinstance(item, kind), item


def _attachment(kind: str, uuid: str = "a1", **fields: Any) -> dict[str, Any]:
    return {
        "type": "attachment",
        "uuid": uuid,
        "sessionId": "s",
        "timestamp": "2026-01-01T00:00:00Z",
        "attachment": {"type": kind, **fields},
    }


def _system(subtype: str | None, uuid: str = "s1", **fields: Any) -> dict[str, Any]:
    return {
        "type": "system",
        "subtype": subtype,
        "uuid": uuid,
        "sessionId": "s",
        "timestamp": "2026-01-01T00:00:00Z",
        **fields,
    }


def _texts(items: list[units.Item]) -> list[tuple[str, str]]:
    return [
        (item.kind, item.body if isinstance(item, units.Segmentable) else item.text)
        for item in items
    ]


def test_every_attachment_and_subtype_is_classified_once() -> None:
    kinds = [name for name in SCHEMA.root if name.startswith("attachment:")]
    subtypes = [name for name in SCHEMA.root if name.startswith("system:")]
    assert len(kinds) == 53 and len(subtypes) == 12
    for name in subtypes:
        assert SCHEMA.root[name].fields.keys() <= SCHEMA.root["record:system"].fields.keys()


@pytest.mark.parametrize(
    "record",
    [_attachment("brand_new"), _system("brand_new"), _system(None)],
    ids=["attachment", "subtype", "no subtype"],
)
def test_an_unclassified_attachment_or_subtype_raises(
    tmp_path: Path, record: dict[str, Any]
) -> None:
    with pytest.raises(ValueError, match=r"docs/public/architecture\.md"):
        list(claude_units(_write(tmp_path, record)))


def test_a_setting_is_an_observation_only_when_it_changes(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        _attachment("plan_mode", "a1", planFilePath="/p.md"),
        _attachment("plan_mode", "a2", planFilePath="/p.md"),
        _attachment("plan_mode_exit", "a3", planFilePath="/p.md"),
        _attachment("plan_mode", "a4", planFilePath="/p.md"),
        _attachment("date", "a5", date="2026-01-01"),
        _attachment("date_change", "a6", newDate="2026-01-01"),
        _attachment("date_change", "a7", newDate="2026-01-02"),
    )

    assert _texts(list(claude_units(path))) == [
        ("system_rules", "plan_mode:\nplanFilePath: /p.md"),
        ("system_rules", "plan_mode_exit:\nplanFilePath: /p.md"),
        ("observation", "plan mode active. See rules a1#rule-1."),
        ("observation", "date:\ndate: 2026-01-01"),
        ("observation", "date:\ndate: 2026-01-02"),
    ]


def test_a_deferred_tools_record_without_entries_is_not_a_change(tmp_path: Path) -> None:
    entries = [{"name": "Monitor", "description": "Watch a script."}]
    path = _write(
        tmp_path,
        _attachment("deferred_tools_record", "a1", entries=entries),
        _attachment("deferred_tools_record", "a2", entries=[], toolInputCopies=[{"id": "t"}]),
        _attachment("deferred_tools_record", "a3", entries=entries),
    )

    assert _texts(list(claude_units(path))) == [
        ("observation", "deferred_tools_record:\nentries: Monitor: Watch a script.")
    ]


def test_first_nudge_is_kept_and_repetitions_are_counted(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        _attachment("todo_reminder", "a1", content=[], itemCount=0),
        _attachment("critical_system_reminder", "a2", content="stay in scope"),
        _attachment("todo_reminder", "a3", content=[], itemCount=0),
        _attachment("thinking_drop", "a4"),
    )
    nudges: Counter[str] = Counter()

    items = list(claude_units(path, nudges))

    assert _texts(items) == [
        ("observation", "todo_reminder:\nitemCount: 0"),
        ("system_rules", "stay in scope"),
    ]
    assert nudges == Counter(todo_reminder=1), nudges


def test_nudges_ignore_changing_counts_but_keep_the_first_of_each_kind_and_session(
    tmp_path: Path,
) -> None:
    merged = _write(
        tmp_path,
        _attachment("total_tokens_reminder", "a", text="Budget 10"),
        _attachment("total_tokens_reminder", "b", text="Budget 20"),
        _attachment("todo_reminder", "c", itemCount=2),
        _attachment("total_tokens_reminder", "d", text="Budget 30"),
        _attachment("todo_reminder", "e", itemCount=3),
        _attachment("total_tokens_reminder", "f", text="Budget 40") | {"sessionId": "other"},
        _attachment("total_tokens_reminder", "g", text="Budget 50"),
    )
    nudges: Counter[str] = Counter()
    items = list(claude_units(merged, nudges))
    assert _texts(items) == [
        ("observation", "Budget 10"),
        ("observation", "todo_reminder:\nitemCount: 2"),
        ("observation", "Budget 40"),
    ]
    assert nudges == Counter(total_tokens_reminder=3, todo_reminder=1)

    part = write_part(merged, 2, None, None, tmp_path / "part", None, "test")
    repeated: Counter[str] = Counter()
    assert list(claude_units(part, repeated)) == items[1:]
    assert repeated == Counter(total_tokens_reminder=2, todo_reminder=1)


def test_attachments_between_a_message_and_its_image_source_keep_the_image(
    tmp_path: Path,
) -> None:
    image = {"type": "image", "source": {"type": "base64", "data": ""}}
    source = _claude_user(
        "u2", [{"type": "text", "text": "[Image: source: /a.png]"}], isMeta=True, parentUuid="a1"
    )
    path = _write(
        tmp_path,
        _claude_user("u1", [{"type": "text", "text": "crop it"}, image], origin={"kind": "human"}),
        _attachment("critical_system_reminder", "a1", content="stay in scope")
        | {"parentUuid": "u1"},
        source,
    )

    message, event = claude_units(path)

    assert isinstance(message, UserMessage), message
    assert message.images == ("/a.png",), message.images
    assert isinstance(event, SystemRules), event


def test_a_file_opened_in_the_ide_is_the_users_the_first_time(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        _attachment("opened_file_in_ide", "a1", filename="/a.py"),
        _attachment("opened_file_in_ide", "a2", filename="/a.py"),
    )

    (item,) = claude_units(path)

    assert isinstance(item, UserMessage), item
    assert item.body == claude_cut._IDE_OPENED_FILE.format("/a.py"), item.body


_GOAL = (
    "<command-name>/goal</command-name>\n            <command-message>goal</command-message>"
    "\n            <command-args>ship the\nparser</command-args>"
)


@pytest.mark.parametrize(
    "command",
    [_claude_user("u1", _GOAL), _system("local_command", "u1", content=_GOAL)],
    ids=["user record", "system record"],
)
def test_a_goal_is_the_users_and_its_relays_cite_it(
    tmp_path: Path, command: dict[str, Any]
) -> None:
    path = _write(
        tmp_path,
        command,
        _attachment("goal_status", "a0", met=False, condition="ship the\nparser", sentinel=True),
        _claude_user("u2", _GOAL),
        _claude_user("u3", "Goal check-in: «ship the parser» is still active.", isMeta=True),
        _attachment("goal_status", "a1", met=False, condition="ship the\nparser", reason="no"),
    )

    message, repeated, check_in, verdict = claude_units(path)
    assert isinstance(repeated, UserMessage) and repeated.body == _GOAL

    assert isinstance(message, UserMessage) and message.body == _GOAL, message
    assert isinstance(check_in, Observation) and isinstance(verdict, Observation), check_in
    assert check_in.text == "Goal check-in: «[the user's /goal]» is still active.", check_in
    assert (
        verdict.text
        == "[Not seen by the AI] goal_status:\ncondition: ship the\nparser\nmet: false\nreason: no"
    ), verdict


def test_a_goal_first_seen_in_its_sentinel_is_the_users(tmp_path: Path) -> None:
    sentinel = _attachment("goal_status", met=False, condition="ship the\nparser", sentinel=True)

    (message,) = claude_units(_write(tmp_path, sentinel, _claude_user("u1", _GOAL)))

    assert isinstance(message, UserMessage) and message.body == "ship the\nparser", message


def test_a_goal_status_for_an_unseen_goal_states_it_first(tmp_path: Path) -> None:
    status = _attachment("goal_status", met=True, condition="ship it", reason="done")

    message, verdict = claude_units(_write(tmp_path, status))

    assert isinstance(message, UserMessage) and message.body == "ship it", message
    assert isinstance(verdict, Observation), verdict
    assert (
        verdict.text
        == "[Not seen by the AI] goal_status:\ncondition: ship it\nmet: true\nreason: done"
    ), verdict


def test_a_goal_command_without_an_objective_is_not_a_message(tmp_path: Path) -> None:
    empty = _GOAL.replace("ship the\nparser", "")

    items = list(claude_units(_write(tmp_path, _claude_user("u1", empty))))

    assert not any(isinstance(i, UserMessage) for i in items), items


def test_system_events_are_observations_and_system_state_is_not(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        _system("turn_duration", "s1", durationMs=5),
        _system("compact_boundary", "s2", content="Conversation compacted"),
        _system(
            "api_error",
            "s3",
            error={"status": 529, "headers": {"date": "x"}},
            retryAttempt=1,
            maxRetries=10,
        ),
        _system("model_refusal_no_fallback", "s4", content="", apiRefusalExplanation="refused"),
    )

    assert _texts(list(claude_units(path))) == [
        ("observation", "Conversation compacted"),
        (
            "observation",
            "[Not seen by the AI] api_error:\nstatus: 529\nretryAttempt: 1\nmaxRetries: 10",
        ),
        ("observation", "refused"),
    ]


def test_a_model_fallback_is_a_system_observation(tmp_path: Path) -> None:
    record = {
        "type": "assistant",
        "uuid": "x1",
        "sessionId": "s",
        "timestamp": "2026-01-01T00:00:00Z",
        "message": {
            "model": "m",
            "content": [{"type": "fallback", "from": {"model": "a"}, "to": {"model": "b"}}],
        },
    }

    (item,) = claude_units(_write(tmp_path, record))

    assert isinstance(item, Observation), item
    assert (item.origin, item.text) == ("system", "fallback:\nfrom: a\nto: b"), item


def test_a_pdf_returned_by_a_read_is_skipped_like_an_image(tmp_path: Path) -> None:
    document = {"type": "document", "source": {"type": "base64", "data": ""}}
    record = _claude_user("u1", [document], isMeta=True)

    items = list(claude_units(_write(tmp_path, record)))

    assert items == [], items


def test_an_unknown_block_in_a_user_message_raises(tmp_path: Path) -> None:
    record = _claude_user("u1", [{"type": "brand_new"}], origin={"kind": "human"})

    with pytest.raises(ValueError, match="block:user:brand_new"):
        list(claude_units(_write(tmp_path, record)))


@pytest.fixture(scope="module", params=MERGED, ids=lambda p: p.name)
def cut(request: pytest.FixtureRequest) -> tuple[list[dict[str, Any]], list[units.Item]]:
    path: Path = request.param
    with path.open(encoding="utf-8") as f:
        records = [json.loads(line) for line in f]
    return records, list(claude_units(path))


@needs_corpus
def test_every_human_message_and_tool_block_appears_once(
    cut: tuple[list[dict[str, Any]], list[units.Item]],
) -> None:
    _check_record_coverage(*cut)


def _only_reminders(text: str) -> bool:
    depth = 0
    for i, token in enumerate(re.split(r"(</?system-reminder(?:\s[^>]*)?>)", text)):
        if i % 2:
            depth += -1 if token.startswith("</") else 1
            if depth < 0:
                return False
        elif not depth and token.strip():
            return False
    return depth == 0 and bool(text.strip())


def _check_record_coverage(records: list[dict[str, Any]], items: list[units.Item]) -> None:
    records = list(
        {
            r["uuid"]: r for r in records if "uuid" in r and "missing" not in r.get("_merge", {})
        }.values()
    )
    # Only labelled messages can be counted from the records: unlabelled text is the
    # user's or not by the cutter's own rules.
    labelled = set()
    reminders = set()
    for record in records:
        queued = record["type"] == "attachment" and record["attachment"]["type"] == "queued_command"
        row = record["attachment"] if queued else record
        if (row.get("origin") or {}).get("kind") != "human":
            continue
        content = row["prompt"] if queued else row["message"]["content"]
        if isinstance(content, str):
            only_reminders = _only_reminders(content)
        else:
            only_reminders = all(b["type"] == "text" for b in content) and _only_reminders(
                "\n".join(b["text"] for b in content)
            )
        if only_reminders and not row.get("inlinedImagePaths"):
            reminders.add(record["uuid"])
        else:
            labelled.add(record["uuid"])
    blocks = Counter(
        b["type"]
        for r in records
        if r["type"] in ("user", "assistant") and isinstance(r["message"]["content"], list)
        for b in r["message"]["content"]
    )
    kinds = Counter(type(item).__name__ for item in items)
    stopped = sum(
        isinstance(x, UserSignal)
        and x.signal in ("rejection", "interrupt")
        and x.tool_use_id is not None
        for x in items
    )
    results = sum(isinstance(x, Observation) and x.origin == "tool_result" for x in items)

    sources = Counter(x.source.uuid for x in items if isinstance(x, UserMessage))
    assert labelled <= sources.keys(), (labelled - sources.keys(), kinds)
    assert reminders.isdisjoint(sources)
    assert reminders <= {
        x.source.uuid for x in items if isinstance(x, Observation) and x.origin == "system"
    }
    assert max(sources.values(), default=1) == 1, sources.most_common(3)
    assert kinds["ToolCall"] == blocks["tool_use"], (kinds, blocks)
    assert stopped + results == blocks["tool_result"], (stopped, results, blocks)


@pytest.mark.parametrize("queued", [False, True])
def test_labelled_record_coverage_offline(tmp_path: Path, queued: bool) -> None:
    reminder = "<system-reminder>context</system-reminder>"
    quoted = f"Explain {reminder} here."
    image = {"type": "image", "source": {"type": "base64", "data": ""}}
    human = {"kind": "human"}

    def message(key: str, content: str | list[dict[str, Any]]) -> dict[str, Any]:
        if queued:
            return _queued(content, origin=human) | {"uuid": key}
        return _claude_user(key, content, origin=human)

    records = [
        message("alone", reminder),
        message("words", reminder + "\nRead this."),
        message("photo", [image, {"type": "text", "text": reminder}]),
        _claude_user("source", "[Image: source: photo.png]", isMeta=True, parentUuid="photo"),
        message("quote", quoted),
    ]
    items = list(claude_units(_write(tmp_path, *records)))
    _check_record_coverage(records, items)
    assert len(items) == 6
    assert [(i.source.uuid, i.text) for i in items if isinstance(i, Observation)] == [
        ("alone", reminder),
        ("words", reminder),
        ("photo", reminder),
    ]
    assert [
        (i.source.uuid, i.body, i.images, i.queued) for i in items if isinstance(i, UserMessage)
    ] == [
        ("words", "Read this.", (), queued),
        ("photo", "[image]", ("photo.png",), queued),
        ("quote", quoted, (), queued),
    ]


@pytest.mark.parametrize("path", MERGED + CODEX_MERGED, ids=lambda p: p.name)
def test_tool_results_follow_their_calls(path: Path) -> None:
    seen: set[str] = set()
    for item in conversation_units(path):
        if isinstance(item, ToolCall):
            seen.add(item.tool_use_id)
        elif isinstance(item, Observation | UserSignal) and item.tool_use_id is not None:
            assert item.tool_use_id in seen, f"result before its call: {item.source}"


def test_unknown_platform_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="names no platform"):
        conversation_units(_write(tmp_path, name="pi-1.jsonl"))


def _codex(kind: str, payload: dict[str, Any], line: int) -> dict[str, Any]:
    return {
        "timestamp": "2026-09-19T19:47:51.691Z",
        "ordinal": line,
        "type": kind,
        "payload": payload,
        "_merge": {"session": "s"},
    }


def _codex_user(text: str, line: int) -> dict[str, Any]:
    message = {"type": "UserMessage", "id": f"m{line}", "content": [{"type": "text", "text": text}]}
    return _codex("event_msg", {"type": "item_completed", "item": message}, line)


def test_codex_unknown_event_raises(tmp_path: Path) -> None:
    record = _codex("event_msg", {"type": "brand_new"}, 0)

    with pytest.raises(ValueError, match="unknown event type 'brand_new'"):
        list(codex_units(_write(tmp_path, record)))


def test_codex_uses_only_readable_reasoning_summaries_once(tmp_path: Path) -> None:
    record = {"type": "reasoning", "encrypted_content": "opaque"}
    summary = [{"type": "summary_text", "text": text} for text in ("One", " ", "Two")]
    unnumbered = _codex("response_item", {**record, "id": None, "summary": summary[-1:]}, 6)
    del unnumbered["ordinal"]
    unnumbered["_merge"].update(file="segment", line=3)
    path = _write(
        tmp_path,
        _codex("response_item", record, 0),
        _codex("response_item", {**record, "summary": []}, 1),
        _codex("response_item", {**record, "summary": summary, "id": "rs"}, 2),
        _codex("event_msg", {"type": "item_completed", "item": {"type": "Reasoning"}}, 3),
        _codex_user("Another", 4),
        _codex("response_item", {**record, "summary": summary[:1]}, 5),
        unnumbered,
    )
    first, user, numbered, last = codex_units(path)
    assert isinstance(first, units.AIThinking) and first.source.uuid == "rs"
    assert first.text == "One\n\nTwo"
    assert isinstance(user, UserMessage) and not user.queued
    assert isinstance(numbered, units.AIThinking) and numbered.source.uuid == "s:5"
    assert numbered.text == "One"
    assert isinstance(last, units.AIThinking) and last.source.uuid == "s:segment:3"
    assert last.text == "Two"


def test_codex_reasoning_reaches_only_the_first_call(tmp_path: Path) -> None:
    record = {"type": "reasoning", "summary": [{"type": "summary_text", "text": "inspect"}]}
    call = {"type": "function_call", "name": "read", "arguments": "{}"}
    path = _write(
        tmp_path,
        _codex("response_item", record, 0),
        _codex("response_item", {**call, "id": "a", "call_id": "c1"}, 1),
        _codex("response_item", {**call, "id": "b", "call_id": "c2"}, 2),
        _codex_user("More", 3),
    )
    items = list(codex_units(path))
    assert isinstance(items[0], units.AIThinking) and items[0].message_id is None
    assert units.thinking_before(items, 1) == [0]
    assert units.thinking_before(items, 2) == []
    assert isinstance(items[3], UserMessage) and items[3].queued


def test_codex_question_answer_replaces_the_acknowledgement(tmp_path: Path) -> None:
    call = {
        "type": "function_call",
        "id": "fc",
        "call_id": "c1",
        "name": "request_user_input_async",
        "arguments": '{"questions": []}',
    }
    ack = {
        "type": "function_call_output",
        "id": "o",
        "call_id": "c1",
        "output": '{"accepted":true}',
    }
    answer = {
        "question": "推吗？",
        "answer": "推",
        "questionItemId": '["request_user_input_async","c1",0]',
    }
    reply = (
        "<send_user_message_question_reply>\n"
        + json.dumps([answer], ensure_ascii=False)
        + "\n</send_user_message_question_reply>"
    )
    path = _write(
        tmp_path,
        _codex("response_item", call, 0),
        _codex("response_item", ack, 1),
        _codex_user(reply, 2),
    )

    items = list(codex_units(path))

    assert [type(x).__name__ for x in items] == ["ToolCall", "Observation"], items
    result = items[1]
    assert isinstance(result, Observation), result
    assert (result.tool_use_id, result.text) == ("c1", "问题：推吗？\n回答：推"), result


def test_codex_goal_status_change_is_not_a_message(tmp_path: Path) -> None:
    def goal(status: str, line: int) -> dict[str, Any]:
        state = {"threadId": "t", "objective": "整理项目", "status": status}
        return _codex("event_msg", {"type": "thread_goal_updated", "goal": state}, line)

    items = list(
        codex_units(_write(tmp_path, goal("active", 0), goal("paused", 1), goal("active", 2)))
    )

    assert [(type(x).__name__, getattr(x, "body", None)) for x in items] == [
        ("UserMessage", "整理项目")
    ], items


def test_codex_message_after_ai_action_is_queued(tmp_path: Path) -> None:
    started = _codex("event_msg", {"type": "task_started"}, 0)
    said = {
        "type": "message",
        "id": "a",
        "role": "assistant",
        "content": [{"type": "output_text", "text": "好"}],
    }
    path = _write(
        tmp_path,
        started,
        _codex_user("先看", 1),
        _codex("response_item", said, 2),
        _codex_user("顺便", 3),
    )

    queued = [x.queued for x in codex_units(path) if isinstance(x, UserMessage)]

    assert queued == [False, True], queued


def _codex_expected(path: Path) -> Counter[str]:
    """Item counts derived from the raw records, independently of the cutter's branches."""
    expected: Counter[str] = Counter()
    question_calls: set[str] = set()
    objectives: dict[str, str] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            payload = record.get("payload", {})
            kind = payload.get("type")
            if "missing" in record.get("_merge", {}):
                expected["Observation"] += 1
            elif kind == "item_completed" and payload["item"]["type"] == "UserMessage":
                text = next(b["text"] for b in payload["item"]["content"] if b["type"] == "text")
                reply = text.startswith("<send_user_message_question_reply>")
                expected["Observation" if reply else "UserMessage"] += 1
            elif kind == "thread_goal_updated":
                goal = payload["goal"]
                if objectives.get(goal["threadId"]) != goal["objective"]:
                    objectives[goal["threadId"]] = goal["objective"]
                    expected["UserMessage"] += 1
            elif kind == "turn_aborted":
                expected["UserSignal"] += 1
            elif record["type"] == "response_item" and kind == "reasoning":
                expected["AIThinking"] += any(
                    b["type"] == "summary_text" and b["text"].strip()
                    for b in payload.get("summary") or []
                )
            elif record["type"] == "response_item" and kind in (
                "custom_tool_call",
                "function_call",
                "web_search_call",
            ):
                expected["ToolCall"] += 1
                if payload.get("name") == "request_user_input_async":
                    question_calls.add(payload["call_id"])
            elif kind in ("custom_tool_call_output", "function_call_output"):
                ack = (
                    payload["call_id"] in question_calls
                    and payload["output"] == '{"accepted":true}'
                )
                expected["Observation"] += not ack
            elif kind == "message" and payload["role"] == "assistant":
                expected["AIText"] += 1
            elif kind == "message" and payload["role"] == "user":
                shell = payload["content"][0].get("text", "").startswith("<user_shell_command>")
                expected["Observation"] += shell
    return expected


@pytest.mark.parametrize("path", CODEX_MERGED, ids=lambda p: p.name)
def test_codex_every_message_call_and_output_appears_once(path: Path) -> None:
    expected = _codex_expected(path)

    kinds = Counter(type(item).__name__ for item in codex_units(path))

    assert kinds == expected, f"{kinds!r} vs {expected!r}"


def test_rule_sections_keep_the_text_and_ignore_fenced_headings() -> None:
    intro = "Intro\r\n"
    section = "# Parent\r\n\r\n## Child ##\r\nRead.\n"
    section += "````md\n# inside\n```\n## still inside\n````\n"
    section += "~~~\nTitle\n---\n~~~\n"
    sibling = "Sibling\n-------\nWrite.\n"
    text = intro + section + sibling + "# End"
    assert list(rule_sections(text)) == [
        ("", intro),
        ("Parent / Child", section),
        ("Parent / Sibling", sibling),
        ("End", "# End"),
    ]


def test_parent_headings_join_children_and_leaves_stand_alone() -> None:
    first = "\r\n---\r\n# First\r\nCheck.\r\n"
    second = "## Group\n\n* * *\n### Next\nRead.\n"
    tail = "## End\n___\n\nLast\n====\n  - - -\n"
    text = first + second + tail
    sections = list(rule_sections(text))
    assert sections == [
        ("First", first),
        ("First / Group / Next", second),
        ("First / End", "## End\n___\n\n"),
        ("Last", "Last\n====\n  - - -\n"),
    ]
    assert "".join(body for _, body in sections) == text


@pytest.mark.parametrize("text", ["", "  \r\n\t", "***\n\n___\n"])
def test_a_rule_text_without_any_body_yields_nothing(text: str) -> None:
    assert list(rule_sections(text)) == []


def test_long_sections_keep_their_heading_and_prefer_blank_lines() -> None:
    first = "# Rule\n\n" + "a" * 4000 + "\n \n"
    rest = "b" * 6001
    assert list(rule_sections(first + rest)) == [
        ("Rule", first),
        ("Rule", rest[:6000]),
        ("Rule", "b"),
    ]


@pytest.mark.parametrize("tail", ["***\n", "   \n"])
def test_splitting_a_long_section_keeps_trailing_markup_with_text(tail: str) -> None:
    first = "# Rule\n" + "a" * 4_000 + "\n\n"
    last = "b" * (6_000 - len(first) - 2) + "\n\n" + tail
    assert list(rule_sections(first + last)) == [("Rule", first), ("Rule", last)]


def test_a_separator_after_a_hard_cut_stays_with_the_following_text() -> None:
    first = "a" * 6_000
    rest = "\n\n---\n\n" + "b" * 7_000
    assert list(rule_sections(first + rest)) == [("", first), ("", rest[:6000]), ("", rest[6000:])]


def test_a_whole_chunk_of_whitespace_never_becomes_a_rule() -> None:
    first = "a" * 6_000
    rest = "\n" * 6_000 + "Read."
    assert list(rule_sections(first + rest)) == [("", first), ("", rest)]


def test_rule_keys_and_deduplication_survive_part_boundaries(tmp_path: Path) -> None:
    def files(uuid: str, second: str) -> dict[str, Any]:
        return _attachment(
            "instructions",
            uuid,
            files=[
                {"path": "A.md", "content": "# First\na\n# Second\n" + second},
                {"path": "B.md", "content": "# First\na\n"},
            ],
        )

    merged = _write(
        tmp_path,
        files("a", "b"),
        files("b", "b"),
        files("c", "c"),
        files("d", "b"),
        files("e", "b") | {"sessionId": "other"},
        name="claude-demo.jsonl",
    )
    items = list(claude_units(merged))
    assert [(i.name, i.heading) for i in items if isinstance(i, SystemRules)] == [
        ("A.md", "First"),
        ("A.md", "Second"),
        ("A.md", "Second"),
        ("A.md", "First"),
        ("A.md", "Second"),
    ]
    assert len({i.source.uuid for i in items}) == len(items) == 5
    assert [record_line(merged, i.source.uuid) for i in items] == [0, 0, 2, 4, 4]
    part = write_part(merged, 1, None, None, tmp_path / "part", None, "test")
    assert list(claude_units(part)) == items[2:]


def test_part_starts_at_the_speech_sharing_a_reminders_record(tmp_path: Path) -> None:
    merged = _write(tmp_path, _claude_user("u", "<system-reminder>Check</system-reminder>Hi"))
    part = write_part(merged, 0, None, "u", tmp_path / "part", None, "test")
    assert unit_start(part, list(claude_units(part))) == 1


@pytest.mark.parametrize(
    ("attachment", "name"),
    [
        (
            _attachment(
                "instructions",
                files=[{"path": "A.md", "content": "Rule", "displayPath": "A.md", "changed": True}],
            ),
            "A.md",
        ),
        (
            _attachment(
                "nested_memory",
                path="B.md",
                content={"content": "Rule", "type": "Project", "contentDiffersFromDisk": True},
            ),
            "B.md",
        ),
        (
            _attachment(
                "output_style_instructions",
                style={"name": "short", "prompt": "Rule", "enabled": False},
            ),
            "short",
        ),
        (
            _attachment(
                "invoked_skills",
                skills=[{"name": "demo", "content": "Rule", "path": "S.md"}],
            ),
            "demo",
        ),
    ],
)
def test_rule_attachments_only_yield_the_rule_text(
    tmp_path: Path, attachment: dict[str, Any], name: str
) -> None:
    path = _write(tmp_path, attachment, attachment | {"uuid": "again"})
    (section,) = claude_units(path)
    assert isinstance(section, SystemRules) and section.name == name and section.body == "Rule"
    assert section.speaker == "system" and section.images == ()


def test_an_empty_file_does_not_hide_the_next_rule(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        _attachment(
            "instructions",
            "a",
            files=[{"path": "A.md", "content": ""}, {"path": "B.md", "content": "Read."}],
        ),
    )
    (section,) = claude_units(path)
    assert isinstance(section, SystemRules)
    assert (section.source.uuid, section.name, section.body) == ("a#rule-1", "B.md", "Read.")


@pytest.mark.parametrize(
    "row",
    [
        _attachment("nested_memory", "b", path="C.md", content={"type": "Project"}),
        _attachment("output_style_instructions", "c", style={"name": "short", "prompt": None}),
        _attachment("invoked_skills", "d", skills=[{"name": "demo", "content": "  \n"}]),
        _attachment("instructions", files=[{"path": "A.md", "text": "unexpected"}]),
        _attachment("prompt_snapshot", systemPrompt=[]),
    ],
)
def test_an_entire_rule_attachment_without_wording_raises(
    tmp_path: Path, row: dict[str, Any]
) -> None:
    with pytest.raises(ValueError, match="no wording"):
        list(claude_units(_write(tmp_path, row)))
