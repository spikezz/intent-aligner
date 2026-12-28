"""Offline contract tests for the nightly checker's publication and validation gates."""

from __future__ import annotations

import getpass
import io
import json
import os
import socket
import stat
import subprocess
import time
from pathlib import Path
from typing import Any
from unittest.mock import create_autospec
from uuid import uuid4

import pytest

from cli_tracking import candidate, guards, install, ledger, network, probe, report, review
from cli_tracking.agent import Answer, Decision, Rejected, Workspace
from cli_tracking.captured import Findings
from cli_tracking.client import Client, Cut
from cli_tracking.config import write_atomic
from cli_tracking.cuts import cut_errors
from cli_tracking.notice import Progress
from intent_aligner.claude_schema import (
    SCHEMA,
    Classification,
    Handling,
    Schema,
    Shape,
    Values,
    unclassified,
)
from tests.test_units import _claude_user, _write


def _field(
    values: Values | None = None, handling: Handling = "bookkeeping", since: str = "2.1.1"
) -> Classification:
    return Classification(owner="none", since=since, handling=handling, values=values, note="Demo.")


def test_schema_protects_existing_entries_including_values() -> None:
    field = _field(["one", "two"])
    definition = Shape(
        owner="none",
        since="2.1.1",
        what="Synthetic",
        fields=dict.fromkeys(("a", "b", "c", "d", "e"), field),
    )
    old = guards.entries(
        Schema(
            {"record:x": definition, "record:gone": definition.model_copy(update={"fields": {}})}
        )
    )
    updated = old.copy()
    updated.update(
        {
            "record:x.a": field.model_copy(update={"owner": "system"}),
            "record:x.b": field.model_copy(update={"since": "2.1.2"}),
            "record:x.c": field.model_copy(update={"handling": "repeats"}),
            "record:x.d": _field(["two"]),
        }
    )
    del updated["record:x.e"], updated["record:gone"]
    with pytest.raises(Rejected) as exc:
        guards.classifications(old, updated, {}, "2.1.4", old.keys())
    assert all(name in str(exc.value) for name in set(old) - {"record:x"})
    guards.classifications(
        old, old | {"record:x.a": _field(["one", "two"], "captured")}, {}, "2.1.4", set()
    )


@pytest.mark.parametrize(
    ("old", "new", "allowed"),
    [
        (_field(["old"]), _field(["old", "new"]), True),
        (_field(["old"]), _field(["new"]), False),
        (_field(["old"]), _field(None, "captured"), False),
        (_field("integer"), _field(["one"], "captured"), True),
        (_field("integer"), _field(["one"]), False),
        (_field("boolean"), _field(None, "captured"), True),
        (_field("empty"), _field(), False),
        (_field("empty"), _field("text"), False),
        (_field(), _field("text"), True),
        (_field(), _field("integer"), False),
    ],
)
def test_rule_changes_require_an_unresolved_field(
    old: Classification, new: Classification, allowed: bool
) -> None:
    name = "record:user.origin.kind"
    with pytest.raises(Rejected):
        guards.classifications({name: old}, {name: new}, {}, "2.1.4", {"record:user.origin"})
    if allowed:
        guards.classifications({name: old}, {name: new}, {}, "2.1.4", {name})
    else:
        with pytest.raises(Rejected) as error:
            guards.classifications({name: old}, {name: new}, {}, "2.1.4", {name})
        assert name in str(error.value)


def test_since_uses_ledger_scan_and_release_fallback(tmp_path: Path) -> None:
    current = ledger.Observation(versions={"2.1.10": {"record:new": {"tag", "value"}}})
    history = ledger.Ledger(versions={"2.1.9": {"record:new": ["tag"]}})
    history.update(tmp_path, current, "2.1.12")
    expected = {"record:new": "2.1.9", "record:new.tag": "2.1.9", "record:new.value": "2.1.10"}
    assert current.earliest == expected
    expected["record:versionless"] = "2.1.12"
    entries: guards.Entries = {name: _field(since=version) for name, version in expected.items()}
    guards.classifications({}, entries, current.earliest, "2.1.12", set())
    with pytest.raises(Rejected, match=r"record:new\.tag since 2\.1\.9"):
        guards.classifications(
            {},
            entries | {"record:new.tag": _field(since="2.1.10")},
            current.earliest,
            "2.1.12",
            set(),
        )


@pytest.mark.parametrize("problem", ["unknown shape", "unknown field", "outside enumeration"])
def test_all_unknown_data_controls_are_required(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, problem: str
) -> None:
    probe_path = _write(
        tmp_path, {"type": "user", "message": {"content": "hi"}}, name="probe.jsonl"
    )
    path = _write(
        tmp_path, {"type": "user", "message": {"content": "hi"}, "origin": {"kind": "human"}}
    )
    request = candidate.Request(
        probes=(Path(probe_path.name),),
        local=(Path(path.name),),
        sizes={Path(p.name): p.stat().st_size for p in (path, probe_path)},
        started_ns=time.time_ns(),
        hidden={},
        captured=frozenset(),
        bookkeeping=frozenset(),
        repeats=frozenset(),
        shapes=frozenset(),
    )
    assert candidate.verify(request, tmp_path).findings
    real = Client.cut

    def ignore_one(client: Client, path: Path) -> Cut:
        if any(
            reason.endswith(problem)
            for line in path.read_text().splitlines()
            if line
            for reason in unclassified(json.loads(line))
        ):
            return Cut(failure=None, texts=(), digest="unchanged")
        return real(client, path)

    monkeypatch.setattr(Client, "cut", ignore_one)
    result = candidate.verify(request, tmp_path)
    assert (
        result.control
        and result.control.kind
        == {"unknown shape": "type", "unknown field": "field", "outside enumeration": "value"}[
            problem
        ]
    )
    work = create_autospec(Workspace, instance=True)
    work.recheck.return_value = result
    with pytest.raises(Rejected, match="the unknown-data check no longer works"):
        review._recut(work, _report(), SCHEMA, SCHEMA)


def _report(notes: str = "release") -> report.Report:
    return report.Report(
        "2.1.12", None, notes, ledger.Observation(), (), probe.Probe((), (), ()), (), ()
    )


def _answer(reason: str = "Sent by @name in #123") -> Answer:
    return Answer(
        summary="Review @coder and #43",
        classifications=(
            Decision(
                name="message:user.content",
                owner="user",
                handling="captured",
                reason=reason,
                unsure=False,
            ),
        ),
    )


def test_missing_evidence_goes_into_pr(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path))
    item = _report()
    names = ("record:user", "message:user.content", "record:user.cwd")
    item.observed.samples.update({name: {"unknown field": "unknown"} for name in names})
    work = create_autospec(Workspace, instance=True)
    work.recheck.side_effect = lambda request: candidate.verify(request, tmp_path)
    evidence = review._recut(work, item, SCHEMA, SCHEMA)
    assert set(evidence.unprovable) == set(names)
    body = review._description(item, _answer(), "", evidence)
    assert "Not provable, please check" in body and all(f"- `{name}`" in body for name in names)
    repeated = next(
        f"{shape}.{key}"
        for shape, definition in SCHEMA.root.items()
        for key, field in definition.fields.items()
        if field.handling == "repeats"
    )
    item.observed.samples[repeated] = {"unknown field": "unknown"}
    assert repeated in review._recut(work, item, SCHEMA, SCHEMA).unprovable
    work.recheck.side_effect = None
    work.recheck.return_value = candidate.Result(
        errors=(),
        findings=Findings(
            captured={"message:user.content": "no occurrence"},
            repeats={repeated: "not proven"},
            free_text=(),
            absent=frozenset(),
        ),
    )
    with pytest.raises(Rejected, match="must be captured") as error:
        review._recut(work, item, SCHEMA, SCHEMA)
    assert repeated in str(error.value)


def test_pr_fences_mentions_size_and_review_sections() -> None:
    evidence = review.Evidence(changed_tests=("tests/test_one.py::test_old",))
    body = review._description(_report("note\n`````\nend"), _answer(), "", evidence)
    assert "\n``````\nnote\n`````\nend\n``````\n" in body
    assert "@" not in body and "#43" not in body and "#123" not in body
    assert "Changed existing tests" in body and "::test_old" in body
    long = _report("x" * 61000)
    body = review._description(long, _answer(), "previous", evidence)
    assert len(body) < 60000 and report.CHANGELOG in body and "previous" in body
    body = review._description(long, _answer(), "x" * 61000, evidence)
    assert len(body) < 60000 and "Older sections omitted" in body and "message:user.content" in body
    with pytest.raises(Rejected, match="too long"):
        review._description(long, _answer("a" * 61000), "", evidence)


def test_probe_sample_removes_identifiers_before_truncation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(getpass, "getuser", lambda: "tester")
    monkeypatch.setattr(socket, "gethostname", lambda: "tester-host")
    values = [str(tmp_path), "tester", "tester-host", "address@example.org", str(uuid4())]
    sample = ledger.probe_sample({"nested": values})
    assert all(value not in sample for value in values)
    assert all(f"<{key}>" in sample for key in ("home", "login", "host", "email", "uuid"))


def test_network_command_backoff_and_ambiguous_create(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    delays: list[int] = []
    calls: list[tuple[str, ...]] = []
    branch = "cli-tracking/new"

    def run(args: tuple[str, ...], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(args)
        if args[0] == "git" and len(calls) <= 5:
            raise subprocess.CalledProcessError(1, args, stderr="HTTP 503")
        if args[:3] == ("gh", "pr", "create"):
            raise subprocess.TimeoutExpired(args, 300)
        prs = [
            dict(
                number=i,
                url=f"pr{i}",
                headRefName=branch,
                isCrossRepository=False,
                isDraft=True,
                body="",
            )
            for i in (1, 3, 2)
        ]
        return subprocess.CompletedProcess(args, 0, json.dumps(prs))

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(time, "sleep", delays.append)
    review._run(tmp_path, "git", "push", "origin", branch)
    assert delays == [10, 30, 60, 120, 300]
    url = review._run(tmp_path, "gh", "pr", "create", "--base", "main", "--head", branch)
    assert url == "pr3" and len(calls) == 8 and calls[-1][:3] == ("gh", "pr", "list")
    for message in (
        "HTTP 502",
        "The requested URL returned error: 503",
        "rate limit exceeded",
        "Connection refused",
        "Operation timed out",
        "could not resolve host",
    ):
        assert network.transient(subprocess.CalledProcessError(1, ["gh"], stderr=message))
    assert not network.transient(subprocess.CalledProcessError(1, ["gh"], stderr="HTTP 401"))


def test_ci_accepts_skipped_and_neutral(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    checks = [
        dict(head_sha="revision", name="check", status="completed", conclusion=value)
        for value in ("skipped", "neutral")
    ]
    monkeypatch.setattr(review, "_run", lambda *args: json.dumps({"check_runs": checks}))
    review._wait(tmp_path, "revision", Progress())


def test_release_network_retries_are_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [0.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    monkeypatch.setattr(time, "sleep", lambda delay: now.append(now.pop() + delay))

    def npm(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if not now[0]:
            raise subprocess.CalledProcessError(1, args, stderr="EAI_AGAIN")
        return subprocess.CompletedProcess(args, 0, "2.1.2")

    def offline(*args: Any, **kwargs: Any) -> io.BytesIO:
        raise ConnectionError

    monkeypatch.setattr(subprocess, "run", npm)
    assert install.latest_version() == "2.1.2" and now[0] == 10
    monkeypatch.setattr(report, "urlopen", offline)
    with pytest.raises(ConnectionError):
        report.changelog(None, "2.1.2")
    assert 1500 <= now[0] - 10 <= 1800


def test_disappearing_transcript_and_durable_replace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "vanished.jsonl"
    observed = ledger.Observation()
    observed.scan([path])
    assert not observed.samples and not cut_errors((path,))
    types: list[bool] = []
    sync = os.fsync

    def track(fd: int) -> None:
        types.append(stat.S_ISDIR(os.fstat(fd).st_mode))
        sync(fd)

    monkeypatch.setattr(os, "fsync", track)
    write_atomic(tmp_path / "state.json", "{}")
    assert types == [False, True]


def test_late_violations_use_each_reason_and_only_the_offending_sample(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base = _claude_user("u", "hello", origin={"kind": "human"})
    records = [
        *([base] * 1000),
        dict(
            base,
            origin={"kind": "visitor", "producer": "private phrase"},
            isMeta="maybe",
            thinkingMetadata={"maxThinkingTokens": True},
        ),
        dict(base, origin={"kind": "another"}),
        dict(base, origin={}),
        dict(base, origin="broken"),
    ]
    calls = 0

    def classify(row: dict[str, Any]) -> list[str]:
        nonlocal calls
        calls += 1
        return unclassified(row)

    monkeypatch.setattr(ledger, "unclassified", classify)
    item = _report()
    item.observed.scan([_write(tmp_path, *records)])
    assert calls == len(records)
    name = "record:user.origin.kind"
    cases = item.observed.samples[name]
    assert set(cases) == {"outside enumeration"}
    assert item.observed.manual == {name + ": missing field", name + ": expected object"}
    assert "需要人工处理" in item.markdown()
    assert json.loads(cases["outside enumeration"])["value"] == "visitor"
    assert name not in item.observed.classified
    assert not item.observed.missing(SCHEMA)
    unresolved = item.markdown().split("## Unclassified shapes and fields")[1].split("##")[0]
    assert unresolved.count(name) == 1
    for reason in (
        "outside enumeration",
        "expected boolean",
        "expected integer",
        "unexpected whitespace in bookkeeping",
    ):
        assert reason in unresolved
    assert "private phrase" not in item.markdown()


def test_inventory_uses_nested_wildcard_violation_and_structure(tmp_path: Path) -> None:
    item = _report()
    path = _write(
        tmp_path,
        {
            "type": "artifact-autoreact-ledger",
            "artifacts": {"key-one": {"threads": None}, "key-two": {"threads": "added"}},
        },
        {
            "type": "attachment",
            "version": "2.1.10",
            "attachment": {
                "type": "queued_command",
                "prompt": "hi",
                "forwardedIntent": {"source": "typed"},
            },
        },
        {"type": "new-shape", "newField": True},
    )
    item.observed.scan([path])
    field = "record:artifact-autoreact-ledger.artifacts.*.threads"
    assert json.loads(item.observed.samples[field]["expected empty"]) == {
        "type": "str",
        "length": 5,
    }
    assert item.observed.local_types["2.1.10"][field] == {"str", "NoneType"}
    assert "attachment:queued_command.forwardedIntent: inconsistent origin" in item.observed.manual
    assert item.observed.missing(SCHEMA) == [
        "record:new-shape",
        "record:new-shape.newField",
        "record:new-shape.type",
    ]
    assert "unknown shape" in item.observed.samples["record:new-shape"]
    assert "unknown field" in item.observed.samples["record:new-shape.type"]
    assert "key-two" not in item.markdown()


def test_probe_violation_and_nonpublic_returned_names_stay_private(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _write(tmp_path, _claude_user("u", "hello", origin={"kind": "private phrase"}))
    item = _report()
    item.observed.scan([path], synthetic=True)
    assert "outside enumeration" in item.markdown() and "private phrase" not in item.markdown()
    bad = "record:user.origin.private name"
    monkeypatch.setattr(ledger, "unclassified", lambda record: [bad + ": expected boolean"])
    item = _report()
    item.observed.scan([path])
    assert item.observed.private_names == {bad}
    assert bad not in item.markdown() and not item.observed.samples
    assert item.observed.hidden[path] == {0}


def test_recut_derives_functions_and_rejects_untrusted_locations(tmp_path: Path) -> None:
    source = tmp_path / "intent_aligner/claude_cut.py"
    source.parent.mkdir()
    source.write_text("def outer():\n    def inner():\n        pass\n")
    work = create_autospec(Workspace, instance=True)
    work.tree = tmp_path
    work.recheck.return_value = candidate.Result(
        errors=(
            "ValueError in intent_aligner.claude_cut:3",
            "Secret in intent_aligner.claude_cut:2",
            "ValueError in intent_aligner.claude_cut.private:2",
            "ValueError in intent_aligner.private:2",
            "ValueError in intent_aligner.claude_cut:4",
            "ValueError in intent_aligner.claude_cut:0",
            "ValueError in intent_aligner.claude_cut:2 private",
        ),
        findings=None,
    )
    with pytest.raises(Rejected) as exc:
        review._recut(work, _report(), SCHEMA, SCHEMA)
    assert set(str(exc.value).splitlines()) == {
        "ValueError in intent_aligner.claude_cut.inner:3",
        "Error in intent_aligner.claude_cut.inner:2",
        "cut failed at an unknown location",
    }


def test_single_enum_appears_in_unprovable_section(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path))
    root = tmp_path / "projects"
    root.mkdir()
    path = _write(root, _claude_user("u", "hello"))
    name = "message:user.role"
    item = report.Report(
        "2.1.1",
        None,
        "",
        ledger.Observation(),
        (),
        probe.Probe((), (), ()),
        (),
        (path,),
        {path: path.stat().st_size},
        time.time_ns(),
    )
    item.observed.samples[name] = {"unknown field": "sample"}
    work = create_autospec(Workspace, instance=True)
    work.recheck.side_effect = lambda request: candidate.verify(request, root)
    assert review._recut(work, item, SCHEMA, SCHEMA).unprovable == (name,)


def test_control_checks_late_nested_objects_all_types_and_enums(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    earlier = _write(tmp_path, _claude_user("one", "hello"), name="early.jsonl")
    later = _write(
        tmp_path,
        _claude_user(
            "two",
            [{"type": "text", "text": "hello"}],
            origin={"kind": "human"},
            permissionMode="plan",
        ),
        {"type": "system", "subtype": "turn_duration"},
        {
            "type": "attachment",
            "attachment": {"type": "queued_command", "prompt": "demo", "origin": {"kind": "human"}},
        },
        {"type": "artifact-autoreact-ledger", "artifacts": {"id": {"threads": None}}},
    )
    seen: set[str] = set()
    real = Client.cut

    def track(client: Client, path: Path) -> Cut:
        result = real(client, path)
        assert result.failure
        for line in path.read_text().splitlines():
            seen.update(unclassified(json.loads(line)))
        if any(".artifacts.*.unknown_" in issue for issue in seen):
            return Cut(failure=None, texts=(), digest="unchanged")
        return result

    monkeypatch.setattr(Client, "cut", track)
    with Client() as client:
        failed = candidate._unknown(client, (earlier, later))
    assert failed == candidate.Control(kind="nested", shape="record:artifact-autoreact-ledger")
    for category in ("record", "system", "attachment", "block:user"):
        assert any(
            issue.startswith(category + ":unknown_") and issue.endswith("unknown shape")
            for issue in seen
        )
    for shape in (
        "record:user",
        "message:user",
        "block:user:text",
        "attachment:queued_command",
        "record:system",
        "system:turn_duration",
        "record:user.origin",
        "attachment:queued_command.origin",
    ):
        assert any(
            issue.startswith(shape + ".unknown_") and issue.endswith("unknown field")
            for issue in seen
        )
    for name in (
        "message:user.role",
        "record:user.origin.kind",
        "record:user.permissionMode",
        "attachment:queued_command.origin.kind",
    ):
        assert f"{name}: outside enumeration" in seen


def test_nested_keys_keep_wildcards_and_filter_local_values(tmp_path: Path) -> None:
    record = _claude_user(
        "u", "privateword", origin={"kind": "visitor", "newTag": "secretword"}, version="2.1.42"
    )
    art = {
        "type": "artifact-autoreact-ledger",
        "artifacts": {"privatekey": {"threads": None, "changed": "sensitive"}},
    }
    item = _report()
    item.observed.scan(
        [
            _write(
                tmp_path, record, art, {"type": "new", "subtype": "public", "secret": "privateword"}
            )
        ]
    )
    names = {"record:user.origin.newTag", "record:artifact-autoreact-ledger.artifacts.*.changed"}
    assert names <= set(item.observed.missing(SCHEMA))
    assert set(item.observed.local_types["2.1.42"]) >= names
    ledger.Ledger().update(tmp_path, item.observed, item.version)
    assert all(item.observed.earliest[name] == "2.1.42" for name in names)
    output = item.markdown()
    assert all(
        word not in output for word in ("secretword", "privatekey", "sensitive", "privateword")
    )
    assert '"value": "visitor"' in output and '"value": "public"' in output
    assert '"value": "new"' in output
    synthetic = _report()
    synthetic.observed.scan([_write(tmp_path, art)], synthetic=True)
    assert "sensitive" in synthetic.markdown()


def test_origin_and_reaction_classifications_are_optional_and_typed() -> None:
    origin = {
        "kind": "peer",
        "from": "agent",
        "name": "agent",
        "server": "relay",
        "body": "a message",
        "handbackReportText": "the report",
        "handback": True,
        "verifiedPeerPid": 1,
    }
    user = _claude_user(
        "u",
        "a message",
        origin={**origin, "runId": "id"},
        permissionDecision={"source": "config", "decision": "accept", "classifierCategory": "one"},
    )
    assert not unclassified(user)
    queued = {
        "type": "attachment",
        "attachment": {
            "type": "queued_command",
            "prompt": "a message",
            "origin": {**origin, "hopChain": [], "producer": "a"},
        },
    }
    assert not unclassified(queued)
    assert unclassified(
        _claude_user("u", "x", origin={"kind": "peer", "verifiedPeerPid": True, "handback": 1})
    ) == [
        "record:user.origin.verifiedPeerPid: expected integer",
        "record:user.origin.handback: expected boolean",
    ]
    assert not unclassified(
        {
            "type": "artifact-autoreact-ledger",
            "artifacts": {
                "id": {
                    "threads": [],
                    "turnTimestamps": [],
                    "savedAt": 1,
                    "everHadThreads": True,
                    "stampHighWater": 1,
                    "everBaselined": True,
                }
            },
        }
    )
    fields = guards.entries(SCHEMA)
    for prefix in ("record:user.origin", "attachment:queued_command.origin"):
        for key in ("name", "server", "from", "body", "handbackReportText"):
            name = f"{prefix}.{key}"
            spec = fields[name]
            assert isinstance(spec, Classification)
            assert spec.handling == ("captured" if key == "name" else "repeats")
            with pytest.raises(Rejected, match="Restore existing"):
                guards.classifications({name: spec}, {}, {}, "2.1.400", set())


def test_changelog_privacy_omits_only_offending_lines(monkeypatch: pytest.MonkeyPatch) -> None:
    address = "private" + "@" + "mail.invalid"
    text = "## 2.1.5\nKeep this.\nContact " + address + "\nAnd this."
    monkeypatch.setattr(report, "urlopen", lambda *a, **k: io.BytesIO(text.encode()))
    assert (
        report.changelog(None, "2.1.5")
        == "## 2.1.5\nKeep this.\n[line omitted by the privacy check]\nAnd this."
    )


def test_text_rule_can_be_promoted_without_a_violation() -> None:
    name = "record:example.key"
    guards.classifications(
        {name: _field("text")}, {name: _field(None, "captured")}, {}, "2.1.1", set()
    )


@pytest.mark.parametrize(
    "identifier", ["skip", "skipif", "xfail", "importorskip", "pytestmark", "__test__"]
)
def test_skip_identifiers_cannot_increase_even_in_new_files(identifier: str) -> None:
    for source in (f"{identifier} = True", f"pytest.{identifier}()"):
        for old in (None, source):
            with pytest.raises(Rejected, match=identifier):
                guards.test_changes("tests/test_example.py", old, (old or "") + "\n" + source)
        assert not guards.test_changes("tests/test_example.py", source, source)
