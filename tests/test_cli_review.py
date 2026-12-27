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
from cli_tracking.config import write_atomic
from cli_tracking.cuts import cut_errors
from cli_tracking.notice import Progress
from intent_aligner.claude_schema import SCHEMA
from intent_aligner.units import claude_units
from tests.test_units import _claude_user, _write


def test_schema_protects_existing_entries_including_values() -> None:
    field = dict(owner="none", since="2.1.1", handling="bookkeeping", values=["one", "two"])
    old = guards.entries(
        {"record:x": {"fields": dict.fromkeys(("a", "b", "c", "d", "e"), field)}, "record:gone": {}}
    )
    updated = old | {
        "record:x.a": dict(field, owner="system"),
        "record:x.b": dict(field, since="2.1.2"),
        "record:x.c": dict(field, handling="repeats"),
        "record:x.d": dict(field, values=["two"]),
    }
    del updated["record:x.e"], updated["record:gone"]
    with pytest.raises(Rejected) as exc:
        guards.classifications(old, updated, {}, "2.1.4")
    assert all(name in str(exc.value) for name in set(old) - {"record:x"})
    guards.classifications(old, old | {"record:x.a": dict(field, handling="captured")}, {}, "2.1.4")


def test_since_uses_ledger_scan_and_release_fallback(tmp_path: Path) -> None:
    current = ledger.Observation(versions={"2.1.10": {"record:new": {"tag", "value"}}})
    history = ledger.Ledger(versions={"2.1.9": {"record:new": ["tag"]}})
    history.update(tmp_path, current, "2.1.12")
    expected = {"record:new": "2.1.9", "record:new.tag": "2.1.9", "record:new.value": "2.1.10"}
    assert current.earliest == expected
    expected["record:versionless"] = "2.1.12"
    entries = {name: dict(since=version) for name, version in expected.items()}
    guards.classifications({}, entries, current.earliest, "2.1.12")
    with pytest.raises(Rejected, match=r"record:new\.tag since 2\.1\.9"):
        guards.classifications(
            {}, entries | {"record:new.tag": dict(since="2.1.10")}, current.earliest, "2.1.12"
        )


@pytest.mark.parametrize("record", [False, True])
def test_both_unknown_data_controls_are_required(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, record: bool
) -> None:
    path = _write(tmp_path, _claude_user("u", "hello"))
    request = candidate.Request(
        probes=(),
        local=(Path(path.name),),
        hidden={},
        captured=frozenset(),
        bookkeeping=frozenset(),
        repeats=frozenset(),
        shapes=frozenset(),
    )
    assert candidate.verify(request, tmp_path).strict
    real = claude_units

    def ignore_one(path: Path) -> Any:
        if ('"type": "unknown_' in path.read_text()) == record:
            return iter(())
        return real(path)

    monkeypatch.setattr(candidate, "claude_units", ignore_one)
    result = candidate.verify(request, tmp_path)
    assert not result.strict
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
    item.observed.samples.update(dict.fromkeys(names, "unknown"))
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
    item.observed.samples[repeated] = "unknown"
    assert repeated in review._recut(work, item, SCHEMA, SCHEMA).unprovable
    work.recheck.side_effect = None
    work.recheck.return_value = candidate.Result(
        errors=(),
        strict=True,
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
