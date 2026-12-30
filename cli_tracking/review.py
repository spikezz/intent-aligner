"""Publish only checker-owned branches, then wait for the exact revision's CI."""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path, PurePosixPath
from uuid import uuid4

import attrs
from pydantic import BaseModel, ConfigDict, TypeAdapter
from yaml import YAMLError

from cli_tracking import guards
from cli_tracking.agent import (
    ALLOWED_PATHS,
    PROTECTED,
    SCHEMA_PATH,
    Agent,
    Answer,
    Rejected,
    Workspace,
)
from cli_tracking.candidate import Request
from cli_tracking.config import Config, claude_home, write_atomic
from cli_tracking.cuts import verified_location
from cli_tracking.network import BACKOFF, transient
from cli_tracking.notice import Progress
from cli_tracking.report import CHANGELOG, Report
from intent_aligner.claude_schema import Schema, Values
from scripts.privacy_check import content_findings

REVIEW_PREFIX = "cli-review-"
PREFIX = "cli-tracking/"
CHECK_START = 180
CHECK_FINISH = 1800
POLL = 15


class Unfinished(Exception):
    """Missing or slow CI requires another night, with no coding feedback."""


class PullRequest(BaseModel):
    """The subset of gh pr list needed to continue one same-repository branch."""

    model_config = ConfigDict(frozen=True)

    number: int
    url: str
    headRefName: str
    isCrossRepository: bool
    isDraft: bool
    body: str


def _run(cwd: Path, *args: str, body: str | None = None, author: Config | None = None) -> str:
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0", GH_PROMPT_DISABLED="1")
    env.pop("GH_REPO", None)
    if author:
        for role in ("AUTHOR", "COMMITTER"):
            env[f"GIT_{role}_NAME"] = author.git_name
            env[f"GIT_{role}_EMAIL"] = author.git_email
    network = args[0] == "gh" or args[:2] in (("git", "clone"), ("git", "push"), ("git", "fetch"))
    retries = iter(BACKOFF)
    while True:
        if args[:2] != ("git", "clone"):
            guards.guard_tree(cwd)
        try:
            return subprocess.run(
                args,
                cwd=cwd,
                input=body,
                check=True,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=300,
                env=env,
            ).stdout.rstrip("\n")
        except (subprocess.SubprocessError, OSError) as exc:
            delay = next(retries, None)
            if not network or not transient(exc) or delay is None:
                raise
            time.sleep(delay)
            if args[:3] == ("gh", "pr", "create"):
                found = _open_pr(
                    cwd, args[args.index("--base") + 1], args[args.index("--head") + 1]
                )
                if found:
                    return found.url


def _open_pr(repo: Path, base: str, branch: str | None = None) -> PullRequest | None:
    raw = _run(
        repo,
        "gh",
        "pr",
        "list",
        "--state",
        "open",
        "--base",
        base,
        "--limit",
        "1000",
        "--json",
        "number,url,headRefName,isCrossRepository,isDraft,body",
    )
    prs = TypeAdapter(list[PullRequest]).validate_json(raw)
    return max(
        (
            pr
            for pr in prs
            if pr.headRefName.startswith(PREFIX)
            and not pr.isCrossRepository
            and (branch is None or pr.headRefName == branch)
        ),
        key=lambda pr: pr.number,
        default=None,
    )


def allowed_path(path: str) -> bool:
    """Match repository-relative files against the same rules shown to Codex."""
    file = PurePosixPath(path)
    return (
        not file.is_absolute()
        and ".." not in file.parts
        and not any(file.full_match(rule) for rule in PROTECTED)
        and any(
            path.startswith(rule) if rule.endswith("/") else file.full_match(rule)
            for rule in ALLOWED_PATHS
        )
    )


def _others(tree: Path) -> list[str]:
    # The repository ignores most top-level paths. Check ignored writes too.
    others = _run(tree, "git", "ls-files", "--others", "-z")
    caches = {".pytest_cache", ".ruff_cache", ".mypy_cache", "__pycache__"}
    return [
        path for path in others.split("\0") if path and not caches.intersection(Path(path).parts)
    ]


def _save_diff(tree: Path, head: str, report_path: Path) -> None:
    guards.quarantine(tree)
    # Include newly created and rejected files in the local patch before cleanup.
    _run(tree, "git", "add", "-A")
    ignored = _others(tree)
    if ignored:
        _run(tree, "git", "--literal-pathspecs", "add", "-f", "--", *ignored)
    patch = _run(tree, "git", "diff", "--binary", "--no-ext-diff", "--no-textconv", head)
    write_atomic(report_path.with_suffix(".patch"), patch + "\n")


def _paths(tree: Path, head: str) -> None:
    if _run(tree, "git", "rev-parse", "HEAD") != head:
        raise Rejected("HEAD changed. Leave all commits to the checker.")
    _run(tree, "git", "add", "-A")
    changed = _run(tree, "git", "diff", "--cached", "--no-renames", "--name-only", "-z", head)
    paths = set(changed.split("\0")) - {""}
    others = _others(tree)
    if others:
        raise Rejected(f"Disallowed untracked path {others[0]!r}. Remove it.")
    _run(tree, "git", "clean", "-ffdxq")
    for path in paths:
        if not allowed_path(path):
            raise Rejected(f"Disallowed path {path!r}. Restore it from HEAD.")
        if (tree / path).is_symlink():
            raise Rejected("Symlinks cannot be published.")


@attrs.frozen
class Evidence:
    free_text: tuple[str, ...] = ()
    unprovable: tuple[str, ...] = ()
    changed_tests: tuple[str, ...] = ()
    loosened: tuple[tuple[str, Values | None, Values | None], ...] = ()


def _test_changes(tree: Path, start: str) -> tuple[str, ...]:
    tests = "tests/test_claude_capture.py"
    paths = _run(
        tree, "git", "diff", "--cached", "--no-renames", "--name-only", "-z", start, "--", "tests"
    ).split("\0")
    changed: list[str] = []
    for path in paths:
        if not path.endswith(".py"):
            continue
        file = tree / path
        prior = None
        if _run(tree, "git", "ls-tree", start, "--", path):
            prior = _run(tree, "git", "show", f"{start}:{path}")
        changed.extend(guards.test_changes(path, prior, file.read_text() if file.is_file() else ""))
    if tests not in paths or not (tree / tests).is_file():
        raise Rejected(f"Add a minimal synthetic record for each new value in {tests}.")
    return tuple(sorted(changed))


def _recut(work: Workspace, report: Report, schema: Schema, before: Schema) -> Evidence:
    root = claude_home() / "projects"
    names = set(report.observed.samples)
    shapes = set(schema.root) - before.root.keys()
    fields = {}
    loosened = []
    for shape, definition in schema.root.items():
        if shape in names:
            shapes.add(shape)
        for key, field in definition.fields.items():
            name = f"{shape}.{key}"
            prior = before.root.get(shape)
            if prior and (old := prior.fields.get(key)) and old.values != field.values:
                loosened.append((name, old.values, field.values))
            if (
                name in names
                or not prior
                or key not in prior.fields
                or prior.fields[key].handling != field.handling
            ):
                fields[name] = field.handling
    request = Request(
        probes=tuple(p.relative_to(root) for p in report.probe.sessions),
        local=tuple(p.relative_to(root) for p in report.local),
        sizes={p.relative_to(root): size for p, size in report.sizes.items()},
        started_ns=report.started_ns,
        hidden={p.relative_to(root): v for p, v in report.observed.hidden.items()},
        shapes=frozenset(shapes),
        captured=frozenset(n for n, h in fields.items() if h == "captured"),
        bookkeeping=frozenset(n for n, h in fields.items() if h == "bookkeeping"),
        repeats=frozenset(n for n, h in fields.items() if h == "repeats"),
    )
    result = work.recheck(request)
    if result.errors:
        locations = dict.fromkeys(
            verified_location(work.tree, error) for error in dict.fromkeys(result.errors)
        )
        raise Rejected("\n".join(locations))
    if result.control:
        shape = result.control.shape if result.control.shape in schema.root else "unknown"
        raise Rejected(f"the unknown-data check no longer works ({result.control.kind}, {shape})")
    findings = result.findings
    if (
        findings is None
        or findings.captured.keys() != request.captured
        or findings.repeats.keys() != request.repeats
        or not request.bookkeeping.issuperset(findings.free_text)
        or not findings.absent <= request.shapes | request.bookkeeping
    ):
        raise Rejected("Incomplete transcript verification.")
    failed = sorted(n for n, v in findings.captured.items() if v == "not proven")
    if failed:
        raise Rejected(f"Capture not proven for {', '.join(failed)}.")
    repeats = sorted(n for n, v in findings.repeats.items() if v == "not proven")
    if repeats:
        raise Rejected(
            f"Missing repeated text. These fields must be captured: {', '.join(repeats)}."
        )
    unknown = findings.absent.union(
        n
        for n, v in (findings.captured | findings.repeats).items()
        if v in ("no occurrence", "not testable")
    )
    return Evidence(
        tuple(sorted(set(findings.free_text))), tuple(sorted(unknown)), loosened=tuple(loosened)
    )


def _covered(work: Workspace, report: Report) -> bool:
    """Check coverage on the actual base or PR head, including the candidate cuts."""
    _run(work.tree, "git", "clean", "-ffdxq")
    schema = Schema.load(work.tree / SCHEMA_PATH)
    if report.observed.missing(schema):
        return False
    try:
        _recut(work, report, schema, schema)
    except Rejected:
        return False
    return True


def _verify(
    work: Workspace,
    head: str,
    start: str,
    before: Schema,
    protected: guards.Entries,
    report: Report,
    answer: Answer,
    progress: Progress,
) -> tuple[str, Evidence]:
    tree = work.tree
    progress.step = "检查改动范围"
    _paths(tree, head)
    snapshot = _run(tree, "git", "write-tree")
    progress.step = "核对新类型和字段的分类"
    try:
        schema = Schema.load(tree / SCHEMA_PATH)
        current = guards.entries(schema)
        guards.classifications(
            protected,
            current,
            report.observed.earliest,
            report.version,
            report.observed.samples.keys(),
        )
    except (ValueError, YAMLError, OSError, TypeError) as exc:
        raise Rejected(f"Invalid schema: {str(exc)[:3000]}") from exc
    problem = answer.check(report, schema)
    if problem:
        raise Rejected(problem)
    progress.step = "检查回归测试是否齐全"
    changed = _test_changes(tree, start)
    python = str(work.config.python)
    progress.step = "检查提交内容的隐私"
    work.execute([python, "scripts/privacy_check.py", "--staged"])
    progress.step = "重新切分会话并验证字段捕获"
    evidence = _recut(work, report, schema, before)
    protected.update(current)
    for step, command in (
        ("检查提交历史的隐私", [python, "scripts/privacy_check.py", "--history", "HEAD"]),
        ("用 Ruff 检查代码", ["ruff", "check", "."]),
        ("用 Ruff 检查格式", ["ruff", "format", "--check", "."]),
        (
            "用 ShellCheck 检查脚本",
            [
                "shellcheck",
                *sorted(str(path.relative_to(tree)) for path in tree.glob("scripts/*.sh")),
            ],
        ),
        ("用 mypy 检查类型", ["mypy", "intent_aligner", "tests", "cli_tracking"]),
        ("运行本地测试", ["pytest", "-q"]),
    ):
        progress.step = step
        work.execute(command)
    progress.step = "复查待提交的改动"
    _paths(tree, head)
    if _run(tree, "git", "write-tree") != snapshot:
        raise Rejected("Files changed during verification. Keep tests independent of the checkout.")
    return snapshot, attrs.evolve(evidence, changed_tests=changed)


def _wait(tree: Path, head: str, progress: Progress) -> None:
    progress.step = "查询 GitHub CI 结果"
    started = time.monotonic()
    while True:
        response = _run(
            tree, "gh", "api", f"repos/{{owner}}/{{repo}}/commits/{head}/check-runs?per_page=100"
        )
        checks = [
            check for check in json.loads(response)["check_runs"] if check["head_sha"] == head
        ]
        elapsed = time.monotonic() - started
        if not any(check["name"] == "check" for check in checks):
            if elapsed >= CHECK_START:
                progress.step = "等待 GitHub 在三分钟内启动 CI"
                progress.pr = "PR 已保留为草稿，尚未检测到本次提交的 CI。"
                raise Unfinished("No CI check for this head commit within three minutes.")
        elif all(check["status"] == "completed" for check in checks):
            for check in checks:
                if check["conclusion"] in ("success", "skipped", "neutral"):
                    continue
                progress.step = "运行 GitHub CI"
                progress.pr = "CI 未通过，PR 已保留为草稿。"
                match = re.search(r"/actions/runs/([0-9]+)", check.get("details_url") or "")
                try:
                    log = _run(tree, "gh", "run", "view", match[1], "--log-failed") if match else ""
                except subprocess.CalledProcessError:
                    log = "GitHub did not provide the failed job log."
                raise Rejected(f"CI {check['name']} {check['conclusion']}\n{log[-24000:]}")
            return
        if elapsed >= CHECK_FINISH:
            progress.step = "等待 GitHub CI 在三十分钟内完成"
            progress.pr = "PR 已保留为草稿，CI 尚未完成。"
            raise Unfinished("CI did not finish in thirty minutes.")
        time.sleep(POLL)


def _neutral(value: str) -> str:
    return value.replace("@", "＠").replace("#", "＃")


def _cell(value: str) -> str:
    return _neutral(" ".join(value.splitlines())).replace("|", "\\|")


def _description(report: Report, answer: Answer, prior: str, evidence: Evidence) -> str:
    lines = [_neutral(" ".join(answer.summary.split())), ""]
    if evidence.loosened:
        reasons = {row.name: row.reason for row in answer.classifications}
        lines.extend(
            [
                "## Loosened checks, please verify",
                "",
                "| Name | Old rule | New rule | Reason |",
                "|---|---|---|---|",
            ]
        )
        for name, old, new in evidence.loosened:
            if name not in reasons:
                raise Rejected(f"Give a reason for changing the rule on {name}.")
            lines.append(
                f"| `{_cell(name)}` | `{_cell(json.dumps(old))}` | `{_cell(json.dumps(new))}` | {_cell(reasons[name])} |"
            )
        lines.append("")
    for title, names in (
        ("Not provable, please check", evidence.unprovable),
        ("Bookkeeping fields containing free text", evidence.free_text),
        ("Changed existing tests", evidence.changed_tests),
    ):
        if names:
            lines.extend([f"## {title}", ""])
            lines.extend(f"- `{_cell(name)}`" for name in names)
            lines.append("")
    lines.extend(
        [
            f"## Claude Code {report.version} classifications",
            "",
            "| Unsure | Name | Owner | Handling | Reason |",
            "|---|---|---|---|---|",
        ]
    )
    for row in sorted(answer.classifications, key=lambda row: (not row.unsure, row.name)):
        lines.append(
            f"| {'Yes' if row.unsure else 'No'} | `{_cell(row.name)}` | {row.owner} | "
            f"{row.handling or 'shape'} | {_cell(row.reason)} |"
        )
    table = "\n".join(lines)
    longest = max((len(run) for run in re.findall(r"`+", report.notes)), default=0)
    fence = "`" * max(3, longest + 1)
    section = f"{table}\n\n<details>\n<summary>Claude Code {report.version} changelog</summary>\n\n{fence}\n{report.notes}\n{fence}\n\n</details>"
    if section in prior and len(prior) < 60000:
        return prior
    older = "\n\n" + prior.strip() if prior.strip() else ""
    if len(section + older) >= 60000:
        section = f"{table}\n\n[Full changelog]({CHANGELOG})"
    if older and len(section + older) >= 60000:
        older = "\n\nOlder sections omitted for length."
    if len(section + older) >= 60000:
        raise Rejected(
            "Current PR table is too long. Shorten the summary and classification reasons."
        )
    return section + older


@attrs.define
class _Publisher:
    config: Config
    branch: str
    title: str
    progress: Progress
    draft: bool
    prior: str
    replace_url: str = ""

    def publish(self, tree: Path, description: str) -> str:
        """Create a draft or refresh the existing PR, always with an explicit destination."""
        problems = content_findings(self.title.encode()) | content_findings(description.encode())
        # Escaped mentions must not hide an address from the privacy rules.
        if "＠" in description:
            problems.update(content_findings(description.replace("＠", "@").encode()))
        if problems:
            raise Rejected("PR privacy: " + ", ".join(sorted(problems)))
        self.progress.step = "提交已验证的改动"
        if not self.branch.startswith(PREFIX) or self.branch == self.config.base_branch:
            raise ValueError("refusing to push outside the checker namespace")
        _run(tree, "git", "check-ref-format", "--branch", self.branch)
        _run(tree, "git", "commit", "--allow-empty", "-m", self.title, author=self.config)
        head = _run(tree, "git", "rev-parse", "HEAD")
        if self.progress.url and not self.draft:
            self.progress.step = "将现有 PR 转为草稿"
            _run(tree, "gh", "pr", "ready", self.progress.url, "--undo")
            self.progress.pr = "现有 PR 已转为草稿，尚未启动新的 CI。"
            self.draft = True
        self.progress.step = "推送已验证的改动"
        _run(tree, "git", "push", "origin", f"{head}:refs/heads/{self.branch}")
        if self.progress.url:
            self.progress.step = "更新 PR 说明"
            self.progress.pr = "代码已推送到现有 PR，CI 结果尚未确认。"
            _run(
                tree,
                "gh",
                "pr",
                "edit",
                self.progress.url,
                "--title",
                self.title,
                "--body-file",
                "-",
                body=description,
            )
        else:
            self.progress.step = "创建 PR"
            self.progress.pr = "代码已推送，PR 和 CI 状态尚未确认。"
            self.progress.url = _run(
                tree,
                "gh",
                "pr",
                "create",
                "--draft",
                "--base",
                self.config.base_branch,
                "--head",
                self.branch,
                "--title",
                self.title,
                "--body-file",
                "-",
                body=description,
            )
            self.draft = True
            if self.replace_url:
                _run(
                    tree,
                    "gh",
                    "pr",
                    "close",
                    self.replace_url,
                    "--comment",
                    f"Replaced by {self.progress.url}",
                )
                self.replace_url = ""
        self.progress.pr = "PR 已保留为草稿，CI 尚未完成。"
        return head


def _conflicts(repo: Path, base: str, branch: str) -> bool:
    ours, theirs = f"origin/{base}", f"origin/{branch}"
    try:
        _run(repo, "git", "merge-tree", "--write-tree", ours, theirs)
    except subprocess.CalledProcessError as exc:
        if exc.returncode == 1:
            return True
        if "unknown rev --write-tree" not in (exc.stderr or ""):
            raise
        # Older Git only offers the three-tree, read-only diff with conflict markers.
        ancestor = _run(repo, "git", "merge-base", ours, theirs)
        diff = _run(repo, "git", "merge-tree", ancestor, ours, theirs)
        return any(
            line.startswith(("+<<<<<<< .our", "removed in ", "added in both"))
            for line in diff.splitlines()
        )
    return False


def review(config: Config, report: Report, report_path: Path, progress: Progress) -> None:
    """Run one shared local and remote repair budget in a fresh linked worktree."""
    with tempfile.TemporaryDirectory(dir=config.work_dir, prefix=REVIEW_PREFIX) as directory:
        root = Path(directory)
        repo = root / "repository"
        progress.step = "获取代码仓库"
        _run(
            root,
            "git",
            "clone",
            "--no-checkout",
            "--branch",
            config.base_branch,
            "--",
            config.repo_url,
            str(repo),
        )
        progress.step = "查找现有 PR"
        pr = _open_pr(repo, config.base_branch)
        replace_url = ""
        if pr and _conflicts(repo, config.base_branch, pr.headRefName):
            replace_url = pr.url
            pr = None
        if pr:
            progress.url = pr.url
            progress.pr = "原 PR 未改动，本次未启动 CI。"
        progress.step = "创建独立工作树"
        branch = pr.headRefName if pr else f"{PREFIX}{report.version}-{uuid4().hex[:8]}"
        publisher = _Publisher(
            config,
            branch,
            f"Support Claude Code {report.version} session changes",
            progress,
            pr.isDraft if pr else False,
            pr.body if pr else "",
            replace_url,
        )
        work = Workspace(config, root / "candidate", root / "scratch")
        work.scratch.mkdir()
        _run(
            repo,
            "git",
            "worktree",
            "add",
            "--detach",
            str(work.tree),
            f"origin/{branch if pr else config.base_branch}",
        )
        head = _run(work.tree, "git", "rev-parse", "HEAD")
        feedback = ""
        progress.step = "核对现有代码的覆盖范围"
        if _covered(work, report):
            if not pr:
                progress.url = replace_url
                progress.pr = "基础分支已覆盖这些变化，本机检查器版本落后，请更新专用检出目录。"
                return
            try:
                _wait(work.tree, head, progress)
            except Unfinished:
                if not pr.isDraft:
                    _run(work.tree, "gh", "pr", "ready", pr.url, "--undo")
                raise
            except Rejected as exc:
                feedback = str(exc)
            else:
                if pr.isDraft:
                    _run(work.tree, "gh", "pr", "ready", pr.url)
                progress.pr = "现有 PR 已覆盖这些变化，CI 已通过。"
                progress.unsure = sum(line.startswith("| Yes |") for line in pr.body.splitlines())
                progress.ready = True
                return
        start = head
        before = Schema.load(work.tree / SCHEMA_PATH)
        protected = guards.entries(before)
        agent = Agent(work)
        published = False
        try:
            for attempt in range(config.max_rounds):
                try:
                    progress.step = "请 Codex 修改代码"
                    answer = agent.run(report, feedback)
                    progress.unsure = sum(row.unsure for row in answer.classifications)
                    snapshot, evidence = _verify(
                        work, head, start, before, protected, report, answer, progress
                    )
                    if (
                        not published
                        and _run(work.tree, "git", "rev-parse", "HEAD^{tree}") == snapshot
                    ):
                        raise Rejected("No changes to review. Add the required regression tests.")
                    head = publisher.publish(
                        work.tree, _description(report, answer, publisher.prior, evidence)
                    )
                    published = True
                    _wait(work.tree, head, progress)
                except Rejected as exc:
                    if attempt + 1 == config.max_rounds:
                        progress.exhausted = True
                        raise
                    feedback = str(exc)
                    continue
                progress.step = "将 PR 标为待审"
                progress.pr = "CI 已通过，PR 仍为草稿。"
                _run(work.tree, "gh", "pr", "ready", progress.url)
                progress.pr = "已更新 PR，CI 已通过。" if pr else "已创建 PR，CI 已通过。"
                progress.ready = True
                return
        finally:
            if not published:
                _save_diff(work.tree, head, report_path)
                progress.saved = True
