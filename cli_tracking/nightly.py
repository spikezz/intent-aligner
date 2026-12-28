"""One locked nightly check with per-transcript progress."""

from __future__ import annotations

import argparse
import fcntl
import json
import shutil
import sys
import time
import tomllib
import traceback
from collections.abc import Callable, Iterable
from contextlib import suppress
from pathlib import Path
from urllib.request import Request, urlopen
from uuid import uuid4

import attrs
from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError

from cli_tracking.client import Client
from cli_tracking.config import Config, Version, claude_home, default_config, write_atomic
from cli_tracking.cuts import cut_errors
from cli_tracking.install import install_cli, latest_version, prune
from cli_tracking.ledger import Ledger, Observation, public_shape, version_key
from cli_tracking.network import output
from cli_tracking.notice import Progress
from cli_tracking.probe import Probe, probe, project_dir
from cli_tracking.report import Report, changelog
from cli_tracking.review import REVIEW_PREFIX, review
from cli_tracking.transcripts import visible

type Notify = Callable[[str], None]


class State(BaseModel):
    """Version attempts and completed transcript snapshots below projects."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    processed: tuple[Version, ...] = ()
    files: dict[str, tuple[int, int]] = Field(default_factory=dict)
    attempts: dict[Version, int] = Field(default_factory=dict)


@attrs.frozen
class Telegram:
    """A send-only notifier. Neither request details nor responses enter diagnostics."""

    token: SecretStr
    chat_id: SecretStr

    @classmethod
    def load(cls, token: Path, chat_id: Path) -> Telegram:
        """Read both secrets locally and reject empty files before starting."""
        values = [p.expanduser().read_text().strip() for p in (token, chat_id)]
        if not all(values):
            raise ValueError("empty Telegram credentials")
        return cls(SecretStr(values[0]), SecretStr(values[1]))

    def __call__(self, message: str) -> None:
        request = Request(
            f"https://api.telegram.org/bot{self.token.get_secret_value()}/sendMessage",
            data=json.dumps({"chat_id": self.chat_id.get_secret_value(), "text": message}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(request, timeout=30) as response:
            if json.load(response).get("ok") is not True:
                raise RuntimeError("notification failed")


def _inventory(paths: Iterable[Path]) -> dict[Path, tuple[int, int]]:
    files = {}
    for path in paths:
        if path.is_symlink() or not path.is_file():
            continue
        with suppress(FileNotFoundError):
            stat = path.stat()
            files[path] = stat.st_size, stat.st_ctime_ns
    return files


def _check(config: Config, progress: Progress) -> str:
    data = config.data_dir
    cursor = data / "state.json"
    progress.step = "读取上次检查的进度"
    state = State.model_validate_json(cursor.read_bytes()) if cursor.exists() else State()
    started = time.time_ns()
    progress.step = "查询 npm 最新版本"
    latest = latest_version()
    progress.version = latest
    fresh = latest not in state.processed
    previous = max(
        (v for v in state.processed if version_key(v) < version_key(latest)),
        key=version_key,
        default=None,
    )
    observed = Observation()
    progress.step = "扫描本地会话"
    projects = claude_home() / "projects"
    synthetic = project_dir(config.work_dir / "probes").name + "-"
    inventory = _inventory(
        path
        for path in projects.rglob("*.jsonl")
        if not path.relative_to(projects).parts[0].startswith(synthetic)
    )
    local = tuple(
        path
        for path, pair in inventory.items()
        if state.files.get(str(path.relative_to(projects))) != pair
    )
    sizes = {path: inventory[path][0] for path in local}
    observed.scan(local, sizes=sizes)
    result = Probe((), (), ())
    if fresh:
        progress.step = "安装隔离的命令行工具"
        binary = install_cli(latest)
        progress.step = "探测新版本会话"
        try:
            result = probe(
                binary,
                config.work_dir / "probes" / uuid4().hex,
                config.extra_steps.get(latest, ()),
            )
        finally:
            progress.step = "清理旧版探测工具"
            prune(Path.home() / ".cache/cc-probe")
            progress.step = "探测新版本会话"
        progress.step = "读取探测会话"
        progress.probe_failures = result.failures
        probes = _inventory(() if result.failures else result.sessions)
        result = attrs.evolve(result, sessions=tuple(probes))
        sizes.update({path: pair[0] for path, pair in probes.items()})
        observed.scan(result.sessions, synthetic=True, sizes=sizes)
    progress.manual = tuple(sorted(observed.manual))
    progress.names = len(observed.samples)
    progress.unreadable = observed.unreadable
    progress.incomplete = len(result.failed_steps)
    progress.step = "更新版本记录"
    ledger = Ledger.load(data).update(data, observed, latest)
    progress.step = "切分本地和探测会话"
    with (
        visible(local, observed.hidden, sizes, started) as local_paths,
        visible(result.sessions, observed.hidden, sizes, started) as probe_paths,
        Client() as client,
    ):
        failures = cut_errors(local_paths, keep_private=True, originals=local_paths, client=client)
        errors = tuple(
            error.public for error in [*failures, *cut_errors(probe_paths, client=client)]
        )
    progress.errors = len(errors)
    attempts = dict(state.attempts)
    completed = fresh and not result.failures
    if completed and result.failed_steps:
        attempts[latest] = attempts.get(latest, 0) + 1
        completed = attempts[latest] >= 3
        if completed:
            progress.retired = result.failed_steps
    unfinished = observed.unresolved | {error.path for error in failures}
    available = set(local_paths.values())

    def checkpoint(pending: set[Path], processed: tuple[str, ...]) -> State:
        files = {
            str(path.relative_to(projects)): pair
            for path, pair in inventory.items()
            if path not in pending
            and path not in observed.hidden
            and (path not in sizes or path in available)
            and path.is_file()
            and not path.is_symlink()
        }
        return State(processed=processed, files=files, attempts=attempts)

    partial = checkpoint(unfinished, state.processed)
    if partial != state:
        write_atomic(cursor, partial.model_dump_json(indent=2) + "\n")
    idle = not fresh and not observed.samples and not observed.hidden and not errors
    if not idle:
        absent = (
            ledger.versions.get(previous, {}).keys() - ledger.versions.get(latest, {}).keys()
            if previous and fresh
            else set()
        )
        reports = data / "reports"
        reports.mkdir(mode=0o700, exist_ok=True)
        path = reports / f"{latest}-{started}.md"
        if failures or observed.private_names:
            private = path.with_suffix(".local.log")
            details = [*sorted(observed.private_names), *(e.private for e in failures if e.private)]
            write_atomic(private, "\n".join(details) + "\n")
            progress.private_names = len(observed.private_names)
            progress.local_log = str(private.relative_to(data))
        progress.step = "读取版本更新说明"
        report = Report(
            latest,
            previous if fresh else latest,
            changelog(previous, latest) if fresh else "No release change.",
            observed,
            tuple(sorted(name for name in absent if public_shape(name))),
            result,
            errors,
            local,
            sizes,
            started,
        )
        progress.step = "保存检查报告"
        write_atomic(path, report.markdown())
        if observed.samples or errors:
            progress.step = "准备代码工作目录"
            config.work_dir.mkdir(parents=True, exist_ok=True)
            review(config, report, path, progress)
        else:
            progress.unsure = 0
            progress.pr = "无需改动代码，本次未更新 PR 或运行 CI。"
    progress.step = "保存检查进度"
    updated = checkpoint(set(), (*state.processed, latest) if completed else state.processed)
    write_atomic(cursor, updated.model_dump_json(indent=2) + "\n")
    if result.failures:
        progress.step = "确认探测会话已完成一轮对话"
        raise RuntimeError(", ".join(result.failures)) from result.error
    return progress.success(idle=idle)


def _log(data: Path, exc: Exception) -> str:
    path = data / f"failure-{time.time_ns()}.log"
    detail = "".join(traceback.format_exception(exc))
    cause: BaseException | None = exc
    while cause is not None:
        tail = output(cause)
        if tail:
            detail += "\n" + tail
        cause = cause.__cause__
    write_atomic(path, detail)
    return path.name


def _send(data: Path, notify: Notify, message: str, failed: bool) -> int:
    try:
        notify(message)
    except Exception as exc:
        log = _log(data, exc)
        write_atomic(
            data / f"pending-{time.time_ns()}.txt", message + f"\n上次发送失败，详情见 {log}。"
        )
        return 1
    print(message.replace("\n", " "), file=sys.stderr if failed else sys.stdout)
    return 3 if failed else 0


def _locked(config: Config, notify: Notify, progress: Progress) -> int:
    data = config.data_dir
    marker = data / "running"
    progress.interrupted = marker.exists()
    write_atomic(marker, "running\n")
    try:
        try:
            progress.step = "重发上次未送达的通知"
            for pending in sorted(data.glob("pending-*.txt")):
                try:
                    notify(pending.read_text())
                    pending.unlink()
                except Exception as exc:
                    _log(data, exc)
            progress.step = "清理中断的工作目录"
            for folder in config.work_dir.glob(REVIEW_PREFIX + "*"):
                if not folder.is_symlink() and folder.is_dir() and not folder.is_mount():
                    shutil.rmtree(folder)
            message = _check(config, progress)
        except Exception as exc:
            progress.failure_log = _log(data, exc)
            return _send(data, notify, progress.failure(), True)
        return _send(data, notify, message, False)
    finally:
        marker.unlink(missing_ok=True)


def run(config: Config, notify: Notify) -> int:
    """Exit 3 only when a failure notice has already reached its recipient."""
    progress = Progress()
    data = config.data_dir
    try:
        data.mkdir(mode=0o700, parents=True, exist_ok=True)
        progress.step = "获取夜间检查锁"
        with (data / "nightly.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return _send(
                    data, notify, "Claude Code 夜间检查仍在运行，已跳过重复请求，无需操作。", False
                )
            return _locked(config, notify, progress)
    except Exception as exc:
        with suppress(OSError):
            progress.failure_log = _log(data, exc)
        try:
            notify(progress.failure())
        except Exception:
            return 1
        return 3


def main() -> int:
    """Run once with an explicit or default TOML file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=default_config())
    path: Path = parser.parse_args().config
    notifier = None
    try:
        with path.expanduser().open("rb") as stream:
            raw = tomllib.load(stream)
        notifier = Telegram.load(
            Path(raw["telegram_token_file"]), Path(raw["telegram_chat_id_file"])
        )
        config = Config.model_validate(raw)
        source = Path(__file__).resolve().parents[1]
        if (source / ".git").exists() and any(
            folder.resolve().is_relative_to(source) for folder in (config.data_dir, config.work_dir)
        ):
            raise ValueError("use data and work directories outside this checkout")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        detail = type(exc).__name__
        if isinstance(exc, ValidationError):
            detail = ", ".join(str(error["loc"][0]) for error in exc.errors() if error["loc"])
        print(f"Invalid tracker configuration ({detail}).", file=sys.stderr)
        if notifier:
            try:
                notifier("Claude Code 夜间检查在读取配置时失败。请检查配置文件，明晚会自动重试。")
            except Exception:
                return 1
            return 3
        return 1
    return run(config, notifier)


if __name__ == "__main__":
    raise SystemExit(main())
