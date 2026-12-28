"""Owner-facing progress without session text."""

from __future__ import annotations

import attrs


@attrs.define
class Progress:
    """Track the operation in progress so failures never have to quote exceptions."""

    step: str = "准备本地数据目录"
    version: str = ""
    names: int | None = None
    errors: int | None = None
    unsure: int | None = None
    unreadable: int = 0
    incomplete: int = 0
    retired: tuple[str, ...] = ()
    private_names: int = 0
    manual: tuple[str, ...] = ()
    probe_failures: tuple[str, ...] = ()
    local_log: str = ""
    failure_log: str = ""
    interrupted: bool = False
    url: str = ""
    pr: str = "本次未发布 PR，未启动 CI。"
    ready: bool = False
    saved: bool = False
    exhausted: bool = False

    def _findings(self) -> str:
        parts: list[str] = []
        if self.names is not None:
            parts.append(f"{self.names} 个新类型或字段")
        if self.errors is not None:
            parts.append(f"{self.errors} 个切分错误")
        if self.unsure is not None:
            parts.append(f"{self.unsure} 项分类待确认")
        if self.unreadable:
            parts.append(f"{self.unreadable} 行无法读取")
        if self.incomplete:
            parts.append(f"{self.incomplete} 个探测步骤未完成")
        for failure in self.probe_failures:
            parts.append(
                {
                    "No finished interactive turn": "交互式探测未完成一轮对话",
                    "Print command failed": "非交互式探测命令失败",
                    "No finished print turn": "非交互式探测未完成一轮对话",
                }.get(failure, "探测会话失败")
            )
        if self.manual:
            parts.append("需要人工处理 " + "、".join(self.manual))
        if self.private_names:
            parts.append(f"{self.private_names} 个非公开名称，请在 {self.local_log} 中查看")
        if self.retired:
            parts.append(f"连续三次探测仍未完成的步骤（已停止重试）{'、'.join(self.retired)}")
        return "共发现 " + "、".join(parts) + "。" if parts else ""

    def _prefix(self) -> str:
        return "上次夜间检查被中断。" if self.interrupted else ""

    def failure(self) -> str:
        """Name the failing operation, what was retained and when the next run happens."""
        subject = f"Claude Code {self.version}" if self.version else "Claude Code 夜间检查"
        message = self._prefix() + f"{subject} 在{self.step}时失败。"
        if self.exhausted:
            message += "已用完修复次数。"
        message += self._findings() + self.pr
        if self.saved:
            message += "请在数据目录查看报告和改动补丁。"
        if self.failure_log:
            message += f"详情见数据目录中的 {self.failure_log}。"
        message += "明晚会自动重试。"
        return message + (f"\n{self.url}" if self.url else "")

    def success(self, *, idle: bool) -> str:
        """Describe only this run's actions and request approval for a verified PR."""
        subject = self._prefix() + f"Claude Code {self.version}"
        if idle:
            message = f"{subject} 没有新版本或待处理的会话变化。"
            if self.unreadable:
                message += f"有 {self.unreadable} 行无法读取。"
            return message + "本次未更新 PR 或运行 CI，无需操作。"
        message = f"{subject} 检查完成。{self._findings()}{self.pr}"
        if self.ready:
            message += "请审阅改动，回复“同意”后才会合并。"
        elif not self.private_names and not self.retired and not self.manual:
            message += "本次无需操作。"
        return message + (f"\n{self.url}" if self.url else "")
