"""Release notes, strict cutter findings and local change reports."""

from __future__ import annotations

import re
from pathlib import Path
from urllib.request import urlopen

import attrs

from cli_tracking.ledger import Observation, version_key
from cli_tracking.network import release_request
from cli_tracking.probe import Probe
from scripts.privacy_check import content_findings

CHANGELOG = "https://raw.githubusercontent.com/anthropics/claude-code/main/CHANGELOG.md"


def changelog(previous: str | None, latest: str) -> str:
    """Extract release sections in (previous, latest], or just latest at bootstrap."""

    def download(remaining: float) -> str:
        with urlopen(CHANGELOG, timeout=min(remaining, 30)) as response:
            data: bytes = response.read()
            return data.decode("utf-8")

    text = release_request(download)
    sections = re.split(r"(?m)(?=^##\s)", text)
    selected = []
    for section in sections:
        match = re.match(r"##\s+\[?v?([0-9]+\.[0-9]+\.[0-9]+)\b", section)
        if match:
            release = match[1]
            if (previous is None and release == latest) or (
                previous is not None
                and version_key(previous) < version_key(release) <= version_key(latest)
            ):
                selected.append(
                    "\n".join(
                        "[line omitted by the privacy check]"
                        if content_findings(line.encode())
                        else line
                        for line in section.strip().splitlines()
                    )
                )
    return "\n\n".join(selected) or "No matching changelog entry."


@attrs.frozen
class Report:
    """The evidence available to the checker before making any changes."""

    version: str
    previous: str | None
    notes: str
    observed: Observation
    absent: tuple[str, ...]
    probe: Probe
    errors: tuple[str, ...]
    local: tuple[Path, ...]
    sizes: dict[Path, int] = attrs.Factory(dict)
    started_ns: int = 0

    def markdown(self) -> str:
        """Render samples only from the privacy-filtered observation."""
        lines = [
            f"# Claude Code {self.previous or 'first scan'} → {self.version}",
            "",
            f"Scanned {self.observed.files} files and {self.observed.records} records. "
            f"Unreadable lines: {self.observed.unreadable}. "
            f"Withheld non-public types: {len(self.observed.private_names)}.",
            "",
            "## Changelog",
            "",
            self.notes,
            "",
        ]
        if self.observed.manual:
            lines.extend(["## 需要人工处理", ""])
            lines.extend(f"- {issue}" for issue in sorted(self.observed.manual))
            lines.append("")
        lines.extend(["## Unclassified shapes and fields", ""])
        lines.extend(
            [
                f"- `{name}` — {reason} — `{value}`"
                for name, reasons in sorted(self.observed.samples.items())
                for reason, value in sorted(reasons.items())
            ]
            or ["None."]
        )
        lines.extend(["", "## First observations already classified", ""])
        lines.extend(
            [f"- `{name}` — `{value}`" for name, value in sorted(self.observed.classified.items())]
            or ["None."]
        )
        lines.append("")
        lines.extend(["## Earliest observed versions", ""])
        for name in sorted(self.observed.samples):
            lines.append(f"- {name} since {self.observed.earliest.get(name, self.version)}")
        if any(self.observed.local_types.values()):
            lines.extend(
                [
                    "## Local session findings",
                    "",
                    "| Observed CLI version | Name | Value types |",
                    "|---|---|---|",
                ]
            )
            for release, findings in self.observed.local_types.items():
                for name, types in sorted(findings.items()):
                    lines.append(f"| {release} | `{name}` | {', '.join(sorted(types))} |")
        for heading, items in (
            ("Previously observed shapes absent in this release", self.absent),
            ("Strict cut errors", self.errors),
            ("Incomplete probe steps", self.probe.failed_steps),
            ("Probe failures", self.probe.failures),
        ):
            lines.extend(["", f"## {heading}", ""])
            lines.extend([f"- {item}" for item in items] or ["None."])
        return "\n".join(lines) + "\n"
