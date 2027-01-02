#!/usr/bin/env python3
"""Check Git objects, never worktree substitutes; diagnostics never quote matched data.

This is a publication guard, not an anonymizer. Real conversations belong outside
the tracked tree even when they contain none of the recognizable patterns below.
"""

from __future__ import annotations

import argparse
import ipaddress
import re
import subprocess
import sys
from pathlib import PurePosixPath

ROOT_FILES = {
    ".gitignore",
    ".gitattributes",
    "LICENSE",
    "README.md",
    "README.en.md",
    "README.zh.md",
    "pyproject.toml",
}
EXACT_FILES = {
    ".claude-plugin/marketplace.json",
    # The history scan still meets the original plugin paths.
    ".claude-plugin/plugin.json",
    "hooks/hooks.json",
    "uv.lock",
    "plugins/claude-code/.claude-plugin/plugin.json",
    "plugins/claude-code/hooks/hooks.json",
    "plugins/claude-code/LICENSE",
    "plugins/claude-code/README.md",
    "plugins/claude-code/README.zh.md",
    "plugins/claude-code/pyproject.toml",
    "plugins/claude-code/uv.lock",
    ".github/workflows/ci.yml",
    ".githooks/pre-commit",
    ".githooks/pre-push",
    "docs/public/pitch/cover.svg",
    "docs/public/pitch/index.html",
    "scripts/llm-chat.sh",
    "scripts/privacy_check.py",
    "scripts/replay_scale.py",
    "examples/sessions.example.yaml",
    "examples/standing.yaml",
    "examples/topic.yaml",
    "intent_aligner/claude_schema.yaml",
    "intent_aligner/py.typed",
    "cli_tracking/systemd/cli-tracking.service",
    "cli_tracking/systemd/cli-tracking.timer",
    "intent_aligner/graph_layout.js",
    "intent_aligner/join.html",
    "intent_aligner/packed_page.js",
    "intent_aligner/replay.html",
    "intent_aligner/undo.js",
    "intent_aligner/vendor/LICENSES.md",
    "intent_aligner/vendor/cytoscape.min.js",
    # Removed from the tree, but the history scan still meets it.
    "intent_aligner/vendor/cytoscape-dagre.js",
    "intent_aligner/vendor/dagre.min.js",
}
PATTERNS = {
    "personal-path": r"/(?:home|Users|media)/[\w.-]+/|[A-Za-z]:[\\/]Users[\\/][\w.-]+",
    "session-reference": r"\b(?:claude|codex)-[0-9a-f]{8}\b",
    "session-uuid": r"\b[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}\b",
    "private-key": r"-----BEGIN (?:RSA |EC |OPENSSH |DSA |ENCRYPTED )?PRIVATE KEY-----",
    "access-key": r"\b(?:gh[pousr]_[A-Za-z0-9]{25,}|github_pat_[A-Za-z0-9_]{30,}|sk-(?:ant-|proj-)?[A-Za-z0-9_-]{20,}|AKIA[A-Z0-9]{16}|AIza[A-Za-z0-9_-]{30,}|xox[baprs]-[A-Za-z0-9-]{16,})\b",
    "credential-url": r"https?://[^\s/:]+:[^\s/@]+@",
    "bearer-token": r"(?i)\bBearer\s+[A-Za-z0-9._~-]{24,}",
    "jwt": r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}",
    "credential-literal": r"""(?i)(?:password|api[_-]?key|access[_-]?token|secret)\s*[=:]\s*["'][A-Za-z0-9_+/=-]{20,}["']""",
}
EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@([A-Za-z0-9.-]+\.[A-Za-z]{2,})\b")
IPV4 = re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])")
RULES = {name: re.compile(pattern) for name, pattern in PATTERNS.items()}
EXAMPLE_DOMAINS = {"example.com", "example.org", "example.net", "example.invalid"}
PUBLIC_BOT_EMAILS = {"noreply@anthropic.com"}


def git(*args: str) -> bytes:
    return subprocess.check_output(["git", *args], stderr=subprocess.PIPE)


def allowed_path(path: str) -> bool:
    p = PurePosixPath(path)
    if path in ROOT_FILES | EXACT_FILES:
        return True
    if p.suffix == ".py" and p.parts[0] in {"intent_aligner", "tests", "cli_tracking", "plugins"}:
        return not any(part.startswith(".") for part in p.parts)
    return path.startswith("docs/public/") and p.suffix == ".md"


def content_findings(data: bytes) -> set[str]:
    if b"\0" in data:
        return {"binary-content"}
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return {"non-utf8-content"}
    found = {name for name, pattern in RULES.items() if pattern.search(text)}
    for match in EMAIL.finditer(text):
        domain = match.group(1).lower()
        if (
            domain not in EXAMPLE_DOMAINS | {"users.noreply.github.com"}
            and match.group().lower() not in PUBLIC_BOT_EMAILS
        ):
            found.add("personal-email")
    for match in IPV4.finditer(text):
        try:
            ip = ipaddress.IPv4Address(match.group())
        except ipaddress.AddressValueError:
            continue
        # Loopback and RFC 5737 documentation networks are suitable examples.
        examples = ("192.0.2.0/24", "198.51.100.0/24", "203.0.113.0/24")
        if not ip.is_loopback and not any(ip in ipaddress.ip_network(n) for n in examples):
            found.add("network-address")
    return found


class Audit:
    def __init__(self) -> None:
        self.failures = 0
        self.files = 0
        self.blobs: set[bytes] = set()
        self.trees: set[bytes] = set()

    def report(self, where: str, rules: set[str]) -> None:
        if rules:
            # Neither a potentially sensitive filename nor matched content is logged.
            print(f"{where}: {', '.join(sorted(rules))}", file=sys.stderr)
            self.failures += 1

    def entries(self, entries: bytes, *, staged: bool = False) -> None:
        for entry in entries.split(b"\0"):
            if not entry:
                continue
            metadata, raw_path = entry.split(b"\t", 1)
            fields = metadata.split()
            mode, oid = (fields[0], fields[1]) if staged else (fields[0], fields[2])
            self.files += 1
            where = f"entry {self.files} (object {oid.decode()[:12]})"
            try:
                path = raw_path.decode("utf-8")
            except UnicodeDecodeError:
                self.report(where, {"non-utf8-path"})
                continue
            rules = content_findings(raw_path)
            if not allowed_path(path):
                rules.add("unapproved-path")
            if mode not in {b"100644", b"100755"}:
                rules.add("symlink-or-submodule")
            if staged and fields[2] != b"0":
                rules.add("unmerged-index")
            self.report(where, rules)
            if mode not in {b"100644", b"100755"} or oid in self.blobs:
                continue
            self.blobs.add(oid)
            data = git("cat-file", "blob", oid.decode())
            self.report(where, content_findings(data))

    def tree(self, revision: str) -> None:
        oid = git("rev-parse", "--verify", revision + "^{tree}").strip()
        if oid not in self.trees:
            self.trees.add(oid)
            self.entries(git("ls-tree", "-rz", oid.decode()))

    def history(self, revisions: list[str]) -> None:
        for raw_oid in git("rev-list", *revisions).splitlines():
            oid = raw_oid.decode()
            self.tree(oid)
            data = git("cat-file", "commit", oid)
            self.report(f"commit {oid[:12]}", content_findings(data))
            headers = data.split(b"\n\n", 1)[0]
            for line in headers.splitlines():
                if line.startswith((b"author ", b"committer ")):
                    email = line.rsplit(b"<", 1)[-1].split(b">", 1)[0]
                    if not email.endswith(b"@users.noreply.github.com"):
                        self.report(f"commit {oid[:12]}", {"non-noreply-identity"})
        # Annotated tags can contain personal identities and messages too.
        for revision in revisions:
            targets = (
                git("tag", "--list").splitlines() if revision == "--all" else [revision.encode()]
            )
            for target in targets:
                if git("cat-file", "-t", target.decode()).strip() == b"tag":
                    self.report(
                        "tag object", content_findings(git("cat-file", "tag", target.decode()))
                    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--staged", action="store_true")
    mode.add_argument("--revision")
    mode.add_argument("--history", nargs="+")
    mode.add_argument("--all", action="store_true", help="scan every locally reachable ref")
    args = parser.parse_args()
    audit = Audit()
    try:
        if args.staged:
            audit.entries(git("ls-files", "--stage", "-z"), staged=True)
            for identity in ("GIT_AUTHOR_IDENT", "GIT_COMMITTER_IDENT"):
                email = git("var", identity).split(b"<", 1)[-1].split(b">", 1)[0]
                if not email.endswith(b"@users.noreply.github.com"):
                    audit.report("commit identity", {"non-noreply-identity"})
        elif args.revision:
            audit.tree(args.revision)
        else:
            audit.history(["--all"] if args.all else args.history)
    except (subprocess.CalledProcessError, ValueError) as exc:
        print(f"Privacy scan could not complete ({type(exc).__name__}).", file=sys.stderr)
        return 2
    print(
        f"Privacy scan: {audit.files} entries, {len(audit.blobs)} blobs, {audit.failures} findings."
    )
    return 1 if audit.failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
