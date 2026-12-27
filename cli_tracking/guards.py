"""Host-side guards for Git, the shared vocabulary and synthetic regressions."""

from __future__ import annotations

import ast
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from cli_tracking.agent import Rejected


def _nested(tree: Path) -> Iterator[Path]:
    pending = [tree]
    while pending:
        parent = pending.pop()
        with os.scandir(parent) as entries:
            for entry in entries:
                path = Path(entry.path)
                if entry.name.casefold() == ".git":
                    if path != tree / ".git":
                        yield path
                elif entry.is_dir(follow_symlinks=False):
                    pending.append(path)


def guard_tree(tree: Path) -> None:
    """Git may run repository-local helpers even when only staging files."""
    path = next(_nested(tree), None)
    if path:
        raise Rejected(f"Nested Git metadata at {path.relative_to(tree)!s}. Remove it.")


def quarantine(tree: Path) -> None:
    """Preserve rejected metadata as ordinary patch content, including nested copies."""
    while paths := list(_nested(tree)):
        for path in paths:
            target = path.with_name("git-rejected")
            count = 0
            while target.exists() or target.is_symlink():
                count += 1
                target = path.with_name(f"git-rejected-{count}")
            path.rename(target)


def functions(source: str, path: str) -> dict[str, str]:
    """Index tests by source file and enclosing classes, ignoring layout changes."""
    result = {}

    def visit(nodes: list[ast.stmt], prefix: str) -> None:
        for node in nodes:
            if isinstance(node, ast.ClassDef):
                visit(node.body, prefix + "::" + node.name)
            elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and node.name.startswith(
                "test"
            ):
                result[prefix + "::" + node.name] = ast.dump(node)

    try:
        visit(ast.parse(source).body, path)
    except SyntaxError as exc:
        raise Rejected(f"Invalid test source {path} at line {exc.lineno}") from exc
    return result


type Entries = dict[str, dict[str, Any]]


def entries(raw: Any) -> Entries:
    """Flatten the YAML before validation so lost entries can be named together."""
    if not isinstance(raw, dict):
        raise ValueError("expected a schema mapping")
    result: Entries = {}
    for shape, definition in raw.items():
        if not isinstance(shape, str) or not isinstance(definition, dict):
            raise ValueError("invalid shape definition")
        result[shape] = definition
        fields = definition.get("fields", {})
        if not isinstance(fields, dict):
            raise ValueError("invalid field definitions")
        for key, field in fields.items():
            if not isinstance(field, dict):
                raise ValueError(f"invalid field in {shape}")
            result[f"{shape}.{key}"] = field
    return result


def classifications(
    before: Entries, after: Entries, earliest: dict[str, str], release: str
) -> None:
    """Preserve prior decisions, allowing promotion to capture only."""
    lost = []
    for name, old in before.items():
        new = after.get(name)
        if (
            new is None
            or any(old.get(k) != new.get(k) for k in ("owner", "since"))
            or new.get("handling") not in (old.get("handling"), "captured")
            or any(value not in (new.get("values") or ()) for value in (old.get("values") or ()))
        ):
            lost.append(name)
    if lost:
        raise Rejected(f"Restore existing classifications: {sorted(lost)}")
    wrong = [
        f"{name} since {earliest.get(name, release)}"
        for name in after.keys() - before.keys()
        if after[name].get("since") != earliest.get(name, release)
    ]
    if wrong:
        raise Rejected(f"Incorrect first observations: {sorted(wrong)}")
