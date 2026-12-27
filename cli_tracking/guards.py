"""Host-side guards for Git, the shared vocabulary and synthetic regressions."""

from __future__ import annotations

import ast
import os
from collections.abc import Iterator, Set
from pathlib import Path

from cli_tracking.agent import Rejected
from intent_aligner.claude_schema import Classification, Schema, Shape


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


type Entries = dict[str, Shape | Classification]


def entries(schema: Schema) -> Entries:
    """Index both shapes and full field paths by their report names."""
    result: Entries = dict(schema.root)
    for name, shape in schema.root.items():
        result.update({f"{name}.{key}": field for key, field in shape.fields.items()})
    return result


def _allowed(old: Classification, new: Classification, unresolved: bool) -> bool:
    if new.handling not in (old.handling, "captured"):
        return False
    previous, current = old.values, new.values
    if previous == current:
        return True
    if not unresolved:
        return False
    if isinstance(previous, list):
        return isinstance(current, list) and set(previous) < set(current)
    if previous in ("boolean", "integer", "empty"):
        return new.handling == "captured" and (current is None or isinstance(current, list))
    return previous is None and old.handling == "bookkeeping" and current == "text"


def classifications(
    before: Entries, after: Entries, earliest: dict[str, str], release: str, unresolved: Set[str]
) -> None:
    """Preserve prior decisions and restrict value changes to reported violations."""
    lost = []
    for name, old in before.items():
        new = after.get(name)
        if (
            new is None
            or old.owner != new.owner
            or old.since != new.since
            or (
                isinstance(old, Classification)
                and (
                    not isinstance(new, Classification)
                    or not _allowed(old, new, name in unresolved)
                )
            )
        ):
            lost.append(name)
    if lost:
        raise Rejected(f"Restore existing classifications: {sorted(lost)}")
    wrong = [
        f"{name} since {earliest.get(name, release)}"
        for name in after.keys() - before.keys()
        if after[name].since != earliest.get(name, release)
    ]
    if wrong:
        raise Rejected(f"Incorrect first observations: {sorted(wrong)}")
