"""Host-side guards for Git, the shared vocabulary and synthetic regressions."""

from __future__ import annotations

import ast
import os
from collections import Counter
from collections.abc import Iterator, Set
from pathlib import Path

import attrs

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


_SKIPS = {"skip", "skipif", "xfail", "importorskip", "pytestmark", "__test__"}


@attrs.frozen
class _Tests:
    functions: dict[str, str]
    statements: Counter[str]
    additions: Counter[str]
    skips: Counter[str]


def _tests(source: str, path: str) -> _Tests:
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise Rejected(f"Invalid test source {path} at line {exc.lineno}") from exc
    skips = Counter(
        name
        for node in ast.walk(tree)
        if isinstance(node, ast.Name | ast.Attribute)
        and (name := node.id if isinstance(node, ast.Name) else node.attr) in _SKIPS
    )
    functions: dict[str, str] = {}

    def visit(nodes: list[ast.stmt], prefix: str) -> list[ast.stmt]:
        # A changed method is reported by qualified name, without flagging its enclosing class.
        remaining = []
        for node in nodes:
            if isinstance(node, ast.ClassDef):
                node.body = visit(node.body, prefix + "::" + node.name)
            elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and node.name.startswith(
                "test"
            ):
                functions[prefix + "::" + node.name] = ast.dump(node)
                continue
            remaining.append(node)
        return remaining

    body = visit(tree.body, path)
    statements = Counter(map(ast.dump, body))
    additions = Counter(
        ast.dump(node)
        for node in body
        if not isinstance(
            node,
            ast.Import | ast.ImportFrom | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef,
        )
    )
    return _Tests(functions, statements, additions, skips)


def test_changes(path: str, before: str | None, after: str) -> list[str]:
    """Compare each file against the review start, including new skip markers."""
    old, new = _tests(before or "", path), _tests(after, path)
    if increased := new.skips - old.skips:
        raise Rejected(f"Increased skip identifiers in {path}: {sorted(increased)}")
    if lost := old.functions.keys() - new.functions.keys():
        raise Rejected(f"Missing test functions: {sorted(lost)}")
    changed = [name for name, value in old.functions.items() if new.functions[name] != value]
    if before is not None and (old.statements - new.statements or new.additions - old.additions):
        changed.append(f"{path}::<module>")
    return changed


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
    if previous == current or (
        previous == "text" and new.handling == "captured" and current is None
    ):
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
