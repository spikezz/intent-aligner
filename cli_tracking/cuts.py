"""Strict cuts of whole sessions, with separate public and local diagnostics."""

from __future__ import annotations

import ast
import builtins
import re
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from cli_tracking.client import Client, Failure

_UNKNOWN = "cut failed at an unknown location"
_LOCATION = re.compile(
    r"([A-Za-z_]\w*) in (intent_aligner(?:\.[A-Za-z_]\w*)+):([1-9][0-9]{0,8})", re.ASCII
)


def _kind(name: str) -> str:
    cls = getattr(builtins, name, None)
    if isinstance(cls, type) and issubclass(cls, Exception) and cls.__name__ == name:
        return name
    return "Error"


def diagnostic(error: Failure) -> str:
    """The worker's message is never a public diagnostic."""
    location = f"{_kind(error.kind)} in {error.module}:{error.line}"
    return location if _LOCATION.fullmatch(location) else _UNKNOWN


def verified_location(tree: Path, location: str) -> str:
    """Derive the enclosing function from the staged source, outside the sandbox."""
    match = _LOCATION.fullmatch(location)
    if not match:
        return _UNKNOWN
    kind, module, number = match.groups()
    path = tree.joinpath(*module.split(".")).with_suffix(".py")
    line = int(number)
    try:
        if path.resolve(strict=True) != tree.resolve() / path.relative_to(tree):
            return _UNKNOWN
        source = path.read_text()
        if line > len(source.splitlines()):
            return _UNKNOWN
        nodes = ast.walk(ast.parse(source))
    except (OSError, ValueError, SyntaxError):
        return _UNKNOWN
    function = ""
    for node in nodes:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and node.lineno <= line <= (
            node.end_lineno or node.lineno
        ):
            function = "." + node.name
    return f"{_kind(kind)} in {module}{function}:{line}"


class CutFailure(BaseModel):
    """The private counterpart is for installed-code cuts only."""

    model_config = ConfigDict(frozen=True)
    path: Path
    public: str
    private: str | None


def cut_errors(
    paths: Iterable[Path],
    *,
    keep_private: bool = False,
    client: Client | None = None,
    originals: dict[Path, Path] | None = None,
) -> list[CutFailure]:
    """Collect one failure per transcript, bounding parallelism on the first scan."""

    def run(path: Path) -> CutFailure | None:
        error = cutters.cut(path).failure
        if not error or (error.kind == "FileNotFoundError" and not path.exists()):
            return None
        original = originals[path] if originals else path
        return CutFailure(
            path=original,
            public=diagnostic(error),
            private=f"{original} {error.kind}: {error.message}" if keep_private else None,
        )

    with (
        nullcontext(client) if client else Client() as cutters,
        ThreadPoolExecutor(max_workers=cutters.size) as pool,
    ):
        return [error for error in pool.map(run, paths) if error is not None]
