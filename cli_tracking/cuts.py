"""Strict cuts of whole sessions, with separate public and local diagnostics."""

from __future__ import annotations

from collections import deque
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, StringConstraints

from intent_aligner.units import claude_units

# Validate the sandbox response again in the parent. Arbitrary exception text must never
# become repair feedback, even if a candidate writes a JSON object to stdout itself.
type Diagnostic = Annotated[
    str, StringConstraints(pattern=r"^[A-Za-z_]\w* in [\w.]+\.[\w<>]+:[0-9]+$")
]


def diagnostic(exc: Exception) -> str:
    """Identify the raising source line without exposing any exception text."""
    tb = exc.__traceback__
    kind = type(exc).__name__
    if tb is None:
        return f"{kind} in unknown.unknown:0"
    while tb.tb_next:
        tb = tb.tb_next
    frame = tb.tb_frame
    module = frame.f_globals.get("__name__", "")
    return f"{kind} in {module}.{frame.f_code.co_name}:{tb.tb_lineno}"


class CutFailure(BaseModel):
    """The public explanation and its optional private counterpart."""

    model_config = ConfigDict(frozen=True)

    public: Diagnostic
    private: str | None


def _cut(path: Path, keep_private: bool) -> CutFailure | None:
    try:
        deque(claude_units(path), maxlen=0)
    except FileNotFoundError:
        if not path.exists():
            return None
        raise
    except Exception as exc:
        return CutFailure(
            public=diagnostic(exc),
            private=f"{path} {type(exc).__name__}: {exc}" if keep_private else None,
        )
    return None


def cut_errors(paths: tuple[Path, ...], *, keep_private: bool = False) -> list[CutFailure]:
    """Collect one failure per transcript, bounding parallelism on the first scan."""
    if len(paths) <= 2:
        return [error for path in paths if (error := _cut(path, keep_private))]
    with ProcessPoolExecutor(
        max_workers=min(8, len(paths)), mp_context=get_context("spawn")
    ) as pool:
        results = pool.map(_cut, paths, [keep_private] * len(paths))
        return [error for error in results if error is not None]
