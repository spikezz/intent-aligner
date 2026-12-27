"""Strict cuts of whole sessions, with separate public and local diagnostics."""

from __future__ import annotations

import re
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Annotated

from pydantic import AfterValidator, BaseModel, ConfigDict

from cli_tracking.ledger import PUBLIC_VALUE
from intent_aligner.units import claude_units

# Validate the sandbox response again in the parent. Arbitrary exception text must never
# become repair feedback, even if a candidate writes a JSON object to stdout itself.
_LOCATION = re.compile(r"[A-Za-z_]\w* in [\w.]+\.[\w<>]+:[0-9]+")
_QUOTED = re.compile(r"""'(?:\\.|[^'\\])*'|"(?:\\.|[^"\\])*" """, re.VERBOSE)
_VALUE = rf"""(?:<private>|'{PUBLIC_VALUE.pattern}'|"{PUBLIC_VALUE.pattern}")"""
_REASON = re.compile(
    r"(?:line [0-9]+ )?(?:"
    r"Unclassified Claude data\. See the session inventory\."
    r"|unexpected madeBy, check the author\."
    rf"|Unknown queue operation {_VALUE} at line [0-9]+\."
    rf"|Unknown content block type {_VALUE}; extend _text_of\."
    rf"|Unknown block type {_VALUE} in a user message\."
    r"|Expected a text block in a user message, got none\."
    r"|has conflicting content for repeated UUID <id>\."
    r"|image source record <id> follows no user message; check its parentUuid chain\."
    r"|Unrecognized local command in <id>\."
    r"|Unrecognized rejection for tool call <id>\."
    rf"|user record <id> has unknown origin {_VALUE}\."
    rf"|user record <id> starts with an unknown tag: {_VALUE}; see docs/public/cli-tracking\.md\."
    r"|user record <id> is a subagent prompt the main agent wrote; cut the main session instead of a subagent transcript\."
    rf"|Invalid isoformat string: {_VALUE}"
    r")"
)


def _public(text: str) -> str:
    location = _LOCATION.match(text)
    if not location:
        raise ValueError("invalid cut location")
    reason = text[location.end() :].strip()
    if location[0].startswith("ValueError in intent_aligner.") and _REASON.fullmatch(reason):
        return f"{location[0]} {reason}"
    return location[0]


type Diagnostic = Annotated[str, AfterValidator(_public)]


def _quoted(match: re.Match[str]) -> str:
    value = match[0][1:-1]
    return match[0] if PUBLIC_VALUE.fullmatch(value) else "<private>"


def _message(path: Path, message: str) -> str:
    # IDs in cutter diagnostics are interpolated without quotes and can be arbitrary strings.
    text = message.removeprefix(str(path)).lstrip()
    if "has unclassified Claude data:" in text:
        # The inventory already reports each public name. The raw list can contain private types.
        return "Unclassified Claude data. See the session inventory."
    text = re.sub(r"^:(\d+) ", r"line \1 ", text)
    text = re.sub(
        r"\b((?:user|image source) record) .* (has unknown origin|starts with an unknown tag:|is a subagent prompt|follows no user message)",
        r"\1 <id> \2",
        text,
        flags=re.S,
    )
    text = re.sub(
        r"(repeated UUID|Unrecognized local command in|Unrecognized rejection for tool call) .+\.$",
        r"\1 <id>.",
        text,
        flags=re.S,
    )
    return _QUOTED.sub(_quoted, text)


def diagnostic(path: Path, exc: Exception) -> str:
    """Expose messages only for plain parser errors, never library validation payloads."""
    tb = exc.__traceback__
    kind = type(exc).__name__
    if tb is None:
        return f"{kind} in unknown.unknown:0"
    while tb.tb_next:
        tb = tb.tb_next
    frame = tb.tb_frame
    module = frame.f_globals.get("__name__", "")
    location = f"{kind} in {module}.{frame.f_code.co_name}:{tb.tb_lineno}"
    if type(exc) is ValueError and module.startswith("intent_aligner."):
        return f"{location} {_message(path, str(exc))}"
    return location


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
            public=diagnostic(path, exc),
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
