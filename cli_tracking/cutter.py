"""Isolate imports and execution of the cutter from the transcript judge."""

from __future__ import annotations

import builtins
import hashlib
import json
import os
import sys
from pathlib import Path

from cli_tracking.client import Cut, Failure


def _failure(exc: Exception) -> Failure:
    module, line = "", 0
    tb = exc.__traceback__
    while tb:
        name = tb.tb_frame.f_globals.get("__name__")
        if isinstance(name, str) and name.startswith("intent_aligner."):
            module, line = name, tb.tb_lineno
        tb = tb.tb_next
    kind = type(exc).__name__
    if getattr(builtins, kind, None) is not type(exc):
        kind = "Error"
    return Failure(kind=kind, module=module, line=line, message=str(exc))


def main() -> None:
    """Reserve the response stream before importing any editable code."""
    with os.fdopen(os.dup(1), "w", encoding="utf-8") as protocol:
        with Path(os.devnull).open("wb") as sink:
            os.dup2(sink.fileno(), 1)
        from intent_aligner.units import Segmentable, claude_units

        for line in sys.stdin.buffer:
            try:
                items = tuple(claude_units(Path(json.loads(line))))
                texts = []
                for item in items:
                    if isinstance(item, Segmentable):
                        texts.append(item.body)
                        texts.extend(item.images)
                    else:
                        texts.append(item.text)
                result = Cut(
                    failure=None,
                    texts=tuple(texts),
                    digest=hashlib.sha256(repr(items).encode()).hexdigest(),
                )
            except Exception as exc:
                result = Cut(failure=_failure(exc), texts=(), digest="")
            print(result.model_dump_json(), file=protocol, flush=True)


if __name__ == "__main__":
    main()
