"""Line-oriented cutter processes shared by concurrent verification jobs."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from contextlib import AbstractContextManager
from pathlib import Path
from queue import LifoQueue

import attrs
from pydantic import BaseModel, ConfigDict, ValidationError


class Failure(BaseModel):
    """The message stays inside the recheck or the host's private log."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    kind: str
    module: str
    line: int
    message: str


class Cut(BaseModel):
    """Only the worker interprets candidate item classes."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    failure: Failure | None
    texts: tuple[str, ...]
    digest: str


@attrs.define
class _Worker:
    process: subprocess.Popen[bytes] | None = None

    def close(self) -> None:
        if self.process is not None:
            self.process.kill()
            self.process.communicate()
            self.process = None

    def cut(self, path: Path) -> Cut:
        if self.process is None:
            self.process = subprocess.Popen(
                [sys.executable, "-P", "-m", "cli_tracking.cutter"],
                env=dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path)),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
        reader, writer = self.process.stdout, self.process.stdin
        assert reader and writer
        try:
            writer.write(json.dumps(str(path)).encode() + b"\n")
            writer.flush()
            return Cut.model_validate_json(reader.readline())
        except (OSError, ValidationError):
            self.close()
            return Cut(
                failure=Failure(kind="Exit", module="", line=0, message=""), texts=(), digest=""
            )


class Client(AbstractContextManager["Client"]):
    """Borrow one process for a complete request and release it even on failure."""

    def __init__(self, size: int = 8) -> None:
        self.size = size
        self._idle: LifoQueue[_Worker] = LifoQueue()
        for _ in range(size):
            self._idle.put(_Worker())

    def cut(self, path: Path) -> Cut:
        """Keep each response paired with its request across concurrent calls."""
        worker = self._idle.get()
        try:
            return worker.cut(path)
        finally:
            self._idle.put(worker)

    def __exit__(self, *exc: object) -> None:
        for _ in range(self.size):
            self._idle.get().close()
