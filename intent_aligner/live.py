"""Serve one run on loopback and publish the same snapshot for offline use."""

from __future__ import annotations

import json
import sys
import threading
from collections.abc import Iterator
from contextlib import suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from intent_aligner.llm import CALLS_FILE, producer_identity
from intent_aligner.packing import pack
from intent_aligner.parts import INITIAL_STANDING
from intent_aligner.replay import (
    REPLAY_LIBRARIES,
    TEMPLATE,
    Run,
    build_page,
    journal_calls,
    parse_run,
    render,
    write_atomic,
)
from intent_aligner.saved_run import CUT_FILE

_POLL_SECONDS = 0.5


def inputs(run: Run) -> Iterator[Path]:
    """The files whose change can change the page."""
    yield run.directory / "run.sh"
    yield run.merged
    yield run.merged.parent / INITIAL_STANDING
    yield run.digests
    yield run.segments
    yield run.extract / "assignments.jsonl"
    yield run.extract / CUT_FILE
    yield run.extract / "tool_compressions.jsonl"
    yield run.extract / "run.log"
    yield run.digests.parent / CALLS_FILE
    yield run.extract / CALLS_FILE
    yield run.segments.parent / "extract" / CALLS_FILE
    yield TEMPLATE
    yield from REPLAY_LIBRARIES


def stamp(path: Path) -> tuple[int, int, int] | None:
    """Inode, size and mtime, so a replaced file counts as changed; None while it is missing."""
    try:
        st = path.stat()
    except FileNotFoundError:
        return None
    return st.st_ino, st.st_size, st.st_mtime_ns


class Snapshots:
    """The latest page and its data for one run, rebuilt when an input or a writer changes."""

    def __init__(self, directory: Path, out: Path):
        self.directory = directory
        self.out = out
        self.condition = threading.Condition()
        self.revision = 0
        self.data = b""
        self.html = b""
        self.stamps: dict[Path, tuple[int, int, int] | None] = {}
        self.writers: dict[int, str | None] = {}
        self.stop = threading.Event()

    def refresh(self) -> None:
        """Rebuild when an input changed or a running call's writer died, then wake the streams.

        Each rebuild also rewrites the run's static page, so the run keeps its own copy.
        """
        if (
            self.revision
            and all(stamp(p) == s for p, s in self.stamps.items())
            and all(producer_identity(pid) == identity for pid, identity in self.writers.items())
        ):
            return
        run = parse_run(self.directory.resolve())
        stamps = {p: stamp(p) for p in inputs(run)}
        writers = {}
        for path in stamps:
            if path.name == CALLS_FILE and path.is_file():
                for begin, end in journal_calls(path):
                    if begin and end is None:
                        writers[begin.pid] = producer_identity(begin.pid)
        initial_transcripts = {p: stamp(p) for p in self.stamps if p not in stamps}
        page = build_page(run)
        for call in page.calls:
            if call.verdict == "unavailable":
                transcript = Path(call.transcript)
                stamps.setdefault(transcript, initial_transcripts.get(transcript))
        chunks = pack(page)
        html = "".join(render(chunks, None))
        write_atomic(self.out, html)
        with self.condition:
            self.data = json.dumps(chunks, separators=(",", ":")).encode()
            self.html = html.replace(
                '<html lang="zh">', '<html lang="zh" data-replay-live>', 1
            ).encode()
            self.writers, self.stamps = writers, stamps
            self.revision += 1
            self.condition.notify_all()

    def refresh_when_ready(self) -> None:
        """A writer may be between records even when the server first starts."""
        while not self.stop.is_set():
            try:
                self.refresh()
                return
            except (OSError, ValueError) as error:
                print(f"Waiting for a complete run record: {error}", file=sys.stderr, flush=True)
                self.stop.wait(_POLL_SECONDS)

    def watch(self) -> None:
        """Poll twice a second until stopped."""
        while not self.stop.wait(_POLL_SECONDS):
            self.refresh_when_ready()


def serve(
    directory: Path,
    out: Path,
    port: int,
) -> None:
    """Serve the run's page, its data and a change stream on loopback until interrupted."""
    state = Snapshots(directory, out)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            # Browsers must address this loopback server directly, including after DNS changes.
            host = self.headers.get("Host", "").split(":")[0]
            if host not in {"127.0.0.1", "localhost"}:
                self.send_error(403)
                return
            if self.path == "/events":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                seen = 0
                with suppress(BrokenPipeError, ConnectionResetError):
                    while not state.stop.is_set():
                        with state.condition:
                            if state.revision == seen and not state.stop.is_set():
                                state.condition.wait(timeout=10)
                            number = state.revision
                        message = f"data: {number}\n\n" if number != seen else ": keepalive\n\n"
                        self.wfile.write(message.encode())
                        self.wfile.flush()
                        seen = number
                return
            if self.path not in {"/", "/data"}:
                self.send_error(404)
                return
            with state.condition:
                body = state.html if self.path == "/" else state.data
                revision = state.revision
            self.send_response(200)
            self.send_header(
                "Content-Type",
                ("text/html" if self.path == "/" else "application/json") + "; charset=utf-8",
            )
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Replay-Revision", str(revision))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            with suppress(BrokenPipeError, ConnectionResetError):
                self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            pass

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        monitor = threading.Thread(target=state.watch, daemon=True)
        try:
            state.refresh_when_ready()
            monitor.start()
            print(f"http://127.0.0.1:{server.server_port}/", flush=True)
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            state.stop.set()
            with state.condition:
                state.condition.notify_all()
            if monitor.is_alive():
                monitor.join()
