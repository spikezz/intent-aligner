"""Cut a Claude Code transcript, build its graph or inspect the session without waiting."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from intent_aligner import session


def main() -> int:
    """Validate all arguments before changing the session or the process umask."""
    parser = argparse.ArgumentParser(prog="intent-aligner", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    cut = commands.add_parser("cut", help="Merge and cut the main transcript offline.")
    cut.add_argument("transcript", type=Path, metavar="TRANSCRIPT")
    cut.add_argument("--session", required=True, metavar="ID")
    cut.add_argument("--out", type=Path, required=True, metavar="DIR")
    build = commands.add_parser("build", help="Build a graph from the latest successful cut.")
    build.add_argument("directory", type=Path, metavar="DIR")
    build.add_argument("--backend", choices=("hive", "claude", "codex"), required=True)
    build.add_argument("--model")
    status = commands.add_parser("status", help="Print the current command states as JSON.")
    status.add_argument("directory", type=Path, metavar="DIR")
    args = parser.parse_args()

    if args.command == "cut" and not session.SESSION_ID.fullmatch(args.session):
        cut.error("invalid session ID")
    if args.command == "build" and not args.model:
        if args.backend != "hive":
            build.error(f"--model is required for {args.backend}")
        args.model = "deployment/local-model"

    try:
        if args.command == "status":
            # Paths can hold characters that a Windows pipe cannot encode.
            print(session.status(args.directory.absolute()).model_dump_json(ensure_ascii=True))
            return 0
        os.umask(0o077)
        if args.command == "cut":
            error = session.cut(args.transcript, args.session, args.out.absolute())
        else:
            error = session.build(args.directory.absolute(), args.backend, args.model)
    except OSError as exc:
        error = str(exc)
    if error is not None:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
