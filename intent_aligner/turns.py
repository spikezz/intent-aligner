"""Retrieve a user message from a merged Claude conversation.

Index N selects the Nth user message in the units file, counting from zero.
This includes queued and unlabelled prompts that the cutter attributes to the user.

Usage: python -m intent_aligner.turns MERGED.jsonl [--index N] --out PATH
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from pathlib import Path

from intent_aligner.units import UserMessage, claude_units


def human_prompts(merged: Path) -> Iterator[UserMessage]:
    """Yield user messages in units file order, including queued and unlabelled prompts."""
    for item in claude_units(merged):
        if isinstance(item, UserMessage):
            yield item


def main() -> None:
    """Write the Nth user message from the units file to --out as indented JSON."""
    parser = argparse.ArgumentParser(description="Write one user message by zero-based index.")
    parser.add_argument("merged", type=Path)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    count = 0
    for message in human_prompts(args.merged):
        if count == args.index:
            args.out.write_text(message.model_dump_json(indent=2) + "\n", encoding="utf-8")
            return
        count += 1
    raise SystemExit(
        f"{args.merged} has {count} human prompts; --index {args.index} is out of range."
    )


if __name__ == "__main__":
    main()
