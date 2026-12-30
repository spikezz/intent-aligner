"""Identify the installed cutter and guard resumed builds against code or schema changes."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path


def cutter_digest() -> str:
    """Include the installed schema and code, independent of the installation path."""
    package = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for path in sorted(package.rglob("*")):
        if path.suffix in {".py", ".yaml", ".yml"} and path.is_file():
            digest.update(path.relative_to(package).as_posix().encode() + b"\0")
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def main() -> None:
    """Stop a saved run script before it can load results from another cutter."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("digest_prefix", metavar="DIGEST_PREFIX")
    args = parser.parse_args()
    if not cutter_digest().startswith(args.digest_prefix):
        raise SystemExit("The installed cutter does not match this run. Start a new build.")


if __name__ == "__main__":
    main()
