"""Keep the Claude Code plugin and the core independently installable."""

from __future__ import annotations

import ast
import json
import re
import sys
import tomllib
from collections.abc import Iterator
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLUGIN = ROOT / "plugins/claude-code"


def _imports(path: Path) -> Iterator[str]:
    for node in ast.walk(ast.parse(path.read_bytes(), filename=str(path))):
        if isinstance(node, ast.Import):
            for name in node.names:
                yield name.name
        elif isinstance(node, ast.ImportFrom):
            prefix = "." * node.level
            if node.module:
                prefix += node.module + "."
            for name in node.names:
                yield prefix + name.name


def test_core_and_tracking_do_not_reference_the_plugin() -> None:
    for package in ("intent_aligner", "cli_tracking"):
        for path in (ROOT / package).rglob("*"):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            source = path.read_bytes()
            for reference in (b"plugins/", b"CLAUDE_PLUGIN", b"intent_aligner.hook"):
                assert reference not in source, path
            if path.suffix == ".py":
                for name in _imports(path):
                    assert "hook" not in name.split("."), (path, name)


def test_plugin_imports_only_the_standard_library() -> None:
    for path in (PLUGIN / "src").rglob("*.py"):
        for name in _imports(path):
            assert name.partition(".")[0] in sys.stdlib_module_names, (path, name)


def test_plugin_tests_do_not_import_from_the_repository() -> None:
    for path in (PLUGIN / "tests").rglob("*.py"):
        for name in _imports(path):
            module = name.lstrip(".").partition(".")[0]
            assert module not in {"intent_aligner", "cli_tracking", "tests"}, (path, name)


def test_marketplace_and_plugin_metadata_agree() -> None:
    marketplace = json.loads((ROOT / ".claude-plugin/marketplace.json").read_bytes())
    [entry] = marketplace["plugins"]
    assert entry["source"] == "./plugins/claude-code"
    manifest = json.loads((PLUGIN / ".claude-plugin/plugin.json").read_bytes())
    assert entry["name"] == manifest["name"]
    project = tomllib.loads((PLUGIN / "pyproject.toml").read_text(encoding="utf-8"))
    assert manifest["version"] == project["project"]["version"]
    rev = project["tool"]["uv"]["sources"]["intent-aligner"]["rev"]
    assert re.fullmatch(r"[0-9a-fA-F]{40}", rev)
    lock = tomllib.loads((PLUGIN / "uv.lock").read_text(encoding="utf-8"))
    [core] = [p for p in lock["package"] if p["name"] == "intent-aligner"]
    assert core["source"]["git"].endswith(f"#{rev}")
