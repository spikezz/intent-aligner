"""Run isolated Python subprocesses against the checkout without installing the project."""

from __future__ import annotations

import subprocess
import sys
import sysconfig
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def session_python(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Make the checkout and existing dependencies importable even in isolated mode."""
    root = tmp_path_factory.mktemp("session-venv")
    subprocess.run(
        [sys.executable, "-m", "venv", "--without-pip", str(root)],
        cwd=root,
        check=True,
        timeout=30,
    )
    site = Path(sysconfig.get_path("purelib", scheme="venv", vars={"base": str(root)}))
    # -I also ignores PYTHONDONTWRITEBYTECODE. Keep generated files out of the checkout.
    (site / "session.pth").write_text(
        f"import sys; sys.dont_write_bytecode = True\n{ROOT}\n{sysconfig.get_path('purelib')}\n",
        encoding="utf-8",
    )
    return root / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
