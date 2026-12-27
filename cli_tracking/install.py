"""Install isolated CLI releases and render the per-user systemd units."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from pathlib import Path

from cli_tracking.config import Config, default_config, write_atomic
from cli_tracking.ledger import version_key
from cli_tracking.network import release_request

PACKAGE = "@anthropic-ai/claude-code"


def latest_version() -> str:
    """Ask the npm registry for the current stable release."""
    version = release_request(
        lambda remaining: subprocess.run(
            ["npm", "view", PACKAGE, "version"],
            capture_output=True,
            text=True,
            timeout=min(90, remaining),
            check=True,
        ).stdout.strip()
    )
    version_key(version)
    return version


def prune(root: Path) -> None:
    """Keep the three numerically newest direct, real release directories."""
    if root.is_symlink():
        raise ValueError("the CLI cache must be a real directory")
    releases: list[Path] = []
    for path in root.iterdir():
        if path.is_symlink() or not path.is_dir() or path.is_mount():
            continue
        try:
            version_key(path.name)
        except ValueError:
            continue
        releases.append(path)
    for path in sorted(releases, key=lambda p: version_key(p.name), reverse=True)[3:]:
        shutil.rmtree(path)


def install_cli(version: str) -> Path:
    """Install exactly one release under its own npm prefix."""
    version_key(version)
    root = Path.home() / ".cache/cc-probe"
    prefix = root / version
    if root.is_symlink() or prefix.is_symlink():
        raise ValueError("refusing a symlinked CLI cache")
    subprocess.run(
        ["npm", "install", "--prefix", str(prefix), f"{PACKAGE}@{version}"],
        check=True,
        capture_output=True,
        timeout=600,
    )
    binary = prefix / "node_modules/.bin/claude"
    if not os.access(binary, os.X_OK):
        raise FileNotFoundError("missing probe binary")
    return binary


def _quote(value: str) -> str:
    if any(c in value for c in "\r\n"):
        raise ValueError("invalid systemd path")
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"').replace("%", "%%") + '"'


def install_units(config_path: Path) -> None:
    """Write the timer and service without changing the user manager's state."""
    config_path = config_path.expanduser().resolve()
    config = Config.load(config_path)
    root = Path(__file__).resolve().parents[1]
    units = Path.home() / ".config/systemd/user"
    units.mkdir(parents=True, exist_ok=True)
    service = Path(__file__).with_name("systemd")
    template = (service / "cli-tracking.service").read_text()
    command = " ".join(
        _quote(arg).replace("$", "$$")
        for arg in (str(config.python), "-m", "cli_tracking.nightly", "--config", str(config_path))
    )
    config.data_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    alert = config.data_dir / "failure_notice.py"
    write_atomic(alert, Path(__file__).with_name(alert.name).read_text())
    args = " ".join(
        _quote(str(path)).replace("$", "$$")
        for path in (alert, config.telegram_token_file, config.telegram_chat_id_file)
    )
    failure = (
        "[Unit]\nDescription=Report a failed Claude Code check\nAfter=network-online.target\n"
        "[Service]\nType=oneshot\nUMask=0077\n"
        f"ExecStart=/usr/bin/python3 -I {args}\n"
    )
    write_atomic(units / "cli-tracking-failure.service", failure)
    update = ""
    if (root / ".git").exists():
        checkout = _quote(str(root)).replace("$", "$$")
        update = f"ExecStartPre=-git -C {checkout} pull --ff-only\n"
    rendered = template.format(
        update=update,
        command=command,
        path=_quote(f"PATH={config.python.parent}:{os.environ['PATH']}"),
        module=_quote(f"PYTHONPATH={root}"),
    )
    (units / "cli-tracking.service").write_text(rendered)
    shutil.copyfile(service / "cli-tracking.timer", units / "cli-tracking.timer")


def main() -> None:
    """Render the user units for an explicit or default TOML file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=default_config())
    install_units(parser.parse_args().config)


if __name__ == "__main__":
    main()
