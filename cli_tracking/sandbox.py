"""Filesystem allow-list for the coding client and local candidate checks."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from cli_tracking.config import Config, claude_home
from intent_aligner.llm import TOKENIZER

_SYSTEM = (
    "/usr",
    "/bin",
    "/sbin",
    "/lib",
    "/lib64",
    "/opt/google/chrome",
    "/etc/alternatives",
    "/etc/ssl/certs",
    "/etc/resolv.conf",
    "/etc/hosts",
    "/etc/nsswitch.conf",
    "/etc/ld.so.cache",
    "/etc/passwd",
    "/etc/group",
    "/etc/localtime",
    "/etc/fonts",
)


def _tokenizer() -> Path:
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    home = Path(os.environ.get("HF_HOME", cache / "huggingface"))
    hub = Path(
        os.environ.get("HF_HUB_CACHE", os.environ.get("HUGGINGFACE_HUB_CACHE", home / "hub"))
    )
    return hub.expanduser() / ("models--" + TOKENIZER.replace("/", "--"))


def _python_paths(python: Path) -> list[Path]:
    # The venv's interpreter symlink and its base installation are both needed.
    environment = python.parent.parent
    base = python.resolve().parent.parent
    paths = [environment if (environment / "pyvenv.cfg").exists() else python.parent]
    # Linuxbrew's loader and shared libraries live in other formula directories.
    for parent in base.parents:
        if parent.name == "Cellar":
            paths.extend(parent.parent / name for name in ("lib", "opt", "Cellar"))
            return paths
    if base != environment and not base.is_relative_to("/usr"):
        paths.append(base)
    return paths


def sandbox(
    config: Config,
    tree: Path,
    scratch: Path,
    *,
    agent: bool,
    recheck: bool = False,
) -> tuple[list[str], dict[str, str]]:
    """Build a private root, exposing only dependencies and this run's checkout."""
    args = [
        "bwrap",
        "--die-with-parent",
        "--unshare-pid",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",
    ]
    # Reject overlapping mounts even when a configured path is a symlink.
    home = Path.home().resolve()
    private = {
        config.data_dir.resolve(),
        config.telegram_token_file.resolve(),
        config.telegram_chat_id_file.resolve(),
        claude_home(),
        *(
            (home / name).resolve()
            for name in (
                ".ssh",
                ".config/gh",
                ".gnupg",
                ".netrc",
                ".git-credentials",
                ".npmrc",
                ".aws",
                ".claude",
            )
        ),
    }

    def mount(path: Path, *, writable: bool = False, target: Path | None = None) -> None:
        source = path.resolve(strict=True)
        if home.is_relative_to(source) or any(
            secret.is_relative_to(source) or source.is_relative_to(secret) for secret in private
        ):
            raise ValueError("sandbox mount would expose private files")
        args.extend(["--bind" if writable else "--ro-bind", str(source), str(target or path)])

    for directory in _SYSTEM:
        path = Path(directory)
        if path.exists():
            mount(path)
    for path in _python_paths(config.python):
        if not path.is_relative_to("/usr"):
            mount(path)
    if not agent:
        args.append("--unshare-net")
    if not recheck:
        mount(tree, writable=True)
        mount(tree / ".git")
        # A linked worktree's .git file points to the disposable clone's metadata.
        mount(tree.parent / "repository/.git")
        mount(scratch, writable=True)
        cache = _tokenizer()
        if cache.exists():
            mount(cache, target=Path("/tokenizers") / cache.name)
    else:
        if agent:
            raise ValueError("the agent cannot receive transcripts")
        # No persistent writable mount can carry session data into a later coding round.
        mount(tree)
        mount(Path(__file__).parent, target=Path("/checker/cli_tracking"))
        scratch = Path("/tmp")
        projects = claude_home() / "projects"
        if projects.is_symlink() or not projects.is_dir():
            raise ValueError("expected a real Claude projects directory")
        args.extend(["--ro-bind", str(projects), "/sessions"])
    search = [str(config.python.parent), "/usr/local/bin", "/usr/bin", "/bin"]
    env = {
        "HOME": str(scratch),
        "TMPDIR": "/tmp",
        "PYTHONPATH": str(tree) if not recheck else f"/checker:{tree}",
        "PYTHONDONTWRITEBYTECODE": "1",
        "HF_HUB_CACHE": "/tokenizers",
        "HF_HUB_OFFLINE": "1",
        "LANG": "C.UTF-8",
    }
    if agent:
        executable = shutil.which("codex")
        if not executable:
            raise FileNotFoundError("missing codex")
        binary = Path(executable).resolve(strict=True)
        release = binary.parent.parent
        if not binary.is_relative_to("/usr"):
            mount(release if (release / "codex-package.json").exists() else binary)
        search.insert(0, str(binary.parent))
        mount(config.codex_home, writable=True)
        env["CODEX_HOME"] = str(config.codex_home)
    env["PATH"] = os.pathsep.join(search)
    for role in ("AUTHOR", "COMMITTER"):
        env[f"GIT_{role}_NAME"] = config.git_name
        env[f"GIT_{role}_EMAIL"] = config.git_email
    return args, env
