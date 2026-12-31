"""Publication checks must inspect Git's index and history, including removed data."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
CHECKER = ROOT / "scripts" / "privacy_check.py"
IDENTITY = "tester@users.noreply.github.com"


def git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True)


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for key in (
        "GIT_AUTHOR_EMAIL",
        "GIT_COMMITTER_EMAIL",
        "GIT_INDEX_FILE",
        "GIT_DIR",
        "GIT_WORK_TREE",
    ):
        monkeypatch.delenv(key, raising=False)
    git(tmp_path, "init", "-q")
    git(tmp_path, "config", "user.name", "Test Contributor")
    git(tmp_path, "config", "user.email", IDENTITY)
    git(tmp_path, "config", "commit.gpgsign", "false")
    (tmp_path / "README.md").write_text("Synthetic project.\n")
    git(tmp_path, "add", "README.md")
    git(tmp_path, "commit", "-qm", "Initial public tree")
    return tmp_path


def scan(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(CHECKER), *args], cwd=repo, text=True, capture_output=True, check=False
    )


def test_clean_history_and_untracked_private_data(repo: Path) -> None:
    (repo / "sessions.yaml").write_text("private local input")
    result = scan(repo, "--all")
    assert result.returncode == 0, result.stderr


def test_plugin_files_and_their_old_paths_pass_the_history_scan(repo: Path) -> None:
    moved = (".claude-plugin/plugin.json", "hooks/hooks.json", "uv.lock")
    for path in moved:
        file = repo / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("Synthetic plugin file.")
    git(repo, "add", *moved)
    git(repo, "commit", "-qm", "Original plugin layout")

    plugin = repo / "plugins/claude-code"
    plugin.mkdir(parents=True)
    for path in moved:
        (plugin / path).parent.mkdir(parents=True, exist_ok=True)
        git(repo, "mv", path, f"plugins/claude-code/{path}")
    for path in (
        "LICENSE",
        "README.md",
        "README.zh.md",
        "pyproject.toml",
        "src/hook.py",
        "tests/test_hook.py",
    ):
        file = plugin / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("Synthetic plugin file.")
    git(repo, "add", "plugins")
    git(repo, "commit", "-qm", "Move the plugin")
    result = scan(repo, "--history", "HEAD")
    assert result.returncode == 0, result.stderr


def test_public_bot_attribution_is_preserved(repo: Path) -> None:
    git(
        repo,
        "commit",
        "--allow-empty",
        "-qm",
        "Attribution\n\nCo-authored-by: Claude <noreply@anthropic.com>",
    )
    assert scan(repo, "--history", "HEAD").returncode == 0


@pytest.mark.parametrize(
    "path",
    [
        "sessions.yaml",
        "corpus/results/README.md",
        "playground/topics.yaml",
        "docs/status.md",
        "plugins/claude-code/.venv/dependency.py",
        "plugins/claude-code/worker.log",
        "notes.txt",
    ],
)
def test_force_added_private_paths_are_rejected(repo: Path, path: str) -> None:
    file = repo / path
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text("Otherwise harmless content.")
    git(repo, "add", "-f", path)
    result = scan(repo, "--staged")
    assert result.returncode == 1 and "unapproved-path" in result.stderr
    assert path not in result.stderr


@pytest.mark.parametrize(
    ("payload", "rule"),
    [
        ("/" + "home/" + "private-user/project", "personal-path"),
        ("private-person" + "@" + "mail.invalid", "personal-email"),
        ("ghp_" + "A" * 36, "access-key"),
        ("claude-" + "123456ab", "session-reference"),
        ("100." + "80.70.60", "network-address"),
        ("-----BEGIN " + "OPENSSH PRIVATE KEY-----", "private-key"),
        ("https://" + "user:secret" + "@example.com", "credential-url"),
    ],
)
def test_staged_bytes_are_checked_without_printing_values(
    repo: Path, payload: str, rule: str
) -> None:
    (repo / "README.md").write_text(payload)
    git(repo, "add", "README.md")
    (repo / "README.md").write_text("Clean worktree must not hide a dirty index.")
    result = scan(repo, "--staged")
    assert result.returncode == 1 and rule in result.stderr
    assert payload not in result.stderr + result.stdout


def test_removed_private_file_is_still_rejected_in_history(repo: Path) -> None:
    (repo / "sessions.yaml").write_text("private")
    git(repo, "add", "sessions.yaml")
    git(repo, "commit", "-qm", "Add local input")
    git(repo, "rm", "-q", "sessions.yaml")
    git(repo, "commit", "-qm", "Remove local input")
    assert scan(repo, "--revision", "HEAD").returncode == 0
    assert scan(repo, "--history", "HEAD").returncode == 1


def test_symlink_cannot_publish_a_private_target(repo: Path) -> None:
    folder = repo / "tests"
    folder.mkdir()
    (folder / "private.py").symlink_to("../README.md")
    git(repo, "add", "tests/private.py")
    result = scan(repo, "--staged")
    assert result.returncode == 1 and "symlink-or-submodule" in result.stderr


def test_binary_disguised_as_source_is_rejected(repo: Path) -> None:
    (repo / "README.md").write_bytes(b"binary\0content")
    git(repo, "add", "README.md")
    assert "binary-content" in scan(repo, "--staged").stderr


def test_personal_commit_email_is_rejected(repo: Path) -> None:
    private_email = "private-person" + "@" + "mail.invalid"
    git(repo, "config", "user.email", private_email)
    git(repo, "commit", "--allow-empty", "-qm", "Private author")
    result = scan(repo, "--history", "HEAD")
    assert result.returncode == 1 and "non-noreply-identity" in result.stderr
    assert private_email not in result.stderr


def test_pre_push_blocks_history_before_it_reaches_the_remote(repo: Path, tmp_path: Path) -> None:
    remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "--bare", "-q", str(remote)], check=True)
    (repo / "scripts").mkdir()
    (repo / "scripts/privacy_check.py").write_bytes(CHECKER.read_bytes())
    hooks = repo / ".githooks"
    hooks.mkdir()
    hook = hooks / "pre-push"
    hook.write_bytes((ROOT / ".githooks/pre-push").read_bytes())
    hook.chmod(0o755)
    git(repo, "config", "core.hooksPath", ".githooks")
    git(repo, "add", "scripts", ".githooks")
    git(repo, "commit", "-qm", "Add publication gate")
    git(repo, "remote", "add", "test", str(remote))
    git(repo, "push", "-q", "test", "HEAD:refs/heads/main")
    before = git(repo, "ls-remote", "test", "refs/heads/main")
    (repo / "sessions.yaml").write_text("local")
    git(repo, "add", "sessions.yaml")
    git(repo, "commit", "-qm", "Accidental input")
    git(repo, "rm", "-q", "sessions.yaml")
    git(repo, "commit", "-qm", "Clean tip")
    result = subprocess.run(
        ["git", "push", "test", "HEAD:refs/heads/main"],
        cwd=repo,
        text=True,
        capture_output=True,
        check=False,
        env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
    )
    assert result.returncode != 0 and "unapproved-path" in result.stderr
    assert git(repo, "ls-remote", "test", "refs/heads/main") == before
