"""Configuration and storage shared by the scheduled run and installer."""

from __future__ import annotations

import os
import tempfile
import tomllib
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

type Version = Annotated[str, Field(pattern=r"^[0-9]+\.[0-9]+\.[0-9]+$")]
type RequiredText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class Step(BaseModel):
    """Literal terminal input followed by a pause and an optional completion check."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: RequiredText
    keys: str = Field(min_length=1)
    wait: Literal["turn", "none", "compact"] = "turn"
    expect: RequiredText | None = None
    pause: float = Field(default=1, ge=0, allow_inf_nan=False)


class Config(BaseModel):
    """All deployment-specific settings. Credentials stay in their own files."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    repo_url: RequiredText
    base_branch: RequiredText
    data_dir: Path
    work_dir: Path
    python: Path
    codex_home: Path
    codex_model: RequiredText
    codex_effort: RequiredText
    max_rounds: int = Field(strict=True, ge=1)
    git_name: RequiredText
    git_email: RequiredText = Field(
        pattern=r"^[a-zA-Z0-9][a-zA-Z0-9+._-]*@users\.noreply\.github\.com$"
    )
    telegram_token_file: Path
    telegram_chat_id_file: Path
    extra_steps: dict[Version, tuple[Step, ...]] = Field(default_factory=dict)

    @field_validator(
        "data_dir",
        "work_dir",
        "python",
        "codex_home",
        "telegram_token_file",
        "telegram_chat_id_file",
    )
    @classmethod
    def absolute_path(cls, path: Path) -> Path:
        """Expand home directories and keep the venv interpreter symlink intact."""
        path = path.expanduser()
        if not path.is_absolute():
            raise ValueError("use an absolute path or a path under ~")
        return path

    @field_validator("base_branch")
    @classmethod
    def base(cls, branch: str) -> str:
        """Keep the base out of the namespace reserved for checker branches."""
        if branch.startswith(("-", "cli-tracking/")) or branch == "cli-tracking":
            raise ValueError("invalid or reserved base branch")
        return branch

    @model_validator(mode="after")
    def separate_storage(self) -> Self:
        """Keep private results outside the disposable work directory."""
        data, work = self.data_dir.resolve(), self.work_dir.resolve()
        if data.is_relative_to(work) or work.is_relative_to(data):
            raise ValueError("data_dir and work_dir must be disjoint")
        return self

    @classmethod
    def load(cls, path: Path) -> Config:
        """Load the entire TOML before performing any scheduled work."""
        with path.expanduser().open("rb") as stream:
            return cls.model_validate(tomllib.load(stream))


def default_config() -> Path:
    """Return the default user configuration path."""
    return Path.home() / ".config/intent-aligner/cli-tracking.toml"


def claude_home() -> Path:
    """Use the same settings, login and project store as the interactive CLI."""
    return Path(os.environ.get("CLAUDE_CONFIG_DIR", Path.home() / ".claude")).expanduser().resolve()


def write_atomic(path: Path, text: str) -> None:
    """Replace a local snapshot only after its full contents are on disk."""
    with tempfile.NamedTemporaryFile(
        dir=path.parent, mode="w", encoding="utf-8", delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    directory = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
