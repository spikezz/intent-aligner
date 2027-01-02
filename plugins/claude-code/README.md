# Intent Aligner for Claude Code

[English](README.md) · [中文](README.zh.md)

The plugin is experimental. Capture has been tested in Claude Code 2.1.358. Graph builds have not yet been tested in a real session.

At the end of each turn (`Stop`) and again when the session ends (`SessionEnd`), the plugin starts a background worker. It merges the main transcript and cuts it into processing units such as messages, tool calls and results. Neither event waits for processing to finish. By default, capture runs locally without calling a model.

If you choose a backend, the worker also builds an intent graph after a successful cut at `SessionEnd`. **This sends session contents to the selected model** and may incur charges.

## What stays on disk

Each session has its own directory under `~/.claude/state/intent-aligner/<session-id>/`. Treat these files as private. They can contain source code, commands and tool output.

| File or directory | Contents |
|---|---|
| `cuts/<name>/` | Merged transcript and processing units from the last successful cut |
| `runs/` | Optional graph builds, including transcript snapshots, model requests and replies, and logs |
| `worker.log` | Output from the background worker |
| `notices.json` | Errors already shown in Claude Code |

The [session commands](https://github.com/spikezz/intent-aligner/blob/main/docs/public/session-commands.md) explain how to check progress, open a replay or resume a graph build. Run them with `.venv/bin/python` in the plugin's `installPath`, which `claude plugin list --json` shows.

## Requirements and installation

Use Claude Code with plugin support, a POSIX shell, Git, [uv](https://docs.astral.sh/uv/) on `PATH`, and Python 3.13 or later available to uv. The shell needs `env`, `cat` and either `setsid` or `nohup`.

```bash
claude plugin marketplace add spikezz/intent-aligner
claude plugin install intent-aligner@intent-aligner
```

Claude Code installs only the plugin directory. On first use, uv prepares a private Python environment from `uv.lock`, including the pinned revision of Intent Aligner. Allow network access for the initial downloads. The first `Stop` waits for them for up to 60 seconds. If they take longer, that turn is processed at the next `Stop`. To try the plugin from a checkout, run `claude --plugin-dir ./plugins/claude-code` from the repository root.

## Configuration

Run `/plugin configure intent-aligner@intent-aligner` in Claude Code. Each nonempty option takes precedence over the environment variable of the same name. To keep capture offline, leave the backend empty in both places.

| Option | How to set it |
|---|---|
| `INTENT_ALIGNER_BACKEND` | Leave empty for capture only. Choose `hive` to send requests to your Hive Frame gateway, or `claude` or `codex` to use the corresponding CLI and provider. |
| `INTENT_ALIGNER_MODEL` | Required for `claude` and `codex`. Use a model name accepted by that CLI. For `hive`, the default is `deployment/local-model`. |
| `INTENT_ALIGNER_STATE` | Choose the parent directory for all session results. The default is `~/.claude/state/intent-aligner`. Use an absolute path to keep one location across projects. |

## Updates and removal

Refresh the marketplace and install the new version.

```bash
claude plugin marketplace update intent-aligner
claude plugin update intent-aligner@intent-aligner
```

An update that changes the cutter can cause the next graph build to repeat model calls.

Older versions wrote `claude-<session-id>.jsonl` and `units.jsonl` directly into the session directory. **After the update these two files stay there but are no longer updated.** Scripts must read the directory given by `cut.output` in the output of the `status` command. It is available after the first successful cut with the new version. See the [session commands](https://github.com/spikezz/intent-aligner/blob/main/docs/public/session-commands.md#cut).

To uninstall the plugin, run the following command.

```bash
claude plugin uninstall intent-aligner@intent-aligner
```

To remove the marketplace entry as well, run `claude plugin marketplace remove intent-aligner`.

**Results stay on disk until you delete them.** If you changed the results directory, check both the old and new locations.

## Failure notices and troubleshooting

At `Stop`, Claude Code reports a new failure or interruption from the same session once. The notice includes the reason, the relevant file and the Claude Code version when known. A running command defers its notice. A changed error appears again, and success clears the previous notice. If the status check fails, the plugin warns you and still starts the worker.

- **The hook could not start.** Check that Claude Code can find uv. Find the plugin's `installPath` with `claude plugin list --json`, then run `uv sync --frozen --no-dev --reinstall` there to repair the environment or see the installation error. An installation that was interrupted can also cause `No module named …` errors, and the same command repairs it. The hook clears `PYTHONPATH`, `UV_PROJECT_ENVIRONMENT` and `UV_LOCKED` and runs Python in isolated mode so the open project cannot supply Python modules.
- **Results are missing.** Check free space and write access to the results directory. The plugin tests whether it can create a file before launching the worker. Check `worker.log` for cut errors. A failed cut preserves the previous successful output.
- **The last cut is missing.** At `SessionEnd` the shell detaches with `setsid` when available. With the `nohup` fallback, stopping the hook's process group can terminate uv before the worker detaches.
- **No graph appeared.** Check the backend, model and access to the gateway or provider. Look in `worker.log` and the build's `runs/<run>/run.log`.

## For maintainers

Run the following checks from the repository root with the core's development dependencies installed. The hook tests use synthetic transcripts, a stand-in for uv and the core commands from the same checkout.

```bash
mypy --config-file pyproject.toml plugins/claude-code/src plugins/claude-code/tests
pytest plugins/claude-code/tests
pytest tests/test_plugin_boundary.py
```

The installed-copy tests skip until you set `INTENT_ALIGNER_PLUGIN_DIR` to the `installPath` from `claude plugin list --json`. Run `pytest plugins/claude-code/tests/test_package.py` with that variable exported. These tests use real uv, temporary session data and no model backend. The `plugin-package` CI job also validates, installs and uninstalls the plugin in a temporary home directory.

### Release a version

1. In `plugins/claude-code/pyproject.toml`, set the core dependency's `rev` to the full 40-character hash of a commit that is already on `main`. Users cannot install the plugin if GitHub no longer has that commit.
2. Raise `version` in both that file and `plugins/claude-code/.claude-plugin/plugin.json`. Claude Code only installs an update when the version changes.
3. Run `uv lock` in `plugins/claude-code/`. Include the updated `uv.lock` with both version changes.
4. Run the checks above and verify the installed copy from the updated marketplace.

## License

[GNU Affero General Public License, version 3 only](LICENSE).
