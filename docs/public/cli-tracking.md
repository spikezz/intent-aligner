# Claude Code release tracking

`python -m cli_tracking.nightly` checks the latest stable npm release and local Claude Code sessions. It can publish a draft PR, repair it and mark it ready for the owner's review. The checker only sends Telegram messages. It cannot read replies or merge changes.

A file lock serializes runs. The first run scans the entire local history. Later runs revisit paths whose size or inode change time differs from the last completed check. The scan, host cut and sandbox recheck use the byte count recorded at discovery. The checker copies that prefix for files that grew or were modified within an hour of the run's start. The checker inventories and cuts every changed transcript under `projects/`, including subagents. Past synthetic projects are excluded. Up to eight processes cut independent files. New values can trigger a review even when the version and field names stay the same. A file removed during the scan is skipped.

## Setup

Use a **dedicated Git clone** on the base branch. The installed service attempts `git pull --ff-only` before each run to pick up merged classifications. If the pull fails, the service continues with the installed checkout. Keep personal edits and unrelated branches in a different checkout.

Use a Linux account with a systemd user manager, working unprivileged Bubblewrap (`bwrap`), Git, GitHub CLI, npm, Codex CLI and ShellCheck on PATH. Prefer Git with `merge-tree --write-tree` for conflict detection. Use Python 3.13 or newer with the project and its development dependencies installed. Local CI runs with the configured interpreter and its adjacent tools. GitHub Actions installs its own dependencies.

Sign in to Claude Code normally. Authenticate the standalone Codex CLI in a dedicated `CODEX_HOME`. Configure Git and `gh` for unattended pushes, PR management and Actions log access. Populate the local Hugging Face cache for the project's Qwen tokenizer before scheduling offline checks. Use a repository URL without credentials and a GitHub commit address ending in `@users.noreply.github.com`. The data and work directories must be disjoint, including after resolving symlinks.

Create `~/.config/intent-aligner/cli-tracking.toml`. Replace the example paths and identities. Use separate directories outside the repository for data, work and Codex. Keep both credential files outside those directories and the repository. Each credential file contains its value alone. Restrict its permissions to the service account.

```toml
repo_url = "https://github.com/OWNER/intent-aligner.git"
base_branch = "main"
data_dir = "~/.local/share/intent-aligner/cli-tracking"
work_dir = "~/.cache/intent-aligner/cli-tracking-work"
python = "~/.venvs/intent-aligner/bin/python"
codex_home = "~/.config/intent-aligner/codex"
codex_model = "gpt-6.1-sol"
codex_effort = "high"
max_rounds = 3
git_name = "CLI Tracker"
git_email = "tracker@users.noreply.github.com"
telegram_token_file = "~/.config/intent-aligner/telegram-token"
telegram_chat_id_file = "~/.config/intent-aligner/telegram-chat"
```

All keys above are required. Optional version-specific steps run before the final `/compact` and `/exit`. Use synthetic text only. Keys are literal terminal input. A trailing `\r` submits a prompt. The pause is in seconds. Use `turn` for a turn-duration record, `compact` for a compaction boundary or `none` to skip the turn check. Optional `expect` requires a text fragment in transcript rows written since that step began. The checker waits up to 20 seconds for it.

```toml
[[extra_steps."2.1.357"]]
name = "extra-read"
keys = "Read notes.txt and repeat the second line.\r"
wait = "turn"
pause = 1.0
expect = "probe line two"
```

Render the units with the intended PATH. Both Python commands accept `--config PATH`. Installation writes the timer and two services under `~/.config/systemd/user/` and leaves activation to the owner.

```sh
python -m cli_tracking.install
systemctl --user daemon-reload
systemctl --user start cli-tracking.service
journalctl --user -u cli-tracking.service
systemctl --user enable --now cli-tracking.timer
```

The first run can create a public PR. The timer runs at 03:15 local time and catches up missed runs when the user manager starts. The service requests network availability and has an eight-hour timeout. Reinstall and reload the units after changing the checkout, config location, interpreter, tool search path, data directory or credential paths.

## Probing a release

The npm version lookup and changelog download each retry transient failures for up to 30 minutes. Each new release gets its own npm prefix under `~/.cache/cc-probe/<version>`. The cache keeps the three numerically newest releases. The daily installation stays untouched.

The probe uses the normal login and consumes model quota. Both the interactive terminal and print requests use `--setting-sources project,local --permission-mode manual --strict-mcp-config`. This keeps user hooks, plugins and automatic permissions out. The synthetic project supplies a single rule in `CLAUDE.md` and a `UserPromptSubmit` hook with fixed output. Its files and terminal logs remain under `work_dir/probes/`. Claude stores the transcripts in the normal project store.

Both entry points must complete a turn. A failed entry point leaves the release unprocessed. The checker still reviews local findings and records completed files. The failure notice includes the PR link when available. The interactive checks look for the hook output, queued prompt, interrupt, rejection and goal records. Incomplete steps appear in the report. The checker still handles changes it found and retries the release on the next run. The checker saves the attempt count before review. On the third incomplete attempt it retires the release after a successful review and names the remaining steps in the notice. Each run considers only the latest release.

## Reports and privacy

- `data_dir/session-schema.json` stores an additive per-version inventory and scan counts. `session-schema.md` lists first observations and absences. A missing shape can simply mean the probe missed a feature.
- `state.json` records processed releases, incomplete attempts by release and each completed local path relative to `projects/` with its size and `ctime_ns`. Files with withheld records or unfinished work remain due. Removed files drop out of the inventory.
- `reports/` contains dated Markdown reports with the changelog, samples, absences, cutter diagnostics, unreadable line counts and incomplete steps. The first report covers the current release. Subsequent reports include intervening releases since the previous success.
- A mode-0600 `.local.log` beside the report holds full local cut errors and non-public names. Affected rows are withheld and the rest of the run continues. The notice gives the count and log name. Structural problems that require a parser change appear by public name and reason under **需要人工处理** in the report and notice. Those records are also withheld.

The **Unclassified shapes and fields** section gives one sample per name and reason. A new shape gets an entry for the shape and one for each field. A value violation shows a description of the offending value, even if the same field passed earlier in the file. Local samples give types and lengths. Only `type`, `subtype` and enumerated fields can show a string. It must match `[a-z][a-z0-9_-]{0,39}` in full and the field must pass the identifier filter. Probe samples replace home paths, login and host names, email addresses and UUIDs with placeholders.

Public cut diagnostics show `ExceptionType in module:line` at the deepest `intent_aligner` frame. Custom exception classes appear as `Error`. For repair feedback the host verifies the candidate file and line and derives the enclosing function from the source. Invalid locations produce `cut failed at an unknown location`. Full local exception messages stay in the private log.

Bubblewrap provides a private `/tmp` for each sandbox. Codex and local CI see system tools, the configured Python environment, the read-only tokenizer cache, the candidate worktree with read-only Git metadata and a scratch directory. Codex also sees its installation and dedicated home. The outer Codex sandbox shares the host network for the provider connection. The inner Codex sandbox blocks other sockets. Local CI runs offline.

Only the offline transcript recheck receives the entire read-only Claude `projects` directory at `/sessions`. It receives relative file names over standard input and runs the installed verification code against the read-only candidate. The judge runs candidate cuts in separate worker processes and compares item digests and text. Candidate prints and standard error are discarded. Temporary copies stay in memory. The recheck can take up to two hours. Other local verification commands have a 15-minute timeout. Only exception locations, names and outcomes return to the checker.

## Checking classifications

The tracker and cutter share `intent_aligner/claude_schema.yaml`. The tracker calls the cutter's `unclassified(record)` on every record. It reports unknown names, values outside an enumeration, wrong types, unexpected whitespace in bookkeeping and inconsistent structures.

The first dot separates a shape from its field path. For example, `record:user.origin.kind` selects `kind` inside the user record's `origin` object. Closed objects reject unknown keys. Each tool can supply its own fields in `toolUseResult`. Its `bashEditDiff` object, file entries and hunks are closed. In `artifacts.*.threads`, the wildcard selects every child of the `artifacts` mapping. A new key inside an entry is reported with the wildcard in place of its private identifier. The checker uses the concrete keys to change a value and treats those keys as interchangeable for proof.

Each new entry's numeric `since` must match the earliest observation in the scan or ledger. An unversioned record inherits the preceding version in its file or the first later one. For a file without a version, the report labels its value types `unknown` and uses the release under test when no version is known.

The checker verifies that the candidate schema declares the reported names. It then cuts the original sessions with the candidate code to verify the values. The checker injects an unknown field for every observed shape, an unknown key inside each described closed object and an invalid value for each observed enumeration. It also checks one unknown record type, attachment type, system subtype and block type where available. Each trial starts with a single real record. An unrelated error triggers a retry with the full transcript. The rejection must identify the injected name or the field outside its enumeration.

- For `captured`, the checker groups nested leaves by path, treating different list indices as the same position. Free text contains whitespace or a non-ASCII letter. Every distinct free-text path must preserve the marker in item text. It tries up to four occurrences per path from the probe, then up to four locally, favoring first occurrences in different sessions and smaller local files. When a rendering masks raw content, it retries both cuts without `rendered`.
- For a captured field without free text, the checker changes a string, increments a number or flips a boolean. Enumerated fields use a different allowed value. Both cuts must succeed and the items must differ. A single allowed value leaves no substitute.
- For `repeats`, each free-text leaf must occur in the same session's item text after whitespace normalization. Missing text requires capture. A repeated field without free text goes on the PR's **Not provable, please check** list, along with names lacking a usable occurrence and untestable mutations.
- For `bookkeeping`, the PR highlights fields holding free text for early inspection. This flag is informational.

Run the capture comparison across the installed schema with one or more transcript files.

```sh
python -m cli_tracking.captured PATH...
```

Each line gives a field name and an outcome. `proven` means the required comparisons passed. `not proven` means a comparison succeeded without the required effect. `not testable` means all attempts failed to cut or lacked a substitute. `no occurrence` means the field was absent. Review the tests for content and attribution even when a field passes.

## Review and approval

The checker reserves `cli-tracking/` for its branches. When names or cut errors need review, it checks the newest open same-repository checker PR against the report. If the PR covers it, the checker waits for CI on that head, marks a green draft ready or passes the failing log to the first coding round. If the branch conflicts with the base, the checker checks coverage on the base first. If covered, the notice links to the old PR. Otherwise it starts on a fresh branch and closes the old PR with a link after creating its replacement. With no open PR, a base that already covers the report triggers a notice that the installed checkout is behind. A quiet release leaves open PRs alone.

The agent may change `intent_aligner/units.py`, direct `intent_aligner/claude*.py` modules except `claude_schema.py`, the shared YAML, tests and public documentation. Checker tests named `test_cli_*.py` and all `conftest.py` files are protected. The cutter turns records into items in `claude_cut.py`. The modules `claude_speech.py`, `claude_relay.py` and `claude_queue.py` handle authorship, relays and queued messages. The module `claude_timeline.py` determines order and repeats. Each change requires synthetic regressions in `tests/test_claude_capture.py`. Existing test functions must remain. The PR lists changed tests and module-level changes under **Changed existing tests**. Added imports and new definitions are allowed. The checker rejects increases in `skip`, `skipif`, `xfail`, `importorskip`, `pytestmark` and `__test__` identifiers per file, including new files. Existing classifications retain their names, owners and versions. Handling can only change to `captured`.

Bookkeeping with `values: text` can move to `captured` and drop the rule. Other changes to an existing `values` rule require a reported violation. Enumerations can only gain entries. A `boolean`, `integer` or `empty` check can become an enumeration or be removed only with `captured` handling. Bookkeeping without a rule can declare `values: text` for free text the model never sees, or move to `captured`. The PR lists changed rules under **Loosened checks, please verify** with the field name, previous rule, new rule and the coding session's reason.

Before publishing, the checker checks paths, classifications, transcript evidence, privacy, Ruff, ShellCheck, mypy and pytest. Nested Git metadata is rejected. The checker cleans untracked and ignored files in the disposable worktree before checking coverage and after each staging check, including cached bytecode. Classifications become protected for later rounds after transcript verification passes. If local verification never passes, a local `.patch` beside the report preserves rejected edits, with nested Git metadata renamed to `git-rejected`. Inspect the patch locally before using it.

The English PR description flags uncertain classifications first in its table. The checker replaces each changelog line flagged by the privacy check with `[line omitted by the privacy check]`. It scans the title and body for privacy findings and neutralizes mentions and issue references in generated prose. To stay below 60,000 characters, it links to the changelog first, then omits older sections with a note. An oversized current table blocks the push.

The initial attempt counts toward `max_rounds`. Local verification failures and completed failing CI checks go back to the same Codex thread. Transient Git and GitHub requests retry after 10, 30, 60, 120 and 300 seconds. A draft becomes ready after CI passes on the pushed commit. Skipped and neutral checks are accepted. Missing checks after three minutes and unfinished checks after thirty minutes end the night as failures. The PR stays in draft and the next check of the same findings waits again on that head.

Relays never change authorship. Check that the cutter preserves the first appearance of model-visible content, including user words relayed through goals, queues or Telegram. Each repeated field must name the original capture. Bookkeeping needs evidence. Examine the synthetic regressions and diff before deciding whether to approve and merge.

## Notices and recovery

Each run sends a Chinese Telegram notice through `sendMessage`. An idle run sends one line. Failure notices identify the step and the private `failure-*.log` in `data_dir`. These mode-0600 logs hold tracebacks and failed command output tails. Undelivered notices are saved as mode-0600 `pending-*.txt` files and retried individually before the next check. A failed retry leaves the file in place, logs the failure and allows the check to proceed. A leftover `running` marker signals an interrupted run. Under the lock, the checker removes abandoned `cli-review-*` directories directly under `work_dir` and leaves symlinks alone.

Exit status 0 means success. Status 3 means the check failed and its notice was delivered. Systemd accepts both. Status 1 and service failures trigger `cli-tracking-failure.service`. This service runs a copy of `failure_notice.py` from `data_dir` with `/usr/bin/python3` and the two credential paths stored in the unit. It sends a fixed alert even when the configuration, virtual environment or checkout cannot be loaded.
