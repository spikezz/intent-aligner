# Session commands

These three commands process one Claude Code session. They are the only interface between Intent Aligner and an integration such as the [Claude Code plugin](../../plugins/claude-code/README.md). An integration runs the commands and must not import modules from `intent_aligner` or read the state files directly. Intent Aligner does not know which integrations exist.

```bash
intent-aligner cut TRANSCRIPT --session ID --out DIR
intent-aligner build DIR --backend BACKEND [--model MODEL]
intent-aligner status DIR
```

`python -m intent_aligner` is equivalent to `intent-aligner`. Add Python's `-I` option when the working directory is not trusted.

`DIR` is the session directory. Each session needs its own directory, which `cut` creates if necessary. Use it only for these commands, because they replace files that have the names of their own files. On POSIX, `cut` and `build` give new files mode `0600` and new directories mode `0700`.

## `cut`

`cut` merges the main transcript and cuts it into processing units. It works offline and calls no model. If the last line of the transcript is still being written, `cut` waits up to two seconds before it recovers the available records.

`TRANSCRIPT` must be outside `DIR`. This applies both to the path you give and to the file it points to, even if `DIR` is a symbolic link. Otherwise `cut` prints an error and exits with code 1 without creating or changing `DIR`. It records nothing.

`cut` can reuse the last cut if it succeeded for the same session ID and both output files still exist. The transcript's size, modification time, change time and inode must all match, as must the cutter digest. The digest covers the Python and YAML files of the installed `intent_aligner` package.

Run `intent-aligner status DIR` and look in `cut.output` for the directory containing `claude-<ID>.jsonl` and `units.jsonl`. Each new cut writes both files in a fresh directory under `DIR/cuts/`. It publishes the pair by atomically replacing `status.json`. A failed or interrupted cut leaves the last successful pair unchanged. `<ID>` is then the session ID of that successful cut.

The directory stays the same on a cache hit and changes with each new successful cut. After publishing the new pair, `cut` deletes the old directory. Copy both files if you need to keep them longer. If cleanup fails, the next run retries it.

## `build`

`build` turns the latest cut into an intent graph. `BACKEND` is `hive`, `claude` or `codex`. All three send the session's contents to a model: `hive` to your gateway, `claude` and `codex` to their providers. `--model` is required for `claude` and `codex`. The default for `hive` is `deployment/local-model`.

`DIR` must exist, and its latest cut must have succeeded with the installed cutter. Otherwise `build` fails before it calls a model.

Each build has its own run directory, `runs/<backend>-<model>-<hash>-<cutter>/`. The hash covers the backend, the exact model name and the merged transcript, so a repeated build of the same input resumes the earlier one. `<cutter>` is the start of the cutter digest, so a build never resumes results from another cutter.

## `status`

`status` changes nothing and does not wait. It prints one JSON object:

```json
{
  "schema_version": 1,
  "cut": {
    "state": "finished",
    "error": null,
    "updated": "2026-01-01T00:00:00Z",
    "file": "/path/to/status.json",
    "output": "/path/to/cuts/tmp7b_3cd9a",
    "cli_version": null,
    "units": {"user_message": 1, "ai_text": 1},
    "damaged": 0,
    "salvaged": 0
  },
  "build": null
}
```

`cut` or `build` is `null` if the command has never run in this directory or if its record has the format of another version. An integration must check `schema_version` and ignore fields that it does not know. The version increases when a field is removed or changes its meaning.

| `state` | Meaning |
|---|---|
| `running` | The command is running. The other fields except `file` are null. |
| `finished` | The latest run succeeded. |
| `failed` | The latest run failed. `error` gives the reason. |
| `interrupted` | The latest run ended without recording a result, for example because it was killed. `error` says so. |

- `file` is the path to the command's state file. A state file that is damaged or cannot be read is reported as `failed`. The next run replaces a damaged file. If `cut` cannot read its state file, it fails and changes nothing.
- `output` is the full path to the last successful cut's directory. It stays available after a failure or interruption when the previous record was readable. It is null for `build`, while `cut` is running and when no successful cut is known.
- `error` is null for `running` and `finished`. Its text stays the same as long as the state file does not change.
- `updated` is the time recorded by the command. It is null if the state file cannot be read.
- `cli_version` is the last Claude Code version named in a transcript that could not be cut.
- `units` counts the processing units by type, `damaged` the lines that could not be read in full, and `salvaged` the records recovered from them. These three are null for `build` and after a failure.

`cut` can also appear as `running` for a moment while `build` copies the transcript. A `build` that is killed while it waits for an earlier build leaves no record.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | Success. For `cut`, this includes a reused cut. For `status`, it means that the state could be read, even if a command failed. |
| 1 | The command failed. `cut` and `build` print the reason to standard error and record it for `status` when possible. Two failures of `cut` leave no record: a refusal because the transcript is inside `DIR`, and a state file that cannot be read. |
| 2 | The arguments are invalid. Nothing was changed. |

## Files in the session directory

| File | Contents |
|---|---|
| `cuts/<name>/claude-<ID>.jsonl` | The merged transcript |
| `cuts/<name>/units.jsonl` | The processing units, one JSON object per line |
| `runs/<run>/` | One graph build: `run.sh`, the transcript snapshot, digests, segments, the graph in `extract/`, model call records in `llm-home/` and the output in `run.log` |

Other files, including the state files and locks, are internal. `cut` and `build` for one session take turns through these locks. A session can still be cut while its graph is being built.

To open a replay, run `python -m intent_aligner.replay DIR/runs/<run>`. To resume an interrupted build by hand, run `bash DIR/runs/<run>/run.sh`, but only if no build is running for this session. A manual run does not update the state.
