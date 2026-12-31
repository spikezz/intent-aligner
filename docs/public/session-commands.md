# Session commands

These three commands process one Claude Code session. They are the only interface between Intent Aligner and an integration such as the [Claude Code plugin](../../plugins/claude-code/README.md). An integration runs the commands and must not import modules from `intent_aligner` or read the state files directly. Intent Aligner does not know which integrations exist.

```bash
intent-aligner cut TRANSCRIPT --session ID --out DIR
intent-aligner build DIR --backend BACKEND [--model MODEL]
intent-aligner status DIR
```

`python -m intent_aligner` is equivalent to `intent-aligner`. Add Python's `-I` option when the working directory is not trusted.

`DIR` is the session directory. Each session needs its own directory, which `cut` creates if necessary. On POSIX, `cut` and `build` give new files mode `0600` and new directories mode `0700`.

## `cut`

`cut` merges the main transcript and cuts it into processing units. It works offline and calls no model. If the last line of the transcript is still being written, `cut` waits up to two seconds before it recovers the available records.

An unchanged transcript is not cut again. A cut is reused only if it succeeded and the transcript's size and modification time and the cutter digest all match and both output files still exist. The cutter digest covers the Python and YAML files of the installed `intent_aligner` package.

A failed cut leaves the files of the previous successful cut in place.

## `build`

`build` turns the latest cut into an intent graph. `BACKEND` is `hive`, `claude` or `codex`. All three send the session's contents to a model: `hive` to your gateway, `claude` and `codex` to their providers. `--model` is required for `claude` and `codex`. The default for `hive` is `deployment/local-model`.

`DIR` must exist, and its latest cut must have succeeded with the installed cutter. Otherwise `build` fails before it calls a model.

Each build has its own run directory, `runs/<backend>-<model>-<hash>-<cutter>/`. The hash covers the backend, the exact model name and the merged transcript, so a repeated build of the same input resumes the earlier one. `<cutter>` is the start of the cutter digest, so a build never resumes results from another cutter.

## `status`

`status` changes nothing and does not wait. It prints one JSON object:

```json
{
  "schema_version": 1,
  "cut": {"state": "finished", "error": null, "updated": "2026-01-01T00:00:00Z", "file": "/path/to/status.json", "cli_version": null, "units": {"user_message": 1, "ai_text": 1}, "damaged": 0, "salvaged": 0},
  "build": null
}
```

`cut` and `build` are `null` until the command has run in this directory. An integration must check `schema_version` and ignore fields that it does not know. The version increases when a field is removed or changes its meaning.

| `state` | Meaning |
|---|---|
| `running` | The command is running. The other fields except `file` are null. |
| `finished` | The latest run succeeded. |
| `failed` | The latest run failed. `error` gives the reason. |
| `interrupted` | The latest run ended without recording a result, for example because it was killed. `error` says so. |

`error` is null for `running` and `finished`. `updated` is also null if the state file cannot be read. Its text stays the same as long as the state file does not change. `cli_version` is the last Claude Code version named in a transcript that could not be cut. `units` counts the processing units by type, `damaged` the lines that could not be read in full, and `salvaged` the records recovered from them. These three are null for `build` and after a failure. An unreadable state file is reported as `failed`. The next run replaces it.

`cut` can also appear as `running` for a moment while `build` copies the transcript. A `build` that is killed while it waits for an earlier build leaves no record.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | Success. For `cut`, this includes a reused cut. For `status`, it means that the state could be read, even if a command failed. |
| 1 | The command failed. `cut` and `build` record the reason for `status` whenever the directory is writable, and also print it to standard error. |
| 2 | The arguments are invalid. Nothing was changed. |

## Files in the session directory

| File | Contents |
|---|---|
| `claude-<ID>.jsonl` | The merged transcript |
| `units.jsonl` | The processing units, one JSON object per line |
| `runs/<run>/` | One graph build: `run.sh`, the transcript snapshot, digests, segments, the graph in `extract/`, model call records in `llm-home/` and the output in `run.log` |

Other files, including the state files and locks, are internal. `cut` and `build` for one session take turns through these locks. A session can still be cut while its graph is being built.

To open a replay, run `python -m intent_aligner.replay DIR/runs/<run>`. To resume an interrupted build by hand, run `bash DIR/runs/<run>/run.sh`, but only if no build is running for this session. A manual run does not update the state.
