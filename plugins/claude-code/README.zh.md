# Claude Code 的 Intent Aligner 插件

[English](README.md) · [中文](README.zh.md)

这个插件仍处于实验阶段。记录和切分功能已在 Claude Code 2.1.358 中测试，构图功能尚未在真实会话中测试。

每轮对话结束时（`Stop`）和整个会话结束时（`SessionEnd`），插件都会启动一个后台进程。它会合并主会话记录，再把记录切分成消息、工具调用、工具结果等处理单元。Claude Code 无需等待后台处理完成。默认情况下，插件只在本地处理会话记录，不调用模型。

如果你指定了后端，后台进程还会在会话结束且切分成功后构建意图图谱。**构图时，插件会把会话内容发送给你选择的模型**，这可能产生费用。

## 插件在本地保存哪些内容

插件默认把每次会话的结果保存在 `~/.claude/state/intent-aligner/<session-id>/`。这些文件可能包含源代码、命令和工具输出，请妥善保管。

| 文件或目录 | 保存的内容 |
|---|---|
| `cuts/<name>/` | 这里保存上一次成功切分得到的会话记录和处理单元。 |
| `runs/` | 如果启用了构图，每次构图的结果、会话快照、模型请求与回复以及日志都保存在这里。 |
| `worker.log` | 这里记录后台进程的输出。 |
| `notices.json` | 插件在这里记录已经向你提示过的错误。 |

[会话命令说明](https://github.com/spikezz/intent-aligner/blob/main/docs/public/session-commands.md)介绍了如何查看处理进度、打开回放和继续上次中断的构图任务。请使用插件 `installPath` 目录下的 `.venv/bin/python` 运行这些命令。`claude plugin list --json` 会显示 `installPath`。

## 运行条件与安装方法

你需要使用支持插件的 Claude Code，并准备好 POSIX 兼容的 shell、Git 和 [uv](https://docs.astral.sh/uv/)。请确保 Claude Code 能在 `PATH` 中找到 uv，且 uv 能使用 Python 3.13 或更高版本。shell 需要能运行 `env` 和 `cat`，还要有 `setsid` 或 `nohup` 中的至少一个。

```bash
claude plugin marketplace add spikezz/intent-aligner
claude plugin install intent-aligner@intent-aligner
```

Claude Code 只安装插件目录。首次使用时，uv 会根据 `uv.lock` 为插件准备独立的 Python 环境，并安装指定版本的 Intent Aligner。首次下载需要联网。第一次 `Stop` 最多等待下载 60 秒。如果超时，插件会在下一次 `Stop` 时处理这一轮对话。如果你已经下载了源码，也可以在仓库根目录运行 `claude --plugin-dir ./plugins/claude-code` 试用插件。

## 配置

在 Claude Code 中运行 `/plugin configure intent-aligner@intent-aligner` 即可修改配置。每个选项都有一个同名的环境变量。插件优先使用配置中填写的值，选项留空时才读取环境变量。如果你只想在本地离线处理会话，请确保两处都没有设置后端。

| 选项 | 设置方法 |
|---|---|
| `INTENT_ALIGNER_BACKEND` | 留空时，插件只记录和切分会话。选择 `hive` 时，插件把请求发送到你的 Hive Frame 网关。选择 `claude` 或 `codex` 时，插件通过相应的命令行工具把请求发送给服务商。 |
| `INTENT_ALIGNER_MODEL` | 使用 `claude` 或 `codex` 时，必须填写相应命令行工具支持的模型名称。使用 `hive` 时，默认模型是 `deployment/local-model`。 |
| `INTENT_ALIGNER_STATE` | 这个选项指定所有会话结果的上级目录，默认为 `~/.claude/state/intent-aligner`。如果希望在不同项目中使用同一目录，请填写绝对路径。 |

## 更新和卸载

先刷新插件市场，再安装新版本。

```bash
claude plugin marketplace update intent-aligner
claude plugin update intent-aligner@intent-aligner
```

如果更新改变了切分器，下次构图时可能会重复调用模型。

旧版本把 `claude-<会话 ID>.jsonl` 和 `units.jsonl` 直接写在会话目录里。**更新后，这两个旧文件会保留，但不再更新。** 脚本应改为运行 `status` 命令，并从输出中 `cut.output` 指向的目录读取。新版本第一次切分成功后，才有这个目录。详见[会话命令说明](https://github.com/spikezz/intent-aligner/blob/main/docs/public/session-commands.md#cut)。

需要卸载插件时，请运行以下命令。

```bash
claude plugin uninstall intent-aligner@intent-aligner
```

如果还要移除插件市场的条目，请运行 `claude plugin marketplace remove intent-aligner`。

**卸载后，已有的结果会保留在磁盘上，直到你手动删除。** 如果你改过结果目录，请同时检查新旧两个位置。

## 错误提示和排查方法

切分或构图失败、中断后，Claude Code 会在同一会话的下一次 `Stop` 时提示一次，说明原因和相关文件的路径。如果能确定 Claude Code 的版本，提示中也会列出版本号。命令仍在运行时，插件会推迟提示。错误内容发生变化时，插件会再次提示。命令成功后，插件会清除上一次的错误提示记录。如果查询状态失败，插件会发出警告，并继续启动后台进程。

- **插件无法启动。** 请确认 Claude Code 能找到 uv。运行 `claude plugin list --json`，找到插件的 `installPath`，进入该目录后运行 `uv sync --frozen --no-dev --reinstall`，修复环境或查看安装错误。安装中途被打断也可能导致 `No module named …` 错误，同一条命令可以修复。插件会清除 `PYTHONPATH`、`UV_PROJECT_ENVIRONMENT` 和 `UV_LOCKED`，并以隔离模式启动 Python，以免从当前项目中导入模块。
- **找不到处理结果。** 请检查磁盘剩余空间和结果目录的写入权限。启动后台进程前，插件会尝试创建文件。你可以在 `worker.log` 中查看切分错误。切分失败时，上一次成功切分的结果会保留。
- **缺少会话结束时的切分结果。** 在 `SessionEnd` 时，shell 会优先使用 `setsid` 让进程独立运行。如果只能使用 `nohup`，在后台进程独立运行之前终止钩子所在的进程组，可能会让 uv 一起退出。
- **没有生成图谱。** 请核对后端和模型配置，确认能访问网关或服务商，并查看 `worker.log` 和本次构图的 `runs/<run>/run.log`。

## 维护者指南

安装核心项目的开发依赖后，在仓库根目录运行以下检查。钩子测试使用合成的会话记录和模拟的 uv，调用的是当前仓库中的核心命令。

```bash
mypy --config-file pyproject.toml plugins/claude-code/src plugins/claude-code/tests
pytest plugins/claude-code/tests
pytest tests/test_plugin_boundary.py
```

默认情况下，测试会跳过已安装的插件。要验证实际安装的副本，请运行 `claude plugin list --json`，把插件的 `installPath` 设为环境变量 `INTENT_ALIGNER_PLUGIN_DIR`，再运行 `pytest plugins/claude-code/tests/test_package.py`。这组测试会调用真正的 uv，把会话数据写入临时目录，全程不配置模型后端。CI 中的 `plugin-package` 任务还会在临时用户目录中验证、安装和卸载插件。

### 发布新版本

1. 在 `plugins/claude-code/pyproject.toml` 中，把核心依赖的 `rev` 改为一个已经在 `main` 上的提交的完整 40 位哈希值。如果 GitHub 上不再有这个提交，用户就无法安装插件。
2. 同时提高该文件和 `plugins/claude-code/.claude-plugin/plugin.json` 中的 `version`，并保持两处版本号一致。只有版本号发生变化，Claude Code 才会安装更新。
3. 在 `plugins/claude-code/` 中运行 `uv lock`，将更新后的 `uv.lock` 和两个版本文件一起发布。
4. 运行上面的检查，再从更新后的插件市场安装插件，验证实际安装的副本。

## 许可证

本插件采用 [GNU Affero 通用公共许可证第 3 版](LICENSE)，仅限该版本。
