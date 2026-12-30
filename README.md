# intent-aligner (Intent Aligner)

[English](README.md) · [中文](README.zh.md)

[![Intent Aligner pitch deck (interactive, in English)](docs/public/pitch/cover.svg)](https://spikezz.github.io/intent-aligner/docs/public/pitch/)

The intent aligner has three parts: a trajectory extractor, a visualization, and a third part yet to be defined.

The trajectory extractor reads a conversation from the beginning of its timeline. In order, it reads what the user said, what the AI said to the user, readable AI thinking, system rules and pushes, the AI's tool calls, and the results the environment returned. From these it extracts intents, observations, and the relationships between them. The extractor currently builds a timeline, produces first-level summaries of thinking, tool operations and pushes, and segments system rules and each utterance (a user message or a passage the AI addressed to the user) by intent. The main loop registers system rules for the whole session. It keeps system messages outside topics, assigns utterances, signals and tool work to topics, matches intents by speaker, groups tool intents into aggregates and deduplicates them within each aggregate. It links intents to one another and to the rules they carry out, then assesses the effects of observations (steps 3–5 below). See `examples/standing.yaml` and `examples/topic.yaml` for synthetic examples. For the general design, see [docs/public/architecture.md](docs/public/architecture.md).

## Privacy and publication

Session configuration, corpora, model call records, replay pages, and experiment notes stay local. Before developing in this repository for the first time, follow the [publication guidelines](docs/public/privacy.md) to configure a Git noreply email address and the commit and push hooks. Apart from the pitch deck, all published examples use synthetic data.

## Running

Python 3.13 or later is required. Run all commands from the repository root. After copying the example, fill in your own session identifiers locally. `sessions.yaml` stays out of Git.

```bash
python3 -m venv .venv
PY=.venv/bin/python
$PY -m pip install -e . --group dev
cp examples/sessions.example.yaml sessions.yaml
# Edit sessions.yaml and enter your own session identifiers and timestamps with time zones.
# claude-demo below is a placeholder. Replace it with the actual filename produced by the build.

# 1. Build the corpus: copy the conversations listed in sessions.yaml into corpus/raw/,
#    then merge forks and duplicate sessions into corpus/merged/<platform>-<seed>.jsonl
$PY -m intent_aligner.corpus

# 2. Write the Nth user message as step 3 cuts it (counting from 0)
mkdir -p corpus/turns
$PY -m intent_aligner.turns corpus/merged/claude-demo.jsonl --index 0 --out corpus/turns/claude-demo-0.json

# 3. Split the merged conversation (Claude or Codex, identified by the filename prefix) into
#    timeline items in chronological order, one per line, and print the count of each type
mkdir -p corpus/units
$PY -m intent_aligner.units corpus/merged/claude-demo.jsonl --out corpus/units/claude-demo.jsonl
```

```bash
# 4. Compress thinking, tool calls, results and pushes in parallel.
#    Output is appended as work proceeds. Rerunning after an interruption resumes where it left off.
OUT=corpus/results/claude-demo-qwen38
mkdir -p $OUT/extract
$PY -m intent_aligner.compress corpus/merged/claude-demo.jsonl \
    --backend hive --model deployment/local-model --workers 6 --out $OUT/digests.jsonl

# 5. A pointer visits the units in chronological order, registering standing rules, segmenting utterances and assigning ordinary units to topics.
#    Compare intents with existing ones, group the underlying intents of tool calls into aggregates and deduplicate within each aggregate, establish relationships between intents, and assess the effects of observations.
#    All steps run serially. Output is appended as work proceeds, and a rerun resumes where it left off after an interruption.
$PY -m intent_aligner.extract corpus/merged/claude-demo.jsonl \
    --digests $OUT/digests.jsonl --segments $OUT/segments.jsonl \
    --backend hive --model deployment/local-model --out $OUT/extract
```

Steps 4 and 5 check each valid answer until two consecutive checks leave it unchanged. Each compression round allows up to `compress.MAX_ATTEMPTS` attempts. If the first round has no valid answer, compression fails and the next run retries the job. If a check exhausts its attempts or the question reaches ten valid rounds without agreement, the last valid answer is kept for human review.

Step 4 reads the full tool call. If its review prompt cannot fit, the digest keeps the latest valid answer with `review round has no room`. A result prompt may shorten its copy of the call to leave room for the result. Long results, thinking blocks and trajectories are split one part at a time. Each part reserves space for checks and retries. The newest summaries that fit within a quarter of the remaining space are shown with a count of omitted parts. The digest retains all part summaries.

Answers that reach the thinking limit (`llm.HIVE_THINKING_BUDGET`) undergo the same validation and checks. Valid capped answers are flagged for human review. Step 4 stores reasons in the digest's `review_reason`. Step 5 copies reasons for tool calls and observations into the unit's `capped_reviews`. Thinking has no extraction unit, so its reasons stay on the digest. Step 5 also flags retained answers requiring review with `needs_review` and records the reasons in `run.log`. A unit that fails to obtain an initial answer records the failure in `review_reason`.

Step 3 produces timeline items of type `user_message` (the sender’s words, with separate image paths and optional relay metadata), `ai_text` (a passage the AI addressed to the user), `ai_thinking` (a readable Claude thinking block or Codex reasoning summary), `system_rules` (one section of standing rules), `user_signal`, `tool_call`, and `observation`. User messages and passages spoken by the AI both count as utterances and are processed the same way. Rule sections have no topic. Rule SEG reads the source name, heading path, speaker, processed and remaining text, and intents of earlier segments in the same section. It has no graph or header. Rule sections start no conversation rounds and stay out of conversation windows. Every system message, including a task notification, gets an observation node outside all topics. Tool results follow their calls.

Thinking supplies context without opening a round or receiving a topic, intent, or graph node. Step 4 reads the thinking immediately before a tool call alongside the full call. Parallel calls in one Claude message share that context even when their results appear between calls. Codex records have no message ID, so only the first consecutive call after a reasoning summary receives it. When space is tight, the prompt labels the retained ending. A purpose stated in the thinking counts as explicit. Evidence can point to the thinking, the call, or excerpts from both. Call evidence uses the earliest match in order. A quote spanning thinking blocks gets one address per part.

User signals include interruptions, rejections, approvals and corrections. A user who changes an edit or plan before accepting it produces a single correction. Call A extracts its intent and the original aggregate records approval. A plain approval needs no model call. Answers include any notes the user added to each question.

Each relayed message keeps its sender and channel in the speaker label. The replay shows the original envelope in a separate detail view. Segmentation and evidence use the sender’s words. A batch of channel messages produces one utterance per message.

During utterance segmentation, the model sees the current utterance, the topic graphs, system messages, and the preceding N conversation rounds. A round consists of one utterance and everything that follows it up to the next utterance. The window shows thinking and pushes verbatim through 600 characters and as first-level summaries above that limit. Tool operations use first-level summaries. When space runs out, a single passage replaces the oldest batch of tool operations and thinking. Step 4 must therefore finish before step 5 begins.

N is set by `--window-rounds` in step 5 and defaults to 2. The replay reads this value from the command in `run.sh` and displays the default when the option is omitted.

If the topic graphs leave too little room for one round, the extractor tries to cut the session at a round boundary. The next part inherits the standing registry and starts with no topics or system messages. Rule SEG, rule B and S cannot trigger a cut. An ambiguous segment ending requires copying from the start of the remaining text for retries in that round only. If SEG runs out of retries or fails with a window error, the remaining text becomes a single segment with `needs_review: true` and no intents. The segment and assignment store the last feedback or window error in `review_reason`. The reason is also printed to standard error.

Step 5 writes the following files under `--out`.

- `assignments.jsonl` records each unit's position and topic ID on one line. Rule sections and system messages have a null topic. A failed topic assignment and its tool result also have a null topic and are marked `needs_review`.
- `standing.yaml` holds every registered rule, the links between rules and the source passages. `system_messages.yaml` lists all system message nodes in arrival order.
- `topics.yaml` lists the topics. Each `topics/<topic ID>.yaml` holds intent nodes for utterances and user signals, aggregates, observations, edges, paired tool calls and results, and segments. Edges from system messages go in the target topic file along with a copy of each linked message node. Each file also includes the directly linked rules and all rules reachable along rule links in either direction.
- `topics/unassigned.yaml` holds only failed topic assignments and their tool results.
- `run.log` records new topics, placeholder spans for whole utterances or rule sections with no intents, units marked `needs_review`, and units that used an answer that reached its thinking limit.
- `tool_compressions.jsonl` records each time the oldest batch of tool operations and thinking is compressed into one passage to fit the window. Recent operations stay separate. `evidence.jsonl` maps each edge's run-specific evidence ID to compact evidence addresses. Rule-to-rule evidence points into `standing.yaml`.

Only calls that answer with rule IDs read the standing registry. Rule B checks whether an intent is already registered. After C, S identifies the rules the unit’s intents or aggregates carry out. Both use the same 6,000-token batches without evidence IDs or expansion, keeping an oversized rule whole. Each batch finishes its checks before the next begins. Later rule B batches show prior decisions by intent text and ask only about unmatched intents. S shows the earlier replies verbatim because they identify rules by ID. If a batch fails, rule B records the error and the text of any intents left unregistered.

Ordinary graph prompts, including checks and expansion rounds, list prior system messages separately under `system_messages`. Topic edges can start at these nodes. Links to rules and their evidence stay out of these prompts. Tool records use IDs starting with `X`. These calls use two stages when there is evidence to expand. In the first stage, the model is asked, round by round, which IDs to expand. Each ID in a request is processed once. The next round shows the expanded evidence and explains any refusals. Expansion ends when all known IDs have been expanded or two consecutive rounds add none. The ten-round limit and retry rules also apply. In the second stage, the model completes its task using the expanded graph. On the replay page, first-stage calls are labeled “Stage 1: Expand evidence.” The title gives the round number and the IDs requested in that round. Below each call's frame is a list of the edges expanded in its graph and the round in which each was requested. The graph panel draws those edges in orange. After an interruption, the first unit without a saved record starts its questions again.

After step 1 finishes, `corpus/index.json` lists each merged conversation, including its member sessions, record count, number of discarded fork copies, and malformed lines.

In step 2, `turns` writes the selected `user_message` as it appears in the units file, including its body, source, `queued` and `delivered` flags, image paths and relay information.

### Result directories and reruns

Steps 4 and 5 put their results in one directory per conversation and model, `corpus/results/<platform>-<seed>-<model>/`. It contains `digests.jsonl`, `segments.jsonl`, and `extract/`. This is `$OUT` in the commands above.

Resuming requires `format: system-messages-v1` on every line of `assignments.jsonl`. Use a fresh result directory whenever the format or timeline changes. Evidence addresses depend on item positions. Rerunning steps 4 and 5 resumes from the results already written and fills in only what is missing. A rerun with complete results makes no model calls. Resuming does not check whether the model is the same as before, so use a different directory when switching models, or the results will contain answers from both. If the conversation or its segments do not match `assignments.jsonl`, processing stops with an error. In that case, use a different `--out` directory as well. To rerun everything, first move `digests.jsonl`, `segments.jsonl`, and `extract/` out of that directory.

To rerun only the main loop, copy `digests.jsonl` into a new result directory only if the timeline is unchanged. For sessions digested before the extractor read AI thinking, rerun step 4 in the new directory. When reusing digests, copy `calls.jsonl` from the same directory so replay can open each first-level compression call.

Step 4 writes `calls.jsonl` beside the compression results, and step 5 writes it under `extract/`. Each request records a start event. A reply or ordinary error records a finish event with the same `call_id`. Ctrl-C leaves the start unpaired, so replay shows the interruption once the process exits. The events record the call type, the task it belongs to, the time, and the location of the response record. Segmentation tasks are identified by the utterance UUID and starting character offset. Failure events also record the reason.

### Replaying a run

```bash
$PY -m intent_aligner.replay corpus/results/claude-demo-sol-rewrite
```

`intent_aligner.replay` locates the inputs and logs using `run.sh` in the run directory. Use the same run directory to generate an offline replay or start the live service.

```bash
$PY -m intent_aligner.replay "$OUT"
$PY -m intent_aligner.replay "$OUT" --serve
```

The first command writes a self-contained `$OUT/replay.html` that you can open directly in a browser. The second starts a service bound to `127.0.0.1` and prints its address to the terminal. You can specify a port with `--serve PORT`. When inputs change, the service updates the static page atomically and notifies open live pages via SSE. Select “Follow latest” to jump to the latest frame. Selecting a frame manually turns this off. A request appears in the replay as soon as it is sent. Pending calls blink, and a call whose writer has exited without a response record is shown as “Interrupted.” With `--watch SECONDS`, the static page is regenerated from the available data at that interval. The page also reloads at the same interval, preserving the frame you are viewing, the graph's position on screen, expanded and collapsed sections, the scroll position within each section, the height of the graph area, and the graph's zoom and pan. During playback, reload waits until playback stops. Press Ctrl-C to end the watch. A page generated without `--watch` or `--serve` does not update itself. For new runs, you can add two lines to `run.sh` before compress: one to start the replay in the background with `--watch 30`, and a `trap` to stop it and generate the page one last time when the script exits. This makes the page available as soon as the run begins, without a separate manual start.

Open the conversation timeline (对话时间线) to see thinking in order, including blocks after the last action. Tool call and AI speech details show the preceding thinking. Blocks over 600 characters start collapsed. Highlights mark evidence in the original text or the window summary.

Each frame shows the following:

- The progress bar identifies the current stage and, in the main loop, the individual call (T, A, B, G, L, C, S, or D). Click a stage or letter to jump to the next call for that step.
- Every replay frame reconstructs the committed topics, system messages and standing rules from the initial registry and `assignments.jsonl`. Accepted S replies show their links immediately. Replay keeps only the links saved for a committed unit. In live view, a new attempt starts collecting links afresh. Replay and join draw connected rules once in a shared box. Connected system messages have their own box outside the topics, one per block in join. Rules and system messages without a connection are not drawn. Two checkboxes above the graph show or hide the rules and the system messages. The title counts visible nodes and edges and reports how many rules and system messages are unconnected. Expand the lists below the graph for every rule and system message and its connection status. The layout is recalculated when the graph changes and kept in place otherwise. Each topic occupies a large dashed box, with nodes that have no edges inside the box arranged on the left. Candidates in the current call's header are shown in bold. User intents, AI intents, system intents, aggregates and observations have distinct names and border colors. System intents are marked as standing rules. Completed intents and aggregates are filled with their border color and have white text, with a green “Completed” badge in white lettering at the upper right. Pending nodes say “Pending” on their first line. An aggregate observation is connected to its aggregate by a red dotted line labeled `validates`. This line represents the observation node's `aggregate` field rather than a stored edge. The graph also shows the current unit's pending intents from the call header. Topic boxes are arranged from top to bottom. The other boxes for this call (the current unit's intents, the answer, and so on) are stacked from top to bottom to the right of the current topic box, with the bottoms aligned. The current unit's intents that calls B, G, and L answer one by one in order appear in the “Intents in this unit” box. Existing underlying intents that L can match are also shown. The call's answer (new intents, matches, edges, or observation outcomes) appears as green dashed boxes and edges. For B, G, and L, answer edges run from each intent to the node it matches or belongs to. When the answer creates something new, B and L mark the intent itself in green. G points to a box bearing the new aggregate's title, and intents with the same new title point to the same box. Answers from failed or rejected calls are drawn the same way in dashed red. When stage 1 requests the original evidence for an edge, the edge itself becomes dashed green and its label gives the requested evidence ID. A node's first line shows its ID and a short description of what it represents; its full text starts on the second line. Click a node or edge to see the full text (for edge evidence, both the ID and the original text) and a list of units that changed it. Click a unit to jump to the frame where its record was committed. Quoted node IDs in model answers and in the records written to disk are clickable too: clicking one selects that node in the graph. You can drag nodes, and the page remembers their positions. The camera automatically follows the focus of each frame: the call's answer, and the current unit's intents in the header. The unit's changes receive focus on its commit frame. Focused nodes and edges have a pale blue halo. Nodes visible only as neighbors have no halo. Focused nodes expand to show their full text, and elements other than those nodes and their neighbors fade. The camera zooms to a field of view 1.4 times the original size so surrounding nodes are visible too. If everything will not fit, the camera visits several positions from left to right and reads tall nodes from top to bottom. Autoplay holds the frame long enough to read the text, up to four seconds. During autoplay the graph is drawn in its final state from the first beat of each frame, so each frame needs only one layout and one camera move. The camera stays put during calls with no focus. New nodes fade in, and new solid edges are drawn from source to target. If the system requests reduced motion, the camera jumps directly into place without animation. Zooming with the wheel, dragging empty space, or dragging a node gives you control of the camera. Press F to resume following, O for the full graph, Tab or Shift+Tab to cycle through focused nodes, Enter to expand or collapse the selected node, and Backspace to return to the previous camera position. These keys work only while the graph is on screen. The minimap at the bottom left shows the full graph, the camera stops for this frame, and the current viewport. Click the minimap to jump to a location. Nodes you expand or collapse manually retain that state across frames and live updates. In full screen, the graph fills the space between the controls and the current-call box, which is pinned to the bottom. Double-click a node to lay out the graph around it. The node stays selected, alone in the leftmost column. Its immediate neighbors go in the first column to the right, their neighbors in the next column, and so on. Edges between nodes in the same column curve to the right around intervening nodes so that no edge overlaps the central node or its connections. The page remembers the central node. “Reapply automatic layout” restores the layered layout.
- The original text of the current task: the full text of the extraction unit and its topic, or the passage of an utterance currently being segmented.
- The request sent to the endpoint: the settings in the request line, the system instructions, and the prompt. Different background colors distinguish fixed text from the source code and text that varies by task. Feedback appended on retries is marked separately. Below the frame title, the page lists the rounds that actually fit in the window. Click a round to jump to the first unit the main loop processed in that round. Beside it you can expand the rules for the context window. The page generates that explanation from source constants and docstrings; it is not sent to the model.
- The model's answer, reasoning, token usage, and schema.
- The code's validation rules for this call and the feedback appended on a retry, both read from the source when the page is generated. The frame also shows the attempt number (with links to the previous attempt and the next retry for the same question), the check number and its findings, whether the answer was accepted, revised later or rejected, the files written, and the needs_review and run.log lines.
- Token statistics in three tabs: thinking tokens, full-context tokens (prompt + thinking + answer), and prompt tokens. Every call with reported usage counts, including retries and abandoned rounds. Answer rounds and review rounds have separate labels. Each tab has one chart ordered by the number of nodes plus edges in the header's graph, and one ordered by value from smallest to largest. Bars for the full context are split into three sections. The dashed red line on the thinking-token tab shows the thinking limit set in the request. If the limit changed during the run, only the highest one is drawn. Each call is assessed against its own request's limit using the same threshold as `llm.py` (the limit minus `llm.HIVE_CAPPED_MARGIN`). Hover over a call to see its limit. The table column “Thinking reached the limit of its own request” counts only calls included in the statistics. You can filter charts by call type. Click a point or bar to jump to that call. The bar chart supports horizontal zoom with the +, −, and Home buttons or with Ctrl+wheel to zoom around the pointer. Use the wheel or click and drag to pan horizontally.
- The final frame fits the whole committed graph on screen and hides the call details. If the context filled up, it shows which units moved to the next part and where to find them. Live replay adds this frame once every unit in the current part has a record.

The dependency graph shows all tasks by round. For extraction units marked needs_review, steps that were never sent to the model appear as red letters: `G✗` means the step was on the route but never sent, while `L?` means whether the step was needed depends on a model answer that was never obtained. In first-level compression, squares represent tool calls and circles represent results, pushes and thinking. A number beside a circle gives the chunk count for a long record. A barrier between first-level compression and the main loop indicates that extract runs after the compress command finishes. Segments cut from the same round's utterance form a chain. Extraction units form a chain as well, each labeled with its call sequence and with the current call highlighted. The table at the top of the page counts actual calls, retries, rejections, failures, and tasks marked `needs_review` by stage. Click a number to jump to the next matching frame. Tasks marked `needs_review` have a distinct color in the dependency graph and on the call time strip, and the reason appears at the top of every frame for that task.

In `calls.jsonl`, request and response events are paired by call ID. The replay uses these pairs to locate each call. A new run with no call records yet shows zero calls. If a run uses `--digests` or `--segments` to read a file from another result directory, the replay also takes the corresponding records from that directory's `calls.jsonl` (for segmentation, the segment calls in `extract/calls.jsonl`) and identifies the directory they came from. When a question restarts, replay marks the previous expansion, answer and review rounds as discarded, even if the conversation window changed. Separate batches and aggregates remain distinct. The restart appears with the original calls for that unit.

### Calling an LLM

The trajectory extractor can call models through the Claude Code, Codex, or pi command line, or call local models on the Hive Frame gateway directly over HTTP. The `--backend` option for `extract` accepts only `claude`, `codex`, and `hive`. The `pi` backend is available only in `intent_aligner.llm` below and in the manual test tool. Each call is one independent question and answer. The prompt is read from standard input, the reply is printed to standard output, and the path to the conversation record is printed to standard error.

```bash
echo "Find out how to use example-project" | $PY -m intent_aligner.llm \
    --backend claude --model opus --effort xhigh \
    --system system.txt --schema schema.json
```

- `--backend` can be `claude`, `codex`, `pi`, or `hive`. Give `--model` in the form used by the corresponding command line. For pi this is `provider/model-id`; for hive it is a `deployment/<deployment name>` listed by the gateway's `/v1/models`.
- `hive` bypasses agent CLIs. The request to the gateway contains only the system instructions and the user prompt. The gateway address defaults to `http://127.0.0.1:8790` and can be changed with the `HIVE_FRAME_URL` environment variable. Thinking parameters follow the model protocol the gateway declares for the deployment. Thinking is enabled for models that use the Qwen template, and all effort levels use the same thinking budget, `llm.HIVE_THINKING_BUDGET`. After that budget is subtracted from the single slot's `window.SLOT_TOKENS`, the prompt and answer share the remaining space, with the prompt limited to `window.PROMPT_BUDGET`. When `--schema` is supplied, the schema is used as `response_format` to constrain the output and is also included in the system instructions, introduced by `llm.HIVE_SCHEMA_INTRO`. This is because `response_format` constrains only generated tokens: the model cannot read it while thinking.
- `--effort` can be `low`, `medium`, `high`, or `xhigh`. The default is `xhigh`.
- `--stream` and `--no-stream` control whether `hive` receives a streamed reply or the whole reply at once. Streaming is the default. These options have no effect on the other backends. If a `--no-stream` request exceeds the gateway's 1200-second read timeout, its slot stays occupied until the deployment restarts. Both options are also available in `extract`.
- `--schema` is an optional JSON schema. When supplied, the reply is JSON that conforms to it. The pi backend does not support this option.
- Claude calls explicitly enable `--thinking-display summarized` to save readable thinking summaries in the native JSONL. The replay reads `thinking`, the regular answer or `StructuredOutput`, and the system instructions and schema in the prompt snapshot. Blank or omitted thinking in older records cannot be recovered. What is saved here is the summary Claude returned, not the full original reasoning.
- Conversation records produced by calls are written only to the directory specified by `--home`, which defaults to `llm-home/` under the tool's root directory. These records do not appear in the usual `~/.claude/projects`, `~/.codex/sessions`, or `~/.pi/agent/sessions` directories.

### Testing endpoints manually

`scripts/llm-chat.sh` is a small interactive tool for sending messages to the four endpoints manually. Each message is an independent call and includes no earlier messages.

```bash
PY=$PY scripts/llm-chat.sh                     # Starts with claude by default; you can specify codex, pi, or hive
PY=$PY scripts/llm-chat.sh --home /some/dir pi   # Write conversation records to /some/dir
```

Enter a line of text and press Return to send it. The reply and the path to the conversation record are printed. Lines beginning with `/` are commands: `/backend` switches endpoints (and selects the new endpoint's default model), `/model` changes the model, `/effort` changes the thinking effort, `/system` changes the system instructions, `/show` displays the current settings, `/help` lists all commands, and `/quit` exits.

## Claude Code plugin

Install [uv](https://docs.astral.sh/uv/) first. On first use, uv prepares the plugin environment from `uv.lock`.

```bash
claude plugin marketplace add spikezz/intent-aligner
claude plugin install intent-aligner@intent-aligner
```

You can also try `claude --plugin-dir /path/to/intent-aligner` without installing the plugin. In Claude Code, run `/plugin configure intent-aligner@intent-aligner` to change the options.

At the end of each turn (`Stop`) and session (`SessionEnd`), the hook starts a detached worker. Neither event waits for the cut or graph build. At `SessionEnd`, the shell starts uv in a new session with `setsid` when available. The `nohup` fallback protects against hangups but leaves uv in the hook's process group until the worker detaches. The hook, worker and graph commands use isolated Python (`-I`) so the open repository and `PYTHONPATH` cannot supply imported modules.

The worker merges the main transcript and cuts it into processing units offline, without model calls or telemetry. It reuses a successful cut only when the transcript size, modification time and cutter digest in `status.json` all match. The worker computes the digest from the Python and YAML files in the installed `intent_aligner` package. If the last line is incomplete, the worker waits up to two seconds for a newline or a complete JSON value, then tries to recover the available records. For subagent sidecars and related forks, use `intent_aligner.corpus`.

### Session files and failures

Results stay in `~/.claude/state/intent-aligner/<session-id>/` until you delete them. Set `INTENT_ALIGNER_STATE` to change the parent directory. On POSIX systems only your user can read the files (files `0600`, directories `0700`).

- `claude-<session-id>.jsonl` holds the merged transcript and `units.jsonl` holds the processing units.
- `status.json` records the latest cut, including counts by unit type, damaged lines and salvaged records. `worker.log` holds the output of the worker. The hook tests that it can write a file before it starts the worker, so a full disk is reported at Stop.
- `build.json` records the latest automatic graph build, its directory, state and exit code. The run's `run.log` contains the command output.

Claude Code shows a cut or build failure **once at the next Stop** in that session, with the status file path and the Claude Code version when known. A busy worker defers the notice. A changed error is shown again, and success clears the previous error. If Stop finds an invalid status file, it renames it to `status.json.invalid` or `build.json.invalid` and shows its path once. Workers ignore invalid status files. Reporting problems do not prevent capture.

If the hook cannot start at Stop, Claude Code warns you immediately. Check that uv is installed and run `uv sync --frozen --no-dev` in the plugin directory to see the cause.

### Optional graph builds

Leave `INTENT_ALIGNER_BACKEND` empty for offline capture only. To build a graph at `SessionEnd`, choose `hive`, `claude` or `codex`. Hive sends requests to your gateway and defaults to `deployment/local-model`. Claude and Codex send requests to their providers and require `INTENT_ALIGNER_MODEL`.

Each build uses a snapshot under `runs/<backend>-<sanitized-model>-<hash>-<cutter>/` inside the session directory. The hash is the first 12 hexadecimal digits of SHA-256 over the backend, a NUL byte, the exact model name, a NUL byte and the merged transcript bytes. The last part of the name is the first 12 digits of the cutter digest, so a build never resumes results from another cutter, and an older `run.sh` stops. After a plugin update, the next `SessionEnd` therefore builds the graph again and repeats the model calls, even if the session has not changed. Builds for one session run one at a time, while new turns can still be cut. On POSIX, the build shell keeps the lock if its worker is killed. Other builds wait and Stop defers any interruption notice until the lock is released.

The run contains `run.sh`, the snapshot, digests, segments, the graph in `extract/` and model call records in `llm-home/`. Set `RUN` to the directory listed in `build.json`. Open the replay with `"$PY" -P -m intent_aligner.replay "$RUN"`. **Only when no build is running for this session**, run `bash "$RUN/run.sh"` to resume compression and extraction by hand. Manual runs bypass the automatic build lock and do not update `build.json`.

## Tests

```bash
$PY -m pytest -q                            # Offline tests
INTENT_ALIGNER_LIVE=1 $PY -m pytest -q -k live   # Make real calls to all four backends; consumes tokens. The hive gateway must be serving deployment/local-model.
```

If no corpus has been built, corpus-dependent tests are skipped. Without `INTENT_ALIGNER_LIVE=1`, tests that make real calls are skipped. CI runs only the offline tests.

## License

Copyright (c) 2026 spikezz.

The project's code and documentation are licensed under the GNU Affero General Public License, version 3 only (SPDX: `AGPL-3.0-only`). Research and commercial use are permitted. Distribution and remote network interaction with modified versions are subject to the license's applicable corresponding-source and other requirements. See [LICENSE](LICENSE) for the full terms. Third-party components retain [their own licenses](intent_aligner/vendor/LICENSES.md).
