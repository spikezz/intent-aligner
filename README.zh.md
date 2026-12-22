# intent-aligner（意图对齐器）

[English](README.md) · [中文](README.zh.md)

[![Intent Aligner 讲义（可交互，英文）](docs/public/pitch/cover.svg)](https://spikezz.github.io/intent-aligner/docs/public/pitch/)

意图对齐器由三部分组成：轨迹提取器、可视化，以及后续待定的部分。

轨迹提取器从一段对话的时间线开头开始，依次读取用户说的话、AI 对用户说的话、AI 的工具调用和环境返回的结果，提取其中的意图、观测以及它们之间的关系。轨迹提取器已经实现的部分是：把对话按时间顺序切成处理单元、第一级压缩工具操作、把每次发言（用户消息或 AI 对用户说的一段话）按意图切成段落，以及主循环，即逐个单元判断它属于哪个 topic、把发言的意图对照 topic 里同一方（用户或 AI）的已有意图、把工具调用的底层意图归入意图聚合并在聚合内去重、建立意图之间的关系，并判断每个观测达成或阻碍了哪些意图（见下面“运行”的第 3 到 5 步）。`examples/topic.yaml` 是合成的存储示例；通用设计说明见 [docs/public/architecture.md](docs/public/architecture.md)。

## 隐私与发布

会话配置、语料、模型回执、回放页面和实验笔记只留在本地。首次开发先按 [发布边界](docs/public/privacy.md) 配置 Git noreply 邮箱和提交、推送 hook；除讲义外，公开示例全部使用合成数据。

## 运行

需要 Python 3.13 或更新版本。命令都在仓库根目录执行。复制示例后，在本地填写自己的会话编号；`sessions.yaml` 不进入 Git。

```bash
python3 -m venv .venv
PY=.venv/bin/python
$PY -m pip install -e . --group dev
cp examples/sessions.example.yaml sessions.yaml
# 编辑 sessions.yaml，填写自己的会话编号和带时区的时间。
# 下文 claude-demo 是占位名称，替换为构建后产生的实际文件名。

# 1. 构建语料：把 sessions.yaml 列出的对话拷贝到 corpus/raw/，
#    再把 fork 和重复的 session 合并成 corpus/merged/<platform>-<seed>.jsonl
$PY -m intent_aligner.corpus

# 2. 取出合并文件里第 N 条用户亲手发送的消息（从 0 开始计数）
mkdir -p corpus/turns
$PY -m intent_aligner.turns corpus/merged/claude-demo.jsonl --index 0 --out corpus/turns/claude-demo-0.json

# 3. 把合并后的对话（Claude 或 Codex，按文件名前缀区分）按时间顺序切成处理单元，
#    每行一个单元，并打印各类单元的数量
mkdir -p corpus/units
$PY -m intent_aligner.units corpus/merged/claude-demo.jsonl --out corpus/units/claude-demo.jsonl
```

```bash
# 4. 把工具调用和工具结果并行压缩成第一级概括。
#    输出边跑边追加，中断后重跑会从断点继续。
OUT=corpus/results/claude-demo-qwen38
mkdir -p $OUT/extract
$PY -m intent_aligner.compress corpus/merged/claude-demo.jsonl \
    --backend hive --model deployment/local-model --workers 6 --out $OUT/digests.jsonl

# 5. 指针按时间顺序逐个走过单元，每一步都带着此时全部 topic 的意图图谱：发言一段一段切分，判断单元属于哪个 topic，
#    对照已有意图，把工具调用的底层意图归入聚合并在聚合内去重，建立意图之间的关系，判断观测的影响。
#    全程串行。输出边跑边追加，中断后重跑会从断点继续。
$PY -m intent_aligner.extract corpus/merged/claude-demo.jsonl \
    --digests $OUT/digests.jsonl --segments $OUT/segments.jsonl \
    --backend hive --model deployment/local-model --out $OUT/extract
```

第 4 步的一次压缩如果思考达到了上限（`llm.HIVE_THINKING_BUDGET`），回答照常校验：通过校验就采用，并在这条压缩结果里写上 `review_reason`；通不过就和其他不合格的回答一样附上错误重新问，一次压缩最多问 `compress.MAX_ATTEMPTS` 次，仍然不通过就报错，重跑同一条命令时会再试一次。第 5 步照常使用带 `review_reason` 的压缩结果，并把原因记进这个单元的 `capped_reviews`。

第 5 步的每一次调用（包括切分和放不下时的概括）也一样：思考达到上限的回答通过校验就采用，这个单元标记 `needs_review`，原因写进 `capped_reviews` 和 `run.log`（以 `capped in` 开头），然后继续往下跑；通不过校验就算一次不合格的回答。用完重答次数仍然不通过时，这个单元也标记 `needs_review`，原因写进 `review_reason`。

第 3 步输出的单元有 `user_message`（用户消息全文，附带图片路径）、`ai_text`（AI 对用户说的一段话）、`user_signal`、`tool_call` 和 `observation`。用户消息和 AI 说的话都算发言，用同样的方式处理。

切分时模型除了这次发言，还会看到全部 topic 的意图图谱和它之前 N 轮对话。一轮是一次发言，加上它之后、下一次发言之前的全部内容。这些对话里，工具操作显示第一级压缩的结果，放不下时最旧的一批工具操作会换成一段概括，所以第 5 步之前必须先跑完第 4 步。

N 由第 5 步的 `--window-rounds` 设定，默认值是 2。回放从 `run.sh` 里的这条命令读这个值，命令里没有写时按默认值显示。

切分时，模型重试几次仍然定位不到段落结尾，或者连一轮对话都放不进窗口时，剩下的文本成为一段 `needs_review: true`、意图为空的段落，原因打印在标准错误里。

第 5 步在 `--out` 目录下写出 `assignments.jsonl`（每个单元一行：单元的位置和它的 topic 编号，判断不出时为 null 并标记 `needs_review`）、`topics.yaml`、每个 topic 一个 `topics/<topic 编号>.yaml`（发言和用户信号的意图节点、工具调用的意图聚合节点、聚合的观测节点、其他观测节点、边、成对存放的工具调用和结果，以及段落；意图节点的 `actor` 标明是用户的还是 AI 的）、topic 判断不出的单元所在的 `topics/unassigned.yaml`，记录新 topic、整次没有意图的发言、`needs_review` 单元和采用了思考顶满回答的单元的 `run.log`，以及 `tool_compressions.jsonl`：模型看到的内容放不下时，最旧的一批工具操作会压缩成一段话，较新的保持逐条，每次压缩的结果记在这里；还有 `evidence.jsonl`，将每条边的运行内证据编号映射到紧凑的时间线地址。每个带图谱的调用分两个阶段：第一阶段一轮一轮地问模型要展开哪些编号，被要的边在下一轮显示原文，直到模型不再要新的编号；第二阶段拿展开后的图谱完成任务。回放页里第一阶段的调用标作“第一阶段：展开证据”，标题里写着第几轮和这一轮要了哪些编号；每次调用的帧下面列出它的图谱展开了哪些边、各是第几轮要的，图谱面板把这些边画成橙色。中断后重跑会从下一个单元继续。

第 1 步完成后，`corpus/index.json` 会列出每个合并后的对话，包括成员 session、记录条数、丢弃的 fork 复制品数量，以及损坏的行。

第 2 步写出的是原始记录，只改成了缩进排版，字段内容不变。

### 结果目录和重跑

第 4、5 步的结果按“对话 + 模型”放在同一个目录 `corpus/results/<platform>-<seed>-<模型>/` 下：`digests.jsonl`、`segments.jsonl` 和 `extract/`，也就是上面命令里的 `$OUT`。

第 4、5 步重跑时从已经写出的结果继续，只补缺少的部分，所以结果齐全时重跑不调用模型。续跑不检查模型是否和之前相同，所以换模型时要换一个目录，否则同一份结果里会混着两个模型的回答。它发现对话或切分结果和 `assignments.jsonl` 对不上时会报错停止，这时也要换一个 `--out` 目录。要完全重跑，先把这个目录里的 `digests.jsonl`、`segments.jsonl` 和 `extract/` 移走。只想重跑主循环时，可以把另一个目录的 `digests.jsonl` 复制到新目录，这时要连同同一目录的 `calls.jsonl` 一起复制，因为回放靠它找到第一级压缩的每次调用；只复制 `digests.jsonl` 时，回放页面上的第一级压缩点不开。

第 4 步在压缩结果旁、第 5 步在 `extract/` 下写 `calls.jsonl`。每次请求发出和结束各写一条事件，用同一个 `call_id` 配对。事件记录调用种类、所属任务、时间及返回记录的位置。切分任务用发言 UUID 加起始字符位置定位，失败事件还记录原因。

### 回放一次运行

```bash
$PY -m intent_aligner.replay corpus/results/claude-demo-sol-rewrite
```

`intent_aligner.replay` 从运行目录的 `run.sh` 找到输入和日志。生成离线回放与打开实时服务都使用同一个运行目录。

```bash
$PY -m intent_aligner.replay "$OUT"
$PY -m intent_aligner.replay "$OUT" --serve
```

第一条命令写出自包含的 `$OUT/replay.html`，可用浏览器直接打开。第二条启动绑定 `127.0.0.1` 的服务，终端打印地址。也可以用 `--serve PORT` 指定端口。输入有变化时，服务原子更新静态页并通过 SSE 通知已打开的实时页面。勾选「跟随最新」会跳到最新帧；手动选帧会关闭跟随。请求发出时即进入回放，等待中的调用闪烁，写入进程退出且缺少返回记录时显示「已中断」。`--watch SECONDS` 每隔这么多秒用已有的数据重新生成静态页面，页面也按同样的间隔重新载入，停在你正在看的那一帧，图谱在屏幕上的位置不变，展开和收起的栏目、各个栏目的滚动位置、图谱区域的高度以及图谱的缩放和平移都保持不变；播放时等播放停下才载入，按 Ctrl-C 结束。不加 `--watch` 和 `--serve` 写出的页面不会自己更新。新运行的 `run.sh` 可以在 compress 之前写两行：一行在后台用 `--watch 30` 启动回放，另一行用 `trap` 在脚本退出时停掉它并最后生成一次页面，这样运行一开始就有页面，不需要另外手动启动。

每一帧显示下面这些内容：

- 流程条标出当前阶段，主循环标到具体的调用（T、A、B、G、L、C、D）；点一个阶段或字母跳到下一次这一步的调用。
- 当前 topic 的图谱，放在当前任务的原文和三栏的上面：按 `assignments.jsonl` 逐单元重建。每一帧都显示图谱：单元提交之前显示它开始前的图谱；调用 T 还不知道 topic、或者这一帧在切分和压缩时，显示最近一个单元所在 topic 到这一帧为止的图谱。图谱有改动时重新排版，没有改动时保持原来的排版。每个 topic 是一个虚线大框，框里一条边都没有的节点排在左边。本单元的改动只在提交的那一帧画出来，因为在那之前，这个单元的调用还在决定它归入哪个 topic、登记成什么编号；这次调用 header 里的候选加粗；用户的意图和 AI 的意图用不同的边框颜色，节点上也写明是谁的。已完成的意图和聚合整块涂满边框颜色、文字变成白色，右上角有绿底白字的“已完成”标记；待完成的在节点第一行写着“待完成”。聚合的观测和它所属的聚合之间画一条红色点线 `validates`，它不是存储里的边，而是观测节点的 `aggregate` 字段。这次调用 header 里的其余内容叠加在同一张图上：别的 topic 的图谱、当前单元还没有登记进图谱的意图、候选观测；topic 大框从上往下排，这次调用的其余框（当前单元的意图、候选观测、回答等）从上往下叠在当前 topic 大框的右边，整叠和它底端对齐；调用 B、G、L 按顺序逐条回答的本单元意图画在“本单元的意图”框里，调用 L 可以匹配的已有底层意图也画出来。这次调用的回答（新意图、匹配、边、观测结果）画成绿色虚线框和绿色虚线边，B、G、L 的回答是从每条意图指向它相同或归入的节点的边，回答新建时，B 和 L 把那条意图本身标成绿色，G 指向一个写着新聚合标题的框，同一个新标题的意图指向同一个框；失败或被驳回的调用的回答也照样画出来，只是改成红色虚线；第一阶段要求看依据原文的边，本身改画成绿色虚线，标签写明要看的依据编号。节点第一行是编号和简短的身份，全文从第二行开始。点击节点或边显示全文（边的依据显示编号和原文），并列出改动过它的单元，点单元跳到它提交记录的那一帧；模型回答和写入记录里加引号的节点编号也可以点，点了在图谱里选中那个节点；节点可以拖动，页面会记住拖动后的位置。镜头自动跟随这一帧的对焦：对焦的是这次调用的回答和 header 里当前单元的意图、候选观测；本单元的改动在提交的那一帧对焦。对焦的节点和边外面有一圈淡蓝色光晕，镜头里只是作为邻居出现的节点没有光晕。对焦的节点自动展开全文，它们和邻居以外的元素变淡；镜头移到视野是原大小 1.4 倍的缩放，这样对焦时能同时看到周围的节点；放不下时从左到右分几站依次看，太高的节点从顶部往下读，自动播放在这一帧停留到文字读完为止（最多 4 秒）。自动播放时，图谱从这一帧的第一拍起就画成这一帧结束时的样子，所以每帧只排版一次，镜头也只移动一次。没有对焦的帧镜头不动。新出现的节点淡入，新出现的实线边从起点画到终点。系统设置了减少动态效果时，镜头直接跳到位，不做动画。滚轮缩放、拖动空白处或拖动节点后镜头交给你，按 F 恢复跟随；O 看全图，Tab / Shift+Tab 在对焦的节点之间切换，Enter 展开或收起选中的节点，Backspace 回到上一个镜头位置；这些键只在图谱出现在屏幕上时生效。左下角小地图显示全图、镜头这一帧的各站和当前视野，点小地图跳到那里。手动展开或收起的节点在之后的帧和实时更新后保持原样。全屏时图谱占满控制栏和当前调用框之间的空间，当前调用框固定在底部。双击一个节点，图谱以它为中心重排：它单独在最左边一列并保持选中，直接相连的节点排在右边第一列，它们的邻居再往右一列，依此类推；同一列节点之间的边向右弯出去绕过中间的节点，所以没有任何边会压到中心节点和它的连线。页面记住这个中心节点，“重新自动排版”恢复分层排版。
- 当前任务的原文：抽取单元的全文和它所属的 topic，或者发言里正在切分的那一段。
- 发给端点的请求：请求行里的设置、system 和提示词。提示词里源码写死的文字和随任务变化的文字用不同底色区分，重问时附上的反馈另外标出来。帧标题下面写明窗口实际放进了哪几轮，点一轮跳到主循环处理那一轮的第一个单元；旁边可以展开上下文窗口的规则，这段说明由页面从源码常量和 docstring 生成，不发给模型。
- 模型的回答、推理、用量和 schema。
- 代码对这个调用的校验规则和重问时追加的反馈，这些都是生成页面时从源码里读出来的；还有这次调用是第几次尝试（可以跳到同一个问题的上一次尝试和重问的下一次尝试）、被接受还是被驳回，以及写入的文件、needs_review 和 run.log 的行。
- token 统计，分三个标签页：思考 token、完整上下文 token（提示词 + 思考 + 回答）和提示词 token。一个问题重新问了以后得到被接受的回答时，统计只算被接受的那一次，之前思考顶满、被驳回或出错的那几次不计入，页面写明有几次没有计入；重新问了仍然没有被接受的回答时，每一次都计入。每页有两张图：一张按 header 里图谱的节点数加边数排开，一张按数值从小到大排列；完整上下文的柱子分三段，思考 token 页的红色虚线是请求里设的思考上限，运行中途换过上限时只画最高的那个。每次调用是否顶满按它自己请求里的上限判断，判定线和 `llm.py` 相同（上限减去 `llm.HIVE_CAPPED_MARGIN`），悬浮提示显示这次调用自己的上限；表格里“思考顶到自己请求的上限”一列只数计入统计的调用。图上可以按调用种类筛选，点一个点或一根柱子跳到那次调用；柱状图可以横向缩放：+、−、Home 按钮，Ctrl+滚轮以光标处为中心缩放，滚轮或按住拖动左右平移。

依赖图按轮次画出全部任务。被标成 needs_review 的抽取单元里，没有发给模型的步骤用红色字母显示：`G✗` 表示这一步在路线上但没有发出去，`L?` 表示这一步要不要走取决于没有拿到的模型回答。第一层压缩的每个工具画成一对方块（压调用、压结果），结果分段压缩时标出段数；第一层压缩和主循环之间画一条屏障，写明 compress 命令结束后才运行 extract；同一轮发言切出的段落连成一条链；抽取单元画成一条链，每个单元标出它的调用序列，并高亮当前调用。页面顶部的表按阶段统计真实的调用次数、重试、驳回和失败，以及 `needs_review` 的任务数；点表里的数字跳到下一个符合条件的帧。`needs_review` 的任务在依赖图和时间条上用单独的颜色标出，这个任务的每一帧顶部都写明原因。

`calls.jsonl` 按同一个调用 ID 配对请求发出和返回事件，回放按它找到每次调用；还没有写出调用记录的新运行显示为零次调用。运行用 `--digests` 或 `--segments` 读另一个结果目录的文件时，回放也从那个目录的 `calls.jsonl`（切分是 `extract/calls.jsonl` 里的 segment 调用）取出对应的调用记录，并标明它们来自哪个目录。同一个任务用同一个基础提示词后来又从头问了一次时（例如换成更高的思考上限单独重跑一个调用，并把这次调用的记录追加到 `calls.jsonl`），回放采用最后一次的回答，前一次标成“后来同一个问题又从头问了一次”；这次重跑的调用排在它所属单元原有调用的后面，不按发出的时间排到最后。

### 调用 LLM

轨迹提取器可以通过 Claude Code、Codex 或 pi 的命令行调用模型，也可以直接通过 HTTP 调用 Hive Frame 网关上的本地模型。`extract` 的 `--backend` 只接受 `claude`、`codex` 和 `hive`，`pi` 只能在下面的 `intent_aligner.llm` 和手动测试工具里使用。每次调用都是独立的一问一答，prompt 从标准输入读入，回复打印到标准输出，对话记录的路径打印到标准错误。

```bash
echo "调查清楚 example-project 项目的使用方法" | $PY -m intent_aligner.llm \
    --backend claude --model opus --effort xhigh \
    --system system.txt --schema schema.json
```

- `--backend` 可以是 `claude`、`codex`、`pi` 或 `hive`。`--model` 按对应命令行的写法给出，pi 的写法是 `provider/model-id`，hive 的写法是网关 `/v1/models` 列出的 `deployment/<部署名>`。
- `hive` 不经过任何 agent 命令行，发给网关的请求里只有系统提示和用户 prompt。网关地址默认是 `http://127.0.0.1:8790`，可以用环境变量 `HIVE_FRAME_URL` 改。思考参数按网关为这个部署声明的模型协议设置：Qwen 模板的模型打开思考，所有 effort 档位都用同一个思考预算 `llm.HIVE_THINKING_BUDGET`；单槽 `window.SLOT_TOKENS` 扣掉这个预算以后，剩下的由 prompt 和答案共用，其中 prompt 最多用 `window.PROMPT_BUDGET`。给了 `--schema` 时，schema 除了作为 `response_format` 约束输出，还以 `llm.HIVE_SCHEMA_INTRO` 开头写进系统提示的末尾，因为 `response_format` 只约束生成的 token，模型思考时读不到它。
- `--effort` 可以是 `low`、`medium`、`high` 或 `xhigh`，默认是 `xhigh`。
- `--stream` 和 `--no-stream` 决定 `hive` 用流式还是整块接收回复，默认是流式，对其他后端没有影响。`--no-stream` 的请求如果超过网关 1200 秒的读取超时，这个槽位就会一直被占着，直到部署重启。`extract` 也有这两个选项。
- `--schema` 是可选的 JSON schema，给出时回复就是满足它的 JSON。pi 不支持这个参数。
- Claude 调用显式启用 `--thinking-display summarized`，将可读思考摘要保存在原生 JSONL 中。回放读取其中的 `thinking`、普通回答或 `StructuredOutput`，以及 prompt snapshot 中的系统提示和 schema；空白或被省略的旧 thinking 无法补回。这里保存的是 Claude 返回的摘要，不是完整的原始推理。
- 调用产生的对话记录只写进 `--home` 指定的目录，默认是工具根目录下的 `llm-home/`。对话记录不会出现在日常使用的 `~/.claude/projects`、`~/.codex/sessions` 或 `~/.pi/agent/sessions` 里。

### 手动测试端点

`scripts/llm-chat.sh` 是一个交互式的小工具，用来手动给四个端点发消息。每条消息都是一次独立的调用，不会带上之前的消息。

```bash
PY=$PY scripts/llm-chat.sh                     # 默认从 claude 开始，也可以写 codex、pi 或 hive
PY=$PY scripts/llm-chat.sh --home /some/dir pi   # 对话记录写进 /some/dir
```

输入一行文字回车就会发出去，回复和对话记录路径会打印出来。以 `/` 开头的是命令：`/backend` 切换端点（模型同时换成这个端点的默认模型），`/model` 换模型，`/effort` 换思考强度，`/system` 换系统提示，`/show` 显示当前设置，`/help` 列出全部命令，`/quit` 退出。

## Claude Code 插件：每个会话自动处理

本仓库同时是一个 Claude Code 插件。安装后，每轮结束（Stop、SubagentStop）和会话结束（SessionEnd）时运行一个 hook：它像上面第 1 步和第 3 步那样合并会话记录并切分成处理单元，按会话保存结果。这一部分完全离线：不调用模型、不联网、不发送遥测。需要 [uv](https://docs.astral.sh/uv/)；首次使用时 uv 按 `uv.lock` 构建插件环境。

```bash
claude plugin marketplace add spikezz/intent-aligner
claude plugin install intent-aligner@intent-aligner
```

结果写入 `~/.claude/state/intent-aligner/<会话 ID>/`（可用插件选项 `INTENT_ALIGNER_STATE` 修改）：

- `claude-<会话 ID>.jsonl`：合并后的会话记录，即第 4、5 步的输入；
- `units.jsonl`：处理单元；
- `status.json`：最近一次运行，包括各类单元数，或 `error` 以及写入该记录的 Claude Code 版本。新版 CLI 可能写入切分器尚不认识的记录类型；报告时请附上该类型和版本。

如需同时构建意图图，设置插件选项 `INTENT_ALIGNER_BACKEND`（`hive`、`claude` 或 `codex`）和 `INTENT_ALIGNER_MODEL`（`claude plugin configure intent-aligner`）。会话结束时，hook 写出包含第 4、5 步 compress 和 extract 命令的 `run/run.sh` 并在后台启动。用 `$PY -m intent_aligner.replay ~/.claude/state/intent-aligner/<会话 ID>/run` 查看结果；中断后重新运行 `run/run.sh` 即可续跑。使用 `hive` 时调用留在你的网关上；使用 `claude` 或 `codex` 时，与这两个后端的其他调用一样，请求发往对应厂商。

hook 从不阻塞代理：不输出任何内容，总是以 0 退出，失败写入 `status.json`，Claude Code 在 60 秒后终止它。会话记录未变化时直接跳过，因此没有写入内容的一轮只需一次文件检查。它只读取主会话记录；子代理附属文件和分叉关系交给 `intent_aligner.corpus` 处理。不安装也可试用：`claude --plugin-dir /path/to/intent-aligner`。

## 测试

```bash
$PY -m pytest -q                            # 离线测试
INTENT_ALIGNER_LIVE=1 $PY -m pytest -q -k live   # 真实调用四个后端，会消耗 token；hive 需要网关上正在运行 deployment/local-model
```

没有构建语料时，语料相关的测试会跳过；没有设置 `INTENT_ALIGNER_LIVE=1` 时，真实调用的测试会跳过。CI 只运行离线测试。

## 许可证

Copyright (c) 2026 spikezz。

本项目的代码和文档采用 GNU Affero General Public License 第 3 版（仅此版本，SPDX：`AGPL-3.0-only`）。允许研究和商用；分发以及让用户通过网络与修改版交互时，须遵守许可证中的相应源码提供等义务。完整条款见 [LICENSE](LICENSE)。第三方组件保留[各自的许可证](intent_aligner/vendor/LICENSES.md)。
