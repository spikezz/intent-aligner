# intent-aligner（意图对齐器）

[English](README.md) · [中文](README.zh.md)

[![Intent Aligner 讲义（可交互，英文）](docs/public/pitch/cover.svg)](https://spikezz.github.io/intent-aligner/docs/public/pitch/)

意图对齐器由三部分组成：轨迹提取器、可视化，以及后续待定的部分。

轨迹提取器从一段对话的时间线开头开始，依次读取用户说的话、AI 对用户说的话、AI 写下的思考、系统规则和推送、AI 的工具调用和环境返回的结果，提取其中的意图、观测以及它们之间的关系。轨迹提取器已经实现的部分是：按时间顺序整理对话记录、对思考、工具操作和推送做第一级压缩、把系统规则和每次发言（用户消息或 AI 对用户说的一段话）按意图切成段落，以及按时间顺序处理各个单元。主循环登记整个会话有效的系统规则，单独保存系统消息，为发言、信号和工具操作确定 topic，按角色匹配意图，把工具调用的底层意图归入聚合并在聚合内去重，建立意图之间及意图与规则的关系，判断观测的影响（见下面“运行”的第 3 到 5 步）。合成示例见 `examples/standing.yaml` 和 `examples/topic.yaml`。通用设计说明见 [docs/public/architecture.md](docs/public/architecture.md)。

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

# 2. 取出第 3 步切分出的第 N 条用户消息（从 0 开始计数）
mkdir -p corpus/turns
$PY -m intent_aligner.turns corpus/merged/claude-demo.jsonl --index 0 --out corpus/turns/claude-demo-0.json

# 3. 把合并后的对话（Claude 或 Codex，按文件名前缀区分）整理成时间线，
#    每行一个条目，并打印各类条目的数量
mkdir -p corpus/units
$PY -m intent_aligner.units corpus/merged/claude-demo.jsonl --out corpus/units/claude-demo.jsonl
```

```bash
# 4. 并行压缩 AI 的思考、工具调用、工具结果和推送。
#    输出边跑边追加，中断后重跑会从断点继续。
OUT=corpus/results/claude-demo-qwen38
mkdir -p $OUT/extract
$PY -m intent_aligner.compress corpus/merged/claude-demo.jsonl \
    --backend hive --model deployment/local-model --workers 6 --out $OUT/digests.jsonl

# 5. 指针按时间顺序逐个走过单元，登记常驻规则，逐段切分发言，为普通单元选择 topic，
#    对照已有意图，把工具调用的底层意图归入聚合并在聚合内去重，建立意图之间的关系，判断观测的影响。
#    全程串行。输出边跑边追加，中断后重跑会从断点继续。
$PY -m intent_aligner.extract corpus/merged/claude-demo.jsonl \
    --digests $OUT/digests.jsonl --segments $OUT/segments.jsonl \
    --backend hive --model deployment/local-model --out $OUT/extract
```

第 4 步和第 5 步在回答通过校验后继续检查，连续两轮确认后结束。压缩每轮最多尝试 `compress.MAX_ATTEMPTS` 次。首轮没有合格回答时压缩报错，重跑时再试。检查轮用完重试次数或达到 10 个有效轮次仍未连续确认两次时，保留最后一个合格回答并登记复核。

第 4 步读取完整工具调用。检查提示词放不下时，调用摘要保留最后一个合格回答，记下 `review round has no room`。概括结果时可以缩短提示词中引用的调用，为结果留出空间。长结果、思考和操作轨迹逐段切分，每段为检查和重试预留空间。此前的概括最多占余下空间的四分之一，优先显示最近的几段，并注明省略段数。摘要文件保留各段的全部概括。

思考达到上限（`llm.HIVE_THINKING_BUDGET`）的回答照常校验和检查，合格回答登记复核。第 4 步在摘要的 `review_reason` 中记录原因。第 5 步把工具调用和观测的复核原因记进对应单元的 `capped_reviews`。思考没有自己的抽取单元，复核原因保留在摘要里。第 5 步把采用了待复核回答的单元标成 `needs_review`，原因写进 `run.log`。单元首轮没有合格回答时，失败原因记入 `review_reason`。

第 3 步输出的时间线条目有 `user_message`（用户正文，另存图片路径和转发信息）、`ai_text`（AI 对用户说的一段话）、`ai_thinking`（Claude 的可读思考块或 Codex 的推理摘要）、`system_rules`（系统规则的一节）、`user_signal`、`tool_call` 和 `observation`。用户消息和 AI 说的话都算发言，用同样的方式处理。系统规则没有 topic。规则 SEG 读取来源名称、标题路径、说话的一方、本节已处理和剩余的正文以及已处理各段的意图，没有 header 或图谱。规则节不开启对话轮次，处理规则时不带对话窗口，对话窗口也不显示规则。系统推送和任务通知各有独立的观测节点，不属于任何 topic。工具结果沿用调用的 topic。

思考提供上下文，不开启轮次，也不单独分配 topic、提取意图或建立节点。第 4 步把紧挨调用之前的思考和完整调用一起交给模型。同一条 Claude 消息中的并行调用共享这些思考，即使中间穿插了这些调用的结果。Codex 记录没有消息编号，推理摘要后连续出现多个调用时，只有第一个调用收到这段摘要。放不下时保留思考的末尾并注明。思考里写明调用目的就算明示。依据可以从思考和调用中按顺序摘录。调用依据取最早的顺序匹配。跨思考块的摘录每段各存一个地址。

用户信号包括中断、拒绝、批准和修改。用户改过编辑提议或计划再批准时，只生成一个修改信号。调用 A 提取修改意图，原调用所属聚合登记批准。单纯批准无需请求模型。提问工具的回答保留用户为每题添加的备注。

转发消息按发送者的原文分段、定位证据。每个 channel 标签单独形成一次发言，说话人标签注明渠道和发送者，回放详情可以展开原始封装。

切分发言时模型除了这次发言，还会看到各 topic 的图谱、系统消息和它之前 N 轮对话。一轮是一次发言，加上它之后、下一次发言之前的全部内容。窗口中，AI 的思考和推送不超过 600 个字符时显示原文，更长时显示第一级摘要。工具操作显示第一级摘要。放不下时，最早的一批工具操作和思考会换成一段概括。第 5 步之前必须先跑完第 4 步。

N 由第 5 步的 `--window-rounds` 设定，默认值是 2。回放从 `run.sh` 里的这条命令读这个值，命令里没有写时按默认值显示。

带上系统消息和各 topic 的图谱后，若连一轮对话都放不下，提取程序尝试在轮次边界切块。下一块继承常驻库，topic 和系统消息从空开始。规则 SEG、规则 B 和 S 都不会触发切块。段尾摘录不唯一时，只要求本轮重试从剩余正文开头抄起。SEG 重试耗尽或因窗口错误而失败时，剩下的文本成为一段 `needs_review: true`、意图为空的段落，切分和分配记录的 `review_reason` 保存最后一次反馈或窗口错误原文，原因也打印在标准错误里。

第 5 步在 `--out` 目录下写出以下文件。

- `assignments.jsonl` 每个单元一行，记录位置和 topic 编号。规则段和系统消息的 topic 固定为 null。T 分配失败的单元及相关工具结果的 topic 也为 null，并标记 `needs_review`。
- `standing.yaml` 保存全部规则、规则之间的边及原文段落。`system_messages.yaml` 按收到消息的顺序保存全部系统消息节点。
- `topics.yaml` 列出各 topic。`topics/<topic 编号>.yaml` 保存意图、聚合、观测、边、成对的工具调用和结果，以及段落。意图节点的 `actor` 标明用户、AI 或系统。系统消息发出的边及对应消息节点写入目标 topic 文件。每个文件还纳入本 topic 直接连到的规则，再沿规则之间的边双向纳入全部相连的规则。
- `topics/unassigned.yaml` 只保存 T 分配失败的单元及相关工具结果。
- `run.log` 记录新 topic、无意图的整次发言或整节规则的占位记录、`needs_review` 单元和采用了思考顶满回答的单元。
- `tool_compressions.jsonl` 记录窗口放不下时对较早一批工具操作和思考的压缩结果，较新的记录仍逐条显示。`evidence.jsonl` 将每条边的运行内证据编号映射到紧凑的地址。规则之间的依据指向 `standing.yaml` 的段落。

只有需要回答规则编号的两种调用读取常驻库。规则 B 判断当前意图是否已登记。C 之后的 S 判断本单元的意图或聚合执行了哪些规则。两者都按 6,000 token 分批，批内没有证据编号或展开阶段，单条超长规则独占一批。每批完成检查后再问下一批。后续规则 B 批次按意图原文列出此前的判断，只回答尚未匹配的意图。S 的回答带有规则编号，后续批次直接看到此前的回答原文。规则 B 有批次失败时会记录错误和未能登记的意图文本。

普通图谱调用及其检查和展开轮次在 `system_messages` 中单独列出已有的系统消息。topic 中的边可以从这些节点出发。指向规则的边及其证据不进入提示词。工具记录编号以 `X` 开头。有可展开内容时，模型先回答要展开的编号。同一请求内的重复编号只处理一次，下一轮显示展开内容和未展开的原因。已展开全部已知编号或连续两轮没有新增编号时结束，仍受 10 轮上限和重试次数限制。随后模型根据展开后的图谱完成任务。回放页里第一阶段的调用标作“第一阶段：展开证据”，标题里写着第几轮和这一轮要了哪些编号；每次调用的帧下面列出它的图谱展开了哪些边、各是第几轮要的，图谱面板把这些边画成橙色。中断后重跑时，第一个尚未写入记录的单元从头提问。

第 1 步完成后，`corpus/index.json` 会列出每个合并后的对话，包括成员 session、记录条数、丢弃的 fork 复制品数量，以及损坏的行。

第 2 步的 `turns` 按单元文件中的顺序选取一条 `user_message`，写出正文、来源、排队标记 `queued`、送达标记 `delivered`、图片路径和转发信息等字段。

### 结果目录和重跑

第 4、5 步的结果按“对话 + 模型”放在同一个目录 `corpus/results/<platform>-<seed>-<模型>/` 下：`digests.jsonl`、`segments.jsonl` 和 `extract/`，也就是上面命令里的 `$OUT`。

续跑要求 `assignments.jsonl` 每行带有 `format: system-messages-v1`。证据地址依赖条目在时间线中的位置，格式或时间线变化时请使用新结果目录。第 4、5 步重跑时从已经写出的结果继续，只补缺少的部分，所以结果齐全时重跑不调用模型。续跑不检查模型是否和之前相同，所以换模型时要换一个目录，否则同一份结果里会混着两个模型的回答。它发现对话或切分结果和 `assignments.jsonl` 对不上时会报错停止，这时也要换一个 `--out` 目录。要完全重跑，先把这个目录里的 `digests.jsonl`、`segments.jsonl` 和 `extract/` 移走。

只想重跑主循环时，只有时间线不变，才可以把 `digests.jsonl` 复制到新结果目录。如果生成摘要时提取器尚未读取 AI 思考，请在新目录重跑第 4 步。复用摘要时，请一起复制同一目录的 `calls.jsonl`，以便在回放中打开每次第一级压缩调用。

第 4 步在压缩结果旁、第 5 步在 `extract/` 下写 `calls.jsonl`。发出请求时记录开始事件，收到回答或遇到普通错误时记录结束事件，用同一个 `call_id` 配对。Ctrl-C 中断时只有开始事件，进程退出后回放显示「已中断」。事件记录调用种类、所属任务、时间及返回记录的位置。切分任务用发言 UUID 加起始字符位置定位，失败事件还记录原因。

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

展开「对话时间线」可按原顺序查看思考，包括最后一次行动之后的思考。工具调用和 AI 发言的详情显示之前的思考，超过 600 个字符时默认折叠。引用的依据在对应的原文或窗口摘要中高亮。

每一帧显示下面这些内容：

- 流程条标出当前阶段，主循环标到具体的调用（T、A、B、G、L、C、S、D）；点一个阶段或字母跳到下一次这一步的调用。
- 回放每一帧都从初始常驻库和 `assignments.jsonl` 重建已提交的各 topic 图谱、系统消息和常驻规则。有连接的系统消息画在所有 topic 外的「系统消息」框中，拼接时每块单独显示。没有连接的常驻规则和系统消息不画进图谱。图谱上方有两个勾选框，可以分别显示或隐藏常驻规则和系统消息。S 的回答被采纳时就显示对应的连接。已提交的单元只显示写入的连接，实时回放在单元重试时重新累计连接。回放和拼接把连接到 topic 的规则集中画在一个「常驻规则」框，每条只画一次。标题统计画出的节点和边，以及未连接的规则和系统消息数。展开图下的两个列表可查看当时全部规则和系统消息及其连接状态。图谱有改动时重新排版，没有改动时保持原来的排版。每个 topic 是一个虚线大框，框里一条边都没有的节点排在左边。这次调用 header 里的候选加粗；用户意图、AI 意图、系统意图、聚合和观测各有边框颜色和名称。系统意图标为常驻。已完成的意图和聚合整块涂满边框颜色、文字变成白色，右上角有绿底白字的“已完成”标记；待完成的在节点第一行写着“待完成”。聚合的观测和它所属的聚合之间画一条红色点线 `validates`，它不是存储里的边，而是观测节点的 `aggregate` 字段。图中还叠加了当前单元尚未登记的意图。topic 大框从上往下排，这次调用的其余框（当前单元的意图、回答等）从上往下叠在当前 topic 大框的右边，整叠和它底端对齐；调用 B、G、L 按顺序逐条回答的本单元意图画在“本单元的意图”框里，调用 L 可以匹配的已有底层意图也画出来。这次调用的回答（新意图、匹配、边、观测结果）画成绿色虚线框和绿色虚线边，B、G、L 的回答是从每条意图指向它相同或归入的节点的边，回答新建时，B 和 L 把那条意图本身标成绿色，G 指向一个写着新聚合标题的框，同一个新标题的意图指向同一个框；失败或被驳回的调用的回答也照样画出来，只是改成红色虚线；第一阶段要求看依据原文的边，本身改画成绿色虚线，标签写明要看的依据编号。节点第一行是编号和简短的身份，全文从第二行开始。点击节点或边显示全文（边的依据显示编号和原文），并列出改动过它的单元，点单元跳到它提交记录的那一帧；模型回答和写入记录里加引号的节点编号也可以点，点了在图谱里选中那个节点；节点可以拖动，页面会记住拖动后的位置。镜头自动跟随这一帧的对焦：对焦的是这次调用的回答和 header 里当前单元的意图；本单元的改动在提交的那一帧对焦。对焦的节点和边外面有一圈淡蓝色光晕，镜头里只是作为邻居出现的节点没有光晕。对焦的节点自动展开全文，它们和邻居以外的元素变淡；镜头移到视野是原大小 1.4 倍的缩放，这样对焦时能同时看到周围的节点；放不下时从左到右分几站依次看，太高的节点从顶部往下读，自动播放在这一帧停留到文字读完为止（最多 4 秒）。自动播放时，图谱从这一帧的第一拍起就画成这一帧结束时的样子，所以每帧只排版一次，镜头也只移动一次。没有对焦的帧镜头不动。新出现的节点淡入，新出现的实线边从起点画到终点。系统设置了减少动态效果时，镜头直接跳到位，不做动画。滚轮缩放、拖动空白处或拖动节点后镜头交给你，按 F 恢复跟随；O 看全图，Tab / Shift+Tab 在对焦的节点之间切换，Enter 展开或收起选中的节点，Backspace 回到上一个镜头位置；这些键只在图谱出现在屏幕上时生效。左下角小地图显示全图、镜头这一帧的各站和当前视野，点小地图跳到那里。手动展开或收起的节点在之后的帧和实时更新后保持原样。全屏时图谱占满控制栏和当前调用框之间的空间，当前调用框固定在底部。双击一个节点，图谱以它为中心重排：它单独在最左边一列并保持选中，直接相连的节点排在右边第一列，它们的邻居再往右一列，依此类推；同一列节点之间的边向右弯出去绕过中间的节点，所以没有任何边会压到中心节点和它的连线。页面记住这个中心节点，“重新自动排版”恢复分层排版。
- 当前任务的原文：抽取单元的全文和它所属的 topic，或者发言里正在切分的那一段。
- 发给端点的请求：请求行里的设置、system 和提示词。提示词里源码写死的文字和随任务变化的文字用不同底色区分，重问时附上的反馈另外标出来。帧标题下面写明窗口实际放进了哪几轮，点一轮跳到主循环处理那一轮的第一个单元；旁边可以展开上下文窗口的规则，这段说明由页面从源码常量和 docstring 生成，不发给模型。
- 模型的回答、推理、用量和 schema。
- 代码对这个调用的校验规则和重问时追加的反馈，这些都是生成页面时从源码里读出来的；还有这次调用是第几次尝试（可以跳到同一个问题的上一次尝试和重问的下一次尝试）、检查轮次和发现的问题、回答被接受、后来被修改或被驳回的情况，以及写入的文件、needs_review 和 run.log 的行。
- token 统计，分三个标签页：思考 token、完整上下文 token（提示词 + 思考 + 回答）和提示词 token。有用量记录的调用全部计入，包括重试和重问前放弃的轮次。回答轮和检查轮分别标注。每页有两张图：一张按 header 里图谱的节点数加边数排开，一张按数值从小到大排列；完整上下文的柱子分三段，思考 token 页的红色虚线是请求里设的思考上限，运行中途换过上限时只画最高的那个。每次调用是否顶满按它自己请求里的上限判断，判定线和 `llm.py` 相同（上限减去 `llm.HIVE_CAPPED_MARGIN`），悬浮提示显示这次调用自己的上限；表格里“思考顶到自己请求的上限”一列只数计入统计的调用。图上可以按调用种类筛选，点一个点或一根柱子跳到那次调用；柱状图可以横向缩放：+、−、Home 按钮，Ctrl+滚轮以光标处为中心缩放，滚轮或按住拖动左右平移。
- 最后一帧把已提交的完整图谱缩放到画面内，并隐藏调用的细节。如果上下文装满了，这一帧会写明哪些单元移到了下一块，以及下一块在哪个目录。实时回放在本块的所有单元都有记录之后才加上这一帧。

依赖图按轮次画出全部任务。被标成 needs_review 的抽取单元里，没有发给模型的步骤用红色字母显示：`G✗` 表示这一步在路线上但没有发出去，`L?` 表示这一步要不要走取决于没有拿到的模型回答。第一层压缩用方块表示工具调用，圆点表示结果、推送和思考，分段压缩时标出段数；第一层压缩和主循环之间画一条屏障，写明 compress 命令结束后才运行 extract；同一轮发言切出的段落连成一条链；抽取单元画成一条链，每个单元标出它的调用序列，并高亮当前调用。页面顶部的表按阶段统计真实的调用次数、重试、驳回和失败，以及 `needs_review` 的任务数；点表里的数字跳到下一个符合条件的帧。`needs_review` 的任务在依赖图和时间条上用单独的颜色标出，这个任务的每一帧顶部都写明原因。

`calls.jsonl` 按同一个调用 ID 配对请求发出和返回事件，回放按它找到每次调用；还没有写出调用记录的新运行显示为零次调用。运行用 `--digests` 或 `--segments` 读另一个结果目录的文件时，回放也从那个目录的 `calls.jsonl`（切分是 `extract/calls.jsonl` 里的 segment 调用）取出对应的调用记录，并标明它们来自哪个目录。同一个问题从头再问时，即使对话窗口变了，回放也会将上次的展开、回答和检查轮次全部标为未保留。同一单元的不同批次和聚合各自独立。重跑的调用排在所属单元原有调用的后面。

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

## Claude Code 插件

先安装 [uv](https://docs.astral.sh/uv/)。首次使用时，uv 会根据 `uv.lock` 准备插件环境。

```bash
claude plugin marketplace add spikezz/intent-aligner
claude plugin install intent-aligner@intent-aligner
```

也可以用 `claude --plugin-dir /path/to/intent-aligner` 免安装试用。在 Claude Code 中运行 `/plugin configure intent-aligner@intent-aligner` 即可修改选项。

每轮结束（`Stop`）和会话结束（`SessionEnd`）时，hook 都会启动一个独立的后台进程。两个事件都无需等待切分或构图完成。在 `SessionEnd` 时，shell 优先用 `setsid` 在新会话中启动 uv。没有 `setsid` 时改用 `nohup` 忽略挂断信号，但在后台进程脱离之前，uv 仍属于 hook 的进程组。hook、后台进程和构图命令都使用 Python 隔离模式（`-I`），避免从当前打开的仓库或 `PYTHONPATH` 导入模块。

后台进程离线合并主会话记录并切分成处理单元，期间不调用模型，也不发送遥测。只有会话文件的字节数、修改时间和切分器摘要都与 `status.json` 中的成功记录一致时，才复用切分结果。后台进程根据已安装的 `intent_aligner` 包内的 Python 和 YAML 文件计算摘要。如果最后一行不完整，后台进程最多等待两秒，等到换行符或完整的 JSON 值就开始切分。超时后仍会尝试从已有内容中恢复记录。要处理子代理的附属记录和相关分叉，请用 `intent_aligner.corpus`。

### 会话文件和错误提示

结果保存在 `~/.claude/state/intent-aligner/<session-id>/`，直到你手动删除。设置 `INTENT_ALIGNER_STATE` 可更改会话目录的上级目录。在 POSIX 系统上，只有你的用户账号能读取这些文件（文件权限 `0600`，目录权限 `0700`）。

- `claude-<session-id>.jsonl` 保存合并后的会话记录，`units.jsonl` 保存处理单元。
- `status.json` 记录最近一次切分的结果，包括各类单元数、损坏行数和恢复的记录数。`worker.log` 保存后台进程的输出。hook 会先确认能写入文件，再启动后台进程，所以磁盘写满时会在 Stop 时提示。
- `build.json` 记录最近一次自动构图的目录、状态和退出码。构图命令的输出保存在该次运行的 `run.log` 中。

切分或构图失败时，Claude Code 会在该会话的**下一次 Stop 提示一次**，附上状态文件路径和已知的 Claude Code 版本。如果后台进程正忙，提示会顺延。错误内容发生变化时会再次提示，成功后会清除上次错误。如果 Stop 发现状态文件无效，会将其重命名为 `status.json.invalid` 或 `build.json.invalid`，并提示一次保存路径。后台进程会忽略无效的状态文件。报告错误时遇到问题也不会阻止记录会话。

如果 hook 在 Stop 时无法启动，Claude Code 会立即提示。请确认已安装 uv，并在插件目录中运行 `uv sync --frozen --no-dev` 查看原因。

### 可选的意图图构建

将 `INTENT_ALIGNER_BACKEND` 留空即可只做离线记录。要在 `SessionEnd` 时构图，可选择 `hive`、`claude` 或 `codex`。Hive 向你的网关发送请求，默认使用 `deployment/local-model`。Claude 和 Codex 向各自的厂商发送请求，必须设置 `INTENT_ALIGNER_MODEL`。

每次构图都使用会话目录内 `runs/<backend>-<sanitized-model>-<hash>-<cutter>/` 目录中的快照。哈希取 SHA-256 的前 12 个十六进制字符，输入依次为后端名、一个空字节、原始模型名、一个空字节和合并后的会话记录字节。目录名的最后一段是切分器摘要的前 12 位，因此构图不会沿用其他切分器的结果，旧目录的 `run.sh` 也会停止。插件更新后，即使会话没有变化，下一次 `SessionEnd` 也会重新构图并再次调用模型。同一会话的构图任务会依次执行，期间仍可切分新一轮的记录。在 POSIX 系统上，即使后台进程被杀死，执行构图的 shell 仍会持有构图锁。其他构图任务会等到锁释放，Stop 也会在锁释放后才提示中断。

运行目录里有 `run.sh`、快照、摘要和分段结果，`extract/` 保存意图图，`llm-home/` 保存模型调用记录。将 `RUN` 设为 `build.json` 中记录的目录，用 `"$PY" -P -m intent_aligner.replay "$RUN"` 查看回放。**仅在该会话没有构图任务运行时**，才可用 `bash "$RUN/run.sh"` 手动续跑压缩和提取。手动运行不经过自动构图的锁，也不会更新 `build.json`。

## 测试

```bash
$PY -m pytest -q                            # 离线测试
INTENT_ALIGNER_LIVE=1 $PY -m pytest -q -k live   # 真实调用四个后端，会消耗 token；hive 需要网关上正在运行 deployment/local-model
```

没有构建语料时，语料相关的测试会跳过；没有设置 `INTENT_ALIGNER_LIVE=1` 时，真实调用的测试会跳过。CI 只运行离线测试。

## 许可证

Copyright (c) 2026 spikezz。

本项目的代码和文档采用 GNU Affero General Public License 第 3 版（仅此版本，SPDX：`AGPL-3.0-only`）。允许研究和商用；分发以及让用户通过网络与修改版交互时，须遵守许可证中的相应源码提供等义务。完整条款见 [LICENSE](LICENSE)。第三方组件保留[各自的许可证](intent_aligner/vendor/LICENSES.md)。
