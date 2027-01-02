# Topic、常驻规则和系统消息存储

`intent_aligner.store` 中的 Pydantic 模型定义实际格式。合成示例见 [topic 文件](../../examples/topic.yaml)和[常驻库](../../examples/standing.yaml)。
所有来源路径相对于仓库根目录。真实 topic 文件写入本地结果目录。

## 常驻库

`standing.yaml` 位于提取输出目录。`graph.nodes` 按登记顺序保存系统意图，从 `R001` 开始独立编号。`graph.edges` 保存规则之间的 `serves` 边，由具体规则指向它细化的规则。`spans` 按顺序保存 `RS001` 起的 `system_text` 段落，包含原文、来源、标题路径、字符范围和意图引用。读取时校验编号、角色、段落、边和证据。规则不属于任何 topic。

## 系统消息

`system_messages.yaml` 和 `standing.yaml` 位于同一目录。文件只有一个 `nodes` 字段，按收到消息的顺序保存全部系统消息，包括没有边的消息。每条消息对应一个 `observation` 节点，和工具结果共用从 `O001` 开始的编号。节点的 `origin` 是 `system` 或 `task_notification`，`source.uuid` 指向原记录，`label` 保存 D 的摘要。D 失败时保留第一级摘要并标记 `needs_review`。

系统消息不属于任何 topic。从系统消息出发的 `satisfies`、`blocks` 和 `triggers` 边保存在目标节点所属的 topic 中。同一条消息可以连到多个 topic。指向常驻规则的 topic 边保存在起点所属的 topic 中。

## Topic 文件结构

用户和 AI 的意图从 `I001` 开始编号。每个文件都包含图中每条边的两个端点。写出文件时，纳入连到本 topic 的系统消息节点。从本 topic 的规则链接出发，沿规则边双向纳入全部相连的规则和这些规则之间的边。规则原文段落只保存在常驻库。回放和拼接把系统消息画在 topic 框外。

- `meta.topic` 保存 topic 编号。`topics/unassigned.yaml` 的编号为 null，只收录 T 分配失败的单元和这些工具调用的结果。
- `meta.graph.nodes`：以节点编号为键，存储意图、聚合及观测。
- `meta.graph.edges`：节点之间的关系、来源段落及证据。一端是聚合、由这个聚合后来的某一步工具调用确立的边，还用 `via` 列出那一步的底层意图，说明这条边说的是那一步，不是整个聚合。
- `meta.tool_intents`：每个聚合内的底层工具意图。
- `meta.tool_pairs`：成对存放工具调用及其结果概括。
- `spans`：时间线上的段落，记录来源、字符范围、原文及意图引用。

## 节点和关系

意图节点 `intent` 带 `actor`（`user`、`ai` 或 `system`）及 `label`。系统规则常驻，永远不会完成。用户和 AI 说出来就已经做成的意图（告知、说明、建议、汇报、提问）另带 `done_when_said: true`。
工具聚合 `aggregate` 表示一组操作的目的。`approved_tool_use_ids` 按批准顺序列出调用编号，包含用户修改后批准的调用。即使修改意图归入其他 topic，批准仍记在原调用的聚合上。`aggregate_observation` 记录该聚合的最新结果。
处理失败的工具结果在调用所属的 topic 中保留为独立的 `observation`。这类节点的 `origin` 也写作 `system`，可通过 `source.tool_use_id` 区分工具结果和系统消息。

| 关系 | 含义 |
|---|---|
| serves | 一个意图直接服务于另一个意图 |
| satisfies | 观测表明某个意图已达成 |
| blocks | 观测表明某个意图受阻 |
| triggers | 观测引出一个意图 |
| responds | 用户和 AI 的意图之间的回应 |

写入存储和读取 topic 文件时都校验引用。段落引用的意图必须在本 topic 中，发出者与段落一致，工具调用只引用底层工具意图。边的两端必须存在。只有观测可以发出 `triggers`、`satisfies` 和 `blocks`，观测不能作为边的目标。聚合也属于图谱中的意图。聚合观测通过 `aggregate` 指向所属聚合，该关联不存成普通边。
只有 `serves` 可以涉及规则，起点为用户意图、AI 意图、工具聚合或另一条规则，终点为规则。`satisfies` 和 `blocks` 的目标只允许用户意图、AI 意图和聚合。`satisfies` 指向的这些节点和带 `done_when_said` 的用户或 AI 意图被视为已完成。边保留 `evidence`，有对应段落时还记录 `span`。

## 证据地址

图谱边和段落意图的 `evidence` 是按摘录顺序排列的数组。每一段写作 `[下标, 来源, 起点, 终点]`。除 `s` 使用常驻库段落下标外，其余使用时间线下标。下标和字符偏移从 0 开始，字符按 Unicode 码点计数，包含起点，排除终点。

| 来源 | 字符区间对应的文本 |
|---|---|
| `s` | `standing.yaml` 中 `spans` 对应段落的 `text`。登记规则时将该节原文地址换算到段内，切块后仍能直接读取规则之间的证据。 |
| `r` | 该条记录的原文。发言以整条正文为基准，规则以该节正文为基准，思考以单个条目的全文为基准，工具调用以管线渲染的调用文本为基准。 |
| `d` | 工具调用、工具结果、推送或思考的第一级摘要。工具记录按 `tool_use_id` 查找，推送和思考分别按条目键查找。窗口中的短推送和短思考即使与原文相同也使用 `d`。 |
| `c` | `tool_compressions.jsonl` 中从该下标开始的一段窗口概括。 |

例如 `[[57,"d",10,14],[58,"r",0,3]]` 从两个来源取出片段，以 `…` 连接。提取输出的 `evidence.jsonl` 将运行内的展开编号（如 `E001`）映射到地址数组。相同地址共用编号，来自不同位置的相同文字各有自己的地址。

## 思考和调用

`ai_thinking` 占一个时间线下标，保存 `source` 和原文 `text`。`digests.jsonl` 中对应的 `thinking` 记录以 `uuid` 为键，`summaries` 保存原文或逐块摘要。思考本身没有分配记录或段落。

Claude 同一条记录里第一块思考沿用记录 UUID，后续各块追加 `#thinking-N`，从 2 开始。思考和工具调用的 `message_id` 标明它们所属的 AI 消息。工具结果通过 `tool_use_id` 找到对应的调用。Codex 的思考和调用没有 `message_id`。推理摘要使用响应条目的 ID。没有 ID 时用会话编号和 `ordinal`，没有 `ordinal` 时用会话编号、来源文件和行号。

调用摘要的 `thinking_start` 是各块思考用两个换行符连接后，产生所保留回答的提示词略过的开头字符数。后续检查放不下时保留该偏移，`review_reason` 记录 `review round has no room`。调用意图引用思考时，证据地址指向相应思考块的 `r`，偏移从该块原文开头计算。跨块摘录按空行分段，每段各存一个地址。能在单一来源中找到的完整摘录只存一个地址。引用调用时，地址指向调用自身的 `r`。时间线变化会改变下标，须在新目录中重新生成摘要、切分和分配记录。

工具结果、推送和思考的 `summaries` 按原文顺序保留全部分段概括。后续提示词可以省略较早的概括，存储中的列表仍然完整。

## 来源和段落

段落类型是 `user_text`、`ai_text`、`system_text`、`tool_calls` 或 `user_signal`。
切分后的 `user_signal.signal` 取值为 `interrupt`、`rejection`、`approval` 或 `correction`。修改信号通过 `tool_use_id` 指向原调用，`text` 保存改动内容。同一决定只产生一次信号。提问工具的答案和备注写进 `user_message.body`，缺少选项时回答行留空。

Claude Code 的 `interruptedByCancel` 为真时，中断信号带有 `interrupted_by_cancel: true`。工具结果和中断标记记录同一次取消时，只保留带调用编号的信号。用户记录中的 `ownNote` 和 `acceptedSuggestion` 布尔值分别保存在切分条目的 `source.own_note` 和 `source.accepted_suggestion` 中。这两个标记不改变正文、发言者或送达状态。

Claude Code 的 `toolCallEnded` 保存在 `source.tool_call_ended` 中。`stopped_during_run` 表示工具在执行中停止，切分器把它记为用户中断。`stopped_before_run` 表示工具在执行前停止。用户停止一批并行调用时，只产生一个中断信号，它属于正在执行的调用。如果当时没有调用在执行，它属于第一个被停止的调用。同一批里尚未执行的调用带有 `user-rejected`，但没有个人拒绝标记，也没有拒绝决定，切分器把它们的结果保留为系统观测。调用在停止之前可能已获自动批准或用户批准，所以批准决定不影响这项判断。用户拒绝调用而没有写任何文字时，Claude Code 会结束这一轮，并在后面写一条中断标记。切分器只保留一个拒绝信号，中断标记和同一批里随之关闭的调用不再产生信号。用户拒绝时写了文字，或者选择先澄清问题，这一轮会继续，所以之后的中断标记是另一次操作，单独计数。来源为 `user_abort` 的拒绝决定表示用户中止了权限提示。它单独出现时记为拒绝。如果同一批里还有被停止的调用，这次操作只产生一个中断信号。如果记录明确表明用户单独拒绝了某个调用，即使同一批里有调用被停止，切分器也保留这个拒绝信号。如果记录里有拒绝决定，切分器按决定来源区分用户拒绝和自动拒绝。如果 `toolDenialByPerson` 明确为 `false`，并且没有来自用户的拒绝决定，`user-rejected` 不算用户拒绝，切分器只保留工具结果。其他在执行前停止的调用保留为系统观测。

Claude Code 用户记录中的 `joinedNoticeLengths`、`joinedNoticeOwn` 和 `joinedNoticeRunIds` 分别保存在 `source.joined_notice_lengths`、`source.joined_notice_own` 和 `source.joined_notice_run_ids` 中。每个列表保留原顺序。切分器不根据这些列表拆分正文或判断发言者。这些列表的元素类型不符、长度不一致，或者出现在非任务通知的消息上时，切分器报错。

转发的 `user_message` 仍属于用户。`relay.via` 保留渠道的原始 `source`、`bridge` 或 `coordinator`，`relay.sender` 依次取 `user`、`user_id`、`sender_id`，缺失时为空。`relay.envelope` 原样保存 `channel` 起始标签或整个 `bridge_context` 块，协调器直接转发时为空字符串。普通消息的 `relay` 为空。`image_path` 加入 `images`。分段字符位置以去掉封装后的正文为准，封装不参与证据定位。

来源包含合并文件、会话编号、时间戳，以及消息编号或工具调用编号。
规则段的 `source` 还保存文件路径、技能名或风格名 `name` 和标题路径 `heading`（以 ` / ` 分隔，首个标题之前为空）。规则键在原记录 UUID 后追加 `#rule-N`，N 从 1 开始，在整条记录内按去重前的顺序编号。同一记录的第二条及后续推送追加 `#push-N`，第二条及后续发言追加 `#speech-N`。无 UUID 的 Claude 记录按类型、会话和原文件行号定位。同一行首个对象沿用原键，后续对象追加从 1 开始的行内序号。合并时用 `_merge.part` 保存非零序号。损坏行另带文件标识。按键回查原记录时移除这些后缀。
发言和规则段落的 `chars` 使用左闭右开的字符区间；意图引用记录证据、是否明示及推断说明。
成功切分的段落可以有空的 `intents`。整次发言或整节规则只有一段且没有意图时，`assignments.jsonl` 中的 `placeholder` 为真，发言原文保存在 topic 文件，规则原文保存在常驻库。切分因定位或窗口错误失败时，切分、分配和段落记录都标记为 `needs_review`。`segments.jsonl` 中该段的 `review_reason` 保存最后一次反馈或窗口错误原文。分配记录保留同一原因。分配记录的 `review_reason` 也写入 `run.log`。
每次发言或每节规则的字符区间必须连续覆盖全文。原文、来源编号和证据都可能包含个人信息，不应作为公开样例。


## 检查点和派生文件

- `segments.jsonl` 可分多行记录同一正文。区间从 0 开始，连续、非空、止于正文内，文本逐字匹配对应区间。只有空正文可以对应空列表。运行中允许只切出前缀。
- `assignments.jsonl` 按单元顺序记录类型、来源编号、工具编号和字符范围。每行须带有 `format: system-messages-v1`。旧格式须换用新的输出目录。分配、切分、窗口概括记录拒绝未知字段。
- `system_segment` 和系统消息的 `topic`、`new_title` 固定为 null，`attempts` 为 0。规则 B 有批次失败时，`review_reason` 列出错误和未能登记的意图文本。系统消息的 `observations` 恰好有一个节点，成功时可以有边。其他单元的 null topic 表示分配失败或跟随分配失败的调用，不能有边。
- 工具结果按聚合更新观测，失败时保留一个待复核的独立观测。发言、规则、信号和调用没有观测。续跑按顺序回放分配记录，重建常驻库、系统消息和各 topic。
- 提取每提交一个单元和每次成功结束时，都从当前存储重写 `standing.yaml`、`system_messages.yaml`、`topics.yaml`、topic 文件和 `evidence.jsonl`。即使检查点包含全部单元，续跑也会恢复这些文件。日志可由分配记录重建。
- 自动切块保留输入文件，在 `after-cut/cut.json` 记录下一块首条发言在本块输入中的下标和编号。同目录保存移走的分配记录和移出本块的 topic 文件。本块的 `system_messages.yaml` 只保留切点前的系统消息。下一块的系统消息从空开始。下一块的 `part.json` 记录语料行范围和首条待处理发言。同目录的 `standing-start.yaml` 保存切点前的常驻库，作为下一块提取、续跑、回放及拼接的初始状态。
