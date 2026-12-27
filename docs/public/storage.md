# Topic 存储

`intent_aligner.store` 中的 Pydantic 模型定义实际格式；[合成示例](../../examples/topic.yaml)用于校验读写往返。
所有来源路径相对于仓库根目录。真实 topic 文件写入本地结果目录。

## 文件结构

- `meta.topic`：topic 编号；未归属文件使用 null。
- `meta.graph.nodes`：以节点编号为键，存储意图、聚合及观测。
- `meta.graph.edges`：节点之间的关系、来源段落及证据。一端是聚合、由这个聚合后来的某一步工具调用确立的边，还用 `via` 列出那一步的底层意图，说明这条边说的是那一步，不是整个聚合。
- `meta.tool_intents`：每个聚合内的底层工具意图。
- `meta.tool_pairs`：成对存放工具调用及其结果概括。
- `spans`：时间线上的段落，记录来源、字符范围、原文及意图引用。

## 节点和关系

意图节点 `intent` 带 `actor`（`user`、`ai` 或 `system`）及 `label`。系统规则常驻，永远不会完成。用户和 AI 说出来就已经做成的意图（告知、说明、建议、汇报、提问）另带 `done_when_said: true`。
工具聚合 `aggregate` 表示一组操作的目的。`approved_tool_use_ids` 按批准顺序列出调用编号，包含用户修改后批准的调用。即使修改意图归入其他 topic，批准仍记在原调用的聚合上。`aggregate_observation` 记录该聚合的最新结果。
每条推送都有独立的 `observation`，即使没有边也写入图谱。`origin` 是 `system` 或 `task_notification`，`source.uuid` 指向原记录，`label` 保存 D 的摘要。失败时用第一级摘要并标记 `needs_review`。处理失败的工具结果也保留为独立观测，来源带 `tool_use_id`，归入 `system`。

| 关系 | 含义 |
|---|---|
| serves | 一个意图直接服务于另一个意图 |
| satisfies | 观测表明某个意图已达成 |
| blocks | 观测表明某个意图受阻 |
| triggers | 观测引出一个意图 |
| responds | 用户和 AI 的意图之间的回应 |

聚合也属于图谱中的意图。聚合观测通过 `aggregate` 指向所属聚合，该关联不存成普通边。
`satisfies` 和 `blocks` 的目标只允许用户意图、AI 意图和聚合。`satisfies` 指向的这些节点和带 `done_when_said` 的用户或 AI 意图被视为已完成。边保留 `evidence`，有对应段落时还记录 `span`。

## 证据地址

图谱边和段落意图的 `evidence` 是按摘录顺序排列的数组。每一段写作 `[时间线下标, 来源, 起点, 终点]`。下标和字符偏移从 0 开始，字符按 Unicode 码点计数，包含起点，排除终点。

| 来源 | 字符区间对应的文本 |
|---|---|
| `r` | 该条记录的原文。发言以整条正文为基准，规则以该节正文为基准，工具调用以管线渲染的调用文本为基准。 |
| `d` | 工具调用、工具结果或推送的第一级摘要。工具记录按 `tool_use_id` 查找，推送按 UUID 查找。短推送即使与原文相同也使用 `d`。 |
| `c` | `tool_compressions.jsonl` 中从该下标开始的一段窗口概括。 |

例如 `[[57,"d",10,14],[58,"r",0,3]]` 从两个来源取出片段，以 `…` 连接。提取输出的 `evidence.jsonl` 将运行内的展开编号（如 `E001`）映射到地址数组。相同地址共用编号，来自不同位置的相同文字各有自己的地址。

## 来源和段落

段落类型是 `user_text`、`ai_text`、`system_text`、`tool_calls` 或 `user_signal`。
切分后的 `user_signal.signal` 取值为 `interrupt`、`rejection`、`approval` 或 `correction`。修改信号通过 `tool_use_id` 指向原调用，`text` 保存改动内容。同一决定只产生一次信号。提问工具的答案和备注写进 `user_message.body`，缺少选项时回答行留空。

转发的 `user_message` 仍属于用户。`relay.via` 保留渠道的原始 `source` 或 `bridge`，`relay.sender` 依次取 `user`、`user_id`、`sender_id`，缺失时为空。`relay.envelope` 原样保存 `channel` 起始标签或整个 `bridge_context` 块。普通消息的 `relay` 为空。`image_path` 加入 `images`。分段字符位置以去掉封装后的正文为准，封装不参与证据定位。

来源包含合并文件、会话编号、时间戳，以及消息编号或工具调用编号。
规则段的 `source` 还保存文件路径、技能名或风格名 `name` 和标题路径 `heading`（以 ` / ` 分隔，首个标题之前为空）。规则键在原记录 UUID 后追加 `#rule-N`，N 从 1 开始，在整条记录内按去重前的顺序编号。同一记录的第二条及后续推送追加 `#push-N`，第二条及后续发言追加 `#speech-N`。无 UUID 的记录按类型、会话和原文件行号定位。损坏行另带文件标识。按键回查原记录时移除这些后缀。
发言和规则段落的 `chars` 使用左闭右开的字符区间；意图引用记录证据、是否明示及推断说明。
成功切分的段落可以有空的 `intents`。整次发言或整节规则只有一段且没有意图时，`assignments.jsonl` 中的 `placeholder` 为真，topic 文件保留这段原文。未能定位结尾的段落标记为 `needs_review`。
每次发言或每节规则的字符区间必须连续覆盖全文。原文、来源编号和证据都可能包含个人信息，不应作为公开样例。
