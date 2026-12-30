"""The main loop of trajectory extraction: the pointer, call T, the intents and the stores.

The pointer visits user and AI speech and standing system rules one segment at
a time. Call T picks a topic for acting units. Tool results inherit their call's
topic. Rules and system messages each have a separate store outside the topics.

A unit on the intent path then gets its intents: a text segment's from segmentation,
a tool call's from level-1 compression, an interruption, rejection or correction's
from call A. Approvals inherit the call's topic without a model request. Call B matches
intents against the registry entries of the same actor; call G files each tool-call intent under
an aggregate, the only form tool calls take in the graph, and call L matches it
against that aggregate's tool-call intents, so a repeated one keeps its id. The code gives new nodes
global ids. Rule spans go into the standing store, all other spans into topic stores.
Call C links the acting unit's intents to topic nodes and system messages. Call S links them to
standing rules. Rules skip both. An observation goes to call D. A tool result is paired with its call outside the graph and updates the observation
node of the call's aggregate, one node per aggregate. Every pushed observation gets a node, with or without edges.
Call D judges outcomes only for non-standing intents and aggregates.

AI thinking, tool work and pushed observations enter the window as level-1 digests. When a
prompt would not fit, the oldest tool records of the window become one passage, batch by
batch until it fits, so the newer records stay one by one. Call G alone also sees what
follows its unit (window.render_following), because an aggregate names what a run of
operations adds up to.

A run writes these files under --out:

    assignments.jsonl      one line per unit in pointer order: its topic and its intents
                           with their ids; a rerun resumes after the last line
    tool_compressions.jsonl  one line per passage that replaced tool records of the window
    standing.yaml          all registered rules, their spans and links to each other
    system_messages.yaml   system messages in arrival order
    topics.yaml            the topic list (format in docs/public/storage.md)
    topics/<id>.yaml       one store per topic; topics/unassigned.yaml for failed assignments
    run.log                new topics, intentless speeches or rule sections and needs_review units

topics.yaml and the stores are rebuilt from assignments.jsonl and the standing
registry at the start of the part. System messages stay in their own part.

Usage: python -m intent_aligner.extract MERGED.jsonl --digests DIGESTS.jsonl
           --segments SEGMENTS.jsonl --backend codex --model gpt-6.1-sol
           [--window-rounds 2] --out DIR
The digests (intent_aligner.compress) must cover the whole conversation. The main loop
cuts each speech or rule section when it reaches it and appends to --segments.

When the graph leaves no room for even one round, the rest of the session becomes a new
part (intent_aligner.parts) with the standing rules and fresh topics. It goes next to the --out
directory's parent, as part-1 -> part-1.1, and runs there in the same process, with its
own extract/ and segments.jsonl and the same digests.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from functools import partial
from itertools import chain
from pathlib import Path
from typing import Any, Literal

import attrs
import yaml
from pydantic import BaseModel, ConfigDict, Field

from intent_aligner.compress import (
    ROUND_SYSTEM_PROMPT,
    SUMMARY_SCHEMA,
    summarize_trajectory,
)
from intent_aligner.evidence import Address, Pointers, SourceText, locate_quote
from intent_aligner.expand import (
    EVIDENCE_NOTE,
    NEED_SCHEMA,
    RECORD_CHARS,
    answer_prompt,
    expand,
    expansion_prompt,
)
from intent_aligner.hook import check_build_cutter
from intent_aligner.intent import (
    DONE_WHEN_SAID_RULE,
    STATED_INTENT_SCHEMA,
    Intent,
    StatedIntent,
    stray_evidence,
)
from intent_aligner.llm import (
    CALL_SUBJECT,
    CALLS_FILE,
    Ask,
    CallLog,
    asker,
    qwen_tokens,
)
from intent_aligner.parts import (
    initial_standing,
    next_part_dir,
    record_line,
    unit_start,
    write_part,
)
from intent_aligner.saved_run import (
    CUT_FILE,
    Assignment,
    Cut,
    NewAggregateObservation,
    NewObservation,
    SavedRunMismatch,
    TextSegment,
    Unit,
    UnitIntent,
    UnitRef,
    _Step,
    block_stop,
    load_assignments,
    load_compressions,
    load_segments,
    paired,
    require_complete,
    unit_ref,
    walk_so_far,
)
from intent_aligner.segment import (
    EXPANSION_PROMPT as SEGMENT_EXPANSION_PROMPT,
)
from intent_aligner.segment import (
    RULE_SYSTEM_PROMPT as RULE_SEGMENT_SYSTEM_PROMPT,
)
from intent_aligner.segment import (
    SCHEMA as SEGMENT_SCHEMA,
)
from intent_aligner.segment import (
    SYSTEM_PROMPT as SEGMENT_SYSTEM_PROMPT,
)
from intent_aligner.segment import (
    MessageSegments,
    Segment,
    build_prompt,
    message_window,
    next_segment,
    review_segment,
)
from intent_aligner.settle import Reviewable, Settled, append_tail
from intent_aligner.store import (
    EVIDENCE_FILE,
    STANDING_FILE,
    STORE_HEADER,
    UNASSIGNED_FILE,
    AggregateNode,
    AggregateObservationNode,
    Edge,
    Graph,
    IntentNode,
    ObservationNode,
    SpanIntent,
    Stores,
    completed,
    graph_with_status,
    write_evidence,
    write_stores,
)
from intent_aligner.units import (
    SPEAKER_NAMES,
    Actor,
    AIThinking,
    Item,
    Observation,
    Segmentable,
    Speech,
    SystemRules,
    ToolCall,
    UserSignal,
    conversation_units,
    speaker_label,
)
from intent_aligner.window import (
    COMPRESSION_BATCH,
    DEFAULT_WINDOW_ROUNDS,
    PROMPT_BUDGET,
    TOOL_WINDOW_DESCRIPTION,
    CallDigest,
    Count,
    Digests,
    FixedWindowError,
    ToolCompression,
    WindowError,
    call_sources,
    covering,
    displayed_source,
    is_tool_record,
    load_digests,
    raw_text,
    render_following,
    round_entry,
    round_start,
    window_reach,
    window_rounds,
    window_sources,
    window_start,
    window_text,
)

T_ATTEMPTS = 2
CALL_ATTEMPTS = 3
STANDING_ROOM = 6_000
NEW = "NEW"

_T_TASK = "判断对话里的一个单元属于哪个 topic"

_T_INTRO = """\
topic 是对话里一件独立的事情。一个 session 里可以穿插几件互不相干的事，一件事也可以延续好几个 session。"""

_T_CONTEXT = f"""\
<header> 是结构化的信息：topics 是已经登记的 topic 列表（编号和标题）；graphs 是每个 topic 的意图图谱，键是 topic 编号，nodes 是已经登记的意图、聚合和观测，edges 是已有的依赖；unit 是当前单元的类型、发出者和时间，发言段落还有它在发言正文里的字符区间 chars。发言段落的 unit_intents 列出切分时提取的意图，尚未分配图谱节点编号。{EVIDENCE_NOTE}

有 <此前的对话> 时，它是当前单元之前的对话。{TOOL_WINDOW_DESCRIPTION}。

<当前单元> 是要判断的单元。发言段落给出整次发言，用 <当前段落> 和 </当前段落> 标出要判断的那一段；工具调用给出它的意图和操作对象的概括。"""

T_SYSTEM_PROMPT = answer_prompt(
    _T_TASK,
    _T_INTRO,
    _T_CONTEXT,
    """\
回答两项：
- topic：当前单元在继续、执行或支撑某个 topic 图谱里的意图时，回答这个 topic 的编号；和已有 topic 的图谱都接不上时，回答 NEW。
- title：topic 为 NEW 时，用一句完整的话写新 topic 的标题，写清楚这件事是什么；topic 不是 NEW 时为空字符串。
""",
)

T_EXPANSION_PROMPT = expansion_prompt(_T_TASK, _T_INTRO, _T_CONTEXT)

T_SCHEMA = {
    "type": "object",
    "properties": {"topic": {"type": "string"}, "title": {"type": "string"}},
    "required": ["topic", "title"],
    "additionalProperties": False,
}

_GRAPH_NODES = "nodes 是已有节点（intent 是用户或 AI 的意图，actor 说明是谁，aggregate 是工具操作的意图聚合，observation 是处理失败的工具结果，aggregate_observation 是一个聚合到目前为止的观测）"

_A_TASK = "判断用户的一个信号表达了什么意图"

_A_INTRO = """\
中断包括用户停止正在执行的调用、按 ESC 或立即发送排队消息。拒绝表示用户没有允许这次调用。修改表示用户改动了 AI 的编辑提议或计划后才批准，判断意图时看用户改了什么、最终批准了什么。以信号标签为准，系统模板可能把中断也写成拒绝。用户另写的话和已选答案保存在后续用户消息里。"""

_A_CONTEXT = f"""\
<header> 是结构化的信息：topics 是已经登记的 topic 列表；current_topic 是这个信号所属的 topic；unit 是这个信号的类型和时间；graph 是这个 topic 的意图图谱，{_GRAPH_NODES}，edges 是已有的关系。{EVIDENCE_NOTE}

<此前的对话> 是这个信号之前的对话。{TOOL_WINDOW_DESCRIPTION}。

<当前单元> 是这个信号的原文。"""

A_SYSTEM_PROMPT = answer_prompt(
    _A_TASK,
    _A_INTRO,
    _A_CONTEXT,
    f"""\
回答 intents：用户通过这个信号表达的意图，每个意图一项，没有意图时是空列表。中断和拒绝通常只说明用户要 AI 停下或不要这样做，停下来针对的是什么、为什么，要靠此前的对话推断。用户在信号之后接着发的消息另外处理，这里只写这个信号本身表达的意图。每项回答五项：
- text：意图，一句完整的话，用此前的对话把“这个”“那里”换成具体的事，脱离对话也能看懂。
- evidence：这个意图在 <当前单元> 原文里的依据，原样摘录。可以用 … 省略中间的部分，但被 … 分开的每个片段都必须原样出现在原文里，并且按原文的先后顺序排列。
- explicit：用户写的话里说出了这个意图就是 true；意图要靠此前的对话或常识推断时是 false。
- note：explicit 为 false 时写推断出了什么、依据的是哪件事；explicit 为 true 时写空字符串。
- {DONE_WHEN_SAID_RULE}
""",
)

A_EXPANSION_PROMPT = expansion_prompt(_A_TASK, _A_INTRO, _A_CONTEXT)

A_SCHEMA = {
    "type": "object",
    "properties": {"intents": {"type": "array", "items": STATED_INTENT_SCHEMA}},
    "required": ["intents"],
    "additionalProperties": False,
}

_B_TASK = "判断对话里一个单元的每个意图是注册表里已经登记的哪一个意图，还是新意图"

_B_INTRO = ""

_B_INTENTS = "<本单元的意图> 按顺序列出这个单元的每个意图：编号、文本和原文依据。"

_B_CONTEXT = f"""\
<header> 是结构化的信息：topics 是已经登记的 topic 列表；current_topic 是这个单元所属的 topic；unit 是这个单元的类型、发出者和时间；graph 是这个 topic 的意图图谱，{_GRAPH_NODES}，edges 是已有的关系；其中 intent 节点组成注册表，candidates 是可以回答的已有编号，只包含和这个单元同一发出者的待完成意图。{EVIDENCE_NOTE}

<此前的对话> 是这个单元之前的对话。<当前单元> 给出用户信号原文或整次发言，发言用 <当前段落> 和 </当前段落> 标出这一段。{_B_INTENTS}"""

_RULE_B_CONTEXT = f"""\
<header> 里，unit 是这个单元的类型、发出者、时间和来源；standing 是一直有效的系统规则；candidates 是这一批可以回答的规则编号。

<当前单元> 给出整节系统规则，用 <当前段落> 和 </当前段落> 标出这一段。{_B_INTENTS}"""

_B_ANSWER = """\
按 <本单元的意图> 的顺序，每个意图回答一项：
- match：这个意图和注册表里的某个意图是同一个意图时，回答那个意图的编号；和注册表里的意图都不同时，回答 NEW。判断看意图本身是否相同，不看措辞是否相似。同一个意图换一种说法再出现，仍然回答原来的编号；措辞相近但要做的事不同，就是不同的意图。
- complete：match 是已有编号时，回答已有意图的文本是否完整包含了这个单元关于这个意图的信息。这个单元给已有意图补充了新的信息，比如指定了具体用哪个文件、加了限定条件，就回答 false。match 是 NEW 时回答 true。
"""

B_SYSTEM_PROMPT = answer_prompt(_B_TASK, _B_INTRO, _B_CONTEXT, _B_ANSWER)
RULE_B_SYSTEM_PROMPT = answer_prompt(_B_TASK, _B_INTRO, _RULE_B_CONTEXT, _B_ANSWER)
B_EXPANSION_PROMPT = expansion_prompt(_B_TASK, _B_INTRO, _B_CONTEXT)

_G_TASK = "把 AI 一个工具调用的底层意图归入意图聚合"

_G_INTRO = """\
底层意图是具体操作，比如读某个文件的某几行；意图聚合说明一串操作合起来在做什么，它和发言的意图在同一个层级，比如“调查 example-project 的文档和目录结构”“搭建音频分析环境”。"""

_G_CONTEXT = f"""\
<header> 是结构化的信息：topics 是已经登记的 topic 列表；current_topic 是这个工具调用所属的 topic；unit 是这个单元的类型和时间；graph 是这个 topic 的意图图谱，type 为 intent 的节点是用户或 AI 的意图（actor 说明是谁），type 为 aggregate 的节点是已有的意图聚合，label 是它们的标准文本；candidates 是可以回答的已有聚合编号，只包含待完成的聚合，可以是空列表。{EVIDENCE_NOTE}

<此前的对话> 是这个工具调用之前的对话。<当前单元> 是这个工具调用的意图和操作对象的概括。<本单元的意图> 按顺序列出这个调用的每个底层意图：编号、文本和原文依据。<此后的对话> 是这个工具调用之后接着发生的事，用来看清这个操作最终是为了做成什么；要回答的只有 <本单元的意图> 里的意图。"""

G_SYSTEM_PROMPT = answer_prompt(
    _G_TASK,
    _G_INTRO,
    _G_CONTEXT,
    """\
按 <本单元的意图> 的顺序，每个底层意图回答一项：
- aggregate：这个操作是在继续某个已有聚合做的事时，回答那个聚合的编号；它在做一件已有聚合都没有覆盖的事时，回答 NEW。一个聚合是 current_topic 里的一段工具操作，范围比 topic 小。比如写任务分发脚本、提交小规模测试、查看测试输出，合起来是“跑通关键帧生成流程”这一个聚合。
- title：aggregate 是 NEW 时，用一句完整的话写这个聚合的标准文本，说明这一串操作最终要做成什么。它要涵盖 <此后的对话> 里为做成同一样东西继续进行的操作，比如先检查依赖、再安装、再运行分析，标题写“完成歌曲结构分析”；<此后的对话> 里开始做另一样东西的操作不算在内。这个聚合不能涵盖 current_topic 的全部操作，能涵盖就说明粒度太粗。标题要脱离对话也能看懂，只写要做成的目标，类名、参数名、文件名、行号和命令都留在底层意图里。aggregate 是已有编号时写空字符串。同一个调用里多个底层意图做的是同一件新事时，title 写成完全相同的文本，它们会归入同一个新聚合。
""",
)

G_EXPANSION_PROMPT = expansion_prompt(_G_TASK, _G_INTRO, _G_CONTEXT)

_L_TASK = "判断 AI 一个工具调用的每个底层意图，是不是同一个意图聚合里已经登记过的底层意图"

_L_INTRO = ""

_L_CONTEXT = f"""\
<header> 是结构化的信息：topics 是已经登记的 topic 列表；current_topic 是这个工具调用所属的 topic；unit 是这个单元的类型和时间；graph 是这个 topic 的意图图谱；candidates 是可以回答的已有底层意图编号。{EVIDENCE_NOTE}

<此前的对话> 是这个工具调用之前的对话。<当前单元> 是这个工具调用的意图和操作对象的概括。<本单元的意图> 按顺序列出这个调用归入这个聚合的底层意图：编号、文本和原文依据。<已有的底层意图> 列出这个聚合已经登记的底层意图：编号和文本。"""

L_SYSTEM_PROMPT = answer_prompt(
    _L_TASK,
    _L_INTRO,
    _L_CONTEXT,
    """\
按 <本单元的意图> 的顺序，每个意图回答一项：
- match：这个底层意图和某个已有底层意图是同一个，并且已有的文本完整包含了这个意图的信息时，回答那个编号；否则回答 NEW。判断看要做的事和操作对象是否相同，不看措辞是否相似。同一个操作换一种说法，仍然回答原来的编号；操作对象不同，比如读的是另一个文件，就是 NEW。
""",
)

L_EXPANSION_PROMPT = expansion_prompt(_L_TASK, _L_INTRO, _L_CONTEXT)

L_SCHEMA = {
    "type": "object",
    "properties": {
        "answers": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"match": {"type": "string"}},
                "required": ["match"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["answers"],
    "additionalProperties": False,
}

G_SCHEMA = {
    "type": "object",
    "properties": {
        "answers": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"aggregate": {"type": "string"}, "title": {"type": "string"}},
                "required": ["aggregate", "title"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["answers"],
    "additionalProperties": False,
}

B_SCHEMA = {
    "type": "object",
    "properties": {
        "answers": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"match": {"type": "string"}, "complete": {"type": "boolean"}},
                "required": ["match", "complete"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["answers"],
    "additionalProperties": False,
}

_C_TASK = "判断对话里一个单元的意图和同一 topic 的其他节点或系统消息之间有什么关系"

_C_INTRO = ""

_C_CONTEXT = f"""\
<header> 是结构化的信息：topics 是已经登记的 topic 列表；current_topic 是这个单元所属的 topic；unit 是这个单元的类型、发出者和时间；graph 是这个 topic 的意图图谱，{_GRAPH_NODES}，edges 是已有的边；unit_intents 是这个单元的意图或聚合（编号和文本）；candidates 是可以连接的节点编号；relations 是可以使用的关系，from 和 to 说明两端的节点种类，intent 指用户或 AI 的意图或聚合，observation 包括系统消息和图谱中的两种观测。{EVIDENCE_NOTE}

<此前的对话> 是这个单元之前的对话。<当前单元> 是这个单元：发言段落给出整次发言，用 <当前段落> 和 </当前段落> 标出这一段；工具调用给出它的意图和操作对象的概括。"""

_C_ANSWER = answer_prompt(
    _C_TASK,
    _C_INTRO,
    _C_CONTEXT,
    """\
回答 edges：每条关系一项，没有关系时是空列表。每条边的两端必须有一端在 unit_intents 里，另一端在 candidates 里。每项回答四项：
- from、to：起点和终点的编号。
- relation：关系类型，含义见 relations。
- evidence：这条关系的依据，从 <当前单元>、<此前的对话> 或 <展开的工具记录> 原样摘录。可以用 … 省略中间的部分，但被 … 分开的每个片段都必须原样出现，并且按原文的先后顺序排列。摘录须足以唯一定位出处；相同文字出现多次时多摘一些上下文。
""",
)

C_EXPANSION_PROMPT = expansion_prompt(_C_TASK, _C_INTRO, _C_CONTEXT)

C_SYSTEM_PROMPT = (
    _C_ANSWER
    + """
某个观测引出这个单元的意图时，记这个观测到这个意图的 triggers 边。triggers 的 to 是产生这个观测的聚合之外的意图或聚合；同一个聚合内部，结果引出下一步操作属于这个聚合本身的推进。记下这个单元实际表现出来的全部关系。
"""
)

# A tool call filed under an aggregate that already has a node: the aggregate's edges
# were recorded when it was set up, and asked for "all relations of this unit" the model
# can keep weighing whether to copy them instead of identifying new relations.
C_STEP_SYSTEM_PROMPT = (
    _C_ANSWER
    + """
这个单元是一个已有聚合里的又一步工具调用，unit_intents 就是这个聚合，图谱里已经有这个聚合的边。只记这一步新表现出来的关系。产生于这个聚合之外的观测引出了这一步时，记这个观测到这个聚合的 triggers 边；这一步表明这个聚合同时在为另一个意图服务时，记这个聚合到那个意图的 serves 边。
"""
)

_C_RELATIONS: dict[str, tuple[str, str, str]] = {
    "serves": ("intent", "intent", "from 直接服务于 to"),
    "triggers": ("observation", "intent", "from 这个观测引出了 to 这个意图"),
    "responds": ("intent", "intent", "from 回应对方说的话 to，其中一端是用户，另一端是 AI"),
}

C_SCHEMA = {
    "type": "object",
    "properties": {
        "edges": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "from": {"type": "string"},
                    "to": {"type": "string"},
                    "relation": {"type": "string", "enum": list(_C_RELATIONS)},
                    "evidence": {"type": "string", "minLength": 1},
                },
                "required": ["from", "to", "relation", "evidence"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["edges"],
    "additionalProperties": False,
}

S_SYSTEM_PROMPT = answer_prompt(
    "判断对话里一个单元的意图是在执行哪些系统常驻规则",
    "",
    "standing 是一直有效的系统规则；unit_intents 是这个单元的意图或聚合。",
    """\
回答 links，每条关系一项，没有时是空列表。from 是 unit_intents 里的编号，to 是 standing 里的规则编号，evidence 从 <当前单元> 或 <此前的对话> 原样摘录。

这个意图因为这条规则才这样做，或者就是在做这条规则要求的事，才算在执行它。内容不违反一条规则，不算在执行它。规则之间有从属关系时，连到最具体的那一条。
""",
)


class _Link(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    from_: str = Field(alias="from")
    to: str
    evidence: str = Field(min_length=1)


class _SAnswer(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    links: list[_Link]


S_SCHEMA = _SAnswer.model_json_schema()

_D_TASK = "判断环境返回的一个观测对已有的意图有什么影响"

_D_INTRO = ""

_D_CONTEXT = f"""\
<header> 是结构化的信息：topics 是已经登记的 topic 列表；unit 是这个观测的类型和时间；candidates 是可以回答的意图或聚合编号；relations 是可以使用的关系。工具结果沿用工具调用的 current_topic，graph 是这个 topic 的意图图谱。观测是系统消息时，graphs 按编号列出所有 topic 的意图图谱。{EVIDENCE_NOTE}

<此前的对话> 是这个观测之前的对话。<当前单元> 是这个观测。"""

_D_ANSWER = answer_prompt(
    _D_TASK,
    _D_INTRO,
    _D_CONTEXT,
    """\
回答 outcomes：这个观测达成或阻碍的每个已有意图各一项，都没有时是空列表。每项回答两项：
- relation：satisfies 表示这个观测表明这件事已经做成；blocks 表示这个观测表明做这件事失败了，或者遇到了障碍。
- target：这个意图的编号，只能是 candidates 里的编号。

意图允许一直不被完成，对话结束时仍然“待完成”是正常的结果。

观测表明这件事已经做成时，才回答 satisfies。观测只说明事情推进了一步，或者看不出是否做成时，outcomes 里不写这个意图。
""",
)

D_EXPANSION_PROMPT = expansion_prompt(_D_TASK, _D_INTRO, _D_CONTEXT)

D_SYSTEM_PROMPT = _D_ANSWER

D_UPDATE_SYSTEM_PROMPT = (
    _D_ANSWER
    + """
这个工具结果属于聚合 aggregate，aggregate_observation 是这个聚合到上一个结果为止的观测，outcomes_so_far 是它目前的关系。

另外回答 summary：根据这个结果，在 aggregate_observation 的基础上重写成一句完整的话，说明这个聚合现在做到了哪一步，和聚合的标题在同一层，脱离对话也能看懂。还没有结果的就写还没有结果。

outcomes 回答合并后的观测现在表明的全部结果：outcomes_so_far 里仍然成立的要继续写，已经不成立的不写。
"""
)

D_SUMMARY_SYSTEM_PROMPT = (
    _D_ANSWER
    + """
另外回答 summary：用一句完整的话概括这个观测报告了什么，脱离对话也能看懂。
"""
)

_D_OUTCOMES = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "relation": {"type": "string", "enum": ["satisfies", "blocks"]},
            "target": {"type": "string"},
        },
        "required": ["relation", "target"],
        "additionalProperties": False,
    },
}

D_SCHEMA = {
    "type": "object",
    "properties": {"outcomes": _D_OUTCOMES},
    "required": ["outcomes"],
    "additionalProperties": False,
}

D_SUMMARY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"outcomes": _D_OUTCOMES, "summary": {"type": "string"}},
    "required": ["outcomes", "summary"],
    "additionalProperties": False,
}


class TopicEntry(BaseModel):
    """One topic of topics.yaml."""

    model_config = ConfigDict(frozen=True)

    id: str
    title: str
    file: str


class _TAnswer(BaseModel):
    model_config = ConfigDict(frozen=True)

    topic: str
    title: str


class _AAnswer(BaseModel):
    model_config = ConfigDict(frozen=True)

    intents: list[StatedIntent]


class _Match(BaseModel):
    model_config = ConfigDict(frozen=True)

    match: str
    complete: bool


class _Filed(BaseModel):
    model_config = ConfigDict(frozen=True)

    aggregate: str
    title: str


class _GAnswer(BaseModel):
    model_config = ConfigDict(frozen=True)

    answers: list[_Filed]


class _ToolMatch(BaseModel):
    model_config = ConfigDict(frozen=True)

    match: str


class _LAnswer(BaseModel):
    model_config = ConfigDict(frozen=True)

    answers: list[_ToolMatch]


class _BAnswer(BaseModel):
    model_config = ConfigDict(frozen=True)

    answers: list[_Match]


class _CEdge(BaseModel):
    model_config = ConfigDict(frozen=True, populate_by_name=True)

    from_: str = Field(alias="from")
    to: str
    relation: Literal["serves", "triggers", "responds"]
    evidence: str = Field(min_length=1)


class _CAnswer(BaseModel):
    model_config = ConfigDict(frozen=True)

    edges: list[_CEdge]


class _Outcome(BaseModel):
    model_config = ConfigDict(frozen=True)

    relation: Literal["satisfies", "blocks"]
    target: str


_OBSERVATION_NODES = (AggregateObservationNode, ObservationNode)


class _DAnswer(BaseModel):
    model_config = ConfigDict(frozen=True)

    outcomes: list[_Outcome]
    summary: str = ""


# Each evidence expansion stage, under the letter its reviews go by.
EXPANSION_PROMPTS = {
    "SEG": SEGMENT_EXPANSION_PROMPT,
    "T": T_EXPANSION_PROMPT,
    "A": A_EXPANSION_PROMPT,
    "B": B_EXPANSION_PROMPT,
    "G": G_EXPANSION_PROMPT,
    "L": L_EXPANSION_PROMPT,
    "C": C_EXPANSION_PROMPT,
    "D": D_EXPANSION_PROMPT,
}


@attrs.frozen(slots=True, auto_attribs=True, kw_only=True)
class Asks:
    """The model behind each call; `round` must carry compress.ROUND_SYSTEM_PROMPT.

    `expand` holds the first stage of each call that can expand evidence, under the call's letter
    (EXPANSION_PROMPTS).
    """

    topic: Reviewable
    signal: Reviewable
    registry: Reviewable
    rule_registry: Reviewable
    aggregate: Reviewable
    tool_intent: Reviewable
    relation: Reviewable
    step_relation: Reviewable
    standing: Reviewable
    outcome: Reviewable
    outcome_summary: Reviewable
    outcome_update: Reviewable
    round: Reviewable
    segment: Reviewable
    rule_segment: Reviewable
    expand: Mapping[str, Ask]


def topics_from(assignments: Sequence[Assignment], out: Path) -> list[TopicEntry]:
    """The topics the assignments opened, in opening order, with their files under `out`."""
    return [
        TopicEntry(id=a.topic, title=a.new_title, file=str(out / "topics" / f"{a.topic}.yaml"))
        for a in assignments
        if a.topic is not None and a.new_title is not None
    ]


def extract_units(
    items: Sequence[Item],
    segments: dict[str, list[Segment]],
    digests: Digests,
    done: Sequence[Assignment],
    compressed: Sequence[ToolCompression],
    asks: Asks,
    count: Count,
    stores: Stores,
    window_rounds: int,
    start: int = 0,
) -> Iterator[Assignment | ToolCompression | MessageSegments]:
    """Yield a record for every unit after the `done` ones, and what was made on the way.

    Units start at items[start] (parts.unit_start); the items before it are only window context.

    Units run in order so calls can draw on earlier assignments. Each new segment
    is added to `segments` and yielded just before its unit runs. After replaying
    `done`, `stores` takes every record up to the last one yielded. A compression
    is yielded before the record whose prompt needed it.
    Raises ValueError when `done` no longer lines up with the conversation's units.
    """
    compressions = list(compressed)
    stores.digests, stores.compressions = digests, compressions
    topics = [(a.topic, a.new_title) for a in done if a.topic and a.new_title]
    context = _Context(
        items=items,
        digests=digests,
        topics=topics,
        count=count,
        window_rounds=window_rounds,
        stores=stores,
        expand=asks.expand,
    )
    call_topics: dict[str, str | None] = {}
    saved = paired(walk_so_far(items, segments, digests, start), done)
    for position, (step, record) in enumerate(saved):
        fold_saved(stores, position, step, record)
        if isinstance(step.unit, ToolCall):
            call_topics[step.unit.tool_use_id] = record.topic
    position = 0

    def process(step: _Step) -> Iterator[Assignment | ToolCompression]:
        nonlocal position
        if position < len(saved):
            position += 1
            return
        ref = unit_ref(step.unit)
        if isinstance(step.unit, UserSignal) and step.unit.signal == "approval":
            call = step.unit.tool_use_id
            assert call is not None
            record = Assignment(unit=ref, topic=call_topics.get(call), attempts=0)
            if not stores.aggregates_of(call):
                record = _review(record, "Approved call has no aggregate in this part.")
            into_stores(stores, step, record)
            yield record
        else:
            window = _Round(in_force=compressions, ask=asks.round)
            if isinstance(step.unit, TextSegment):
                window.capped_reviews.extend(step.unit.segment.capped_reviews)
            CALL_SUBJECT.set(f"unit:{position}")
            if ref.kind == "system_segment" or ref.is_system_message:
                record = Assignment(unit=ref, topic=None, attempts=0)
            else:
                record = _assign(step, ref, context, window, call_topics, asks.topic)
            if record.new_title is not None:
                assert record.topic is not None
                topics.append((record.topic, record.new_title))
            if isinstance(step.unit, Observation):
                record = _observe(step, step.unit, record, context, window, asks, stores)
            else:
                record = _with_intents(step, record, context, window, asks, stores)
                if ref.kind != "system_segment" and record.intents and not record.needs_review:
                    record = _relate(step, record, context, window, asks, stores)
                    if stores.standing.graph.nodes:
                        record = _link_rules(step, record, context, window, asks.standing)
            # Retained answers can finish the unit before it is flagged for human review.
            reviews = window.capped_reviews
            record = record.model_copy(
                update={
                    "capped_reviews": reviews,
                    "needs_review": record.needs_review or bool(reviews),
                }
            )
            into_stores(stores, step, record)
            yield from window.fresh
            yield record
        if isinstance(step.unit, ToolCall):
            call_topics[step.unit.tool_use_id] = record.topic
        position += 1

    def run() -> Iterator[Assignment | ToolCompression | MessageSegments]:
        round_start: int | None = None
        for index, item in enumerate(items):
            if isinstance(item, Speech):
                round_start = index
            if index < start or isinstance(item, AIThinking):
                continue
            if isinstance(item, Segmentable):
                for made in _text_segments(index, item, segments, compressions, context, asks):
                    if isinstance(made, Segment):
                        unit = TextSegment(item=item, segment=made)
                        yield from process(_Step(unit=unit, index=index, round_start=round_start))
                    else:
                        yield made
                stores.check_coverage(item)
            else:
                yield from process(_Step(unit=item, index=index, round_start=round_start))

    return run()


def _prompt_graphs(stores: Stores) -> Iterator[tuple[str, Graph]]:
    """Hide rule targets while retaining edges from system messages."""
    for topic, store in stores.stores.items():
        if topic is None:
            continue
        graph = store.meta.graph
        edges = [edge for edge in graph.edges if edge.to in graph.nodes]
        yield topic, graph.model_copy(update={"edges": edges})


def _graph_fields(
    stores: Stores, expanded: Mapping[str, int], current: str | None = None
) -> dict[str, object]:
    graphs = {
        topic: graph_with_status(graph, stores.evidence_ids, expanded, stores.resolve)
        for topic, graph in _prompt_graphs(stores)
    }
    fields: dict[str, object] = {}
    if current is None:
        fields["graphs"] = graphs
    else:
        fields.update(current_topic=current, graph=graphs.pop(current))
        if graphs:
            fields["other_graphs"] = graphs
    if stores.system_messages:
        fields["system_messages"] = {
            key: {"origin": node.origin, "label": node.label}
            for key, node in stores.system_messages.items()
        }
    return fields


def _visible_evidence(stores: Stores) -> set[str]:
    """The persistent ID table also holds evidence of rule links and retired edges."""
    return {
        stores.evidence_ids[edge.evidence]
        for _, graph in _prompt_graphs(stores)
        for edge in graph.edges
    }


@attrs.frozen(slots=True, auto_attribs=True, kw_only=True)
class _ToolRecords:
    """What a call's first stage may expand besides edges, and how each expansion reads.

    `listed` maps an aggregate's observation node to the timeline indexes of the
    aggregate's calls and results; expanding it lists their level-1 digests, each under
    its record id X<index>. `raw` maps a record id, a single observation node and a later
    page id X<index>.<page> to the record and the page of its raw text the expansion
    shows; a record id and an observation node show page 1.
    """

    listed: Mapping[str, tuple[int, ...]]
    raw: Mapping[str, tuple[int, int]]
    items: Sequence[Item]
    digests: Digests

    @property
    def ids(self) -> set[str]:
        """Every id the first stage may ask for here."""
        return {*self.listed, *self.raw}

    def shown(self, expanded: Mapping[str, int]) -> tuple[str, list[SourceText]]:
        """The <展开的工具记录> block for `expanded` ("" when it holds none of these ids)
        and the texts it shows, which evidence may quote."""
        entries: list[str] = []
        sources: list[SourceText] = []
        for shown_id, number in expanded.items():
            if shown_id in self.listed:
                lines = [f"{shown_id} 的工具记录（第 {number} 轮展开）："]
                for index in self.listed[shown_id]:
                    label, source = displayed_source(index, self.items[index], self.digests)
                    lines.append(f"X{index}【{label}】\n{source.text}")
                    sources.append(source)
                entries.append("\n".join(lines))
            elif shown_id in self.raw:
                index, page = self.raw[shown_id]
                text = raw_text(self.items[index])
                begin = (page - 1) * RECORD_CHARS
                cut = text[begin : begin + RECORD_CHARS]
                pages = _pages(text)
                which = shown_id if shown_id.startswith("X") else f"{shown_id}（记录 X{index}）"
                where = (
                    f"，第 {page} 页，共 {pages} 页，字符 [{begin}, {begin + len(cut)})"
                    if pages > 1
                    else ""
                )
                more = (
                    f"\n（这条记录共 {len(text)} 个字符，其余各页的编号是 "
                    + "、".join(f"X{index}.{n}" for n in range(2, pages + 1))
                    + "。）"
                    if page == 1 and pages > 1
                    else ""
                )
                entries.append(f"{which} 的原文（第 {number} 轮展开{where}）：\n{cut}{more}")
                item = self.items[index]
                # A verbatim push in both the window and an expansion has one address.
                verbatim = (
                    isinstance(item, Observation)
                    and item.is_system_message
                    and self.digests.result(item).summaries == [text]
                )
                sources.append(SourceText(index, "d" if verbatim else "r", cut, begin))
        if not entries:
            return "", []
        return "<展开的工具记录>\n" + "\n\n".join(entries) + "\n</展开的工具记录>", sources


def _tool_records(index: int, context: _Context) -> _ToolRecords:
    """The observation nodes of every graph and the records before `index` they stand for."""
    by_tool: dict[str, list[int]] = {}
    by_source: dict[tuple[str, str | None], int] = {}
    for position, item in enumerate(context.items[:index]):
        if isinstance(item, ToolCall):
            by_tool.setdefault(item.tool_use_id, []).append(position)
        elif isinstance(item, Observation):
            by_source.setdefault((item.source.uuid, item.tool_use_id), position)
            if not item.is_system_message:
                by_tool.setdefault(item.digest_key, []).append(position)
    listed: dict[str, tuple[int, ...]] = {}
    raw: dict[str, tuple[int, int]] = {}
    standalone = context.stores.system_messages.copy()
    for topic, store in context.stores.stores.items():
        if topic is None:
            continue
        for node_id, node in store.meta.graph.nodes.items():
            if isinstance(node, AggregateObservationNode):
                pairs = store.meta.tool_pairs.get(node.aggregate, [])
                records = sorted(p for pair in pairs for p in by_tool.get(pair.tool_use_id, []))
                if records:
                    listed[node_id] = tuple(records)
                    raw.update({f"X{p}": (p, 1) for p in records})
            elif isinstance(node, ObservationNode):
                standalone[node_id] = node
    for node_id, observation in standalone.items():
        found = by_source.get((observation.source.uuid, observation.source.tool_use_id))
        if found is not None:
            raw[node_id] = (found, 1)
    for record, _ in list(raw.values()):
        pages = _pages(raw_text(context.items[record]))
        raw.update({f"X{record}.{n}": (record, n) for n in range(2, pages + 1)})
    return _ToolRecords(listed=listed, raw=raw, items=context.items, digests=context.digests)


def _pages(text: str) -> int:
    return max(1, -(-len(text) // RECORD_CHARS))


def _with_records(header: str, block: str) -> str:
    return f"{header}\n\n{block}" if block else header


def header_block(header: dict[str, object]) -> str:
    """Keep each topic, node and edge on its own line."""
    members = [f"{_compact(key)}:{_spread(value, key)}" for key, value in header.items()]
    return "<header>\n{\n" + ",\n".join(members) + "\n}\n</header>"


# The header fields whose members each take a line; each topic map holds one graph per member.
_SPREAD_KEYS = frozenset(
    {"topics", "graphs", "other_graphs", "graph", "nodes", "edges", "system_messages"}
)


def _spread(value: object, key: str) -> str:
    if key not in _SPREAD_KEYS or not value:
        return _compact(value)
    if isinstance(value, dict):
        inner = ((k, "graph" if key in {"graphs", "other_graphs"} else k) for k in value)
        members = [f"{_compact(k)}:{_spread(value[k], kind)}" for k, kind in inner]
        return "{\n" + ",\n".join(members) + "\n}"
    if isinstance(value, list):
        return "[\n" + ",\n".join(_compact(v) for v in value) + "\n]"
    return _compact(value)


def _compact(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _text_segments(
    index: int,
    item: Segmentable,
    segments: dict[str, list[Segment]],
    compressions: list[ToolCompression],
    context: _Context,
    asks: Asks,
) -> Iterator[Segment | MessageSegments | ToolCompression]:
    """The segments of `item` in order, each made only when the one before has been processed."""
    uuid, body = item.source.uuid, item.body
    if uuid not in segments and not body:
        segments[uuid] = []
        yield MessageSegments(uuid=uuid, segments=[])
        return
    known = segments.get(uuid, [])
    yield from known
    start = known[-1].end if known else 0
    ask = asks.rule_segment if isinstance(item, SystemRules) else asks.segment
    while start < len(body):
        window = _Round(in_force=compressions, ask=asks.round)
        segment = _make_segment(index, item, start, context, window, ask, known)
        reviews = [*window.capped_reviews, *segment.capped_reviews]
        segment = segment.model_copy(update={"capped_reviews": reviews})
        yield from window.fresh
        known.append(segment)
        segments[uuid] = known
        yield MessageSegments(uuid=uuid, segments=[segment])
        yield segment
        start = segment.end


def _make_segment(
    index: int,
    item: Segmentable,
    start: int,
    context: _Context,
    window: _Round,
    ask: Reviewable,
    earlier: Sequence[Segment],
) -> Segment:
    CALL_SUBJECT.set(f"message:{item.source.uuid}:{start}")
    records = _tool_records(index, context) if isinstance(item, Speech) else None

    def render(expanded: Mapping[str, int], note: str) -> str:
        header = ""
        if records is not None:
            header = _with_records(
                header_block(_graph_fields(context.stores, expanded)),
                records.shown(expanded)[0],
            )

        def fitted(rounds: int) -> str:
            return message_window(
                header,
                context.items,
                index,
                context.digests,
                window.in_force,
                context.count,
                rounds,
                start=start,
                note=note,
                earlier=earlier,
            )

        text = _within_budget(
            index, index, context, window, fitted, topic_graph=isinstance(item, Speech)
        )
        return append_tail(build_prompt(header, text, item, start, earlier), note)

    try:
        expanded: dict[str, int] = {}
        if records is not None:
            known = _visible_evidence(context.stores) | records.ids
            expanded, reviews = expand(context.expand["SEG"], render, known)
            window.capped_reviews.extend(f"call SEG {review}" for review in reviews)
        return next_segment(item, start, ask, partial(render, expanded))
    except WindowError as error:
        print(f"needs_review: {error}", file=sys.stderr, flush=True)
        return review_segment(item, start, error.calls, str(error))


@attrs.frozen(slots=True, auto_attribs=True, kw_only=True)
class _Context:
    """What every prompt of one run is built from; `topics` and `stores` grow as units run."""

    items: Sequence[Item]
    digests: Digests
    topics: Sequence[tuple[str, str]]
    count: Count
    window_rounds: int
    stores: Stores
    expand: Mapping[str, Ask]


def _round_low(step: _Step) -> int:
    """Where the round shown before `step` starts; a speech segment opens its round, so none is."""
    if isinstance(step.unit, TextSegment):
        return step.index
    return step.round_start or 0


@attrs.define(slots=True, kw_only=True)
class _Round:
    """The passages in force around one unit; `fresh` are the ones made for it.

    `in_force` is the run's own list, so a passage made for one call of a unit is in
    force for its later calls and for the units after it. `capped_reviews` collects
    reasons to review the answers and passages kept for this unit.
    """

    in_force: list[ToolCompression]
    ask: Reviewable
    visible_from: int = 0
    fresh: list[ToolCompression] = attrs.field(factory=list)
    capped_reviews: list[str] = attrs.field(factory=list)

    def decide[Answer](
        self,
        call: str,
        ask: Reviewable,
        render: Callable[[str], str],
        parse: Callable[[str], Answer],
    ) -> Settled[Answer]:
        result = ask.settle(render, parse, T_ATTEMPTS if call == "T" else CALL_ATTEMPTS)
        self.capped_reviews.extend(f"call {call}: {reason}" for reason in result.reviews)
        return result


def _within_budget(
    low: int,
    index: int,
    context: _Context,
    window: _Round,
    attempt: Callable[[int], str],
    *,
    topic_graph: bool,
) -> str:
    """`attempt(rounds)`, compressing the oldest tool records until it fits.

    A cut frees space only in prompts that carry topic graphs. The standing
    registry stays the same size across the boundary.
    """
    rounds = context.window_rounds
    while True:
        try:
            return attempt(rounds)
        except WindowError as error:
            if not isinstance(error, FixedWindowError) and _compress_oldest(
                low, index, rounds, context, window
            ):
                continue
            if rounds == 1:
                if topic_graph and context.topics:
                    raise ContextFull(index, error) from error
                raise
            rounds -= 1


class ContextFull(Exception):
    """The graph leaves no room for one round before items[index]; the session is cut where its round began."""

    def __init__(self, index: int, error: WindowError) -> None:
        super().__init__(f"Context full before item {index}: {error}")
        self.index = index


def _compress_oldest(low: int, index: int, rounds: int, context: _Context, window: _Round) -> bool:
    """Turn the oldest tool records of the window into one passage; False when none are left.

    A batch stays inside one round, because its passage is written against that round's
    speech.
    """
    items, digests, count = context.items, context.digests, context.count
    batch: list[int] = []
    used = 0
    for position in range(window_start(items, low, rounds), index):
        item = items[position]
        if batch and (
            isinstance(item, Speech)
            or (isinstance(item, UserSignal) and item.signal == "correction")
        ):
            break
        if is_tool_record(item) and covering(position, window.in_force) is None:
            batch.append(position)
            used += count(round_entry(item, digests))
            if used >= COMPRESSION_BATCH:
                break
    if not batch:
        return False
    lines = [" ".join(round_entry(items[position], digests).split()) for position in batch]
    speeches = [item for item in items[: batch[0]] if isinstance(item, Speech)]
    where = f"items {batch[0]} to {batch[-1]}"
    summary, reviews = summarize_trajectory(
        speeches[-1] if speeches else None, lines, window.ask, count, where
    )
    window.capped_reviews.extend(f"round compression of {where}: {r}" for r in reviews)
    compression = ToolCompression(begin=batch[0], through=batch[-1] + 1, summary=summary)
    window.in_force.append(compression)
    window.fresh.append(compression)
    return True


def _fitted_prompt(
    step: _Step,
    context: _Context,
    system: str,
    head: str,
    window: _Round,
    current: str,
    *,
    topic_graph: bool,
) -> str:
    """The prompt of one call, compressing tool records first when it would not fit otherwise.

    Raises WindowError when the prompt does not fit even after compressing.
    """

    def fitted(rounds: int) -> str:
        fitted_prompt = _prompt(step, context, system, head, window.in_force, current, rounds)
        window.visible_from = window_start(context.items, _round_low(step), rounds)
        return fitted_prompt

    return _within_budget(
        _round_low(step), step.index, context, window, fitted, topic_graph=topic_graph
    )


def _two_stage(
    call: str,
    step: _Step,
    context: _Context,
    window: _Round,
    system: str,
    head: Callable[[Mapping[str, int]], str],
    tail: str = "",
) -> tuple[Callable[[str], str], list[SourceText]]:
    """The prompt renderer of call `call`'s second stage, after its first stage expanded the evidence,
    and the tool record texts the expansion added to it.

    `head` gives the header with the given evidence ids expanded; `system` is the second
    stage's. Fit each prompt with its actual tail and the longer system prompt.
    """
    longer = max(system, EXPANSION_PROMPTS[call], key=context.count)
    records = _tool_records(step.index, context)
    text = render_unit(step.unit, context.digests)
    current = f"<当前单元>\n{text}\n</当前单元>"
    if tail:
        current = f"{current}\n\n{tail}"

    def render(expanded: Mapping[str, int], note: str) -> str:
        shown = _with_records(head(expanded), records.shown(expanded)[0])
        return _fitted_prompt(
            step,
            context,
            longer,
            append_tail(shown, note),
            window,
            current,
            topic_graph=True,
        )

    known = _visible_evidence(context.stores) | records.ids
    expanded, reviews = expand(context.expand[call], render, known)
    window.capped_reviews.extend(f"call {call} {review}" for review in reviews)
    return partial(render, expanded), records.shown(expanded)[1]


def _assign(
    step: _Step,
    ref: UnitRef,
    context: _Context,
    window: _Round,
    call_topics: dict[str, str | None],
    ask: Reviewable,
) -> Assignment:
    unit = step.unit
    if isinstance(unit, Observation):
        assert unit.tool_use_id is not None
        return Assignment(unit=ref, topic=call_topics[unit.tool_use_id], attempts=0)

    def head(expanded: Mapping[str, int]) -> str:
        return _header(
            unit,
            context.topics,
            {
                **_graph_fields(context.stores, expanded),
                "unit_intents": (
                    [intent.model_dump() for intent in unit.segment.intents]
                    if isinstance(unit, TextSegment)
                    else None
                ),
            },
        )

    topics = context.topics
    ids = {topic_id for topic_id, _ in topics}

    def parse(reply: str) -> _TAnswer:
        answer = _TAnswer.model_validate_json(reply)
        if answer.topic == NEW and not answer.title.strip():
            raise ValueError("topic 为 NEW 时 title 不能为空。")
        if answer.topic != NEW and answer.topic not in ids:
            raise ValueError(f"{answer.topic!r} 不在 topics 列表里，只能回答列表里的编号或 NEW。")
        return answer

    try:
        render, _ = _two_stage("T", step, context, window, T_SYSTEM_PROMPT, head)
        result = window.decide("T", ask, render, parse)
    except WindowError as error:
        return Assignment(
            unit=ref, topic=None, needs_review=True, review_reason=str(error), attempts=error.calls
        )
    answer = result.answer
    attempts = result.calls
    if answer is None:
        return Assignment(
            unit=ref,
            topic=None,
            needs_review=True,
            review_reason=f"call T gave no valid answer in {T_ATTEMPTS} attempts: {result.failure}",
            attempts=attempts,
        )
    if answer.topic == NEW:
        topic_id = f"T{len(topics) + 1:03d}"
        return Assignment(
            unit=ref, topic=topic_id, new_title=answer.title.strip(), attempts=attempts
        )
    return Assignment(unit=ref, topic=answer.topic, attempts=attempts)


def _with_intents(
    step: _Step,
    record: Assignment,
    context: _Context,
    window: _Round,
    asks: Asks,
    stores: Stores,
) -> Assignment:
    """`record` with the unit's intents under their registry ids, or marked needs_review.

    System segments use the standing registry. Other units need a topic to match against.
    """
    unit, topic = step.unit, record.topic
    assert not isinstance(unit, Observation)
    if isinstance(unit, TextSegment) and unit.segment.needs_review:
        reason = unit.segment.review_reason
        assert reason is not None
        return _review(
            record, f"{record.review_reason} {reason}" if record.review_reason else reason
        )
    if topic is None and record.unit.kind != "system_segment":
        return record
    if topic is not None and record.new_title is not None:
        stores.open_topic(topic)
    if isinstance(unit, TextSegment):
        intents = unit.segment.intents
    elif isinstance(unit, ToolCall):
        assert topic is not None
        digest = context.digests.calls[unit.tool_use_id]
        if digest.review_reason is not None:
            window.capped_reviews.append(f"level-1 compression: {digest.review_reason}")
        return _file_under_aggregates(
            step, record, topic, digest, context, window, asks.aggregate, asks.tool_intent, stores
        )
    else:
        assert topic is not None
        signal_text = unit.text

        def parse_a(reply: str) -> list[StatedIntent]:
            found = _AAnswer.model_validate_json(reply).intents
            strays = stray_evidence(found, signal_text)
            if strays:
                raise ValueError(
                    f"这些 evidence 不是 <当前单元> 原文的摘录：{strays!r}。evidence 被 … 分开的"
                    "每个片段都必须原样出现在原文里，并且按原文的先后顺序排列。"
                )
            return found

        try:
            render, _ = _two_stage(
                "A",
                step,
                context,
                window,
                A_SYSTEM_PROMPT,
                lambda expanded: _graph_header(step, context, topic, stores, expanded),
            )
            result = window.decide("A", asks.signal, render, parse_a)
        except WindowError as error:
            return _review(record, str(error))
        answered = result.answer
        if answered is None:
            return _review(
                record, f"call A gave no valid answer in {CALL_ATTEMPTS} attempts: {result.failure}"
            )
        intents = answered
    if not intents:
        whole = isinstance(unit, TextSegment) and (unit.segment.start, unit.segment.end) == (
            0,
            len(unit.item.body),
        )
        return record.model_copy(update={"placeholder": whole})
    registry = asks.rule_registry if topic is None else asks.registry
    return _match_intents(step, record, topic, intents, context, window, registry, stores)


def _listed(intents: Sequence[Intent]) -> str:
    lines = "\n".join(
        f"{n}. {i.text}（依据：{i.evidence}）" for n, i in enumerate(intents, start=1)
    )
    return f"<本单元的意图>\n{lines}\n</本单元的意图>"


def _file_under_aggregates(
    step: _Step,
    record: Assignment,
    topic: str,
    digest: CallDigest,
    context: _Context,
    window: _Round,
    ask: Reviewable,
    ask_match: Reviewable,
    stores: Stores,
) -> Assignment:
    """Call G, then call L for each aggregate that has members, then the ids.

    NEW answers with the same title share one new aggregate. A new aggregate has no
    members to match, so it skips call L. A completed aggregate is no candidate: work
    after it opens a new aggregate even when it means the same, and call C may link the
    two.
    """
    intents = digest.intents
    done = completed(stores.stores[topic].meta.graph)
    candidates = [
        i for i, n in stores.topic_nodes(topic).items() if n.type == "aggregate" and i not in done
    ]
    allowed = {*candidates, NEW}

    def parse(reply: str) -> list[_Filed]:
        got = _GAnswer.model_validate_json(reply).answers
        errors = []
        if len(got) != len(intents):
            errors.append(
                f"answers 有 {len(got)} 项，但 <本单元的意图> 有 {len(intents)} 个，"
                "要按顺序给每个意图回答一项。"
            )
        wrong = [f.aggregate for f in got if f.aggregate not in allowed]
        if wrong:
            errors.append(
                f"{wrong!r} 不在 candidates 里，aggregate 只能是 candidates 里的编号或 NEW。"
            )
        if any(f.aggregate == NEW and not f.title.strip() for f in got):
            errors.append("aggregate 为 NEW 时 title 不能为空。")
        if errors:
            raise ValueError("\n".join(errors))
        return got

    try:
        following = render_following(context.items, step.index, context.digests, context.count)
        tail = f"{_listed(intents)}\n\n<此后的对话>\n{following}\n</此后的对话>"
        render, _ = _two_stage(
            "G",
            step,
            context,
            window,
            G_SYSTEM_PROMPT,
            lambda expanded: _graph_header(step, context, topic, stores, expanded, candidates),
            tail,
        )
        result = window.decide("G", ask, render, parse)
    except WindowError as error:
        return _review(record, str(error))
    answered = result.answer
    if answered is None:
        return _review(
            record, f"call G gave no valid answer in {CALL_ATTEMPTS} attempts: {result.failure}"
        )
    opened: dict[str, str] = {}
    filed: list[tuple[Intent, str, str | None]] = []
    for intent, answer in zip(intents, answered, strict=True):
        title = answer.title.strip()
        if answer.aggregate != NEW:
            filed.append((intent, answer.aggregate, None))
        elif title in opened:
            filed.append((intent, opened[title], None))
        else:
            opened[title] = stores.next_aggregate_id(len(opened))
            filed.append((intent, opened[title], title))

    matches: dict[int, str] = {}
    registered = stores.stores[topic].meta.tool_intents
    for aggregate in dict.fromkeys(f[1] for f in filed):
        if aggregate not in registered:
            continue
        places = [n for n, f in enumerate(filed) if f[1] == aggregate]
        members = registered[aggregate]
        got = _match_tool_intents(
            step, topic, [intents[n] for n in places], members, context, window, ask_match, stores
        )
        if isinstance(got, str):
            return _review(record, got)
        matches.update(zip(places, got, strict=True))

    resolved: list[UnitIntent] = []
    new = 0
    sources = call_sources(context.items, step.index, digest.thinking_start)
    for n, (intent, aggregate, label) in enumerate(filed):
        found = intent.model_dump(exclude={"text"})
        found["evidence"] = locate_quote(intent.evidence, sources, unique=False)
        matched = matches.get(n, NEW)
        if matched != NEW:
            if all(r.id != matched for r in resolved):
                resolved.append(UnitIntent(id=matched, aggregate=aggregate, **found))
            continue
        node_id = stores.next_tool_intent_id(new)
        new += 1
        resolved.append(
            UnitIntent(id=node_id, aggregate=aggregate, text=intent.text, label=label, **found)
        )
    return record.model_copy(update={"intents": resolved})


def _match_tool_intents(
    step: _Step,
    topic: str,
    intents: list[Intent],
    members: dict[str, str],
    context: _Context,
    window: _Round,
    ask: Reviewable,
    stores: Stores,
) -> list[str] | str:
    """Call L against one aggregate's members: an id or NEW per intent, or why it failed."""
    registered = "\n".join(f"{i}：{text}" for i, text in members.items())
    tail = f"{_listed(intents)}\n\n<已有的底层意图>\n{registered}\n</已有的底层意图>"
    allowed = {*members, NEW}

    def parse(reply: str) -> list[str]:
        got = [m.match for m in _LAnswer.model_validate_json(reply).answers]
        errors = []
        if len(got) != len(intents):
            errors.append(
                f"answers 有 {len(got)} 项，但 <本单元的意图> 有 {len(intents)} 个，"
                "要按顺序给每个意图回答一项。"
            )
        wrong = [m for m in got if m not in allowed]
        if wrong:
            errors.append(f"{wrong!r} 不在 candidates 里，match 只能是 candidates 里的编号或 NEW。")
        if errors:
            raise ValueError("\n".join(errors))
        return got

    try:
        render, _ = _two_stage(
            "L",
            step,
            context,
            window,
            L_SYSTEM_PROMPT,
            lambda expanded: _graph_header(step, context, topic, stores, expanded, list(members)),
            tail,
        )
        result = window.decide("L", ask, render, parse)
    except WindowError as error:
        return str(error)
    answered = result.answer
    if answered is None:
        return f"call L gave no valid answer in {CALL_ATTEMPTS} attempts: {result.failure}"
    return answered


def _standing_batches(
    stores: Stores, count: Count
) -> Iterator[tuple[list[str], dict[str, object]]]:
    """Take the longest fitting prefix each time, counting exactly the standing value B and S see."""
    graph = stores.standing.graph
    sources = stores.standing.sources()
    ids = list(graph.nodes)

    def batch(keys: list[str]) -> dict[str, object]:
        nodes = {key: graph.nodes[key] for key in keys}
        edges = [e for e in graph.edges if e.from_ in nodes and e.to in nodes]
        return {
            "nodes": {
                key: {
                    "text": node.label,
                    "name": sources[key].name,
                    "heading": sources[key].heading,
                }
                for key, node in nodes.items()
            },
            "edges": [
                e.model_dump(by_alias=True, include={"from_", "to", "relation"}) for e in edges
            ],
        }

    start = 0
    while start < len(ids):
        low, high = start + 1, len(ids)
        while low < high:
            mid = (low + high + 1) // 2
            if count(_compact(batch(ids[start:mid]))) <= STANDING_ROOM:
                low = mid
            else:
                high = mid - 1
        keys = ids[start:low]
        yield keys, batch(keys)
        start = low


def _earlier_batches(current: str, earlier: list[str]) -> str:
    if not earlier:
        return current
    replies = "\n".join(earlier)
    return f"{current}\n\n<此前各批的回答>\n{replies}\n</此前各批的回答>\n只回答这一批，规则编号只能用这一批的。"


def _parse_matches(reply: str, size: int, candidates: Sequence[str]) -> list[_Match]:
    got = _BAnswer.model_validate_json(reply).answers
    errors = []
    if len(got) != size:
        errors.append(
            f"answers 有 {len(got)} 项，但 <本单元的意图> 有 {size} 个，"
            "要按顺序给每个意图回答一项。"
        )
    allowed = {*candidates, NEW}
    wrong = [m.match for m in got if m.match not in allowed]
    if wrong:
        errors.append(f"{wrong!r} 不在 candidates 里，match 只能是 candidates 里的编号或 NEW。")
    if errors:
        raise ValueError("\n".join(errors))
    return got


def _match_intents(
    step: _Step,
    record: Assignment,
    topic: str | None,
    intents: list[StatedIntent],
    context: _Context,
    window: _Round,
    ask: Reviewable,
    stores: Stores,
) -> Assignment:
    """B settles each complete or refining match once. Only unmatched intents go on."""
    actor = _actor(step.unit)
    matches = [_Match(match=NEW, complete=True) for _ in intents]

    def batches() -> Iterator[tuple[list[str], dict[str, object] | None]]:
        if topic is None:
            yield from _standing_batches(stores, context.count)
            return
        done = completed(stores.stores[topic].meta.graph)
        candidates = [
            node_id
            for node_id, node in stores.topic_nodes(topic).items()
            if isinstance(node, IntentNode) and node.actor == actor and node_id not in done
        ]
        if candidates:
            yield candidates, None

    errors = []
    earlier: list[str] = []
    for candidates, standing in batches():
        pending = [n for n, m in enumerate(matches) if m.match == NEW]
        if not pending:
            break
        try:
            if standing is not None:
                head = _header(step.unit, None, {"standing": standing, "candidates": candidates})
                text = render_unit(step.unit, context.digests)
                listed = _listed([intents[n] for n in pending])
                current = f"<当前单元>\n{text}\n</当前单元>\n\n{listed}"

                def render_rule(
                    tail: str, header: str = head, body: str = _earlier_batches(current, earlier)
                ) -> str:
                    return _fitted_prompt(
                        step,
                        context,
                        RULE_B_SYSTEM_PROMPT,
                        append_tail(header, tail),
                        window,
                        body,
                        topic_graph=False,
                    )

                render: Callable[[str], str] = render_rule
            else:
                assert topic is not None
                render, _ = _two_stage(
                    "B",
                    step,
                    context,
                    window,
                    B_SYSTEM_PROMPT,
                    partial(_graph_header, step, context, topic, stores, candidates=candidates),
                    _listed(intents),
                )
            result = window.decide(
                "B", ask, render, partial(_parse_matches, size=len(pending), candidates=candidates)
            )
        except WindowError as error:
            errors.append(f"call B ({candidates[0]}): {error}")
            continue
        answered = result.answer
        if answered is None:
            errors.append(
                f"call B gave no valid answer in {CALL_ATTEMPTS} attempts ({candidates[0]}): {result.failure}"
            )
            continue
        for n, match in zip(pending, answered, strict=True):
            matches[n] = match
        if standing is not None:
            earlier = [
                f"{intent.text}：{m.match if m.match != NEW else '前面各批里没有相同的规则'}"
                for intent, m in zip(intents, matches, strict=True)
            ]
    if errors:
        if topic is None:
            omitted = [i.text for i, m in zip(intents, matches, strict=True) if m.match == NEW]
            if omitted:
                errors.append(f"Rule intents not registered: {_compact(omitted)}")
        record = _review(record, "\n".join(errors))
    resolved: list[UnitIntent] = []
    new = 0
    for intent, matched in zip(intents, matches, strict=True):
        # A failed batch could still contain a match for any unsettled intent.
        if errors and matched.match == NEW:
            continue
        found = intent.model_dump(exclude={"text"})
        if actor == "system":
            found["done_when_said"] = False
        found["evidence"] = locate_quote(intent.evidence, [_intent_source(step)], unique=False)
        if matched.match != NEW and matched.complete:
            if all(r.id != matched.match for r in resolved):
                resolved.append(UnitIntent(id=matched.match, **found))
            continue
        node_id = stores.next_rule_id(new) if actor == "system" else stores.next_intent_id(new)
        new += 1
        details_of = None if matched.match == NEW else matched.match
        resolved.append(UnitIntent(id=node_id, label=intent.text, details_of=details_of, **found))
    return record.model_copy(update={"intents": resolved})


def _actor(unit: Unit) -> Actor:
    """Who stated the intents of a unit on the intent path outside call G."""
    return unit.item.speaker if isinstance(unit, TextSegment) else "user"


def _unit_nodes(record: Assignment, topic: str, stores: Stores) -> dict[str, dict[str, str]]:
    """What call C connects for this unit: each intent or aggregate, once, with its text."""
    labels = {node_id: node.label for node_id, node in stores.topic_nodes(topic).items()}
    labels |= {i.aggregate or i.id: i.label for i in record.intents if i.label is not None}
    nodes: dict[str, dict[str, str]] = {}
    for intent in record.intents:
        node_id = intent.aggregate or intent.id
        nodes.setdefault(node_id, {"id": node_id, "text": labels[node_id]})
    return nodes


def _intent_source(step: _Step) -> SourceText:
    unit = step.unit
    if isinstance(unit, TextSegment):
        start, end = unit.segment.start, unit.segment.end
        return SourceText(step.index, "r", unit.item.body[start:end], start)
    return SourceText(step.index, "r", raw_text(unit))


def _relation_sources(step: _Step, context: _Context, window: _Round) -> list[SourceText]:
    sources = [
        source
        for _, source in window_sources(
            context.items, window.visible_from, step.index, context.digests, window.in_force
        )
    ]
    unit = step.unit
    if isinstance(unit, TextSegment):
        text = raw_text(unit.item)
        a, b = unit.segment.start, unit.segment.end
        # The prompt inserts tags at the two boundaries; each shown piece keeps its own offset.
        sources.extend(
            SourceText(step.index, "r", text[low:high], low)
            for low, high in ((0, a), (a, b), (b, len(text)))
            if low < high
        )
    else:
        sources.append(displayed_source(step.index, unit, context.digests)[1])
    return sources


def _relate(
    step: _Step,
    record: Assignment,
    context: _Context,
    window: _Round,
    asks: Asks,
    stores: Stores,
) -> Assignment:
    """Call C: connect this unit to other nodes in its topic and to system messages.

    A tool call filed under an aggregate that already has a node is asked only for what
    this step adds (C_STEP_SYSTEM_PROMPT).

    Two kinds of edge are taken out of the answer and the rest of it is kept: an edge
    whose two ends come from one speech, and a trigger from an aggregate's own observation
    into that aggregate. The code recognises both by itself, avoiding another model call
    just to remove invalid edges.
    """
    topic = record.topic
    assert topic is not None
    unit_nodes = _unit_nodes(record, topic, stores)
    known = {**stores.topic_nodes(topic), **stores.system_messages}
    if isinstance(step.unit, ToolCall) and set(unit_nodes) <= set(known):
        system, ask = C_STEP_SYSTEM_PROMPT, asks.step_relation
    else:
        system, ask = C_SYSTEM_PROMPT, asks.relation
    relations = [
        {"relation": name, "from": start, "to": end, "meaning": meaning}
        for name, (start, end, meaning) in _C_RELATIONS.items()
    ]

    same_speech = set(unit_nodes)
    if isinstance(step.unit, TextSegment):
        uuid = step.unit.item.source.uuid
        same_speech |= {
            i.id
            for span in stores.stores[topic].spans
            if span.source.uuid == uuid
            for i in span.intents
        }
    linkable = [i for i in known if i not in same_speech]
    more: dict[str, object] = {
        "relations": relations,
        "unit_intents": list(unit_nodes.values()),
    }

    def head(expanded: Mapping[str, int]) -> str:
        return _graph_header(step, context, topic, stores, expanded, linkable, more)

    own_aggregate = {
        i: node.aggregate for i, node in known.items() if isinstance(node, AggregateObservationNode)
    }
    observations = {i for i, n in known.items() if isinstance(n, _OBSERVATION_NODES)}
    allowed = set(linkable)
    # An aggregate is the AI's side too: acting on what the user said is a way of answering it.
    speakers: dict[str, Actor] = {
        i: n.actor if isinstance(n, IntentNode) else "ai"
        for i, n in known.items()
        if isinstance(n, IntentNode | AggregateNode)
    }
    unit_actor = _actor(step.unit) if isinstance(step.unit, TextSegment | UserSignal) else "ai"
    speakers |= {i: unit_actor for i in unit_nodes if i not in speakers}

    def parse(reply: str) -> list[Edge]:
        sources = _relation_sources(step, context, window)
        # The prompt shows expanded records after the current unit, but an excerpt's pieces follow
        # the conversation's order, so an expanded record must not count as later than the unit.
        sources = sorted(
            dict.fromkeys([*sources, *expanded_records]), key=lambda s: (s.item, s.offset)
        )

        got = [
            edge
            for edge in _CAnswer.model_validate_json(reply).edges
            if len({edge.from_, edge.to} & same_speech) < 2
            and not (edge.relation == "triggers" and edge.to == own_aggregate.get(edge.from_))
        ]
        errors = []
        edges = []
        for edge in got:
            ends = (edge.from_, edge.to)
            if not set(ends) & set(unit_nodes) or not set(ends) & allowed:
                errors.append(
                    f"{edge.relation} 必须一端在 unit_intents 里，另一端在 candidates 里。"
                )
                continue
            start, end, _ = _C_RELATIONS[edge.relation]
            kinds = tuple("observation" if e in observations else "intent" for e in ends)
            if kinds != (start, end):
                errors.append(f"{edge.relation} 的方向必须是 {start} -> {end}，{ends!r} 不是。")
            if (
                edge.relation == "responds"
                and set(ends) <= speakers.keys()
                and speakers[edge.from_] == speakers[edge.to]
            ):
                errors.append(
                    f"responds 只连用户和 AI 之间的相互回应，{ends!r} 两端都是"
                    f"{SPEAKER_NAMES[speakers[edge.from_]]}一方的。"
                )
            try:
                edges.append(
                    Edge.model_validate(
                        {
                            **edge.model_dump(by_alias=True),
                            "evidence": locate_quote(edge.evidence, sources),
                        }
                    )
                )
            except ValueError as error:
                errors.append(f"{ends!r}：{error}")
        if errors:
            raise ValueError("\n".join(errors))
        return edges

    try:
        render, expanded_records = _two_stage("C", step, context, window, system, head)
        result = window.decide("C", ask, render, parse)
    except WindowError as error:
        return _review(record, str(error))
    answered = result.answer
    if answered is None:
        return _review(
            record, f"call C gave no valid answer in {CALL_ATTEMPTS} attempts: {result.failure}"
        )
    return record.model_copy(update={"edges": answered})


def _parse_links(
    reply: str, unit_ids: set[str], rules: Sequence[str], sources: Sequence[SourceText]
) -> list[Edge]:
    errors = []
    edges = []
    for link in _SAnswer.model_validate_json(reply).links:
        if link.from_ not in unit_ids or link.to not in rules:
            errors.append(
                f"{link.from_} 必须在 unit_intents 里，{link.to} 必须在这一批 standing 里。"
            )
        try:
            edges.append(
                Edge.model_validate(
                    {
                        "from": link.from_,
                        "to": link.to,
                        "relation": "serves",
                        "evidence": locate_quote(link.evidence, sources),
                    }
                )
            )
        except ValueError as error:
            errors.append(f"{link.from_} -> {link.to}：{error}")
    if errors:
        raise ValueError("\n".join(errors))
    return edges


def _link_rules(
    step: _Step, record: Assignment, context: _Context, window: _Round, ask: Reviewable
) -> Assignment:
    """S has no topic graph to shrink by cutting. Keep the successful batches even on review."""
    assert record.topic is not None
    stores = context.stores
    nodes = _unit_nodes(record, record.topic, stores)
    current = f"<当前单元>\n{render_unit(step.unit, context.digests)}\n</当前单元>"
    edges = list(record.edges)
    errors = []
    earlier: list[str] = []
    for batch, standing in _standing_batches(stores, context.count):
        head = _header(
            step.unit, None, {"unit_intents": list(nodes.values()), "standing": standing}
        )
        first = batch[0]

        def render(tail: str, header: str = head) -> str:
            return _fitted_prompt(
                step,
                context,
                S_SYSTEM_PROMPT,
                append_tail(header, tail),
                window,
                _earlier_batches(current, earlier),
                topic_graph=False,
            )

        def parse(reply: str, rules: Sequence[str] = batch) -> list[Edge]:
            return _parse_links(reply, set(nodes), rules, _relation_sources(step, context, window))

        try:
            result = window.decide("S", ask, render, parse)
        except WindowError as error:
            errors.append(f"call S ({first}): {error}")
            continue
        answered = result.answer
        if answered is None:
            errors.append(
                f"call S gave no valid answer in {CALL_ATTEMPTS} attempts ({first}): {result.failure}"
            )
        else:
            assert result.reply is not None
            earlier.append(result.reply)
            edges.extend(answered)
    if errors:
        record = _review(record, "\n".join(filter(None, [record.review_reason, *errors])))
    return record.model_copy(update={"edges": edges})


def _parse_outcomes(reply: str, candidates: Sequence[str], needs_summary: bool) -> _DAnswer:
    answer = _DAnswer.model_validate_json(reply)
    errors = []
    for index, outcome in enumerate(answer.outcomes, start=1):
        if outcome.target not in candidates:
            errors.append(f"outcomes 第 {index} 项的 target 不在 candidates 里。")
    targets = [o.target for o in answer.outcomes]
    if len(targets) != len(set(targets)):
        errors.append("每个目标只能出现一次。")
    if needs_summary and not answer.summary.strip():
        errors.append("summary 不能为空。")
    if errors:
        raise ValueError("\n".join(errors))
    return answer


def _outcome_edges(
    node_id: str,
    answer: _DAnswer,
    evidence: Pointers,
    earlier: dict[tuple[str, str], Pointers],
) -> list[Edge]:
    """Edges of the answer; one `earlier` already holds keeps the evidence it was first given.

    The address points at the representation D saw, the level-1 digest.
    """
    return [
        Edge.model_validate(
            {
                "from": node_id,
                "to": o.target,
                "relation": o.relation,
                "evidence": earlier.get((o.target, o.relation), evidence),
            }
        )
        for o in answer.outcomes
    ]


def _observe(
    step: _Step,
    unit: Observation,
    record: Assignment,
    context: _Context,
    window: _Round,
    asks: Asks,
    stores: Stores,
) -> Assignment:
    """Call D: which intents the observation shows done or blocked, and where its text goes.

    A tool result updates its aggregates' observation nodes, whatever the outcomes. A
    pushed observation always gets a standalone node. A failure keeps the digest on
    a standalone node marked for review.
    """
    shown = displayed_source(step.index, unit, context.digests)[1]
    known_text = shown.text
    evidence = (Address(step.index, shown.source, 0, len(known_text)),)
    aggregates = [] if unit.is_system_message else stores.aggregates_of(unit.digest_key)
    if record.topic is not None and aggregates:
        record = record.model_copy(update={"tool_result": known_text})

    def failed(reason: str) -> Assignment:
        built = NewObservation(
            id=stores.next_observation_id(),
            label=known_text,
        )
        return _review(record, reason).model_copy(update={"observations": [built]})

    review = context.digests.result(unit).review_reason
    if review is not None:
        window.capped_reviews.append(f"level-1 compression: {review}")
    topic = record.topic
    if topic is None and not unit.is_system_message:
        return failed("The tool call that produced this has no topic.")
    if not known_text.strip():
        return failed("The observation has no text to cite.")
    candidates = [
        i
        for key, store in stores.stores.items()
        if key is not None and (topic is None or key == topic)
        for i, n in store.meta.graph.nodes.items()
        if isinstance(n, AggregateNode) or (isinstance(n, IntentNode) and n.actor != "system")
    ]

    def judge(
        system: str,
        ask: Reviewable,
        needs_summary: bool,
        more: dict[str, object],
    ) -> _DAnswer | str:
        """The answer of call D, or why there is none."""
        try:
            extra = {"relations": ["satisfies", "blocks"], **more}
            render, _ = _two_stage(
                "D",
                step,
                context,
                window,
                system,
                lambda expanded: _graph_header(
                    step, context, topic, stores, expanded, candidates, extra
                ),
            )
            result = window.decide(
                "D", ask, render, lambda r: _parse_outcomes(r, candidates, needs_summary)
            )
        except WindowError as error:
            return str(error)
        if result.answer is None:
            return f"call D gave no valid answer in {CALL_ATTEMPTS} attempts: {result.failure}"
        return result.answer

    if unit.is_system_message:
        judged = judge(D_SUMMARY_SYSTEM_PROMPT, asks.outcome_summary, True, {})
        if isinstance(judged, str):
            return failed(judged)
        text = judged.summary.strip()
        node_id = stores.next_observation_id()
        built = NewObservation(id=node_id, label=text)
        edges = _outcome_edges(node_id, judged, evidence, {})
        return record.model_copy(update={"edges": edges, "observations": [built]})

    assert topic is not None
    if not aggregates:
        return failed("The tool call that produced this has no aggregate to file it under.")
    updated: list[NewAggregateObservation] = []
    all_edges: list[Edge] = []
    opened = 0
    for aggregate in aggregates:
        existing = stores.aggregate_observation(topic, aggregate)
        old_edges = [
            edge
            for edge in stores.stores[topic].meta.graph.edges
            if edge.from_ == existing and edge.relation in ("satisfies", "blocks")
        ]
        if existing is None:
            judged = judge(D_SYSTEM_PROMPT, asks.outcome, False, {"aggregate": aggregate})
        else:
            more: dict[str, object] = {
                "aggregate": aggregate,
                "aggregate_observation": stores.topic_nodes(topic)[existing].label,
                "outcomes_so_far": [{"relation": e.relation, "target": e.to} for e in old_edges],
            }
            judged = judge(D_UPDATE_SYSTEM_PROMPT, asks.outcome_update, True, more)
        if isinstance(judged, str):
            return failed(judged)
        label = known_text if existing is None else judged.summary.strip()
        node_id = existing or stores.next_observation_id(opened)
        opened += existing is None
        updated.append(NewAggregateObservation(id=node_id, aggregate=aggregate, label=label))
        earlier: dict[tuple[str, str], Pointers] = {
            (e.to, e.relation): e.evidence for e in old_edges
        }
        all_edges.extend(_outcome_edges(node_id, judged, evidence, earlier))
    return record.model_copy(update={"edges": all_edges, "aggregate_observations": updated})


def _review(record: Assignment, reason: str) -> Assignment:
    return record.model_copy(update={"needs_review": True, "review_reason": reason})


def fold_saved(stores: Stores, position: int, step: _Step, record: Assignment) -> None:
    """A bad graph reference invalidates the checkpoint before publication."""
    try:
        for intent in record.intents:
            stores.resolve(intent.evidence)
        for edge in record.edges:
            stores.resolve(edge.evidence)
        into_stores(stores, step, record)
    except (ValueError, KeyError) as error:
        raise SavedRunMismatch(f"Unit {position} ({record.unit})", str(error)) from error


def into_stores(stores: Stores, step: _Step, record: Assignment) -> None:
    """Register the record's new intents and put the unit's span in its store.

    A unit marked needs_review puts its span and new observation nodes up for review.
    """
    unit, topic = step.unit, record.topic
    review = record.needs_review
    if topic is not None and topic not in stores.stores:
        stores.open_topic(topic)
    if isinstance(unit, Observation):
        for observation in record.observations:
            stores.add_observation(topic, observation.id, observation.label, unit, review=review)
        if unit.is_system_message:
            by_topic: dict[str, list[Edge]] = {}
            for edge in record.edges:
                by_topic.setdefault(stores.topic_of(edge.to), []).append(edge)
            for target_topic, edges in by_topic.items():
                stores.add_edges(target_topic, edges)
            return
        if record.tool_result is not None:
            assert topic is not None and unit.tool_use_id is not None
            stores.add_tool_pair(topic, unit.tool_use_id, record.tool_result)
        for built in record.aggregate_observations:
            assert topic is not None
            stores.set_aggregate_observation(topic, built.id, built.aggregate, built.label)
        stores.add_edges(topic, record.edges)
        return
    spans = [
        SpanIntent(id=i.id, evidence=i.evidence, explicit=i.explicit, note=i.note or None)
        for i in record.intents
    ]
    if isinstance(unit, TextSegment) and isinstance(unit.item, SystemRules):
        stores.add_rules(
            unit.item,
            (unit.segment.start, unit.segment.end),
            spans,
            {i.id: i.label for i in record.intents if i.label is not None},
            {i.id: i.details_of for i in record.intents if i.details_of is not None},
            review or unit.segment.needs_review,
        )
        return
    had_node = set(stores.topic_nodes(topic)) if topic is not None else set()
    aggregates: set[str] = set()
    for intent in record.intents:
        assert topic is not None
        if intent.aggregate is None:
            if intent.label is not None:
                stores.register_intent(
                    topic, intent.id, intent.label, _actor(unit), intent.done_when_said
                )
            continue
        aggregates.add(intent.aggregate)
        if intent.label is not None:
            stores.register_aggregate(topic, intent.aggregate, intent.label)
        if intent.text is not None:
            stores.register_tool_intent(topic, intent.aggregate, intent.id, intent.text)
    if isinstance(unit, TextSegment):
        segment = unit.segment
        assert isinstance(unit.item, Speech)
        span = stores.add_segment(
            topic, unit.item, (segment.start, segment.end), spans, review or segment.needs_review
        )
    elif isinstance(unit, UserSignal):
        span = stores.add_user_signal(topic, unit, spans, review)
    else:
        span = stores.add_tool_call(topic, unit, step.index, spans, frozenset(aggregates), review)
    details = [
        Edge.model_validate(
            {"from": i.id, "to": i.details_of, "relation": "serves", "evidence": i.evidence}
        )
        for i in record.intents
        if i.details_of is not None
    ]
    stores.add_edges(
        topic,
        [
            e.model_copy(update={"span": span, "via": _via(e, record, aggregates & had_node)})
            for e in [*details, *record.edges]
        ],
    )


def _via(edge: Edge, record: Assignment, stepped: set[str]) -> list[str] | None:
    """This step's tool-call intents under the end of `edge` that is a later step's aggregate."""
    for end in (edge.from_, edge.to):
        if end in stepped:
            return list(dict.fromkeys(i.id for i in record.intents if i.aggregate == end))
    return None


def _graph_header(
    step: _Step,
    context: _Context,
    topic: str | None,
    stores: Stores,
    expanded: Mapping[str, int],
    candidates: Sequence[str] | None = None,
    more: dict[str, object] | None = None,
) -> str:
    extra = _graph_fields(stores, expanded, topic)
    if candidates is not None:
        extra["candidates"] = candidates
    extra.update(more or {})
    return _header(step.unit, context.topics, extra)


def _prompt(
    step: _Step,
    context: _Context,
    system: str,
    head: str,
    in_force: Sequence[ToolCompression],
    current: str,
    rounds: int,
) -> str:
    """The prompt of one call for `step`; raises WindowError when the window does not fit.

    A rule has no window. Other units see the conversation up to this unit.
    `system` only counts against the budget.
    """
    items, digests, count = context.items, context.digests, context.count
    item = items[step.index]
    fixed = f"{current}\n\n{head}"
    if not isinstance(item, SystemRules):
        fixed = f"<此前的对话>\n\n</此前的对话>\n\n{fixed}"
    room = PROMPT_BUDGET - count(system) - count(fixed)
    window = window_text(
        items, _round_low(step), step.index, digests, in_force, room, count, rounds
    )
    if isinstance(item, SystemRules):
        return f"{current}\n\n{head}"
    return f"<此前的对话>\n{window}\n</此前的对话>\n\n{current}\n\n{head}"


def unit_actor(unit: Unit) -> Actor | Literal["environment"]:
    """The source role shared by prompt headers and replay."""
    if isinstance(unit, Observation):
        return "system" if unit.origin == "system" else "environment"
    if isinstance(unit, ToolCall):
        return "ai"
    return _actor(unit)


def _header(
    unit: Unit,
    topics: Sequence[tuple[str, str]] | None,
    extra: dict[str, object],
) -> str:
    ref = unit_ref(unit)
    source = unit.item.source if isinstance(unit, TextSegment) else unit.source
    described: dict[str, object] = {
        "kind": ref.kind,
        "actor": unit_actor(unit),
        "session": source.session,
        "timestamp": source.timestamp.isoformat(),
    }
    if ref.chars is not None:
        described["chars"] = list(ref.chars)
    if isinstance(unit, TextSegment) and isinstance(unit.item, SystemRules):
        described.update(name=unit.item.name, heading=unit.item.heading)
    header: dict[str, object] = {
        **(
            {"topics": [{"id": topic_id, "title": title} for topic_id, title in topics]}
            if topics is not None
            else {}
        ),
        "unit": described,
        **{key: value for key, value in extra.items() if value is not None},
    }
    return header_block(header)


def render_unit(unit: Unit, digests: Digests) -> str:
    """The unit as the <当前单元> block shows it; a speech segment is marked inside its speech."""
    if not isinstance(unit, TextSegment):
        return round_entry(unit, digests)
    body, segment = unit.item.body, unit.segment
    marked = (
        f"{body[: segment.start]}<当前段落>{body[segment.start : segment.end]}"
        f"</当前段落>{body[segment.end :]}"
    )
    images = "".join(f"\n[图片] {path}" for path in unit.item.images)
    return f"【{speaker_label(unit.item)}】\n{marked}{images}"


def write_topic_files(out: Path, topics: Sequence[TopicEntry], stores: Stores) -> None:
    """Rewrite topics.yaml and every store file, the unassigned one included."""
    listing = {"topics": [topic.model_dump() for topic in topics]}
    out.mkdir(parents=True, exist_ok=True)
    (out / "topics.yaml").write_text(
        STORE_HEADER + yaml.safe_dump(listing, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    write_stores(out / "topics", stores, {topic.id: Path(topic.file) for topic in topics})
    write_evidence(out / EVIDENCE_FILE, stores)


def _place(assignment: Assignment) -> str:
    if assignment.unit.is_system_message:
        return "system messages"
    if assignment.unit.kind == "system_segment":
        return "standing"
    return assignment.topic or "unassigned"


def log_lines(assignment: Assignment) -> list[str]:
    """The run.log lines for `assignment`; empty when it is not worth a human's look."""
    unit = assignment.unit
    where = f"{unit.kind} {unit.uuid}" + (f" chars {list(unit.chars)}" if unit.chars else "")
    if unit.tool_use_id:
        where += f" tool_use_id {unit.tool_use_id}"
    lines = []
    if assignment.new_title is not None:
        lines.append(f"new topic {assignment.topic}: {assignment.new_title} (opened by {where})")
    if assignment.placeholder:
        source = "rule section" if unit.kind == "system_segment" else "speech"
        lines.append(f"whole {source} has no intent, placeholder span: {where}")
    place = _place(assignment)
    if assignment.review_reason is not None:
        lines.append(f"needs_review in {place}: {where}: {assignment.review_reason}")
    for reason in assignment.capped_reviews:
        status = "capped" if "thinking reached" in reason else "needs_review"
        lines.append(f"{status} in {place}: {where}: {reason}")
    return lines


def main() -> None:
    """CLI entry point: extract a conversation into --out, continuing at its checkpoint."""
    parser = argparse.ArgumentParser(description="Assign conversation units to topics.")
    parser.add_argument("merged", type=Path)
    parser.add_argument("--digests", type=Path, required=True)
    parser.add_argument("--segments", type=Path, required=True)
    parser.add_argument("--backend", choices=["claude", "codex", "hive"], default="hive")
    parser.add_argument("--model", default="qwen38-27b-pool-medium")
    parser.add_argument("--effort", choices=["low", "medium", "high", "xhigh"], default="xhigh")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--window-rounds", type=window_rounds, default=DEFAULT_WINDOW_ROUNDS)
    parser.add_argument(
        "--stream",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="hive only: read the reply as a stream or as one block",
    )
    args = parser.parse_args()
    check_build_cutter()

    merged, out, segments = args.merged, args.out, args.segments
    while (cut := _run_part(args, merged, out, segments)) is not None:
        directory = next_part_dir(out.parent)
        items = list(conversation_units(merged))
        cut_index = next(
            i
            for i, item in enumerate(items)
            if isinstance(item, Speech) and item.source.uuid == cut
        )
        lead = items[window_reach(items, cut_index, args.window_rounds)].source.uuid
        merged = write_part(
            merged,
            record_line(merged, lead),
            None,
            cut,
            directory,
            out.parent,
            f"context full before {cut}",
            standing=out / STANDING_FILE,
        )
        out, segments = directory / "extract", directory / "segments.jsonl"
        print(
            f"context full before record {cut}; the rest runs as the part in {directory}",
            flush=True,
        )


def _run_part(args: argparse.Namespace, merged: Path, out: Path, segments: Path) -> str | None:
    """Run one part; the uuid of the record to cut the session before when its context fills."""
    items = list(conversation_units(merged))
    assignments_path = out / "assignments.jsonl"
    done = load_assignments(assignments_path)
    topics = topics_from(done, out)
    compressions_path = out / "tool_compressions.jsonl"
    calls = CallLog(path=out / CALLS_FILE)

    def send_to(name: str, system: str, schema: dict[str, Any]) -> Ask:
        send = asker(
            args.backend,
            args.model,
            args.effort,
            system,
            schema,
            args.stream,
            calls,
            name,
            refuse_capped=True,
        )

        def logged(prompt: str) -> str:
            # Fitting the first prompt can fail before the call log is needed.
            if not out.is_dir():
                out.mkdir(parents=True, exist_ok=True)
            return send(prompt)

        return logged

    ask = partial(Reviewable.bind, send_to)
    asks = Asks(
        segment=ask("segment", SEGMENT_SYSTEM_PROMPT, SEGMENT_SCHEMA),
        rule_segment=ask("rule_segment", RULE_SEGMENT_SYSTEM_PROMPT, SEGMENT_SCHEMA),
        topic=ask("topic", T_SYSTEM_PROMPT, T_SCHEMA),
        signal=ask("signal", A_SYSTEM_PROMPT, A_SCHEMA),
        registry=ask("registry", B_SYSTEM_PROMPT, B_SCHEMA),
        rule_registry=ask("rule_registry", RULE_B_SYSTEM_PROMPT, B_SCHEMA),
        aggregate=ask("aggregate", G_SYSTEM_PROMPT, G_SCHEMA),
        tool_intent=ask("tool_intent", L_SYSTEM_PROMPT, L_SCHEMA),
        relation=ask("relation", C_SYSTEM_PROMPT, C_SCHEMA),
        step_relation=ask("step_relation", C_STEP_SYSTEM_PROMPT, C_SCHEMA),
        standing=ask("standing", S_SYSTEM_PROMPT, S_SCHEMA),
        outcome=ask("outcome", D_SYSTEM_PROMPT, D_SCHEMA),
        outcome_summary=ask("outcome_summary", D_SUMMARY_SYSTEM_PROMPT, D_SUMMARY_SCHEMA),
        outcome_update=ask("outcome_update", D_UPDATE_SYSTEM_PROMPT, D_SUMMARY_SCHEMA),
        round=ask("round", ROUND_SYSTEM_PROMPT, SUMMARY_SCHEMA),
        expand={
            call: send_to(f"expand_{call}", prompt, NEED_SCHEMA)
            for call, prompt in EXPANSION_PROMPTS.items()
        },
    )
    stores = Stores(merged_file=str(merged), items=items, standing=initial_standing(merged))
    start = unit_start(merged, items)
    cached, digests = load_segments(segments), load_digests(args.digests)
    results = extract_units(
        items,
        cached,
        digests,
        done,
        load_compressions(compressions_path),
        asks,
        qwen_tokens,
        stores,
        args.window_rounds,
        start,
    )
    stop = block_stop(out, items)
    if stop < len(items):
        require_complete(items, start, stop, cached, digests, done)
        write_topic_files(out, topics, stores)
        return items[stop].source.uuid
    position = len(done)
    try:
        # Empty speeches have no unit. Delay their checkpoint until a cut can
        # leave some work in this part, or extraction ends successfully.
        pending: list[Assignment | ToolCompression | MessageSegments] = []
        for event in results:
            pending.append(event)
            if not isinstance(event, MessageSegments) or event.segments:
                break
        out.mkdir(parents=True, exist_ok=True)
        with (
            assignments_path.open("a", encoding="utf-8") as assignment_file,
            compressions_path.open("a", encoding="utf-8") as compressions,
            (out / "run.log").open("w", encoding="utf-8") as log,
            segments.open("a", encoding="utf-8") as segment_file,
        ):
            log.writelines(line + "\n" for record in done for line in log_lines(record))
            log.flush()
            for assignment in chain(pending, results):
                if isinstance(assignment, MessageSegments):
                    segment_file.write(assignment.model_dump_json() + "\n")
                    segment_file.flush()
                    continue
                if isinstance(assignment, ToolCompression):
                    compressions.write(assignment.model_dump_json() + "\n")
                    compressions.flush()
                    print(
                        f"compressed the tool records of items {assignment.begin}-"
                        f"{assignment.through - 1}",
                        flush=True,
                    )
                    continue
                assignment_file.write(assignment.model_dump_json() + "\n")
                assignment_file.flush()
                if assignment.new_title is not None:
                    topics = [*topics, *topics_from([assignment], out)]
                write_topic_files(out, topics, stores)
                for line in log_lines(assignment):
                    log.write(line + "\n")
                    log.flush()
                    print(line, file=sys.stderr, flush=True)
                place = _place(assignment)
                print(f"{position}: {assignment.unit.kind} -> {place}", flush=True)
                position += 1

    except ContextFull as full:
        cut = _cut_index(items, full.index)
        try:
            _roll_back(out, items, cached, digests, start, cut, merged)
        except WindowError as error:
            raise WindowError(f"{full}. {error}") from full
        return items[cut].source.uuid
    write_topic_files(out, topics, stores)
    return None


def _cut_index(items: Sequence[Item], index: int) -> int:
    """Rewinding to one call can expose another pair across the new boundary."""
    cut = round_start(items, index)
    results = {
        item.tool_use_id: i
        for i, item in enumerate(items)
        if isinstance(item, Observation) and not item.is_system_message
    }
    for i in range(cut - 1, -1, -1):
        call = items[i]
        if i < cut and isinstance(call, ToolCall) and results.get(call.tool_use_id, -1) >= cut:
            cut = round_start(items, i)
    return cut


def _roll_back(
    out: Path,
    items: Sequence[Item],
    segments: dict[str, list[Segment]],
    digests: Digests,
    start: int,
    cut: int,
    merged: Path,
) -> None:
    """Take the units from items[cut] on out of this part, since the next part runs them again.

    Their records, and the store files of the topics only they opened, move to
    after-cut/. The retained records define the remaining stores.
    """
    assignments_path = out / "assignments.jsonl"
    done = load_assignments(assignments_path)
    steps = walk_so_far(items, segments, digests, start)
    saved = paired(steps, done)
    kept = sum(1 for step, _ in saved if step.index < cut)
    if not kept:
        raise WindowError(f"No complete round before the cut at item {cut}.")
    stores = Stores(merged_file=str(merged), items=items, standing=initial_standing(merged))
    stores.digests = digests
    stores.compressions = load_compressions(out / "tool_compressions.jsonl")
    for position, (step, record) in enumerate(saved[:kept]):
        fold_saved(stores, position, step, record)
    require_complete(items, start, cut, segments, digests, done[:kept])
    if kept < len(saved):
        remainder = stores.fork()
        for position, (step, record) in enumerate(saved[kept:], kept):
            fold_saved(remainder, position, step, record)
    boundary = Cut(index=cut, uuid=items[cut].source.uuid)
    moved = (out / CUT_FILE).parent
    (moved / "topics").mkdir(parents=True, exist_ok=True)
    (moved / "assignments.jsonl").write_text(
        "".join(a.model_dump_json() + "\n" for a in done[kept:]), encoding="utf-8"
    )
    assignments_path.write_text(
        "".join(a.model_dump_json() + "\n" for a in done[:kept]), encoding="utf-8"
    )
    stale = [Path(t.file) for t in topics_from(done[kept:], out)]
    if None not in stores.stores:
        stale.append(out / "topics" / UNASSIGNED_FILE)
    for path in stale:
        if path.exists():
            path.replace(moved / "topics" / path.name)
    (out / "run.log").write_text(
        "".join(line + "\n" for record in done[:kept] for line in log_lines(record)),
        encoding="utf-8",
    )
    write_topic_files(out, topics_from(done[:kept], out), stores)
    (out / CUT_FILE).write_text(boundary.model_dump_json() + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
