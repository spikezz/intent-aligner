"""An intent as the steps that find one write it: text, evidence, and whether it was said.

Segmentation writes the intents of speech segments, call A those of user signals and
level-1 compression those of tool calls; the main loop takes them as they are, so all
share this model, its JSON schema and the evidence check. What a user or the AI states
also says whether saying it already did it (StatedIntent).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

INTENT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "text": {"type": "string", "minLength": 1},
        "evidence": {"type": "string", "minLength": 1},
        "explicit": {"type": "boolean"},
        "note": {"type": "string"},
    },
    "required": ["text", "evidence", "explicit", "note"],
    "additionalProperties": False,
}


DONE_WHEN_SAID_RULE = (
    "done_when_said：说完这些话时，text 这件事是不是已经做成了。告知、说明、建议、汇报和向对方提问，"
    "说出来就做成了，是 true；说话的一方宣布自己接下来要做的事，或者请对方去做的事（包括请对方去查清楚某件事、同意对方提出要去做的事），"
    "要等之后有人去做，是 false。"
)

STATED_INTENT_SCHEMA: dict[str, Any] = {
    **INTENT_SCHEMA,
    "properties": {**INTENT_SCHEMA["properties"], "done_when_said": {"type": "boolean"}},
    "required": [*INTENT_SCHEMA["required"], "done_when_said"],
}


class Intent(BaseModel):
    """One intent of a unit; `note` gives the grounds whenever `explicit` is false."""

    model_config = ConfigDict(frozen=True)

    text: str = Field(min_length=1)
    evidence: str = Field(min_length=1)
    explicit: bool
    note: str

    @model_validator(mode="after")
    def _inferred_has_grounds(self) -> Intent:
        if not self.explicit and not self.note.strip():
            raise ValueError(f"意图 {self.text!r} 的 explicit 是 false，note 必须写推断依据")
        return self


class StatedIntent(Intent):
    """An intent a user or the AI stated; `done_when_said` marks one that saying it already did.

    Such an intent is done when registered, because no observation would ever show that
    something was said. The default is for segments files written before the field existed,
    whose runs treated every intent as pending.
    """

    done_when_said: bool = False


def is_excerpt(evidence: str, text: str) -> bool:
    """Whether every `…`-separated piece of `evidence` occurs in `text`, in order.

    Examples:
        >>> is_excerpt("调查清楚…使用方法", "调查清楚这个项目的使用方法，")
        True
        >>> is_excerpt("使用方法…调查清楚", "调查清楚这个项目的使用方法，")
        False
    """
    pieces = [p.strip() for p in evidence.split("…") if p.strip()]
    if not pieces:
        return False
    position = 0
    for piece in pieces:
        found = text.find(piece, position)
        if found < 0:
            return False
        position = found + len(piece)
    return True


def stray_evidence(intents: Sequence[Intent], text: str) -> list[str]:
    """The evidence of `intents` that is not an excerpt of `text`."""
    return [i.evidence for i in intents if not is_excerpt(i.evidence, text)]
