"""Read relay headers without interpreting markup inside the sender's words."""

from __future__ import annotations

import re
from collections.abc import Iterator

from intent_aligner.units import Relay

_OPEN = re.compile(r"""<channel\s+(?:[^>"']|"[^"]*"|'[^']*')*>""")
_BOUNDARY = re.compile(r"<channel(?=\s)|</channel>")
_ATTRIBUTE = re.compile(r"""([\w:-]+)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+))""")
_BRIDGE = re.compile(r"<bridge_context>(.*?)</bridge_context>(?:\r?\n){0,2}", re.S)
_HEADER_LINE = re.compile(r"(?m)^[ \t]*(\w+):[ \t]*([^\r\n]*)")


def _fields(pairs: Iterator[tuple[str, str]]) -> dict[str, str]:
    fields: dict[str, str] = {}
    for key, value in pairs:
        if (
            key in ("source", "user", "user_id", "sender_id", "image_path", "chat_id")
            and fields.setdefault(key, value) != value
        ):
            raise ValueError(f"Conflicting relay attribute {key}.")
    return fields


def _sender(fields: dict[str, str]) -> str | None:
    return fields.get("user") or fields.get("user_id") or fields.get("sender_id") or None


def bridge(text: str) -> tuple[str, Relay] | None:
    """Bridge metadata ends before the body of this individual text block."""
    match = _BRIDGE.match(text.lstrip())
    if not match:
        return None
    fields = _fields((m[1], m[2]) for m in _HEADER_LINE.finditer(match[1]))
    return match.string[match.end() :], Relay(
        via="bridge", sender=_sender(fields), envelope=match[0].rstrip("\r\n")
    )


def channels(text: str, *, typed: bool) -> Iterator[tuple[str, str, Relay | None, tuple[str, ...]]]:
    """Only balanced top-level siblings can establish a new sender."""
    start = 0
    depth = 0
    opening: re.Match[str] | None = None
    ranges = []
    unbalanced = False
    for boundary in _BOUNDARY.finditer(text):
        if boundary.start() < start:
            continue
        if boundary[0] == "</channel>":
            if not depth:
                unbalanced = True
                break
            depth -= 1
            if not depth and opening is not None:
                ranges.append((opening, boundary.start(), boundary.end()))
        elif header := _OPEN.match(text, boundary.start()):
            start = header.end()
            if depth == 0:
                opening = header
            depth += 1
    if depth or unbalanced:
        if typed:
            raise ValueError("Incomplete channel markup.")
        first = _OPEN.search(text)
        if first:
            ranges = [(first, len(text), len(text))]
    end = 0
    for tag, close, stop in ranges:
        fields = _fields((m[1], m[2] or m[3] or m[4] or "") for m in _ATTRIBUTE.finditer(tag[0]))
        if not fields.get("source"):
            continue
        if (outside := text[end : tag.start()]).strip():
            yield outside, outside, None, ()
        relay = Relay(via=fields["source"], sender=_sender(fields), envelope=tag[0])
        images = (fields["image_path"],) if fields.get("image_path") else ()
        yield text[tag.start() : stop], text[tag.end() : close], relay, images
        end = stop
    if (tail := text[end:]).strip():
        yield tail, tail, None, ()
