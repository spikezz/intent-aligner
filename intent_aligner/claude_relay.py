"""Separate relay metadata from the user text inside Claude deliveries."""

from __future__ import annotations

import re
from collections.abc import Iterator

import attrs

from intent_aligner.units import Relay

_BRIDGE = re.compile(r"<bridge_context>(.*?)</bridge_context>", re.DOTALL)
_CHANNEL = re.compile(r"""(<channel\s+(?:[^>"']|"[^"]*"|'[^']*')*>)(.*?)</channel>""", re.DOTALL)
_ATTRIBUTE = re.compile(r"""([\w:-]+)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+))""")
_SEPARATOR = re.compile(r"^(?:\r?\n){1,2}")
_FRAMING_NEWLINES = re.compile(r"^\r?\n|\r?\n\Z")


def _sender(fields: dict[str, str]) -> str | None:
    return fields.get("user") or fields.get("user_id") or fields.get("sender_id") or None


@attrs.frozen
class Delivery:
    """A single sender's delivery, including the original queue matching key."""

    raw: str
    body: str
    relay: Relay | None = None
    images: tuple[str, ...] = ()


def deliveries(text: str) -> Iterator[Delivery]:
    """Split a batch by sender while preserving the original text of each envelope."""
    bridge = _BRIDGE.match(text.lstrip())
    if bridge:
        fields = dict(re.findall(r"(?m)^[ \t]*(\w+):[ \t]*([^\r\n]*)", bridge[1]))
        relay = Relay(via="bridge", sender=_sender(fields), envelope=bridge[0])
        yield Delivery(text, _SEPARATOR.sub("", bridge.string[bridge.end() :]), relay)
        return
    if not text.lstrip().startswith("<channel "):
        yield Delivery(text, text)
        return
    end = 0
    for tag in _CHANNEL.finditer(text):
        fields = {
            k: double or single or plain for k, double, single, plain in _ATTRIBUTE.findall(tag[1])
        }
        if not fields.get("source"):
            continue
        if (outside := text[end : tag.start()]).strip():
            yield Delivery(outside, outside)
        relay = Relay(via=fields["source"], sender=_sender(fields), envelope=tag[1])
        images = (fields["image_path"],) if fields.get("image_path") else ()
        # The relay puts a line break on each side of the text, including preformatted messages.
        yield Delivery(tag[0], _FRAMING_NEWLINES.sub("", tag[2]), relay, images)
        end = tag.end()
    if (tail := text[end:]).strip():
        yield Delivery(tail, tail)
