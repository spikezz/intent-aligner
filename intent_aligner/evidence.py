"""Evidence addresses in a single run: each piece is [item, source, begin, end]."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Annotated, Literal, NamedTuple

from pydantic import AfterValidator, Field, StrictInt

Basis = Literal["r", "d", "c", "s"]
Index = Annotated[StrictInt, Field(ge=0)]


class Address(NamedTuple):
    """Characters [begin, end) of one representation of timeline item `item`.

    `source` is r for the item's raw text, d for its level-1 digest, c for the window
    compression that begins at it. For s, `item` indexes standing spans and the
    range is local to the span's text.
    """

    item: Index
    source: Basis
    begin: Index
    end: Index


def _check_range(address: Address) -> Address:
    if address.end <= address.begin:
        raise ValueError("an evidence range must contain at least one character")
    return address


Piece = Annotated[Address, AfterValidator(_check_range)]
Pointers = Annotated[tuple[Piece, ...], Field(min_length=1)]


class SourceText(NamedTuple):
    """Text a prompt showed, with the address it came from; `offset` is where `text` starts."""

    item: int
    source: Basis
    text: str
    offset: int = 0


def locate_quote(quote: str, sources: Sequence[SourceText], *, unique: bool = True) -> Pointers:
    """Find the ordered excerpts. The earliest and latest valid matches detect ambiguity."""
    pieces: list[str] = []
    for excerpt in quote.split("…"):
        piece = excerpt.strip()
        if not piece:
            continue
        # A blank line can belong to one source or separate two blocks in the prompt.
        if "\n\n" in piece and not any(piece in source.text for source in sources):
            pieces.extend(part.strip() for part in piece.split("\n\n") if part.strip())
        else:
            pieces.append(piece)
    if not pieces:
        raise ValueError("evidence 必须包含可定位的文字。")

    def scan(backwards: bool) -> tuple[Address, ...]:
        ordered = list(reversed(sources)) if backwards else sources
        pos = 0
        limit: int | None = None
        found = []
        for piece in reversed(pieces) if backwards else pieces:
            while pos < len(ordered):
                src = ordered[pos]
                at = (
                    src.text.rfind(piece, 0, limit)
                    if backwards
                    else src.text.find(piece, limit or 0)
                )
                if at >= 0:
                    begin = src.offset + at
                    found.append(Address(src.item, src.source, begin, begin + len(piece)))
                    limit = at if backwards else at + len(piece)
                    break
                pos += 1
                limit = None
            else:
                raise ValueError(f"evidence {quote[:200]!r} 不是所示记录中按顺序出现的原文摘录。")
        return tuple(reversed(found)) if backwards else tuple(found)

    result = scan(False)
    if unique and result != scan(True):
        raise ValueError(f"evidence {quote[:200]!r} 有多个可能的出处。请加上能区分出处的上下文。")
    return result
