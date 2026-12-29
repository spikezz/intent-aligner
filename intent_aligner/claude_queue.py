"""One-to-one matching of Claude queue operations and delivered utterances."""

from __future__ import annotations

import re
from collections import OrderedDict, defaultdict, deque
from typing import Any

import attrs

from intent_aligner.claude_speech import Part, parts

type Position = tuple[int, int]
type Key = tuple[str, str | None, str]
type Ids = tuple[str | None, str | None]
SYSTEM_DELIVERIES = frozenset({"scheduled", "meta", "skill", "task_notification", "peer"})
_ATTACHED = re.compile(r"\A(?:\[(?:image|document)\]\n)+|(?:\n\[(?:image|document)\])+\Z")
_PEER = re.compile(r"<(cross-session-message|agent-message)\b[^>]*>(.*)</\1>", re.S)


def canonical(piece: Part) -> str:
    """Plain and CLI-wrapped commands address the same submission."""
    if piece.kind in ("meta", "skill"):
        return piece.raw
    if piece.kind == "goal":
        return "/goal " + piece.body
    if piece.kind == "shell":
        return "! " + piece.body.removeprefix("<bash-input>").removesuffix("</bash-input>")
    if piece.kind == "speech" and piece.relay is None and piece.body.startswith("!"):
        return "! " + piece.body[1:].lstrip()
    if piece.kind == "peer" and (match := _PEER.fullmatch(piece.body)):
        return match[2]
    return piece.body


def _key(part: Part) -> Key:
    via = part.kind if part.kind in SYSTEM_DELIVERIES else "user"
    # A coordinator adds its relay label after enqueue. Channel headers already
    # identify the sender in the submission and must still match the delivery.
    relay = part.relay
    if relay and relay.via == "coordinator" and not relay.sender and not relay.envelope:
        relay = None
    return (
        relay.via if relay else via,
        relay.sender if relay else None,
        " ".join(canonical(part).split()),
    )


@attrs.frozen(kw_only=True)
class _Entry:
    line: Position
    text: str
    pieces: tuple[Part, ...]
    keys: tuple[Key, ...]
    ids: Ids
    operation: str


@attrs.frozen(kw_only=True)
class _Delivery:
    line: Position
    keys: tuple[Key, ...]
    ids: Ids
    raw: str
    system: bool


@attrs.frozen(kw_only=True)
class Ledger:
    """Keep fallback locations independent of the order in which exits resolve."""

    _entries: list[_Entry] = attrs.Factory(list)
    _deliveries: list[_Delivery] = attrs.Factory(list)
    fallback: dict[Position, list[tuple[Part, bool]]] = attrs.Factory(dict)
    matched: set[Position] = attrs.Factory(set)

    def operation(self, line: Position, row: dict[str, Any]) -> None:
        """Empty enqueues still occupy a slot for positional exits."""
        pieces = tuple(parts(row))
        self._entries.append(
            _Entry(
                line=line,
                text=row.get("content") or "",
                pieces=pieces,
                keys=tuple(_key(p) for p in pieces if p.kind != "reminder"),
                ids=(row.get("commandUuid"), row.get("deliveryId")),
                operation=row["operation"],
            )
        )

    def delivery(self, line: Position, piece: Part, attachment: dict[str, Any]) -> None:
        """Each sender in a batch owns one independently consumable delivery."""
        key = _key(piece)
        system = piece.kind in SYSTEM_DELIVERIES
        keys: tuple[Key, ...] = (key,)
        if system:
            # The queue has only the words. Attribution can first appear at delivery.
            words = _ATTACHED.sub("", piece.raw)
            copy = parts({"type": "queue-operation", "operation": "enqueue", "content": words})
            # A named sender in the queue needs a delivery that names the sender too.
            own = (_key(p) for p in copy if p.kind != "reminder" and p.relay is None)
            keys = (key, ("user", None, key[2]), *own)
        self._deliveries.append(
            _Delivery(
                line=line,
                keys=keys,
                ids=(attachment.get("source_uuid"), attachment.get("delivery_id")),
                raw=piece.raw,
                system=system,
            )
        )

    def withdraw(self, line: Position) -> None:
        """A goal status stands in for its prompt until the prompt itself appears."""
        self._deliveries[:] = [d for d in self._deliveries if d.line != line]

    def resolve(self) -> None:
        """Reserve identified deliveries before resolving any positional exits."""
        by_id: dict[tuple[int, str], list[int]] = defaultdict(list)
        self._deliveries.sort(key=lambda d: d.line)
        for i, d in enumerate(self._deliveries):
            for j, value in enumerate(d.ids):
                if value:
                    by_id[j, value].append(i)
        for group in by_id.values():
            group.sort(key=lambda i: self._deliveries[i].system)
        used: set[int] = set()
        reserved: dict[Position, list[int]] = {}
        for e in self._entries:
            if e.operation not in ("remove", "dequeue") or not any(e.ids):
                continue
            for j, value in enumerate(e.ids):
                if not value:
                    continue
                keys = list(e.keys)
                for i in by_id[j, value]:
                    d = self._deliveries[i]
                    if i in used or any(v and v != d.ids[k] for k, v in enumerate(e.ids)):
                        continue
                    if e.text:
                        key = next((k for k in d.keys if k in keys), None)
                        if key is None:
                            continue
                        keys.remove(key)
                    reserved.setdefault(e.line, []).append(i)
                    used.add(i)
                    if not keys:
                        break
                break

        by_key: dict[Key, deque[int]] = defaultdict(deque)
        system: dict[Key, deque[int]] = defaultdict(deque)
        unclaimed = deque(
            i for i, d in enumerate(self._deliveries) if i not in used and not d.system
        )
        for i, d in enumerate(self._deliveries):
            if i not in used:
                index = system if d.system else by_key
                for key in dict.fromkeys(d.keys):
                    index[key].append(i)

        def next_match(key: Key, after: Position, exit_row: _Entry | None) -> int | None:
            """Exits advance in order. A waiting draft has no delivery by the system."""

            def front(queue: deque[int]) -> int:
                while queue and (queue[0] in used or self._deliveries[queue[0]].line <= after):
                    queue.popleft()
                return queue[0] if queue else len(self._deliveries)

            for candidates in (system, by_key) if exit_row else (by_key,):
                queue = candidates.get(key)
                if queue is None:
                    continue
                front(queue)
                # User records carry no identifiers, so only a different one rules a delivery out.
                ids = exit_row.ids if exit_row else (None, None)
                for i in queue:
                    pairs = zip(ids, self._deliveries[i].ids, strict=True)
                    if i in used or any(a and b and a != b for a, b in pairs):
                        continue
                    # The same words from the system after another turn by the user are a
                    # later prompt. They do not explain what the user had queued.
                    if candidates is system and key[0] == "user" and i > front(unclaimed):
                        break
                    return i
            return None

        def finish(entry: _Entry, exit_row: _Entry | None = None, withdrawn: bool = False) -> None:
            removed = exit_row is not None and exit_row.operation == "remove"
            line = exit_row.line if exit_row and removed else entry.line
            matches = reserved.get(exit_row.line, []) if exit_row else []
            delivered: list[str] = []
            # Reminders come last because the delivery can already contain them.
            for piece in sorted(entry.pieces, key=lambda p: p.kind == "reminder"):
                found = None
                if not withdrawn and piece.kind != "reminder":
                    key = _key(piece)
                    found = next((i for i in matches if key in self._deliveries[i].keys), None)
                    if found is not None:
                        matches.remove(found)
                    else:
                        found = next_match(key, (exit_row or entry).line, exit_row)
                if piece.kind == "reminder" and any(piece.raw in raw for raw in delivered):
                    continue
                if found is None:
                    self.fallback.setdefault(line, []).append((piece, removed))
                else:
                    used.add(found)
                    delivered.append(self._deliveries[found].raw)
                    self.matched.add(self._deliveries[found].line)

        pending: OrderedDict[Position, _Entry] = OrderedDict()
        texts: dict[str, OrderedDict[Position, None]] = defaultdict(OrderedDict)
        keys_pending: dict[Key, OrderedDict[Position, None]] = defaultdict(OrderedDict)

        def take(position: Position) -> _Entry:
            item = pending.pop(position)
            del texts[item.text][position]
            for key in set(item.keys):
                del keys_pending[key][position]
                if not keys_pending[key]:
                    del keys_pending[key]
            return item

        for e in self._entries:
            if e.operation == "enqueue":
                pending[e.line] = e
                texts[e.text][e.line] = None
                for key in e.keys:
                    keys_pending[key][e.line] = None
                continue
            if e.operation == "popAll" and not e.text:
                while pending:
                    finish(take(next(iter(pending))), withdrawn=True)
                continue
            if e.text:
                q = take(next(iter(texts[e.text]))) if texts[e.text] else e
            elif pending:
                oldest = next(iter(pending))
                if e.line in reserved:
                    positions = (
                        next(iter(keys_pending[key]))
                        for i in reserved[e.line]
                        for key in self._deliveries[i].keys
                        if key in keys_pending
                    )
                    position = next(positions, oldest)
                else:
                    same_author: list[tuple[int, Position]] = []
                    same_words: list[tuple[int, Position]] = []
                    for key, waiting in keys_pending.items():
                        candidate = next_match(key, e.line, e)
                        if candidate is not None:
                            by_system = self._deliveries[candidate].system
                            found = same_words if by_system and key[0] == "user" else same_author
                            found.append((candidate, next(iter(waiting))))
                    if same_author:
                        # Equal words alone do not let a system prompt overtake an older entry.
                        _, limit = min(same_author)
                        same_words = [c for c in same_words if c[1] < limit]
                    _, position = min(same_author + same_words, default=(0, oldest))
                    if e.operation == "dequeue":
                        while (stale := next(iter(pending))) != position:
                            finish(take(stale), withdrawn=True)
                q = take(position)
            else:
                continue
            finish(q, e, e.operation == "popAll")
        if pending:
            # Enqueue positions can precede the last exit. Rewind the unused deliveries once.
            by_key.clear()
            for i, d in enumerate(self._deliveries):
                if i not in used and not d.system:
                    by_key[d.keys[0]].append(i)
            for q in pending.values():
                finish(q)
