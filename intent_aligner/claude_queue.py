"""One-to-one matching of Claude queue operations and delivered utterances."""

from __future__ import annotations

from collections import Counter, OrderedDict, defaultdict, deque
from heapq import heappop, heappush
from itertools import product
from typing import Any

import attrs

from intent_aligner.claude_speech import Part, parts
from intent_aligner.units import split_reminders

type Position = tuple[int, int]
type Key = tuple[str, str | None, str]
type Ids = tuple[str | None, str | None]
SYSTEM_DELIVERIES = frozenset({"scheduled", "meta", "skill", "task_notification", "peer"})


def canonical(piece: Part) -> str:
    """Plain and CLI-wrapped commands address the same submission."""
    if piece.kind == "goal":
        return "/goal " + piece.body
    if piece.kind == "shell":
        return "! " + piece.body.removeprefix("<bash-input>").removesuffix("</bash-input>")
    if piece.kind == "speech" and piece.relay is None and piece.body.startswith("!"):
        return "! " + piece.body[1:].lstrip()
    return piece.body


def emitted_reminders(part: Part) -> list[str]:
    """Speech can retain a trailing reminder in raw after splitting it off."""
    if part.kind in SYSTEM_DELIVERIES or part.kind in ("reminder", "host"):
        text = part.text_only or part.body
        leading, _, trailing = split_reminders(text)
        return [text[span] for span in leading + trailing]
    return []


def _whole(text: str) -> str:
    leading, middle, _ = split_reminders(text)
    if not middle and leading:
        middle = " ".join(text[span] for span in leading)
    return " ".join(middle.split())


def _key(part: Part) -> Key:
    if part.kind in SYSTEM_DELIVERIES or part.kind == "reminder":
        words = _whole(part.raw)
        if words.startswith("<system-reminder") and not split_reminders(words)[1]:
            return "reminder", None, words
        return part.kind, None, words
    # A coordinator adds its relay label after enqueue. Channel headers already
    # identify the sender in the submission and must still match the delivery.
    relay = part.relay
    if relay and relay.via == "coordinator" and not relay.sender and not relay.envelope:
        relay = None
    return (
        f"relay:{relay.via}" if relay else "user",
        relay.sender if relay else None,
        " ".join(canonical(part).split()),
    )


@attrs.frozen(kw_only=True)
class _Entry:
    line: Position
    text: str
    pieces: tuple[Part, ...]
    keys: tuple[Key, ...]
    whole: str
    ids: Ids
    operation: str


@attrs.frozen(kw_only=True)
class _Delivery:
    line: Position
    key: Key
    ids: Ids
    wholes: tuple[str, ...]


def _reserve(entries: list[_Entry], deliveries: list[_Delivery]) -> dict[Position, list[int]]:
    """An identified user delivery takes precedence over a system copy with the same IDs."""
    index: dict[tuple[Ids, Key | str | None], deque[int]] = defaultdict(deque)
    for i in sorted(range(len(deliveries)), key=lambda i: bool(deliveries[i].wholes)):
        delivery = deliveries[i]
        source, target = delivery.ids
        for ids in {delivery.ids, (source, None), (None, target)}:
            if any(ids):
                index[ids, None].append(i)
                for key in delivery.wholes or (delivery.key,):
                    index[ids, key].append(i)

    used: set[int] = set()
    reserved: dict[Position, list[int]] = {}

    def claim(entry: _Entry, key: Key | str | None) -> None:
        candidates = index.get((entry.ids, key))
        while candidates:
            i = candidates.popleft()
            if deliveries[i].key[0] == "reminder" and deliveries[i].line <= entry.line:
                continue
            if i not in used:
                reserved.setdefault(entry.line, []).append(i)
                used.add(i)
                break

    for entry in entries:
        if entry.operation not in ("remove", "dequeue") or not any(entry.ids):
            continue
        if not entry.text:
            claim(entry, None)
        else:
            for key in entry.keys:
                claim(entry, key)
            if entry.line not in reserved and entry.whole:
                claim(entry, entry.whole)
    return reserved


def _filters(ids: Ids) -> tuple[Ids, ...]:
    """None leaves a field unconstrained. An empty string selects only absent IDs."""
    source, target = ids
    return tuple(product((source, "") if source else (None,), (target, "") if target else (None,)))


@attrs.frozen(kw_only=True)
class _Available:
    """One compatible group of deliveries, with a heap for exits that omit the text."""

    queues: dict[Key | str, deque[int]] = attrs.Factory(lambda: defaultdict(deque))
    ready: list[int] = attrs.Factory(list)


@attrs.frozen(kw_only=True)
class Ledger:
    """Keep fallback locations independent of the order in which exits resolve."""

    _entries: list[_Entry] = attrs.Factory(list)
    _deliveries: list[_Delivery] = attrs.Factory(list)
    reminders: dict[Position, Counter[str]] = attrs.Factory(dict)
    fallback: dict[Position, list[tuple[Part, bool]]] = attrs.Factory(dict)
    matched: set[Position] = attrs.Factory(set)

    def operation(self, line: Position, row: dict[str, Any]) -> None:
        """Empty enqueues still occupy a slot for positional exits."""
        pieces = tuple(parts(row))
        text = row.get("content") or ""
        # A named sender in the queue needs a delivery that names the sender too.
        whole = "" if any(p.relay for p in pieces) else _whole(text)
        self._entries.append(
            _Entry(
                line=line,
                text=text,
                pieces=pieces,
                keys=tuple(_key(p) for p in pieces if p.kind != "reminder"),
                whole=whole,
                ids=(row.get("commandUuid"), row.get("deliveryId")),
                operation=row["operation"],
            )
        )

    def delivery(self, line: Position, piece: Part, attachment: dict[str, Any]) -> None:
        """Each sender in a batch owns one independently consumable delivery."""
        key = _key(piece)
        wholes: tuple[str, ...] = ()
        if piece.kind in SYSTEM_DELIVERIES or piece.kind == "reminder":
            wholes = (key[2],)
            if piece.text_only and split_reminders(piece.text_only)[1]:
                wholes += (_whole(piece.text_only),)
            if notes := emitted_reminders(piece):
                self.reminders.setdefault(line, Counter()).update(notes)
        self._deliveries.append(
            _Delivery(
                line=line,
                key=key,
                wholes=wholes,
                ids=(attachment.get("source_uuid"), attachment.get("delivery_id")),
            )
        )

    def withdraw(self, line: Position) -> None:
        """A goal status stands in for its prompt until the prompt itself appears."""
        self._deliveries[:] = [d for d in self._deliveries if d.line != line]

    def resolve(self) -> None:
        """Reserve identified deliveries before resolving any positional exits."""
        deliveries = self._deliveries
        deliveries.sort(key=lambda d: d.line)
        reserved = _reserve(self._entries, deliveries)
        used = {i for group in reserved.values() for i in group}
        end = len(deliveries)
        groups: dict[Ids, _Available] = {(None, None): _Available()}
        for entry in self._entries:
            if (
                entry.operation in ("remove", "dequeue")
                and entry.line not in reserved
                and any(entry.ids)
            ):
                for ids in _filters(entry.ids):
                    groups.setdefault(ids, _Available())

        unclaimed: deque[int] = deque()
        sleeping: dict[Key, list[_Available]] = defaultdict(list)
        for i, d in enumerate(deliveries):
            if i in used:
                continue
            if not d.wholes:
                unclaimed.append(i)
            source, target = d.ids
            for ids in product((None, source or ""), (None, target or "")):
                if not (group := groups.get(ids)):
                    continue
                if not group.queues[d.key]:
                    sleeping[d.key].append(group)
                group.queues[d.key].append(i)
                for whole in d.wholes:
                    if whole:
                        group.queues[whole].append(i)

        def front(queue: deque[int], after: Position) -> int:
            while queue and (queue[0] in used or deliveries[queue[0]].line <= after):
                queue.popleft()
            return queue[0] if queue else end

        def first(key: Key | str, origin: _Entry) -> int | None:
            filters = _filters(origin.ids) if origin.operation != "enqueue" else ((None, None),)
            candidate = min(
                (
                    front(queue, origin.line)
                    for ids in filters
                    if (queue := groups[ids].queues.get(key))
                ),
                default=end,
            )
            return candidate if candidate < end else None

        def system_copy(entry: _Entry, exit_row: _Entry) -> int | None:
            """The same words after another turn by the user are a later prompt."""
            if not entry.whole:
                return None
            if matches := reserved.get(exit_row.line):
                return next((i for i in matches if entry.whole in deliveries[i].wholes), None)
            found = first(entry.whole, exit_row)
            if found is None or found > front(unclaimed, exit_row.line):
                return None
            return found

        def finish(entry: _Entry, exit_row: _Entry | None = None, withdrawn: bool = False) -> None:
            removed = exit_row is not None and exit_row.operation == "remove"
            line = exit_row.line if exit_row and removed else entry.line
            matches = reserved.get(exit_row.line) if exit_row else None
            delivered: dict[Position, None] = {}

            def consume(i: int) -> None:
                used.add(i)
                delivered[deliveries[i].line] = None
                self.matched.add(deliveries[i].line)

            if exit_row and not withdrawn and (copy := system_copy(entry, exit_row)) is not None:
                consume(copy)
                leading, _, trailing = split_reminders(entry.text)
                notes = [entry.text[span] for span in leading + trailing]
            else:
                notes = []
                identified: dict[Key, deque[int]] = defaultdict(deque)
                for i in matches or ():
                    if not deliveries[i].wholes:
                        identified[deliveries[i].key].append(i)
                for piece in entry.pieces:
                    if piece.kind == "reminder":
                        notes.append(piece.raw)
                        continue
                    found = None
                    if not withdrawn and piece.kind not in SYSTEM_DELIVERIES:
                        key = _key(piece)
                        if identified[key]:
                            found = identified[key].popleft()
                        elif not matches:
                            found = first(key, exit_row or entry)
                    if found is None:
                        self.fallback.setdefault(line, []).append((piece, removed))
                    else:
                        consume(found)

            # A batch shares the record's reminder parts across all of its senders.
            needed = Counter(notes)
            covered: Counter[str] = Counter()
            for source in delivered:
                if available := self.reminders.get(source):
                    for note in needed.keys() & available.keys():
                        count = min(needed[note] - covered[note], available[note])
                        covered[note] += count
                        available[note] -= count
            for note in notes:
                if covered[note]:
                    covered[note] -= 1
                else:
                    part = Part(kind="reminder", raw=note, body=note)
                    self.fallback.setdefault(line, []).append((part, removed))

        pending: OrderedDict[Position, _Entry] = OrderedDict()
        texts: dict[str, OrderedDict[Position, None]] = defaultdict(OrderedDict)
        waiting: dict[Key | str, OrderedDict[Position, None]] = defaultdict(OrderedDict)

        def next_position(exit_row: _Entry, oldest: Position) -> Position:
            if matches := reserved.get(exit_row.line):
                delivery = deliveries[matches[0]]
                for key in delivery.wholes or (delivery.key,):
                    if waiting[key]:
                        return next(iter(waiting[key]))
                return oldest

            # Only the oldest entry competes on words alone. The heap covers
            # matches with sender or notification evidence, one head per key.
            copy = system_copy(pending[oldest], exit_row)
            best = (copy if copy is not None else end, oldest)
            for ids in _filters(exit_row.ids):
                group = groups[ids]
                while group.ready and group.ready[0] < best[0]:
                    i = heappop(group.ready)
                    key = deliveries[i].key
                    if not waiting[key]:
                        sleeping[key].append(group)
                        continue
                    candidate = front(group.queues[key], exit_row.line)
                    if candidate < end:
                        heappush(group.ready, candidate)
                    if candidate == i:
                        best = i, next(iter(waiting[key]))
                        break
            return best[1]

        def take(position: Position) -> _Entry:
            item = pending.pop(position)
            del texts[item.text][position]
            del waiting[item.whole][position]
            for key in set(item.keys):
                del waiting[key][position]
            return item

        for e in self._entries:
            if e.operation == "enqueue":
                pending[e.line] = e
                texts[e.text][e.line] = None
                waiting[e.whole][e.line] = None
                for key in e.keys:
                    waiting[key][e.line] = None
                    for group in sleeping.pop(key, ()):
                        if queue := group.queues[key]:
                            heappush(group.ready, queue[0])
                continue
            if e.operation == "popAll" and not e.text:
                while pending:
                    finish(take(next(iter(pending))), withdrawn=True)
                continue
            if e.text:
                q = take(next(iter(texts[e.text]))) if texts[e.text] else e
            elif pending:
                position = next_position(e, next(iter(pending)))
                if e.operation == "dequeue" and e.line not in reserved:
                    while (stale := next(iter(pending))) != position:
                        finish(take(stale), withdrawn=True)
                q = take(position)
            else:
                continue
            finish(q, e, e.operation == "popAll")
        if pending:
            # Enqueue positions can precede the last exit. Rewind the unused deliveries once.
            for group in groups.values():
                group.queues.clear()
            for i, d in enumerate(deliveries):
                if i not in used and not d.wholes:
                    groups[None, None].queues[d.key].append(i)
            for q in pending.values():
                finish(q)
