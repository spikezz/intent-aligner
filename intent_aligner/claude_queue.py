"""One-to-one matching of Claude queue operations and delivered utterances."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter, OrderedDict, defaultdict, deque
from heapq import heappop, heappush
from typing import Any

import attrs

from intent_aligner.claude_speech import MACHINE_MESSAGE, UTTERANCES, Part, parts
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
        return _edges(part.text_only or part.body)
    return []


def _edges(text: str) -> list[str]:
    leading, _, trailing = split_reminders(text)
    return [text[span] for span in leading + trailing]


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
        # The empty string marks an identifier that the delivery lacks.
        exact = source or "", target or ""
        for ids in {delivery.ids, (source, None), (None, target), exact}:
            if any(ids):
                index[ids, None].append(i)
                for key in delivery.wholes or (delivery.key,):
                    index[ids, key].append(i)

    used: set[int] = set()
    reserved: dict[Position, list[int]] = {}

    def claim(entry: _Entry, key: Key | str | None) -> None:
        source, target = entry.ids
        for ids in (entry.ids, (source, ""), ("", target)) if source and target else (entry.ids,):
            candidates = index.get((ids, key))
            while candidates:
                i = candidates.popleft()
                if deliveries[i].key[0] == "reminder" and deliveries[i].line <= entry.line:
                    continue
                if i not in used:
                    reserved.setdefault(entry.line, []).append(i)
                    used.add(i)
                    return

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


def _named(entries: list[_Entry]) -> dict[Position, Position]:
    """Pair each exit that states its text with the latest earlier entry of that text."""
    pairs: dict[Position, Position] = {}
    exits: dict[str, deque[Position]] = defaultdict(deque)
    for entry in reversed(entries):
        if entry.operation == "enqueue":
            if waiting := exits.get(entry.text):
                pairs[waiting.popleft()] = entry.line
        elif entry.text:
            exits[entry.text].append(entry.line)
        elif entry.operation == "popAll":
            exits.clear()
    return pairs


@attrs.frozen(kw_only=True)
class _Available:
    """Deliveries that an exit may search, with a heap for exits that omit the text."""

    queues: dict[Key | str, deque[int]] = attrs.Factory(lambda: defaultdict(deque))
    ready: list[int] = attrs.Factory(list)


def _missing(
    entries: list[_Entry],
    deliveries: list[_Delivery],
    available: _Available,
    reserved: dict[Position, list[int]],
) -> dict[Position, int]:
    """Count exits without a delivery from each point where the queue starts out empty.

    A complete period needs no guess about which delivery is missing.
    """
    periods: list[list[_Entry]] = []
    size = 0
    for e in entries:
        if not size:
            periods.append([])
        periods[-1].append(e)
        if e.operation == "enqueue":
            size += 1
        elif e.operation == "popAll" and not e.text:
            size = 0
        else:
            size = max(0, size - 1)

    indexes = {key: list(queue) for key, queue in available.queues.items()}
    counts: dict[Position, int] = {}
    # Deliveries of a period precede the exits of the next one.
    end = len(deliveries)
    for period in reversed(periods):
        start = bisect_right(deliveries, period[0].line, key=lambda d: d.line)
        queued = Counter((e.keys, e.whole) for e in period if e.operation == "enqueue")
        found = 0
        for (keys, whole), count in queued.items():
            matches: set[int] = set()
            words: list[Key | str] = [*keys, whole]
            for key in words:
                index = indexes.get(key, [])
                matches.update(index[bisect_left(index, start) : bisect_left(index, end)])
            found += min(count, len(matches))
        exits = [e for e in period if e.operation != "enqueue"]
        counts[period[0].line] = (
            sum(e.operation != "popAll" and e.line not in reserved for e in exits) - found
        )
        if exits:
            end = bisect_left(deliveries, exits[0].line, key=lambda d: d.line)
    return counts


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
        keys = [_key(p) for p in pieces if p.kind != "reminder"]
        if whole and any(p.kind in SYSTEM_DELIVERIES for p in pieces):
            # The user can paste a notification. Only the delivery tells.
            keys.append(("user", None, whole))
        self._entries.append(
            _Entry(
                line=line,
                text=text,
                pieces=pieces,
                keys=tuple(keys),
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
            # The CLI frames a peer message with instructions that the queue does not have.
            if piece.kind == "peer" and (element := MACHINE_MESSAGE.search(piece.raw)):
                wholes += (_whole(element[0]),)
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
        # An identified exit without a reservation can only mean a record without identifiers.
        everything, unidentified = _Available(), _Available()

        unclaimed: deque[int] = deque()
        sleeping: dict[Key, list[_Available]] = defaultdict(list)
        for i, d in enumerate(deliveries):
            if i in used:
                continue
            if not d.wholes:
                unclaimed.append(i)
            for group in (everything,) if any(d.ids) else (everything, unidentified):
                if not group.queues[d.key]:
                    sleeping[d.key].append(group)
                group.queues[d.key].append(i)
                for whole in dict.fromkeys(d.wholes):
                    if whole:
                        group.queues[whole].append(i)

        def front(queue: deque[int], after: Position) -> int:
            while queue and (queue[0] in used or deliveries[queue[0]].line <= after):
                queue.popleft()
            return queue[0] if queue else end

        def first(key: Key | str, origin: _Entry) -> int | None:
            identified = origin.operation != "enqueue" and any(origin.ids)
            group = unidentified if identified else everything
            queue = group.queues.get(key)
            candidate = front(queue, origin.line) if queue else end
            return candidate if candidate < end else None

        missing_deliveries = _missing(self._entries, deliveries, everything, reserved)
        missing = 0
        named = _named(self._entries)
        last_claim: dict[Key | str, Position] = {}
        for exit_line, group_ids in sorted(reserved.items()):
            if exit_line in named:
                # This delivery belongs to the entry that the exit names, not to its equals.
                continue
            for i in group_ids:
                last_claim[deliveries[i].key] = exit_line
                for whole in filter(None, deliveries[i].wholes):
                    last_claim[whole] = exit_line

        def arrives(entry: _Entry, line: Position) -> bool:
            """A later delivery, or one that a later exit has reserved, can be the entry's."""
            keys: list[Key | str] = [*entry.keys, entry.whole]
            for key in keys:
                if key in last_claim and last_claim[key] > line:
                    return True
                if (queue := everything.queues.get(key)) and front(queue, line) < end:
                    return True
            return False

        def system_copy(entry: _Entry, exit_row: _Entry) -> int | None:
            """An earlier delivery by the user takes the copy.

            Typed words that the system repeats after any other user turn are a later prompt.
            """
            if not entry.whole:
                return None
            if matches := reserved.get(exit_row.line):
                return next((i for i in matches if entry.whole in deliveries[i].wholes), None)
            found = first(entry.whole, exit_row)
            if found is None:
                return None
            if any(p.kind in UTTERANCES for p in entry.pieces):
                rival = front(unclaimed, exit_row.line)
            else:
                pasted = first(("user", None, entry.whole), exit_row)
                rival = end if pasted is None else pasted
            return found if found < rival else None

        def finish(
            entry: _Entry,
            exit_row: _Entry | None = None,
            withdrawn: bool = False,
            copy: int | None = None,
        ) -> bool:
            """Tell whether the entry has a delivery."""
            removed = exit_row is not None and exit_row.operation == "remove"
            line = exit_row.line if exit_row and removed else entry.line
            matches = reserved.get(exit_row.line) if exit_row else None
            delivered: dict[Position, None] = {}

            def consume(i: int) -> None:
                used.add(i)
                delivered[deliveries[i].line] = None
                self.matched.add(deliveries[i].line)

            if copy is None and exit_row and not withdrawn:
                copy = system_copy(entry, exit_row)
            if copy is not None:
                consume(copy)
                notes = _edges(entry.text)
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
                    pasted = piece.kind in SYSTEM_DELIVERIES
                    if not withdrawn:
                        key = ("user", None, entry.whole) if pasted else _key(piece)
                        if identified[key]:
                            found = identified[key].popleft()
                        elif not matches:
                            found = first(key, exit_row or entry)
                    if found is None:
                        self.fallback.setdefault(line, []).append((piece, removed))
                    else:
                        consume(found)
                        if pasted:
                            notes.extend(_edges(piece.raw))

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
            return bool(delivered)

        starts: list[Position] = []

        def period(line: Position) -> int:
            """The queue has been empty between two rows with different numbers."""
            return bisect_right(starts, line)

        # Entries that an exit without text took or skipped without a delivery, by their words, with
        # that exit and where their fallback stands.
        lost: dict[str, list[tuple[_Entry, _Entry, Position]]] = defaultdict(list)
        explained: set[Position] = set()

        leaves_by_name = set(named.values())
        pending: OrderedDict[Position, _Entry] = OrderedDict()
        unnamed: list[Position] = []
        texts: dict[str, OrderedDict[Position, None]] = defaultdict(OrderedDict)
        waiting: dict[Key | str, list[Position]] = defaultdict(list)

        def head(heap: list[Position]) -> Position | None:
            while heap and heap[0] not in pending:
                heappop(heap)
            return heap[0] if heap else None

        named_exits: list[Position] = []
        naming: dict[Key, list[Position]] = defaultdict(list)
        naming_without_ids: dict[Key, list[Position]] = defaultdict(list)
        blank_exits: list[Position] = []
        blank_exits_without_ids: list[Position] = []
        withdrawals: list[Position] = []
        for e in self._entries:
            if e.operation == "enqueue":
                continue
            if e.text:
                named_exits.append(e.line)
                if e.operation == "popAll" or e.line in reserved:
                    continue
                for key in dict.fromkeys(e.keys):
                    naming[key].append(e.line)
                    if not any(e.ids):
                        naming_without_ids[key].append(e.line)
            elif e.operation == "popAll":
                withdrawals.append(e.line)
            elif e.line not in reserved:
                blank_exits.append(e.line)
                if not any(e.ids):
                    blank_exits_without_ids.append(e.line)

        def another_exit_can_take(line: Position, delivery: _Delivery) -> bool:
            """Past the next exit that names its entry, the delivery can belong to a later exit."""

            def after(exits: list[Position]) -> Position:
                index = bisect_right(exits, line)
                return exits[index] if index < len(exits) else delivery.line

            if missing <= 0 or after(named_exits) >= delivery.line:
                return False
            same, blanks = naming, blank_exits
            if any(delivery.ids):
                same, blanks = naming_without_ids, blank_exits_without_ids
            if after(same.get(delivery.key, [])) < delivery.line:
                return True
            return after(blanks) < min(delivery.line, after(withdrawals))

        def next_position(exit_row: _Entry, oldest: Position) -> Position:
            if matches := reserved.get(exit_row.line):
                delivery = deliveries[matches[0]]
                for words in delivery.wholes or (delivery.key,):
                    if position := head(waiting[words]):
                        return position
                return oldest

            # Only the oldest entry competes on words alone. The heap covers
            # matches with sender or notification evidence, one head per key.
            copy = system_copy(pending[oldest], exit_row)
            best = (copy if copy is not None else end, oldest)
            group = unidentified if any(exit_row.ids) else everything
            while group.ready and group.ready[0] < best[0]:
                i = heappop(group.ready)
                key = deliveries[i].key
                if not (position := head(waiting[key])):
                    sleeping[key].append(group)
                    continue
                candidate = front(group.queues[key], exit_row.line)
                if candidate < end:
                    heappush(group.ready, candidate)
                if candidate == i:
                    # Words alone then do not show that this exit skipped the oldest entry,
                    # whose delivery can be missing.
                    if (
                        key[0] != "user"
                        or not another_exit_can_take(exit_row.line, deliveries[i])
                        or arrives(pending[oldest], exit_row.line)
                    ):
                        best = i, position
                    break
            return best[1]

        def offer(item: _Entry) -> None:
            """Exits without text can take only the entries that no later exit names."""
            heappush(unnamed, item.line)
            heappush(waiting[item.whole], item.line)
            for key in item.keys:
                heappush(waiting[key], item.line)
                for group in sleeping.pop(key, ()):
                    if queue := group.queues[key]:
                        heappush(group.ready, queue[0])

        def take(position: Position) -> _Entry:
            item = pending.pop(position)
            del texts[item.text][position]
            return item

        for e in self._entries:
            missing = missing_deliveries.get(e.line, missing)
            # A dequeue can also withdraw entries that it skips, which the count above cannot see.
            if e.line in missing_deliveries or (e.operation == "enqueue" and not pending):
                starts.append(e.line)
            if e.operation == "enqueue":
                pending[e.line] = e
                texts[e.text][e.line] = None
                if e.line not in leaves_by_name:
                    offer(e)
                continue
            if e.operation == "popAll" and not e.text:
                while pending:
                    finish(take(next(iter(pending))), withdrawn=True)
                continue
            if e.text:
                same = texts[e.text]
                position = next(iter(same), e.line)
                partner = named.get(e.line)
                if partner and partner in same:
                    if e.operation == "popAll":
                        position = partner
                    elif position not in leaves_by_name:
                        # The oldest of equal entries leaves first. The other one stays queued.
                        leaves_by_name.discard(partner)
                        offer(pending[partner])
                q = take(position) if same else e
            elif pending:
                # An entry that a later exit names is still in the queue now.
                oldest = head(unnamed)
                if oldest is None:
                    continue
                position = next_position(e, oldest)
                if e.operation == "dequeue" and e.line not in reserved:
                    while (
                        (stale := head(unnamed))
                        and stale < position
                        and not arrives(pending[stale], e.line)
                    ):
                        skipped = take(stale)
                        finish(skipped, withdrawn=True)
                        lost[skipped.whole].append((skipped, e, stale))
                q = take(position)
            else:
                continue
            if finish(q, e, e.operation == "popAll"):
                explained.add(e.line)
            elif e.operation != "popAll":
                missing -= 1
                if not e.text:
                    place = e.line if e.operation == "remove" else position
                    lost[q.whole].append((q, e, place))

        # The next delivery after an exit without text shows what that exit took. If it is a system
        # delivery, its words are no speech. After a delivery by the user, or if the queue was empty
        # between the entry and the exit, the system can be repeating typed words instead. The same
        # holds for an entry that an earlier exit lost, if another unmatched system delivery
        # followed the later exit.
        unexplained = set(blank_exits) - explained
        blank = [e for e in self._entries if e.line in unexplained]
        prompts = [d.line for d in deliveries if not d.wholes]
        exits = [e.line for e in self._entries if e.operation != "enqueue"]
        for left in lost.values():
            left.sort(key=lambda loss: loss[0].line)
        latest: Position | None = None
        copies: list[tuple[_Entry, _Entry, int]] = []
        for i, d in enumerate(deliveries):
            index = bisect_left(blank, d.line, key=lambda e: e.line) - 1
            if i in used or not d.wholes or index < 0:
                continue
            exit_row = blank[index]
            last_exit = exits[bisect_left(exits, d.line) - 1]
            number = period(exit_row.line)
            later = starts[number] if number < len(starts) else d.line
            previous, latest = latest, d.line
            if any(exit_row.ids) and any(d.ids):
                continue
            if bisect_left(prompts, exit_row.line) != bisect_left(prompts, d.line):
                continue
            for whole in filter(None, d.wholes):
                left = lost.get(whole, [])
                oldest_lost = bisect_left(left, starts[number - 1], key=lambda loss: loss[0].line)
                repeat = bisect_left(left, later, key=lambda loss: loss[0].line)
                if oldest_lost == repeat:
                    continue
                # An equal entry of a later period that also lacks a delivery can explain this one.
                if repeat < len(left) and left[repeat][0].line < last_exit:
                    continue
                entry, taker, place = left[oldest_lost]
                if entry.line >= exit_row.line:
                    continue
                if taker.line < exit_row.line and previous and previous > exit_row.line:
                    continue
                del left[oldest_lost]
                del self.fallback[place]
                del blank[index]
                # The entry that the exit seemed to take stayed, so the guessed starts after the exit
                # are unreliable.
                wrong = bisect_right(starts, exit_row.line)
                while wrong < len(starts) and starts[wrong] not in missing_deliveries:
                    del starts[wrong]
                latest = previous
                copies.append((entry, exit_row, i))
                break
        for entry, exit_row, i in copies:
            finish(entry, exit_row, copy=i)
        if pending:
            # Enqueue positions can precede the last exit. Rewind the unused deliveries once.
            everything.queues.clear()
            for i, d in enumerate(deliveries):
                if i not in used and not d.wholes:
                    everything.queues[d.key].append(i)
            for q in pending.values():
                finish(q)
