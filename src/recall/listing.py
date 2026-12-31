from __future__ import annotations

import json
from typing import TYPE_CHECKING, NamedTuple

from recall import exits
from recall.hosts import HostError, objects, parse_object
from recall.notes import notes_on
from recall.search import Result
from recall.values import counted, first_text, format_timestamp, printable, session_path

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping, Sequence
    from pathlib import Path

MAX_EXCERPT_CHARS = 200


class Shown(NamedTuple):
    result: Result
    transcript_gone: bool
    copied_from: str | None
    conversation: str


class Listing(NamedTuple):
    host: str
    index_id: str
    verb: str
    total_sessions: int
    total_messages: int
    shown: list[Shown]
    nothing_found: str
    exit_code: int
    own: frozenset[str] = frozenset()


def without_copies(listing: Listing, elsewhere: Collection[str], limit: int) -> Listing:
    seen = {*elsewhere}
    kept: list[Shown] = []
    for each in listing.shown:
        if each.copied_from is None or each.conversation not in seen:
            seen.add(each.conversation)
            kept.append(each)
    if kept == [] and listing.shown != []:
        return listing._replace(shown=[], nothing_found="No other sessions found")
    return listing._replace(shown=kept[:limit])


def each_conversation_once(whole: Sequence[Listing], limit: int) -> list[Listing]:
    elsewhere = {
        each.conversation
        for listing in whole
        for each in listing.shown
        if each.copied_from is None
    }.union(*(listing.own for listing in whole))
    listings: list[Listing] = []
    for listing in whole:
        listings.append(without_copies(listing, elsewhere, limit))
        elsewhere |= {each.conversation for each in listings[-1].shown}
    return listings


def show(line: str) -> None:
    print(printable(line))


def print_listing(
    listing: Listing, notes: Mapping[str, Path], *, labeled: bool
) -> None:
    where = f" on {listing.host}" if labeled else ""
    if listing.exit_code == exits.BROKEN_INDEX:
        return
    if listing.shown == []:
        show(f"{listing.nothing_found}{where}.")
        return
    show(
        f"{listing.verb} {counted(len(listing.shown), 'session')}{where} (index: {counted(listing.total_sessions, 'session')}, {counted(listing.total_messages, 'message')}):\n"
    )

    for i, (result, transcript_gone, copied_from, _) in enumerate(listing.shown, 1):
        date = format_timestamp(result.timestamp)
        session_where = f" on {copied_from}" if copied_from is not None else where
        src_tag = f"[{result.source}{session_where}]" if result.source != "" else ""
        proj_name = (
            session_path(result.project).name if result.project != "" else "unknown"
        )
        show(
            f"[{i}] {date} | {first_text(result.slug, result.session_id[:12])} | {proj_name} {src_tag}"
        )
        if result.project != "":
            show(f"    {result.project}")
        show(f"    ID: {result.session_id}")
        if result.file_path != "":
            gone = "  (transcript gone)" if transcript_gone else ""
            show(f"    File: {result.file_path}{gone}")
        for note in notes_on(notes, result.session_id, result.file_path):
            show(f"    {note}")
        if result.excerpt != "":
            excerpt_clean = result.excerpt.replace("\n", " ").strip()
            if len(excerpt_clean) > MAX_EXCERPT_CHARS:
                excerpt_clean = excerpt_clean[:MAX_EXCERPT_CHARS] + "..."
            show(f"    > {excerpt_clean}")
        print()


def listing_json(listing: Listing) -> str:
    fields = listing._asdict()
    del fields["own"]
    fields["shown"] = [
        {
            **each.result._asdict(),
            "transcript_gone": each.transcript_gone,
            "copied_from": each.copied_from,
            "conversation": each.conversation,
        }
        for each in listing.shown
    ]
    return json.dumps(fields)


def answered[T](fields: Mapping[str, object], name: str, kind: type[T], host: str) -> T:
    value = fields.get(name)
    if not isinstance(value, kind):
        raise HostError(f"recall's answer from {host} has no {kind.__name__} {name}")
    return value


def shown_from_json(row: Mapping[str, object], host: str) -> Shown:
    rank = row.get("rank")
    if not isinstance(rank, (int, float)):
        raise HostError(f"recall's answer from {host} has no number rank")
    result = Result(
        answered(row, "session_id", str, host),
        answered(row, "source", str, host),
        answered(row, "file_path", str, host),
        answered(row, "project", str, host),
        answered(row, "slug", str, host),
        answered(row, "timestamp", int, host),
        answered(row, "excerpt", str, host),
        float(rank),
    )
    copied_from = (
        None
        if row.get("copied_from") is None
        else answered(row, "copied_from", str, host)
    )
    return Shown(
        result,
        answered(row, "transcript_gone", bool, host),
        copied_from,
        answered(row, "conversation", str, host),
    )


def listing_from_json(text: str, host: str) -> Listing:
    fields = parse_object(text, f"recall's answer from {host}")
    return Listing(
        answered(fields, "host", str, host),
        answered(fields, "index_id", str, host),
        answered(fields, "verb", str, host),
        answered(fields, "total_sessions", int, host),
        answered(fields, "total_messages", int, host),
        [shown_from_json(row, host) for row in objects(fields.get("shown"))],
        answered(fields, "nothing_found", str, host),
        answered(fields, "exit_code", int, host),
    )
