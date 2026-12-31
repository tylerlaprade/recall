from __future__ import annotations

import json
from typing import TYPE_CHECKING, NamedTuple

from recall import exits
from recall.hosts import HostError, objects, parse_object
from recall.notes import notes_on
from recall.search import Result
from recall.values import first_text, format_timestamp, session_path

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

MAX_EXCERPT_CHARS = 200


class Shown(NamedTuple):
    result: Result
    transcript_gone: bool
    copied_from: str | None


class Listing(NamedTuple):
    host: str
    verb: str
    total_sessions: int
    total_messages: int
    shown: list[Shown]
    nothing_found: str
    exit_code: int


def without_copies_of(listing: Listing, host: str | None) -> Listing:
    kept = [
        shown
        for shown in listing.shown
        if shown.copied_from is None or (host is not None and shown.copied_from != host)
    ]
    return listing._replace(shown=kept)


def print_listing(
    listing: Listing, notes: Mapping[str, Path], *, labeled: bool
) -> None:
    where = f" on {listing.host}" if labeled else ""
    if listing.exit_code == exits.BROKEN_INDEX:
        return
    if listing.shown == []:
        print(f"{listing.nothing_found}{where}.")
        return
    print(
        f"{listing.verb} {len(listing.shown)} sessions{where} (index: {listing.total_sessions} sessions, {listing.total_messages} messages):\n"
    )

    for i, (result, transcript_gone, copied_from) in enumerate(listing.shown, 1):
        date = format_timestamp(result.timestamp)
        session_where = f" on {copied_from}" if copied_from is not None else where
        src_tag = f"[{result.source}{session_where}]" if result.source != "" else ""
        proj_name = (
            session_path(result.project).name if result.project != "" else "unknown"
        )
        print(
            f"[{i}] {date} | {first_text(result.slug, result.session_id[:12])} | {proj_name} {src_tag}"
        )
        if result.project != "":
            print(f"    {result.project}")
        print(f"    ID: {result.session_id}")
        if result.file_path != "":
            gone = "  (transcript gone)" if transcript_gone else ""
            print(f"    File: {result.file_path}{gone}")
        for note in notes_on(notes, result.session_id, result.file_path):
            print(f"    {note}")
        if result.excerpt != "":
            excerpt_clean = result.excerpt.replace("\n", " ").strip()
            if len(excerpt_clean) > MAX_EXCERPT_CHARS:
                excerpt_clean = excerpt_clean[:MAX_EXCERPT_CHARS] + "..."
            print(f"    > {excerpt_clean}")
        print()


def listing_json(listing: Listing) -> str:
    fields = listing._asdict()
    fields["shown"] = [
        {**result._asdict(), "transcript_gone": gone, "copied_from": copied_from}
        for result, gone, copied_from in listing.shown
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
    return Shown(result, answered(row, "transcript_gone", bool, host), copied_from)


def listing_from_json(text: str, host: str) -> Listing:
    fields = parse_object(text, f"recall's answer from {host}")
    return Listing(
        answered(fields, "host", str, host),
        answered(fields, "verb", str, host),
        answered(fields, "total_sessions", int, host),
        answered(fields, "total_messages", int, host),
        [shown_from_json(row, host) for row in objects(fields.get("shown"))],
        answered(fields, "nothing_found", str, host),
        answered(fields, "exit_code", int, host),
    )
