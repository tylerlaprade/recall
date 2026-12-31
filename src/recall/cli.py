from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import time
from pathlib import Path, PureWindowsPath
from typing import TYPE_CHECKING

from recall import exits
from recall.hosts import (
    ALL_HOSTS,
    HostError,
    copy_folders,
    hosts_always_searched,
    hosts_named,
    run_on,
)
from recall.index import IndexRun, open_index
from recall.listing import (
    Listing,
    Shown,
    listing_from_json,
    listing_json,
    print_listing,
    without_copies,
)
from recall.schema import index_identity
from recall.search import (
    QueryError,
    Scope,
    ToolRows,
    check_query,
    inside,
    list_sessions,
    search,
)
from recall.settings import Settings, load_settings
from recall.sources.registry import SOURCES
from recall.transcripts import Skip, transcript_exists
from recall.values import counted, sql_count

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Mapping, Sequence

MAX_NAMED_SKIPS = 10
NO_SUCH_COMMAND = 127


def report_skipped(skipped: list[Skip]) -> None:
    count = len(skipped)
    noun = "file or folder" if count == 1 else "files or folders"
    print(f"Skipped {count} session {noun} during indexing:", file=sys.stderr)
    for path, reason in skipped[:MAX_NAMED_SKIPS]:
        print(f"  {path}: {reason}", file=sys.stderr)
    if count > MAX_NAMED_SKIPS:
        print(f"  ... and {count - MAX_NAMED_SKIPS} more", file=sys.stderr)


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError(f"must be 1 or more, got {number}")
    return number


def project_folder(text: str) -> str:
    if text == "" or PureWindowsPath(text).drive != "":
        return text.rstrip("\\/")
    try:
        return os.path.normpath(Path(text).expanduser().absolute())
    except RuntimeError as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def from_home(folder: str) -> str:
    home = str(Path.home())
    if not inside(folder, home):
        return folder
    return f"~{folder.removeprefix(home)}".replace(os.sep, "/")


class Arguments(argparse.Namespace):
    query: str | None
    project: str | None
    days: int | None
    source: str | None
    limit: int
    tools: ToolRows
    reindex: bool
    host: list[str] | None
    without_copies_of: list[str]
    json: bool
    paths: bool


def parse_arguments(argv: Sequence[str] | None) -> Arguments:
    parser = argparse.ArgumentParser(
        prog="recall",
        description="Search everything you and your coding agents have said and done",
    )
    parser.add_argument(
        "query",
        nargs="?",
        help="words to find; quote a phrase, join with AND, OR or NOT, end a word with * for a prefix. Leave it out to list recent sessions",
    )
    parser.add_argument(
        "--project",
        type=project_folder,
        help="only sessions from this folder or one inside it",
    )
    parser.add_argument(
        "--days", type=int, help="only sessions from the last DAYS days"
    )
    parser.add_argument(
        "--source", choices=SOURCES, help="only sessions from this agent"
    )
    parser.add_argument(
        "--limit",
        type=positive_int,
        default=10,
        help="how many results to show (default: 10)",
    )
    tool_rows = parser.add_mutually_exclusive_group()
    tool_rows.add_argument(
        "--no-tools",
        dest="tools",
        action="store_const",
        const=ToolRows.EXCLUDE,
        help="search what was said and leave tool calls out",
    )
    tool_rows.add_argument(
        "--tools-only",
        dest="tools",
        action="store_const",
        const=ToolRows.ONLY,
        help="search only tool calls",
    )
    parser.set_defaults(tools=ToolRows.INCLUDE)
    parser.add_argument(
        "--reindex", action="store_true", help="read every session again"
    )
    parser.add_argument(
        "--host",
        action="append",
        metavar="HOST",
        help=f"also search this machine over SSH, in its own index; repeat for more, or give {ALL_HOSTS} for every host in the config file",
    )
    parser.add_argument(
        "--without-copies-of",
        action="append",
        default=[],
        metavar="HOST",
        help="leave out the sessions copied here from this machine",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="print this machine's results as one line of JSON",
    )
    parser.add_argument(
        "--paths",
        action="store_true",
        help="print, as JSON, every place recall reads from and writes to",
    )
    args = parser.parse_args(argv, namespace=Arguments())
    if args.json and args.host is not None:
        parser.error("--json reports this machine only, so it takes no --host")
    return args


def unreadable(host: str) -> Listing:
    return Listing(host, "", "Found", 0, 0, [], "", exits.BROKEN_INDEX)


def search_here(args: Arguments, without: Sequence[str], settings: Settings) -> Listing:
    t0 = time.time()
    folders = tuple(
        str(settings.copies / folder)
        for name in (*args.without_copies_of, *without)
        for folder in copy_folders(name, settings)
    )
    try:
        with open_index(settings, reindex=args.reindex) as (conn, run):
            scope = Scope(
                args.project, args.days, args.source, args.limit, args.tools, folders
            )
            report_run(run, time.time() - t0, settings)
            return search_index(args.query, scope, conn, run, settings)
    except (sqlite3.Error, OSError) as e:
        print(f"Cannot use the index at {settings.index}: {e}", file=sys.stderr)
        return unreadable(settings.hostname)


def copied_from(file_path: str, copies: Path) -> str | None:
    own = f"{copies}/"
    return (
        file_path.removeprefix(own).split("/", 1)[0]
        if file_path.startswith(own)
        else None
    )


def report_run(run: IndexRun, seconds: float, settings: Settings) -> None:
    if run.indexed > 0:
        print(
            f"Indexed {counted(run.indexed, 'session')} in {seconds:.1f}s",
            file=sys.stderr,
        )
    if run.gone.saved > 0:
        print(
            f"Saved {counted(run.gone.saved, 'session')} whose transcripts are gone to {settings.gone}",
            file=sys.stderr,
        )
    if run.gone.failures != ():
        print(
            f"Could not save the text of {counted(len(run.gone.failures), 'deleted session')} to {settings.gone}, so only the index has it: {run.gone.failures[0]}",
            file=sys.stderr,
        )
    if run.skipped != []:
        report_skipped(run.skipped)


def search_index(
    query: str | None,
    scope: Scope,
    conn: sqlite3.Connection,
    run: IndexRun,
    settings: Settings,
) -> Listing:
    if query is not None and query != "":
        results = search(conn, query, scope)
        nothing_found = "No matching sessions found"
        header_verb = "Found"
    else:
        results = list_sessions(conn, scope)
        nothing_found = "No sessions in the time window"
        header_verb = "Listed"

    total_sessions = sql_count(conn, "SELECT COUNT(*) FROM sessions")
    total_messages = sql_count(conn, "SELECT COUNT(*) FROM messages_docsize")
    shown = [
        Shown(
            result,
            result.file_path != "" and not transcript_exists(result.file_path),
            copied_from(result.file_path, settings.copies),
        )
        for result in results
    ]
    if run.skipped != [] or not run.current:
        exit_code = exits.DEGRADED_INDEX
    else:
        exit_code = exits.NO_RESULTS if shown == [] else 0
    return Listing(
        settings.hostname,
        index_identity(conn),
        header_verb,
        total_sessions,
        total_messages,
        shown,
        nothing_found,
        exit_code,
    )


def tool_rows_flags(tools: ToolRows) -> list[str]:
    match tools:
        case ToolRows.INCLUDE:
            return []
        case ToolRows.EXCLUDE:
            return ["--no-tools"]
        case ToolRows.ONLY:
            return ["--tools-only"]


def remote_arguments(args: Arguments, without: Sequence[str]) -> list[str]:
    words: list[str] = []
    for flag, value in (
        ("--project", None if args.project is None else from_home(args.project)),
        ("--days", args.days),
        ("--source", args.source),
    ):
        if value is not None:
            words += [flag, str(value)]
    words += [
        "--limit",
        str(args.limit),
        *tool_rows_flags(args.tools),
        *(["--reindex"] if args.reindex else []),
        *(f"--without-copies-of={name}" for name in without),
        "--json",
    ]
    return words if args.query is None else [*words, "--", args.query]


def search_on(
    host: str, args: Arguments, without: Sequence[str], settings: Settings
) -> Listing:
    ran = run_on(host, remote_arguments(args, without), settings)
    if ran.exit_code == NO_SUCH_COMMAND:
        raise HostError(f"recall isn't installed there ({'; '.join(ran.lines)})")
    if ran.exit_code == exits.BROKEN_INDEX:
        said, answer = ran.lines, None
    else:
        said, answer = ran.lines[:-1], "".join(ran.lines[-1:])
    for line in said:
        print(f"{host}: {line}", file=sys.stderr)
    if answer is None:
        return unreadable(host)
    try:
        return listing_from_json(answer, host)
    except HostError as error:
        raise HostError(
            f"{error} ({answer})" if answer != "" else f"{error}"
        ) from error


def combined_exit(listings: list[Listing], unsearched: int) -> int:
    codes = {listing.exit_code for listing in listings}
    if exits.BROKEN_INDEX in codes:
        return exits.BROKEN_INDEX
    if exits.DEGRADED_INDEX in codes or unsearched > 0:
        return exits.DEGRADED_INDEX
    if any(listing.shown != [] for listing in listings):
        return 0
    return exits.NO_RESULTS


def answer_from(
    host: str, args: Arguments, without: Sequence[str], settings: Settings
) -> Listing | None:
    try:
        return search_on(host, args, without, settings)
    except HostError as error:
        print(
            f"recall: could not search {host}, so its sessions are missing from these results: {error}",
            file=sys.stderr,
        )
        return None


def crowded_out(listing: Listing, limit: int, answered: Collection[str]) -> bool:
    return len(listing.shown) >= limit and any(
        each.copied_from in answered for each in listing.shown
    )


def search_elsewhere(
    hosts: Sequence[str], args: Arguments, settings: Settings
) -> dict[str, Listing]:
    found: dict[str, Listing] = {}
    for host in hosts:
        listing = answer_from(
            host, args, [settings.hostname, *answering(found)], settings
        )
        if listing is not None:
            found[host] = listing
    answered = answering(found)
    for host, listing in [*found.items()]:
        others = [name for name in answered if name != host]
        if crowded_out(listing, args.limit, others):
            again = answer_from(host, args, [settings.hostname, *others], settings)
            found[host] = listing if again is None else again
    return found


def answering(found: Mapping[str, Listing]) -> list[str]:
    return [
        host
        for host, listing in found.items()
        if listing.exit_code != exits.BROKEN_INDEX
    ]


def each_machine_once(listings: Iterable[Listing]) -> list[Listing]:
    machines: dict[tuple[str, str], Listing] = {}
    for listing in listings:
        _ = machines.setdefault((listing.host, listing.index_id), listing)
    return [*machines.values()]


def search_everywhere(
    hosts: Sequence[str], args: Arguments, settings: Settings
) -> tuple[list[Listing], int]:
    found = search_elsewhere(hosts, args, settings)
    answered = answering(found)
    here = search_here(args, answered, settings)
    listings: list[Listing] = []
    shown: set[str] = set()
    for listing in each_machine_once([here, *found.values()]):
        listings.append(without_copies(listing, answered, shown))
        shown |= {each.result.session_id for each in listing.shown}
    return listings, len(hosts) - len(found)


def paths_json(settings: Settings) -> str:
    return json.dumps(
        {
            "config": str(settings.config),
            "index": str(settings.index),
            "gone": str(settings.gone),
            "copies": str(settings.copies),
            "notes": {label: str(folder) for label, folder in settings.notes.items()},
            "sources": dict(
                zip(settings.roots._fields, map(str, settings.roots), strict=True)
            ),
        },
        indent=2,
    )


def run(argv: Sequence[str] | None, settings: Settings) -> int:
    args = parse_arguments(argv)
    if args.paths:
        print(paths_json(settings))
        return 0
    try:
        hosts = (
            hosts_always_searched(settings)
            if args.host is None
            else hosts_named(args.host, settings)
        )
    except HostError as error:
        print(f"recall: {error}", file=sys.stderr)
        return exits.USAGE
    if args.query is not None and args.query != "":
        try:
            check_query(args.query)
        except QueryError as error:
            print(
                f"recall: cannot search for {args.query}: {error}. Put double quotes around a word to search for it as it is.",
                file=sys.stderr,
            )
            return exits.USAGE
    if args.json:
        here = search_here(args, (), settings)
        print(listing_json(here))
        return here.exit_code
    listings, unsearched = search_everywhere(hosts, args, settings)
    for listing in listings:
        print_listing(listing, settings.notes, labeled=hosts != [])
    return combined_exit(listings, unsearched)


def main() -> None:
    sys.exit(run(None, load_settings()))
