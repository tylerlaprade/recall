from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import sys
import time
from contextlib import closing
from copy import copy
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import TYPE_CHECKING

from recall import exits
from recall.forgetting import Forgetting, forget_sessions
from recall.hosts import (
    ALL_HOSTS,
    HostError,
    hosts_always_searched,
    hosts_named,
    run_on,
)
from recall.index import (
    IndexRun,
    connect_index,
    index_lock,
    open_index,
    prepare_index,
)
from recall.listing import (
    Listing,
    Shown,
    each_conversation_once,
    listing_from_json,
    listing_json,
    print_listing,
)
from recall.query import QueryError
from recall.schema import first_message, index_identity
from recall.search import (
    Result,
    Scope,
    ToolRows,
    check_query,
    every_match,
    inside,
    list_sessions,
    search,
)
from recall.settings import Settings, load_settings
from recall.sources.registry import SOURCES
from recall.transcripts import PATH_DIGEST, UNIQUE_ID, Skip, transcript_exists
from recall.values import counted, first_text, session_path, sql_count

if TYPE_CHECKING:
    from collections.abc import Sequence

MAX_NAMED_SKIPS = 10
NO_SUCH_COMMAND = 127
ANSWERS = {0, exits.NO_RESULTS, exits.BROKEN_INDEX, exits.DEGRADED_INDEX}
ROOM_FOR_COPIES = 3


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


def readable(text: str) -> str:
    try:
        _ = text.encode()
    except UnicodeEncodeError as error:
        raise argparse.ArgumentTypeError("is not valid UTF-8 text") from error
    return text


def project_folder(given: str) -> str:
    text = readable(given)
    if text == "" or PureWindowsPath(text).drive != "":
        return text.rstrip("\\/")
    try:
        return os.path.normpath(Path(text).expanduser().absolute())
    except RuntimeError as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def session_or_folder(given: str) -> str:
    if readable(given) == "":
        raise argparse.ArgumentTypeError("must name a session or a folder")
    return given


def from_home(folder: str) -> str:
    if not inside(folder, str(Path.home())):
        return folder
    return (PurePosixPath("~") / Path(folder).relative_to(Path.home())).as_posix()


class Arguments(argparse.Namespace):
    query: str | None
    project: str | None
    days: int | None
    source: str | None
    limit: int
    tools: ToolRows
    reindex: bool
    host: list[str] | None
    json: bool
    paths: bool
    forget: str | None


def parse_arguments(argv: Sequence[str] | None) -> Arguments:
    parser = argparse.ArgumentParser(
        prog="recall",
        description="Search everything you and your coding agents have said and done",
    )
    parser.add_argument(
        "query",
        nargs="?",
        type=readable,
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
        "--json",
        action="store_true",
        help="print this machine's results as one line of JSON",
    )
    parser.add_argument(
        "--paths",
        action="store_true",
        help="print, as JSON, every place recall reads from and writes to",
    )
    parser.add_argument(
        "--forget",
        type=session_or_folder,
        metavar="SESSION_OR_FOLDER",
        help="remove what recall still holds of a deleted session, by its ID, or of every deleted session that ran in a folder. --source and --project narrow it",
    )
    args = parser.parse_args(argv, namespace=Arguments())
    options: dict[str, object] = vars(args)
    given = {name for name in options if options[name] != parser.get_default(name)}
    if args.forget is not None and not given <= {"forget", "source", "project"}:
        parser.error("--forget can be combined only with --source and --project")
    if args.json and args.host is not None:
        parser.error("--json reports this machine only, so it takes no --host")
    return args


def unreadable(host: str) -> Listing:
    return Listing(host, "", "Found", 0, 0, [], "", exits.BROKEN_INDEX)


def own_matches(
    query: str, scope: Scope, conn: sqlite3.Connection, settings: Settings
) -> frozenset[str]:
    return frozenset(
        conversation(conn, result)
        for result in every_match(conn, query, scope)
        if copied_from(result.file_path, settings.copies) is None
    )


def search_here(
    args: Arguments, limit: int, settings: Settings, *, name_all: bool = False
) -> Listing:
    t0 = time.time()
    try:
        with open_index(settings, reindex=args.reindex) as (conn, run):
            scope = Scope(args.project, args.days, args.source, limit, args.tools)
            report_run(run, time.time() - t0, settings)
            listing = search_index(args.query, scope, conn, run, settings)
            if not name_all or args.query in {None, ""} or len(listing.shown) < limit:
                return listing
            return listing._replace(own=own_matches(args.query, scope, conn, settings))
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


def conversation(conn: sqlite3.Connection, result: Result) -> str:
    session_id = PATH_DIGEST.sub("", result.session_id)
    if UNIQUE_ID.search(session_id) is not None:
        return session_id
    folder = session_path(result.file_path).parent.name
    opening = first_message(conn, result.session_id)
    told_apart_by = f"{folder}\0{opening}".encode()
    return f"{session_id} {hashlib.sha256(told_apart_by).hexdigest()[:16]}"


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
            conversation(conn, result),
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


def remote_arguments(args: Arguments, limit: int) -> list[str]:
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
        str(limit),
        *tool_rows_flags(args.tools),
        *(["--reindex"] if args.reindex else []),
        "--json",
    ]
    return words if args.query is None else [*words, "--", args.query]


def search_on(host: str, args: Arguments, limit: int, settings: Settings) -> Listing:
    ran = run_on(host, remote_arguments(args, limit), settings)
    if ran.exit_code == NO_SUCH_COMMAND:
        raise HostError(f"recall isn't installed there ({'; '.join(ran.lines)})")
    if ran.exit_code not in ANSWERS:
        raise HostError(first_text("; ".join(ran.lines), f"exit {ran.exit_code}"))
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
    host: str, args: Arguments, limit: int, settings: Settings
) -> Listing | None:
    try:
        return search_on(host, args, limit, settings)
    except HostError as error:
        print(
            f"recall: could not search {host}, so its sessions are missing from these results: {error}",
            file=sys.stderr,
        )
        return None


def deeper(
    host: str | None, before: Listing, args: Arguments, limit: int, settings: Settings
) -> Listing | None:
    only_searching = copy(args)
    only_searching.reindex = False
    after = (
        search_here(only_searching, limit, settings)
        if host is None
        else answer_from(host, only_searching, limit, settings)
    )
    if after is None or after.exit_code == exits.BROKEN_INDEX:
        print(
            f"recall: could not get every result from {before.host}, so some may be missing",
            file=sys.stderr,
        )
        return None
    return before._replace(shown=after.shown)


def search_everywhere(
    hosts: Sequence[str], args: Arguments, settings: Settings
) -> tuple[list[Listing], int]:
    if hosts == []:
        return [search_here(args, args.limit, settings)], 0
    depth = args.limit * ROOM_FOR_COPIES
    here = search_here(args, depth, settings, name_all=True)
    answers: dict[str | None, Listing] = {None: here}
    machines = {(here.host, here.index_id)}
    unsearched: set[str | None] = set()
    for host in hosts:
        listing = answer_from(host, args, depth, settings)
        if listing is None:
            unsearched.add(host)
        elif (listing.host, listing.index_id) not in machines:
            machines.add((listing.host, listing.index_id))
            answers[host] = listing
    while True:
        listings = each_conversation_once([*answers.values()], args.limit)
        cut_off = {
            host for host, listing in answers.items() if len(listing.shown) >= depth
        }
        short = {
            host
            for host, listing in zip(answers, listings, strict=True)
            if len(listing.shown) < args.limit
        }
        if short.isdisjoint(cut_off):
            return listings, len(unsearched)
        depth *= ROOM_FOR_COPIES
        for host in cut_off:
            listing = deeper(host, answers[host], args, depth, settings)
            if listing is None:
                unsearched.add(host)
            else:
                answers[host] = listing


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


def forget_here(target: str, args: Arguments, settings: Settings) -> int:
    asked = Forgetting(target, project_folder(target), args.source, args.project)
    try:
        settings.index.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with index_lock(settings.index) as have_lock:
            if not have_lock:
                print("Nothing was forgotten. Try again.", file=sys.stderr)
                return exits.DEGRADED_INDEX
            with closing(connect_index(settings.index)) as conn:
                prepare_index(conn)
                forgotten = forget_sessions(conn, settings.gone, asked)
    except (sqlite3.Error, OSError) as error:
        print(f"Could not forget {target}: {error}", file=sys.stderr)
        return exits.BROKEN_INDEX
    for session_id in forgotten.removed:
        print(f"Forgot {session_id}")
    for session_id in forgotten.on_disk:
        print(f"Kept {session_id}: its transcript is still on disk", file=sys.stderr)
    if forgotten.on_disk != []:
        return exits.NO_RESULTS
    if forgotten.removed == []:
        print(f"recall holds nothing from {target}", file=sys.stderr)
    return 0


def run(argv: Sequence[str] | None, settings: Settings) -> int:
    args = parse_arguments(argv)
    if args.forget is not None:
        return forget_here(args.forget, args, settings)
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
                f"recall: cannot search for {args.query}: {error}.",
                file=sys.stderr,
            )
            return exits.USAGE
    if args.json:
        here = search_here(args, args.limit, settings)
        print(listing_json(here))
        return here.exit_code
    listings, unsearched = search_everywhere(hosts, args, settings)
    for listing in listings:
        print_listing(listing, settings.notes, labeled=hosts != [])
    return combined_exit(listings, unsearched)


def main() -> None:
    exits.leave_with(lambda: run(None, load_settings()))
