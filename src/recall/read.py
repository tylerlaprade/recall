from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from contextlib import closing
from typing import TYPE_CHECKING

from recall import exits
from recall.gone import gone_file_name, saved_in, without_date
from recall.notes import notes_on
from recall.settings import load_settings
from recall.sources.opencode import opencode_messages
from recall.sources.registry import MESSAGE_READERS, TOOL_ROW_READERS
from recall.transcripts import (
    OPENCODE_PATH_SEP,
    UNREADABLE,
    open_transcript,
    split_opencode_path,
    transcript_exists,
)
from recall.values import (
    JSONObject,
    fetch_one,
    parse_json,
    printable,
    session_path,
    sql_int,
    sql_text,
)

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence
    from pathlib import Path

    from recall.messages import Message
    from recall.settings import Settings

MAX_PRETTY_CHARS = 500


def iter_json_objects(path: str) -> Iterator[JSONObject]:
    with open_transcript(path) as f:
        for raw in f:
            stripped = raw.decode("utf-8", errors="replace").strip()
            if stripped == "":
                continue
            try:
                entry = parse_json(stripped)
            except ValueError:
                continue
            if isinstance(entry, dict):
                yield entry


def iter_messages(path: str, *, tools: bool = False) -> Iterator[Message]:
    if OPENCODE_PATH_SEP in path:
        db_path, session_id = split_opencode_path(path)
        yield from opencode_messages(db_path, session_id, tools=tools)
        return

    fmt = detect_format(path)
    for entry in iter_json_objects(path):
        if entry.get("record_type") == "state":
            continue
        message = MESSAGE_READERS[fmt](entry)
        if message is not None:
            yield message
        if tools:
            yield from TOOL_ROW_READERS[fmt](entry)


def detect_format_from_entry(entry: JSONObject) -> str | None:
    detected = (
        (
            "muse",
            "retained_frame" in entry
            or ("payload_type" in entry and "stream" in entry),
        ),
        ("codex", entry.get("record_type") == "state"),
        ("claude", "parentUuid" in entry or "message" in entry),
        (
            "codex",
            ("id" in entry and "instructions" in entry)
            or entry.get("type") == "session_meta",
        ),
        (
            "grok",
            entry.get("type") in ("reasoning", "tool_result")
            or "synthetic_reason" in entry,
        ),
    )
    return next((name for name, matched in detected if matched), None)


def detect_format(path: str) -> str:
    path_obj = session_path(path)
    if (
        path_obj.name == "chat_history.jsonl"
        or "/.grok/sessions/" in path_obj.as_posix()
    ):
        return "grok"
    if (
        path_obj.name == "transcript.jsonl"
        or "/antigravity-cli/" in path_obj.as_posix()
    ):
        return "antigravity"
    for entry in iter_json_objects(path):
        fmt = detect_format_from_entry(entry)
        if fmt is not None:
            return fmt
    return "claude"


class Arguments(argparse.Namespace):
    path: str
    pretty: bool
    tools: bool


def parse_arguments(argv: Sequence[str] | None) -> Arguments:
    parser = argparse.ArgumentParser(
        prog="recall-read",
        description="Print one past session: what was said, in order",
    )
    parser.add_argument(
        "path",
        help="the File: line of a recall result, a transcript or <opencode.db>#<session id>",
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        help=f"print text instead of JSON, each message cut to {MAX_PRETTY_CHARS} characters",
    )
    parser.add_argument(
        "--tools",
        action="store_true",
        help="also print each tool call, in the short form recall searches",
    )
    return parser.parse_args(argv, namespace=Arguments())


def saved_as(path: str, settings: Settings) -> Path | None:
    if not settings.index.exists():
        return None
    with closing(sqlite3.connect(str(settings.index))) as conn:
        row = fetch_one(
            conn,
            "SELECT session_id, source, project, timestamp FROM sessions WHERE file_path = ?",
            (path,),
        )
    if row is None:
        return None
    session_id, source, project, timestamp = row
    name = gone_file_name(
        sql_text(session_id), sql_text(source), sql_text(project), sql_int(timestamp)
    )
    saved = saved_in(settings.gone).get(without_date(name))
    return settings.gone / (name if saved is None else saved.name)


def report_missing(path: str, settings: Settings) -> int:
    try:
        saved = saved_as(path, settings)
    except sqlite3.Error as error:
        print(f"Cannot use the index at {settings.index}: {error}", file=sys.stderr)
        return exits.BROKEN_INDEX
    if saved is None:
        print(f"recall-read: there is no transcript at {path}", file=sys.stderr)
        return exits.USAGE
    kept = (
        f"What recall read of it is saved in {saved}."
        if saved.exists()
        else "recall still finds what it read of it."
    )
    print(f"Transcript gone: {path} no longer exists. {kept}", file=sys.stderr)
    return exits.TRANSCRIPT_GONE


def print_messages(path: str, *, pretty: bool, tools: bool) -> None:
    messages = iter_messages(path, tools=tools)
    if pretty:
        for role, text in messages:
            print(f"--- {role} ---\n{printable(text[:MAX_PRETTY_CHARS])}\n")
    else:
        rows = [{"role": role, "text": text} for role, text in messages]
        print(json.dumps(rows, indent=2))


def read(argv: Sequence[str] | None, settings: Settings) -> int:
    args = parse_arguments(argv)
    if not transcript_exists(args.path):
        return report_missing(args.path, settings)
    opencode_id = (
        [split_opencode_path(args.path)[1]] if OPENCODE_PATH_SEP in args.path else []
    )
    for note in notes_on(settings.notes, args.path, *opencode_id):
        print(printable(note), file=sys.stderr)
    try:
        print_messages(args.path, pretty=args.pretty, tools=args.tools)
    except UNREADABLE as error:
        print(f"recall-read: cannot read {args.path}: {error}", file=sys.stderr)
        return exits.DEGRADED_INDEX
    return 0


def main() -> None:
    exits.leave_with(lambda: read(None, load_settings()))
