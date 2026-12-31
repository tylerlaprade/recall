from __future__ import annotations

import argparse
import json
import sys
from typing import TYPE_CHECKING

from recall import exits
from recall.messages import Message, turn_message
from recall.notes import notes_on
from recall.settings import load_settings
from recall.sources.antigravity import antigravity_message
from recall.sources.claude import claude_turn
from recall.sources.codex import CODEX_SKIP_MARKERS, codex_turn
from recall.sources.grok import GROK_SKIP_MARKERS, grok_turn
from recall.sources.muse import muse_message
from recall.sources.opencode import opencode_messages
from recall.sources.registry import TOOL_ROW_READERS
from recall.transcripts import (
    OPENCODE_PATH_SEP,
    open_transcript,
    split_opencode_path,
    transcript_exists,
)
from recall.values import JSONObject, JSONValue, parse_json, session_path

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

    from recall.settings import Settings

MAX_PRETTY_CHARS = 500

SKIP_MARKERS: dict[str, tuple[str, ...]] = {
    "claude": (),
    "codex": CODEX_SKIP_MARKERS,
    "grok": GROK_SKIP_MARKERS,
    "antigravity": (),
    "muse": (),
}


def iter_json_objects(path: str) -> Iterator[JSONObject]:
    with open_transcript(path) as f:
        for raw in f:
            stripped = raw.decode("utf-8", errors="replace").strip()
            if stripped == "":
                continue
            try:
                entry = parse_json(stripped)
            except json.JSONDecodeError:
                continue
            if isinstance(entry, dict):
                yield entry


def codex_entry_turn(entry: JSONObject) -> tuple[JSONValue, JSONValue] | None:
    if entry.get("type", "") in ("session_meta", "event_msg", "turn_context"):
        return None
    return codex_turn(entry)


TURN_READERS: dict[str, Callable[[JSONObject], tuple[JSONValue, JSONValue] | None]] = {
    "claude": claude_turn,
    "codex": codex_entry_turn,
    "grok": grok_turn,
}


def entry_message(fmt: str, entry: JSONObject) -> Message | None:
    if fmt == "antigravity":
        return antigravity_message(entry)
    if fmt == "muse":
        return muse_message(entry)
    turn = TURN_READERS[fmt](entry)
    return turn_message(*turn, SKIP_MARKERS[fmt]) if turn is not None else None


def iter_messages(path: str, *, tools: bool = False) -> Iterator[Message]:
    if OPENCODE_PATH_SEP in path:
        db_path, session_id = split_opencode_path(path)
        yield from opencode_messages(db_path, session_id, tools=tools)
        return

    fmt = detect_format(path)
    for entry in iter_json_objects(path):
        if entry.get("record_type") == "state":
            continue
        message = entry_message(fmt, entry)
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


def read(argv: Sequence[str] | None, settings: Settings) -> int:
    args = parse_arguments(argv)
    if not transcript_exists(args.path):
        print(
            f"Transcript gone: {args.path} no longer exists. What recall indexed of it is saved in {settings.gone}.",
            file=sys.stderr,
        )
        return exits.TRANSCRIPT_GONE

    for note in notes_on(settings.notes, args.path):
        print(note, file=sys.stderr)

    messages = iter_messages(args.path, tools=args.tools)
    if args.pretty:
        for role, text in messages:
            print(f"--- {role} ---\n{text[:MAX_PRETTY_CHARS]}\n")
    else:
        rows = [{"role": role, "text": text} for role, text in messages]
        print(json.dumps(rows, indent=2))
    return 0


def main() -> None:
    sys.exit(read(None, load_settings()))
