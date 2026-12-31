from __future__ import annotations

from pathlib import Path
from typing import NamedTuple
from urllib.parse import unquote

from recall.messages import Message, tool_call_row, turn_message, turn_role
from recall.transcripts import ParsedSession, SessionMetadata, iter_entries
from recall.values import (
    JSONObject,
    JSONValue,
    Span,
    decoded,
    first_text,
    json_object,
    json_text,
    parse_iso_timestamp,
    parse_json,
    widened,
)

GROK_HARNESS_MARKERS = ("<user_info>", "<system-reminder>", "<git_status>")


GROK_SUMMARY = "summary.json"


class GrokSummary(NamedTuple):
    project: str
    slug: str
    span: Span


NO_GROK_SUMMARY = GrokSummary("", "", Span())


def grok_summary_mtime(session_dir: Path) -> float:
    try:
        return (session_dir / GROK_SUMMARY).stat().st_mtime
    except OSError:
        return 0.0


def read_grok_summary(session_dir: Path) -> GrokSummary:
    summary_path = session_dir / GROK_SUMMARY
    if not summary_path.is_file():
        return NO_GROK_SUMMARY
    try:
        summary = parse_json(summary_path.read_text(encoding="utf-8", errors="replace"))
    except OSError, ValueError:
        return NO_GROK_SUMMARY
    if not isinstance(summary, dict):
        return NO_GROK_SUMMARY
    info = json_object(summary.get("info"))
    return GrokSummary(
        first_text(json_text(info.get("cwd")), json_text(summary.get("git_root_dir"))),
        first_text(
            json_text(summary.get("generated_title")),
            json_text(summary.get("session_summary")),
        ),
        widened(
            Span(),
            *(
                parse_iso_timestamp(summary.get(field))
                for field in ("created_at", "updated_at", "last_active_at")
            ),
        ),
    )


def grok_turn(entry: JSONObject) -> tuple[str, JSONValue] | None:
    if entry.get("synthetic_reason") not in (None, ""):
        return None
    role = turn_role(entry.get("type", ""))
    if role is None:
        return None
    return role, entry.get("content", "")


def grok_message(entry: JSONObject) -> Message | None:
    turn = grok_turn(entry)
    return turn_message(*turn, GROK_HARNESS_MARKERS) if turn is not None else None


GROK_BACKEND_RESULTS = {"sources"}


def grok_tool_rows(entry: JSONObject) -> list[Message]:
    match entry.get("type"):
        case "assistant":
            calls = entry.get("tool_calls")
            return [
                tool_call_row(
                    json_text(json_object(call).get("name")),
                    decoded(json_object(call).get("arguments")),
                )
                for call in (calls if isinstance(calls, list) else [])
            ]
        case "backend_tool_call":
            kind = json_object(entry.get("kind"))
            action = {
                field: value
                for field, value in json_object(kind.get("action")).items()
                if field not in GROK_BACKEND_RESULTS
            }
            return [tool_call_row(json_text(kind.get("tool_type")), action)]
        case _:
            return []


def parse_grok_session(path: str, start: int) -> ParsedSession:
    session_dir = Path(path).parent
    summary = read_grok_summary(session_dir)
    project = first_text(summary.project, unquote(session_dir.parent.name))
    messages: list[Message] = []
    end_offset = start

    for entry, offset in iter_entries(path, start):
        end_offset = offset
        message = grok_message(entry)
        if message is not None:
            messages.append(message)
        messages.extend(grok_tool_rows(entry))

    metadata = SessionMetadata(
        session_dir.name,
        "grok",
        path,
        project,
        summary.slug,
        summary.span,
    )
    return ParsedSession(metadata, messages, end_offset)
