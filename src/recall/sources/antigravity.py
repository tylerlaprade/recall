from __future__ import annotations

import re
from pathlib import Path

from recall.messages import Message, outcome_row, tool_call_row
from recall.transcripts import ParsedSession, SessionMetadata, Skip, iter_entries
from recall.values import (
    JSONObject,
    decoded,
    earliest,
    json_object,
    json_text,
    parse_iso_timestamp,
)

ANTIGRAVITY_USER_STEP = ("USER_EXPLICIT", "USER_INPUT")


ANTIGRAVITY_ASSISTANT_STEP = ("MODEL", "PLANNER_RESPONSE")


ANTIGRAVITY_REQUEST_RE = re.compile(
    r"<USER_REQUEST>\s*(.*?)\s*</USER_REQUEST>", re.DOTALL
)


def antigravity_message(entry: JSONObject) -> Message | None:
    step = (entry.get("source", ""), entry.get("type", ""))
    content = entry.get("content")
    if not isinstance(content, str) or content.strip() == "":
        return None
    if step == ANTIGRAVITY_USER_STEP:
        match = ANTIGRAVITY_REQUEST_RE.search(content)
        text: str = match.group(1) if match is not None else content.strip()
        return ("user", text) if text != "" else None
    if step == ANTIGRAVITY_ASSISTANT_STEP:
        return "assistant", content.strip()
    return None


def antigravity_tool_rows(entry: JSONObject) -> list[Message]:
    calls = entry.get("tool_calls")
    rows = [
        tool_call_row(
            json_text(json_object(call).get("name")),
            {
                field: decoded(value)
                for field, value in json_object(json_object(call).get("args")).items()
            },
        )
        for call in (calls if isinstance(calls, list) else [])
    ]
    if json_text(entry.get("error")) != "":
        rows.append(outcome_row("", "error"))
    return rows


def parse_antigravity_session(
    path: str, start: int, skipped: list[Skip]
) -> ParsedSession | None:
    session_id = Path(path).parents[2].name
    earliest_ts: int | None = None
    messages: list[Message] = []
    end_offset = start

    try:
        for entry, offset in iter_entries(path, start):
            end_offset = offset
            earliest_ts = earliest(
                earliest_ts, parse_iso_timestamp(entry.get("created_at"))
            )
            message = antigravity_message(entry)
            if message is not None:
                messages.append(message)
            messages.extend(antigravity_tool_rows(entry))
    except OSError as e:
        skipped.append((path, str(e)))
        return None

    metadata = SessionMetadata(
        session_id,
        "antigravity",
        path,
        "",
        "",
        0 if earliest_ts is None else earliest_ts,
    )
    return ParsedSession(metadata, messages, end_offset)
