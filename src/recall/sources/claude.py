from __future__ import annotations

import re
from pathlib import Path

from recall.messages import (
    CONVERSATION_ROLES,
    Message,
    outcome_row,
    tool_call_row,
    turn_message,
    turn_role,
)
from recall.transcripts import ParsedSession, SessionMetadata, iter_entries
from recall.values import (
    JSONObject,
    JSONValue,
    Span,
    first_text,
    json_object,
    json_text,
    parse_iso_timestamp,
    widened,
)


def claude_turn(entry: JSONObject) -> tuple[str, JSONValue] | None:
    attachment = json_object(entry.get("attachment", {}))
    if (
        attachment.get("type") == "queued_command"
        and attachment.get("commandMode") == "prompt"
    ):
        return "user", attachment.get("prompt", "")
    role: str | None = None
    declared = entry.get("role", "")
    if isinstance(declared, str) and declared in CONVERSATION_ROLES:
        role = declared
    else:
        role = turn_role(entry.get("type", ""))
    if role is None:
        return None
    message = entry.get("message", {})
    if isinstance(message, dict):
        return role, message.get("content", "")
    if isinstance(message, str):
        return role, message
    return role, entry.get("content", "")


REMINDER = "<system-reminder>"


REMINDER_END = "</system-reminder>"


REMINDER_LINE = re.compile(rf"^[ \t]*{REMINDER}", re.MULTILINE)


SPACE = re.compile(r"\s*")


def without_leading_reminders(text: str) -> str:
    kept: list[str] = []
    position = 0
    while True:
        again = position > 0 and text.startswith(REMINDER, position)
        found = None if again else REMINDER_LINE.search(text, position)
        start = position if again or found is None else found.start()
        end = text.find(REMINDER_END, start)
        if end < 0 or (found is None and not again):
            return "".join([*kept, text[position:]])
        kept.append(text[position:start])
        after = SPACE.match(text, end + len(REMINDER_END))
        position = len(text) if after is None else after.end()


def without_trailing_reminders(text: str) -> str:
    kept = text.rstrip()
    while kept.endswith(REMINDER_END):
        start = kept.rfind(REMINDER)
        if start < 0 or kept.find(REMINDER_END, start) + len(REMINDER_END) < len(kept):
            return kept
        kept = kept[:start].rstrip()
    return kept


HARNESS_ORIGINS = ("", "task-notification")


def claude_message(entry: JSONObject) -> Message | None:
    turn = claude_turn(entry)
    if turn is None:
        return None
    origin = json_text(json_object(entry.get("origin")).get("kind"))
    if entry.get("isMeta") is True and origin in HARNESS_ORIGINS:
        return None
    message = turn_message(*turn)
    if message is None or message[0] != "user" or "<system-reminder>" not in message[1]:
        return message
    return turn_message(
        "user", without_trailing_reminders(without_leading_reminders(message[1]))
    )


CLAUDE_CALL_BLOCKS = ("tool_use", "server_tool_use")


def claude_tool_rows(entry: JSONObject) -> list[Message]:
    turn = claude_turn(entry)
    if turn is None:
        return []
    role, content = turn
    if not isinstance(content, list):
        return []
    blocks = [json_object(block) for block in content]
    if role == "assistant":
        return [
            tool_call_row(json_text(block.get("name")), block.get("input"))
            for block in blocks
            if block.get("type") in CLAUDE_CALL_BLOCKS
        ]
    denial = json_text(entry.get("toolDenialKind"))
    outcome = f"denied: {denial}" if denial != "" else "error"
    return [
        outcome_row("", outcome)
        for block in blocks
        if block.get("type") == "tool_result"
        and (block.get("is_error") is True or denial != "")
    ]


def parse_claude_session(path: str, start: int) -> ParsedSession:
    project = ""
    slug = ""
    span = Span()
    messages: list[Message] = []
    end_offset = start

    for entry, offset in iter_entries(path, start):
        end_offset = offset
        project = first_text(project, json_text(entry.get("cwd", "")))
        slug = first_text(
            slug,
            json_text(entry.get("slug", "")),
            json_text(entry.get("leafName", "")),
        )
        span = widened(span, parse_iso_timestamp(entry.get("timestamp")))
        message = claude_message(entry)
        if message is not None:
            messages.append(message)
        messages.extend(claude_tool_rows(entry))

    metadata = SessionMetadata(
        Path(path).stem,
        "claude",
        path,
        project,
        slug,
        span,
    )
    return ParsedSession(metadata, messages, end_offset)
