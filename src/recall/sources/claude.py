from __future__ import annotations

from pathlib import Path

from recall.messages import (
    CONVERSATION_ROLES,
    Message,
    outcome_row,
    tool_call_row,
    turn_message,
    turn_role,
)
from recall.transcripts import ParsedSession, SessionMetadata, Skip, iter_entries
from recall.values import (
    JSONObject,
    JSONValue,
    earliest,
    first_text,
    json_object,
    json_text,
    parse_iso_timestamp,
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


def parse_claude_session(
    path: str, start: int, skipped: list[Skip]
) -> ParsedSession | None:
    project = ""
    slug = ""
    earliest_ts: int | None = None
    messages: list[Message] = []
    end_offset = start

    try:
        for entry, offset in iter_entries(path, start):
            end_offset = offset
            project = first_text(project, json_text(entry.get("cwd", "")))
            slug = first_text(
                slug,
                json_text(entry.get("slug", "")),
                json_text(entry.get("leafName", "")),
            )
            earliest_ts = earliest(
                earliest_ts, parse_iso_timestamp(entry.get("timestamp"))
            )
            turn = claude_turn(entry)
            message = turn_message(*turn, ()) if turn is not None else None
            if message is not None:
                messages.append(message)
            messages.extend(claude_tool_rows(entry))
    except OSError as e:
        skipped.append((path, str(e)))
        return None

    metadata = SessionMetadata(
        Path(path).stem,
        "claude",
        path,
        project,
        slug,
        0 if earliest_ts is None else earliest_ts,
    )
    return ParsedSession(metadata, messages, end_offset)
