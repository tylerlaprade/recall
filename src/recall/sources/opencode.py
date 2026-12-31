from __future__ import annotations

import json
import sqlite3
from itertools import groupby

from recall.messages import CONVERSATION_ROLES, Message, outcome_row, tool_call_row
from recall.transcripts import ParsedSession, SessionMetadata, Skip, split_opencode_path
from recall.values import (
    JSONObject,
    SqlValue,
    fetch_all,
    fetch_one,
    json_object,
    json_text,
    parse_json,
    sql_int,
    sql_text,
)


def opencode_json(data: SqlValue) -> JSONObject:
    if not isinstance(data, str):
        return {}
    try:
        return json_object(parse_json(data))
    except json.JSONDecodeError:
        return {}


def opencode_role(message_data: SqlValue) -> str:
    return json_text(opencode_json(message_data).get("role", ""))


def opencode_part_text(part: JSONObject) -> str:
    return json_text(part.get("text", "")) if part.get("type") == "text" else ""


def opencode_tool_rows(part: JSONObject) -> list[Message]:
    if part.get("type") != "tool":
        return []
    name = json_text(part.get("tool"))
    state = json_object(part.get("state"))
    failed = [outcome_row(name, "error")] if state.get("status") == "error" else []
    return [tool_call_row(name, state.get("input")), *failed]


def opencode_messages(db_path: str, session_id: str, *, tools: bool) -> list[Message]:
    conn = sqlite3.connect(db_path)
    try:
        rows = fetch_all(
            conn,
            "SELECT m.id, m.data, p.data FROM message m "
            "LEFT JOIN part p ON p.message_id = m.id "
            "WHERE m.session_id = ? "
            "ORDER BY m.time_created, m.id, p.time_created, p.id",
            (session_id,),
        )
    finally:
        conn.close()

    messages: list[Message] = []
    for _, message_rows in groupby(rows, key=lambda row: row[0]):
        grouped = list(message_rows)
        role = opencode_role(grouped[0][1])
        if role not in CONVERSATION_ROLES:
            continue
        parts = [opencode_json(part_data) for _, _, part_data in grouped]
        text = "\n".join(
            part_text for part_text in map(opencode_part_text, parts) if part_text != ""
        )
        if text != "":
            messages.append((role, text))
        if tools:
            messages.extend(row for part in parts for row in opencode_tool_rows(part))
    return messages


def parse_opencode_session(path: str, skipped: list[Skip]) -> ParsedSession | None:
    db_path, session_id = split_opencode_path(path)

    try:
        conn = sqlite3.connect(db_path)
        try:
            row = fetch_one(
                conn,
                "SELECT directory, title, time_created FROM session WHERE id = ?",
                (session_id,),
            )
        finally:
            conn.close()
        messages = opencode_messages(db_path, session_id, tools=True)
        directory, title, time_created = ("", "", 0) if row is None else row
        metadata = SessionMetadata(
            session_id,
            "opencode",
            path,
            "" if directory is None else sql_text(directory),
            "" if title is None else sql_text(title),
            sql_int(time_created),
        )
    except sqlite3.Error as e:
        skipped.append((path, str(e)))
        return None

    return ParsedSession(metadata, messages, 0)
