from __future__ import annotations

import re

from recall.messages import Message, outcome_row, tool_call_row, turn_message
from recall.transcripts import (
    ParsedSession,
    SessionMetadata,
    Skip,
    iter_entries,
    transcript_stem,
)
from recall.values import (
    JSONObject,
    JSONValue,
    decoded,
    earliest,
    first_text,
    json_object,
    json_text,
    parse_iso_timestamp,
)

CODEX_SKIP_MARKERS = (
    "<user_instructions>",
    "<environment_context>",
    "<permissions instructions>",
    "# AGENTS.md instructions",
)


CODEX_CWD_RE = re.compile(r"Current working directory:\s*(.+)")


def codex_session_id(entry_id: str, session_id: str) -> str:
    return (
        entry_id if entry_id != "" and session_id.startswith("rollout-") else session_id
    )


def codex_turn(entry: JSONObject) -> tuple[JSONValue, JSONValue]:
    if entry.get("type", "") == "response_item":
        payload = json_object(entry.get("payload", {}))
        return payload.get("role", ""), payload.get("content", "")
    return entry.get("role", ""), entry.get("content", "")


def legacy_codex_cwd(content: JSONValue) -> str:
    project = ""
    if isinstance(content, list):
        for block in content:
            if isinstance(block, dict):
                cwd_match = CODEX_CWD_RE.search(json_text(block.get("text", "")))
                if cwd_match is not None:
                    project = cwd_match.group(1).strip()
    return project


def is_legacy_codex_header(entry: JSONObject) -> bool:
    return (
        entry.get("type", "") != "response_item"
        and "id" in entry
        and "instructions" in entry
    )


CODEX_ITEM_BOOKKEEPING = {
    "type",
    "id",
    "status",
    "aggregated_output",
    "result",
    "results",
    "stdout",
    "stderr",
    "output",
    "exit_code",
    "duration",
    "durationMs",
}


CODEX_OUTCOMES = {"failed": "error", "declined": "denied"}


def codex_item_rows(item: JSONObject) -> list[Message]:
    kind = json_text(item.get("type"))
    name = kind
    tool_input: JSONValue
    match kind:
        case "UserMessage" | "AgentMessage" | "Reasoning":
            return []
        case "CommandExecution":
            tool_input = {"command": item.get("command")}
        case "McpToolCall":
            name = (
                f"mcp__{json_text(item.get('server'))}__{json_text(item.get('tool'))}"
            )
            tool_input = item.get("arguments")
        case "FileChange":
            tool_input = {"paths": [*json_object(item.get("changes"))]}
        case _:
            tool_input = {
                field: value
                for field, value in item.items()
                if field not in CODEX_ITEM_BOOKKEEPING
            }
    outcome = CODEX_OUTCOMES.get(json_text(item.get("status")))
    return [
        tool_call_row(name, tool_input),
        *([] if outcome is None else [outcome_row(name, outcome)]),
    ]


def codex_tool_rows(entry: JSONObject) -> list[Message]:
    if entry.get("type") == "event_msg":
        payload = json_object(entry.get("payload"))
        return (
            codex_item_rows(json_object(payload.get("item")))
            if payload.get("type") == "item_completed"
            else []
        )
    item = (
        json_object(entry.get("payload"))
        if entry.get("type") == "response_item"
        else entry
    )
    name = json_text(item.get("name"))
    match item.get("type"):
        case "function_call":
            return [tool_call_row(name, decoded(item.get("arguments")))]
        case "custom_tool_call":
            return [tool_call_row(name, item.get("input"))]
        case "local_shell_call" | "web_search_call":
            return [tool_call_row(json_text(item.get("type")), item.get("action"))]
        case _:
            return []


def parse_codex_session(
    path: str, start: int, skipped: list[Skip]
) -> ParsedSession | None:
    session_id = transcript_stem(path)
    project = ""
    earliest_ts: int | None = None
    messages: list[Message] = []
    end_offset = start

    try:
        for entry, offset in iter_entries(path, start):
            end_offset = offset
            if entry.get("record_type") == "state":
                continue
            earliest_ts = earliest(
                earliest_ts, parse_iso_timestamp(entry.get("timestamp"))
            )
            messages.extend(codex_tool_rows(entry))
            etype = entry.get("type", "")

            if etype == "session_meta":
                payload = json_object(entry.get("payload", {}))
                session_id = codex_session_id(
                    json_text(payload.get("id", "")), session_id
                )
                project = first_text(project, json_text(payload.get("cwd", "")))
                continue
            if etype in ("event_msg", "turn_context"):
                continue
            if project == "" and is_legacy_codex_header(entry):
                session_id = codex_session_id(
                    json_text(entry.get("id", "")), session_id
                )
                continue

            role, content = codex_turn(entry)
            if etype != "response_item" and project == "":
                project = legacy_codex_cwd(content)
            message = turn_message(role, content, CODEX_SKIP_MARKERS)
            if message is not None:
                messages.append(message)
    except OSError as e:
        skipped.append((path, str(e)))
        return None

    metadata = SessionMetadata(
        session_id,
        "codex",
        path,
        project,
        "",
        0 if earliest_ts is None else earliest_ts,
    )
    return ParsedSession(metadata, messages, end_offset)
