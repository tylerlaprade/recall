from __future__ import annotations

from pathlib import Path

from recall.messages import Message, tool_call_row, turn_message
from recall.transcripts import ParsedSession, SessionMetadata, Skip, iter_entries
from recall.values import (
    JSONObject,
    decoded,
    earliest,
    first_text,
    json_object,
    json_text,
)


def muse_run_event(entry: JSONObject) -> JSONObject:
    payload = json_object(entry.get("payload"))
    if entry.get("payload_type") != "runtime.session" or payload.get("kind") != "run":
        return {}
    return json_object(payload.get("event"))


def muse_message(entry: JSONObject) -> Message | None:
    event = muse_run_event(entry)
    match event.get("kind"):
        case "started":
            return turn_message("user", event.get("prompt"), ())
        case "assistant_message_committed":
            return turn_message("assistant", event.get("text"), ())
        case _:
            return None


def muse_tool_rows(entry: JSONObject) -> list[Message]:
    event = muse_run_event(entry)
    if event.get("kind") != "assistant_tool_calls_committed":
        return []
    calls = event.get("tool_calls")
    return [
        tool_call_row(
            json_text(json_object(call).get("name")),
            decoded(json_object(call).get("args")),
        )
        for call in (calls if isinstance(calls, list) else [])
    ]


def parse_muse_session(
    path: str, start: int, skipped: list[Skip]
) -> ParsedSession | None:
    session_id = Path(path).parent.name
    project = ""
    earliest_ts: int | None = None
    messages: list[Message] = []
    end_offset = start
    canonical_id = ""
    try:
        for entry, offset in iter_entries(path, start):
            end_offset = offset
            stream = json_object(entry.get("stream"))
            if stream.get("kind") != "session":
                continue
            canonical_id = first_text(canonical_id, json_text(stream.get("id")))
            recorded_at = entry.get("recorded_at")
            if isinstance(recorded_at, int):
                earliest_ts = earliest(earliest_ts, recorded_at // 1_000_000)
            if entry.get("payload_type") == "runtime.session.metadata":
                record = json_object(json_object(entry.get("payload")).get("record"))
                project = first_text(project, json_text(record.get("workspace_root")))
            message = muse_message(entry)
            if message is not None:
                messages.append(message)
            messages.extend(muse_tool_rows(entry))
    except OSError as e:
        skipped.append((path, str(e)))
        return None
    metadata = SessionMetadata(
        first_text(canonical_id, session_id),
        "muse",
        path,
        project,
        "",
        0 if earliest_ts is None else earliest_ts,
    )
    return ParsedSession(metadata, messages, end_offset)
