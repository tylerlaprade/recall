from __future__ import annotations

import hashlib
import os
import re
from typing import TYPE_CHECKING

from recall.schema import SESSION_MESSAGES_SQL
from recall.transcripts import transcript_exists
from recall.values import (
    SqlValue,
    fetch_all,
    first_text,
    format_timestamp,
    session_path,
    sql_int,
    sql_text,
)

if TYPE_CHECKING:
    import sqlite3
    from collections.abc import Sequence
    from pathlib import Path


MAX_STEM_BYTES = 240


def gone_file_name(session_id: str, source: str, project: str, timestamp: int) -> str:
    date = format_timestamp(timestamp).replace("unknown", "undated")
    name = session_path(project).name if project != "" else "no-project"
    stem = re.sub(r"[^\w.@-]+", "-", f"{date}_{source}_{name}_{session_id}")
    whole = stem.encode()
    if len(whole) > MAX_STEM_BYTES:
        digest = hashlib.sha256(whole).hexdigest()[:16]
        kept = whole[: MAX_STEM_BYTES - len(digest) - 1].decode(errors="ignore")
        stem = f"{kept}-{digest}"
    return f"{stem}.md"


def gone_session_text(conn: sqlite3.Connection, row: Sequence[SqlValue]) -> str:
    session_id, source, file_path, project, slug, timestamp = row
    when = sql_int(timestamp)
    lines = [
        f"# Session {sql_text(session_id)}",
        "",
        f"- Source: {sql_text(source)}",
        f"- Started: {format_timestamp(when)}",
        f"- Project: {first_text(sql_text(project), 'unknown')}",
        f"- Name: {first_text(sql_text(slug), 'none')}",
        f"- Transcript was: {first_text(sql_text(file_path), 'unknown')}",
        "",
        "Only what recall indexed survives here: the user and assistant messages and, for a session indexed by recall 0.11.0 or later, each tool call in short form. Tool output was never indexed.",
    ]
    messages = fetch_all(conn, SESSION_MESSAGES_SQL, (sql_text(session_id),))
    for role, text in messages:
        lines += ["", f"## {sql_text(role)}", "", sql_text(text)]
    return "\n".join(lines) + "\n"


def save_gone_sessions(
    conn: sqlite3.Connection, on_disk: set[str], folder: Path
) -> int:
    rows = fetch_all(
        conn,
        "SELECT session_id, source, file_path, project, slug, timestamp FROM sessions",
    )
    saved = {entry.name for entry in folder.iterdir()} if folder.is_dir() else set()
    count = 0
    for row in rows:
        session_id, source, file_path, project, _slug, timestamp = row
        path = sql_text(file_path)
        if path in on_disk or (path != "" and transcript_exists(path)):
            continue
        name = gone_file_name(
            sql_text(session_id),
            sql_text(source),
            sql_text(project),
            sql_int(timestamp),
        )
        if name in saved:
            continue
        old_umask = os.umask(0o077)
        try:
            folder.mkdir(parents=True, exist_ok=True)
            partial = folder / f".{name}.partial"
            partial.write_text(gone_session_text(conn, row), encoding="utf-8")
            partial.rename(folder / name)
        finally:
            os.umask(old_umask)
        saved.add(name)
        count += 1
    return count
