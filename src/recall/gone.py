from __future__ import annotations

import hashlib
import os
import re
from typing import TYPE_CHECKING, NamedTuple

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


class GoneSaves(NamedTuple):
    saved: int = 0
    failures: tuple[str, ...] = ()


def gone_file_name(session_id: str, source: str, project: str, timestamp: int) -> str:
    date = format_timestamp(timestamp).replace("unknown", "undated")
    name = session_path(project).name if project != "" else "no-project"
    stem = re.sub(r"[^\w.@-]+", "-", f"{source}_{name}_{session_id}")
    whole = stem.encode()
    room = MAX_STEM_BYTES - len(f"{date}_")
    if len(whole) > room:
        digest = hashlib.sha256(whole).hexdigest()[:16]
        kept = whole[: room - len(digest) - 1].decode(errors="ignore")
        stem = f"{kept}-{digest}"
    return f"{date}_{stem}.md"


def without_date(name: str) -> str:
    return name.partition("_")[2]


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


def save_text(text: str, folder: Path, name: str) -> None:
    old_umask = os.umask(0o077)
    try:
        folder.mkdir(parents=True, exist_ok=True)
        partial = folder / f".{name}.partial"
        partial.write_text(text, encoding="utf-8")
        partial.rename(folder / name)
    finally:
        os.umask(old_umask)


def names_in(folder: Path) -> set[str]:
    try:
        return {without_date(entry.name) for entry in folder.iterdir()}
    except OSError:
        return set()


def save_gone_sessions(
    conn: sqlite3.Connection, on_disk: set[str], folder: Path
) -> GoneSaves:
    already = names_in(folder)
    rows = fetch_all(
        conn,
        "SELECT session_id, source, file_path, project, slug, timestamp FROM sessions",
    )
    saved = 0
    failures: list[str] = []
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
        if without_date(name) in already:
            continue
        already.add(without_date(name))
        try:
            save_text(gone_session_text(conn, row), folder, name)
        except OSError as error:
            failures.append(str(error))
        else:
            saved += 1
    return GoneSaves(saved, tuple(failures))
