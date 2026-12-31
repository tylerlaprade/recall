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
    sql_optional_float,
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


def safe(text: str) -> str:
    return re.sub(r"[^\w.@-]+", "-", text)


def gone_file_name(session_id: str, source: str, project: str, timestamp: int) -> str:
    date = format_timestamp(timestamp).replace("unknown", "undated")
    name = session_path(project).name if project != "" else "no-project"
    stem = safe(f"{source}_{name}_{session_id}")
    if safe(session_id) != session_id.lower():
        stem += f"-{hashlib.sha256(session_id.encode()).hexdigest()[:16]}"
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


def save_text(text: str, folder: Path, name: str, mtime: float | None) -> None:
    old_umask = os.umask(0o077)
    try:
        folder.mkdir(parents=True, exist_ok=True)
        partial = folder / f".{name}.partial"
        partial.write_text(text, encoding="utf-8")
        if mtime is not None and mtime > partial.stat().st_mtime:
            os.utime(partial, (mtime, mtime))
        partial.rename(folder / name)
    finally:
        os.umask(old_umask)


def saved_in(folder: Path) -> dict[str, os.DirEntry[str]]:
    try:
        with os.scandir(folder) as entries:
            return {without_date(entry.name): entry for entry in entries}
    except OSError:
        return {}


def unchanged_since(saved: os.DirEntry[str], mtime: float | None) -> bool:
    try:
        return mtime is None or mtime <= saved.stat().st_mtime
    except OSError:
        return False


def added_to(saved: Path, text: str) -> str:
    before = saved.read_text(encoding="utf-8")
    said_before = before.partition("\n## ")[2]
    return text if said_before != "" and said_before in text else f"{before}\n{text}"


def save_gone_sessions(
    conn: sqlite3.Connection, on_disk: set[str], folder: Path
) -> GoneSaves:
    already = saved_in(folder)
    rows = fetch_all(
        conn,
        "SELECT session_id, source, file_path, project, slug, timestamp, mtime FROM sessions",
    )
    saved = 0
    failures: list[str] = []
    for row in rows:
        session_id, source, file_path, project, _slug, timestamp, mtime = row
        path = sql_text(file_path)
        if path in on_disk or (path != "" and transcript_exists(path)):
            continue
        name = gone_file_name(
            sql_text(session_id),
            sql_text(source),
            sql_text(project),
            sql_int(timestamp),
        )
        changed = sql_optional_float(mtime)
        earlier = already.get(without_date(name))
        if earlier is not None and unchanged_since(earlier, changed):
            continue
        try:
            text = gone_session_text(conn, row[:-1])
            if earlier is None:
                save_text(text, folder, name, changed)
            else:
                whole = added_to(folder / earlier.name, text)
                save_text(whole, folder, earlier.name, changed)
        except OSError as error:
            failures.append(str(error))
        else:
            saved += 1
    return GoneSaves(saved, tuple(failures))
