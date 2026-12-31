from __future__ import annotations

from itertools import islice
from typing import TYPE_CHECKING, NamedTuple

from recall.schema import forget
from recall.search import inside
from recall.transcripts import PATH_DIGEST, transcript_exists
from recall.values import fetch_all, sql_text

if TYPE_CHECKING:
    import sqlite3
    from collections.abc import Iterator
    from pathlib import Path

HEADER_LINES = 7


class Forgetting(NamedTuple):
    session_id: str
    folder: str
    source: str | None
    project: str | None


class Held(NamedTuple):
    session_id: str
    source: str
    file_path: str
    project: str
    saved: Path | None = None


class Forgotten(NamedTuple):
    removed: list[str]
    on_disk: list[str]


def saved_session(saved: Path) -> Held | None:
    fields: dict[str, str] = {}
    with saved.open(encoding="utf-8", errors="replace") as lines:
        for line in islice(lines, HEADER_LINES):
            name, _, value = line.rstrip("\n").partition(": ")
            fields[name] = value
    title = next(iter(fields), "")
    if not title.startswith("# Session ") or "- Transcript was" not in fields:
        return None
    return Held(
        title.removeprefix("# Session "),
        fields.get("- Source", ""),
        fields["- Transcript was"],
        fields.get("- Project", ""),
        saved,
    )


def everything_held(conn: sqlite3.Connection, gone: Path) -> Iterator[Held]:
    for session_id, source, file_path, project in fetch_all(
        conn, "SELECT session_id, source, file_path, project FROM sessions"
    ):
        yield Held(
            sql_text(session_id),
            sql_text(source),
            sql_text(file_path),
            sql_text(project),
        )
    for saved in sorted(gone.glob("*.md")):
        held = saved_session(saved)
        if held is not None:
            yield held


def asked_for(held: Held, asked: Forgetting) -> bool:
    return (
        asked.session_id in {held.session_id, PATH_DIGEST.sub("", held.session_id)}
        or held.project == asked.folder
    ) and (
        asked.source in {None, held.source}
        and (asked.project is None or inside(held.project, asked.project))
    )


def forget_sessions(
    conn: sqlite3.Connection, gone: Path, asked: Forgetting
) -> Forgotten:
    found = [held for held in everything_held(conn, gone) if asked_for(held, asked)]
    on_disk = {
        held.session_id
        for held in found
        if held.file_path != "" and transcript_exists(held.file_path)
    }
    removed = [held for held in found if held.session_id not in on_disk]
    for held in removed:
        if held.saved is None:
            forget(conn, held.session_id)
        else:
            held.saved.unlink()
    conn.commit()
    return Forgotten(sorted({held.session_id for held in removed}), sorted(on_disk))
