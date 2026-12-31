from __future__ import annotations

import hashlib
import os
import sqlite3
import sys
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from recall.gone import GoneSaves, save_gone_sessions
from recall.query import spaced
from recall.scan import ScannedFile, resumable, scan_session_files
from recall.schema import (
    SESSION_MESSAGES_SQL,
    create_schema,
    delete_messages,
    forget,
    has_schema,
    migrate_message_columns,
    migrate_schema,
)
from recall.sources.grok import grok_summary_mtime
from recall.sources.registry import parse_session
from recall.transcripts import (
    UNIQUE_ID,
    ParsedSession,
    SessionMetadata,
    Skip,
    tail_hash_at,
    transcript_exists,
)
from recall.values import (
    fetch_all,
    first_text,
    sql_int,
    sql_optional_float,
    sql_optional_text,
    sql_text,
    widened,
)

if TYPE_CHECKING:
    from collections.abc import Generator

    from recall.messages import Message
    from recall.settings import Settings

if sys.platform == "win32":
    import msvcrt
else:
    import fcntl

LOCK_WAIT_SECONDS: float = 20


def try_index_lock(fd: int) -> None:
    if sys.platform == "win32":
        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        except PermissionError as error:
            raise BlockingIOError from error
    else:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)


@contextmanager
def index_lock(index: Path) -> Generator[bool]:
    with index.with_name(f"{index.name}.lock").open("ab") as lock_file:
        lock_file.seek(0)
        deadline = time.monotonic() + LOCK_WAIT_SECONDS
        while True:
            try:
                try_index_lock(lock_file.fileno())
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    print(
                        "Another recall is still indexing, so newer sessions may be missing from these results.",
                        file=sys.stderr,
                    )
                    yield False
                    return
                time.sleep(0.1)
        yield True


PARSER_VERSION = 4


class Indexed(NamedTuple):
    session_id: str
    mtime: float | None
    byte_offset: int
    tail_hash: str | None
    parser_version: int
    project: str
    slug: str
    timestamp: int
    last_active: int


def resume_offset(
    path: str, offset: int, tail_hash: str | None, parser_version: int
) -> int:
    if offset == 0 or tail_hash in (None, "") or parser_version != PARSER_VERSION:
        return 0
    return offset if tail_hash_at(path, offset) == tail_hash else 0


def load_indexed_state(conn: sqlite3.Connection) -> dict[str, Indexed]:
    rows = fetch_all(
        conn,
        "SELECT file_path, session_id, mtime, byte_offset, tail_hash, "
        "parser_version, project, slug, timestamp, last_active FROM sessions",
    )
    return {
        sql_text(file_path): Indexed(
            sql_text(session_id),
            sql_optional_float(mtime),
            sql_int(byte_offset),
            sql_optional_text(tail_hash),
            sql_int(parser_version),
            sql_text(project),
            sql_text(slug),
            sql_int(timestamp),
            sql_int(last_active),
        )
        for (
            file_path,
            session_id,
            mtime,
            byte_offset,
            tail_hash,
            parser_version,
            project,
            slug,
            timestamp,
            last_active,
        ) in rows
    }


def continues(
    conn: sqlite3.Connection, session_id: str, messages: list[Message]
) -> bool:
    kept = [
        (sql_text(role), sql_text(text))
        for role, text in fetch_all(conn, SESSION_MESSAGES_SQL, (session_id,))
    ]
    return messages[: len(kept)] == kept


def belongs_to(
    conn: sqlite3.Connection, parsed: ParsedSession, former: Indexed | None
) -> bool:
    session_id = parsed.metadata.session_id
    if continues(conn, session_id, parsed.messages):
        return True
    read_by_older_rules = former is not None and former.parser_version < PARSER_VERSION
    return read_by_older_rules and UNIQUE_ID.search(session_id) is not None


def claim_session_id(
    conn: sqlite3.Connection,
    parsed: ParsedSession,
    prior: Indexed | None,
    existing: dict[str, Indexed],
    claimed_by: dict[str, str],
) -> str:
    session_id, fpath = parsed.metadata.session_id, parsed.metadata.file_path
    owner = claimed_by.get(session_id)
    if owner is not None and owner != fpath:
        if (
            prior is not None
            or transcript_exists(owner)
            or not belongs_to(conn, parsed, existing.get(owner))
        ):
            digest = hashlib.sha256(fpath.encode("utf-8")).hexdigest()[:8]
            session_id = f"{session_id}@{digest}"
        else:
            delete_messages(conn, session_id)
    claimed_by[session_id] = fpath
    return session_id


class IndexRun(NamedTuple):
    indexed: int
    skipped: list[Skip]
    gone: GoneSaves = GoneSaves()
    current: bool = True


def current_mtime(scanned: ScannedFile, skipped: list[Skip]) -> float | None:
    if scanned.mtime is not None:
        return scanned.mtime
    transcript = Path(scanned.path)
    beside = grok_summary_mtime(transcript.parent) if scanned.source == "grok" else 0.0
    try:
        return max(transcript.stat().st_mtime, beside)
    except OSError as e:
        skipped.append((scanned.path, str(e)))
        return None


def record_tail_read(
    conn: sqlite3.Connection,
    prior: Indexed,
    metadata: SessionMetadata,
    resume_point: tuple[float, int, str | None],
) -> None:
    mtime, end_offset, tail_hash = resume_point
    span = widened(metadata.span, prior.timestamp, prior.last_active)
    conn.execute(
        "UPDATE sessions SET project = ?, slug = ?, timestamp = ?, last_active = ?, "
        "mtime = ?, byte_offset = ?, tail_hash = ?, parser_version = ? "
        "WHERE session_id = ?",
        (
            first_text(prior.project, metadata.project),
            first_text(prior.slug, metadata.slug),
            *span,
            mtime,
            end_offset,
            tail_hash,
            PARSER_VERSION,
            prior.session_id,
        ),
    )


def record_full_read(
    conn: sqlite3.Connection,
    session_id: str,
    metadata: SessionMetadata,
    resume_point: tuple[float, int, str | None],
) -> None:
    mtime, end_offset, tail_hash = resume_point
    conn.execute(
        "INSERT OR REPLACE INTO sessions (session_id, source, file_path, project, slug, timestamp, last_active, mtime, byte_offset, tail_hash, parser_version) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            session_id,
            metadata.source,
            metadata.file_path,
            metadata.project,
            metadata.slug,
            *metadata.span,
            mtime,
            end_offset,
            tail_hash,
            PARSER_VERSION,
        ),
    )


def index_file(
    conn: sqlite3.Connection,
    scanned: ScannedFile,
    existing: dict[str, Indexed],
    claimed_by: dict[str, str],
    skipped: list[Skip],
) -> bool:
    prior = existing.get(scanned.path)
    mtime = current_mtime(scanned, skipped)
    if mtime is None:
        return False
    if (
        prior is not None
        and prior.mtime == mtime
        and prior.parser_version == PARSER_VERSION
    ):
        return False

    start = 0
    if prior is not None and resumable(scanned):
        start = resume_offset(
            scanned.path, prior.byte_offset, prior.tail_hash, prior.parser_version
        )

    result = parse_session(scanned.path, scanned.source, start, skipped)
    if result is None:
        return False

    if prior is not None and start == 0:
        forget(conn, prior.session_id)

    end_offset = result.end_offset if resumable(scanned) else 0
    resume_point = (mtime, end_offset, tail_hash_at(scanned.path, end_offset))

    if prior is not None and start != 0:
        session_id = prior.session_id
        record_tail_read(conn, prior, result.metadata, resume_point)
    else:
        session_id = claim_session_id(conn, result, prior, existing, claimed_by)
        if prior is None:
            delete_messages(conn, session_id)
        record_full_read(conn, session_id, result.metadata, resume_point)

    conn.executemany(
        "INSERT INTO messages (session_id, role, text, spaced) VALUES (?, ?, ?, ?)",
        [(session_id, role, text, spaced(text)) for role, text in result.messages],
    )
    return True


def paths_read_twice(existing: dict[str, Indexed], on_disk: set[str]) -> list[str]:
    left = [path for path in existing if path not in on_disk and Path(path).exists()]
    if left == []:
        return []
    read_as = {os.path.realpath(path): path for path in on_disk}
    twice: list[str] = []
    for path in left:
        now = read_as.get(os.path.realpath(path))
        if now is not None:
            twice.append(path)
            if now in existing and now not in twice:
                twice.append(now)
    return twice


def index_sessions(
    conn: sqlite3.Connection, settings: Settings, *, force: bool = False
) -> IndexRun:
    existing = load_indexed_state(conn)

    if force:
        existing = {
            path: row._replace(mtime=None, byte_offset=0, tail_hash=None)
            for path, row in existing.items()
        }

    indexed = 0
    skipped: list[Skip] = []

    conn.execute("INSERT INTO messages(messages, rank) VALUES('automerge', 0)")

    on_disk = scan_session_files(settings, skipped)
    for path in paths_read_twice(existing, {scanned.path for scanned in on_disk}):
        forget(conn, existing.pop(path).session_id)
    claimed_by = {row.session_id: path for path, row in existing.items()}
    for scanned in on_disk:
        if index_file(conn, scanned, existing, claimed_by, skipped):
            indexed += 1
    gone = save_gone_sessions(
        conn, {scanned.path for scanned in on_disk}, settings.gone
    )

    conn.execute("INSERT INTO messages(messages, rank) VALUES('automerge', 4)")
    if force and indexed > 0:
        conn.execute("INSERT INTO messages(messages) VALUES('optimize')")
    conn.commit()

    return IndexRun(indexed, skipped, gone)


@contextmanager
def open_index(
    settings: Settings, *, reindex: bool
) -> Generator[tuple[sqlite3.Connection, IndexRun]]:
    settings.index.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with ExitStack() as resources:
        with index_lock(settings.index) as have_lock:
            old_umask = os.umask(0o077)
            try:
                conn = sqlite3.connect(str(settings.index))
                resources.callback(conn.close)
            finally:
                os.umask(old_umask)
            settings.index.chmod(0o600)
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            if have_lock:
                create_schema(conn)
                migrate_schema(conn)
                migrate_message_columns(conn)
                run = index_sessions(conn, settings, force=reindex)
            elif has_schema(conn):
                run = IndexRun(0, [], current=False)
            else:
                raise BlockingIOError(
                    "Another recall is building the first index. Search again when it has finished"
                )
        yield conn, run
