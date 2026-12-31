from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from recall.query import spaced
from recall.values import fetch_all, fetch_one, sql_text

if TYPE_CHECKING:
    import sqlite3


def create_schema(conn: sqlite3.Connection) -> None:
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS sessions (
            session_id TEXT PRIMARY KEY,
            source TEXT,
            file_path TEXT,
            project TEXT,
            slug TEXT,
            timestamp INTEGER,
            mtime REAL,
            byte_offset INTEGER DEFAULT 0,
            tail_hash TEXT,
            parser_version INTEGER DEFAULT 0,
            last_active INTEGER DEFAULT 0
        );

        CREATE TABLE IF NOT EXISTS identity (id TEXT NOT NULL);

        CREATE VIRTUAL TABLE IF NOT EXISTS messages USING fts5(
            session_id UNINDEXED,
            role UNINDEXED,
            text,
            spaced,
            tokenize='porter unicode61'
        );
    """)
    conn.execute(SESSION_INDEX_SQL)
    conn.execute(
        "INSERT INTO identity SELECT lower(hex(randomblob(16))) "
        "WHERE NOT EXISTS (SELECT 1 FROM identity)"
    )
    conn.commit()


def index_identity(conn: sqlite3.Connection) -> str:
    row = fetch_one(conn, "SELECT id FROM identity")
    return "" if row is None else sql_text(row[0])


SESSION_INDEX_SQL = (
    "CREATE INDEX IF NOT EXISTS messages_by_session ON messages_content(c0)"
)


DELETE_SESSION_SQL = (
    "DELETE FROM messages WHERE rowid IN (SELECT id FROM messages_content WHERE c0 = ?)"
)


SESSION_MESSAGES_SQL = """
    SELECT role, text FROM messages
    WHERE rowid IN (SELECT id FROM messages_content WHERE c0 = ?)
    ORDER BY rowid
"""


def first_message(conn: sqlite3.Connection, session_id: str) -> str:
    row = fetch_one(conn, f"{SESSION_MESSAGES_SQL} LIMIT 1", (session_id,))
    return "" if row is None else sql_text(row[1])


def delete_messages(conn: sqlite3.Connection, session_id: str) -> None:
    conn.execute(DELETE_SESSION_SQL, (session_id,))


def forget(conn: sqlite3.Connection, session_id: str) -> None:
    conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
    delete_messages(conn, session_id)


def has_schema(conn: sqlite3.Connection) -> bool:
    return (
        fetch_one(conn, "SELECT 1 FROM sqlite_master WHERE name = 'identity'")
        is not None
    )


ADDED_COLUMNS = (
    ("source", "TEXT DEFAULT 'claude'"),
    ("file_path", "TEXT DEFAULT ''"),
    ("byte_offset", "INTEGER DEFAULT 0"),
    ("tail_hash", "TEXT"),
    ("parser_version", "INTEGER DEFAULT 0"),
    ("last_active", "INTEGER DEFAULT 0"),
)


def migrate_schema(conn: sqlite3.Connection) -> None:
    present = {
        sql_text(row[1]) for row in fetch_all(conn, "PRAGMA table_info(sessions)")
    }
    for name, definition in ADDED_COLUMNS:
        if name not in present:
            conn.execute(f"ALTER TABLE sessions ADD COLUMN {name} {definition}")
    if "parser_version" not in present:
        conn.execute("UPDATE sessions SET parser_version = 1")
    if "last_active" not in present:
        conn.execute("UPDATE sessions SET last_active = timestamp")
    conn.commit()


def migrate_message_columns(conn: sqlite3.Connection) -> None:
    schema = fetch_one(conn, "SELECT sql FROM sqlite_master WHERE name = 'messages'")
    if schema is None or "spaced" in sql_text(schema[0]):
        return

    print(
        "Rebuilding the message index so it finds Chinese, Japanese and Korean words. This happens once.",
        file=sys.stderr,
    )
    conn.create_function("spaced", 1, spaced, deterministic=True)
    conn.execute("BEGIN")
    try:
        conn.execute("""
            CREATE VIRTUAL TABLE messages_rebuilt USING fts5(
                session_id UNINDEXED,
                role UNINDEXED,
                text,
                spaced,
                tokenize='porter unicode61'
            )
        """)
        conn.execute(
            "INSERT INTO messages_rebuilt(session_id, role, text, spaced) "
            "SELECT session_id, role, text, spaced(text) FROM messages"
        )
        conn.execute("DROP TABLE messages")
        conn.execute("ALTER TABLE messages_rebuilt RENAME TO messages")
        conn.execute(SESSION_INDEX_SQL)
        conn.commit()
    except BaseException:
        conn.rollback()
        raise
