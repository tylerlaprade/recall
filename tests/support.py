from __future__ import annotations

import io
import json
import os
import sqlite3
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import quote

from recall.cli import run
from recall.index import index_sessions
from recall.schema import create_schema, migrate_message_columns, migrate_schema
from recall.settings import SSH, SessionRoots, Settings
from recall.transcripts import opencode_path
from recall.values import JSONObject, fetch_all, sql_int, sql_text

if TYPE_CHECKING:
    import unittest
    from collections.abc import Iterable

    from recall.messages import Message

BASE_MTIME = 1_800_000_000


def claude_entry(
    text: str,
    role: str = "user",
    cwd: str = "/work/project",
    slug: str | None = None,
    ts: str | None = None,
) -> JSONObject:
    entry: JSONObject = {"type": role, "cwd": cwd, "message": {"content": text}}
    if slug is not None and slug != "":
        entry["slug"] = slug
    if ts is not None and ts != "":
        entry["timestamp"] = ts
    return entry


def claude_tool_use(
    name: str,
    tool_input: JSONObject,
    tool_id: str = "toolu_1",
    cwd: str = "/work/project",
) -> JSONObject:
    return {
        "type": "assistant",
        "cwd": cwd,
        "message": {
            "role": "assistant",
            "content": [
                {"type": "tool_use", "id": tool_id, "name": name, "input": tool_input}
            ],
        },
    }


def claude_tool_result(
    output: str,
    tool_id: str = "toolu_1",
    *,
    is_error: bool = False,
    denial: str = "",
    cwd: str = "/work/project",
) -> JSONObject:
    entry: JSONObject = {
        "type": "user",
        "cwd": cwd,
        "message": {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": tool_id,
                    "content": output,
                    "is_error": is_error,
                }
            ],
        },
    }
    if denial != "":
        entry["toolDenialKind"] = denial
    return entry


def codex_meta(
    session_uuid: str, cwd: str = "/work/project", ts: str = "2026-01-01T00:00:00.000Z"
) -> JSONObject:
    return {
        "timestamp": ts,
        "type": "session_meta",
        "payload": {"id": session_uuid, "cwd": cwd},
    }


def codex_entry(text: str, role: str = "user", ts: str | None = None) -> JSONObject:
    return {
        "timestamp": ts if ts is not None and ts != "" else "2026-01-01T00:01:00.000Z",
        "type": "response_item",
        "payload": {"role": role, "content": [{"type": "input_text", "text": text}]},
    }


def codex_response(payload: JSONObject) -> JSONObject:
    return {
        "timestamp": "2026-01-01T00:01:00.000Z",
        "type": "response_item",
        "payload": payload,
    }


def codex_item(item: JSONObject) -> JSONObject:
    return {
        "timestamp": "2026-01-01T00:01:00.000Z",
        "type": "event_msg",
        "payload": {"type": "item_completed", "item": item},
    }


def grok_entry(text: str, role: str = "user") -> JSONObject:
    return {"type": role, "content": text}


def grok_tool_call(
    name: str, arguments: JSONObject, call_id: str = "call-1"
) -> JSONObject:
    return {
        "type": "assistant",
        "content": "",
        "tool_calls": [
            {"id": call_id, "name": name, "arguments": json.dumps(arguments)}
        ],
    }


def antigravity_tool_call(
    name: str, args: JSONObject, ts: str = "2026-01-01T00:00:00Z"
) -> JSONObject:
    return {
        "source": "MODEL",
        "type": "PLANNER_RESPONSE",
        "created_at": ts,
        "tool_calls": [
            {
                "name": name,
                "args": {field: json.dumps(value) for field, value in args.items()},
            }
        ],
    }


def antigravity_entry(
    text: str, role: str = "user", ts: str = "2026-01-01T00:00:00Z"
) -> JSONObject:
    if role == "user":
        return {
            "source": "USER_EXPLICIT",
            "type": "USER_INPUT",
            "created_at": ts,
            "content": f"<USER_REQUEST>\n{text}\n</USER_REQUEST>\n"
            "<ADDITIONAL_METADATA>\nThe current local time is: "
            "2026-01-01T00:00:00-05:00.\n</ADDITIONAL_METADATA>",
        }
    return {
        "source": "MODEL",
        "type": "PLANNER_RESPONSE",
        "created_at": ts,
        "content": text,
    }


ANTIGRAVITY_NON_MESSAGE_STEPS = (
    ("SYSTEM", "CONVERSATION_HISTORY"),
    ("SYSTEM", "CHECKPOINT"),
    ("MODEL", "VIEW_FILE"),
    ("MODEL", "LIST_DIRECTORY"),
    ("MODEL", "GENERIC"),
    ("MODEL", "INVOKE_SUBAGENT"),
)


def antigravity_noise(ts: str = "2026-01-01T00:00:00Z") -> list[JSONObject]:
    return [
        {
            "source": source,
            "type": kind,
            "created_at": ts,
            "content": f"{kind} payload text",
        }
        for source, kind in ANTIGRAVITY_NON_MESSAGE_STEPS
    ]


CLAUDE_NON_MESSAGE_TYPES = (
    "last-prompt",
    "mode",
    "permission-mode",
    "attachment",
    "agent-name",
    "system",
    "custom-title",
    "file-history-snapshot",
    "summary",
)

GROK_NON_MESSAGE_TYPES = ("reasoning", "tool_result", "tool_call", "system")


def claude_noise(cwd: str = "/work/project") -> list[JSONObject]:
    return [
        {"type": kind, "cwd": cwd, "message": {"content": f"{kind} payload text"}}
        for kind in CLAUDE_NON_MESSAGE_TYPES
    ]


def grok_noise() -> list[JSONObject]:
    return [
        {"type": kind, "content": f"{kind} payload text"}
        for kind in GROK_NON_MESSAGE_TYPES
    ]


class Corpus:
    def __init__(self, root: Path | str) -> None:
        self.root: Path = Path(root)
        self.claude: Path = self.root / "claude" / "projects"
        self.codex: Path = self.root / "codex" / "sessions"
        self.codex_archived: Path = self.root / "codex" / "archived_sessions"
        self.grok: Path = self.root / "grok" / "sessions"
        self.antigravity: Path = self.root / "antigravity" / "brain"
        self.muse: Path = self.root / "muse" / "sessions"
        self.opencode_db: Path = self.root / "opencode" / "opencode.db"
        self.copies: Path = self.root / "hosts"
        for directory in (
            self.claude,
            self.codex,
            self.grok,
            self.antigravity,
            self.muse,
        ):
            directory.mkdir(parents=True, exist_ok=True)
        self.opencode_db.parent.mkdir(parents=True, exist_ok=True)
        self._tick: int = 0

    def _stamp(self, path: Path) -> None:
        self._tick += 1
        os.utime(path, (BASE_MTIME + self._tick, BASE_MTIME + self._tick))

    def write(
        self, path: Path | str, entries: Iterable[JSONObject], mode: str = "a"
    ) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open(mode, encoding="utf-8") as handle:
            for entry in entries:
                handle.write(json.dumps(entry) + "\n")
        self._stamp(path)
        return path

    def write_raw(self, path: Path | str, text: str, mode: str = "a") -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open(mode, encoding="utf-8") as handle:
            handle.write(text)
        self._stamp(path)
        return path

    def stamp(self, path: Path | str) -> None:
        self._stamp(Path(path))

    def claude_session(
        self, session_id: str, entries: Iterable[JSONObject], project: str = "proj"
    ) -> Path:
        return self.write(self.claude / project / f"{session_id}.jsonl", entries)

    def codex_session(
        self, session_uuid: str, entries: Iterable[JSONObject], day: str = "2026/01/01"
    ) -> Path:
        name = f"rollout-2026-01-01T00-00-00-{session_uuid}.jsonl"
        return self.write(self.codex / day / name, entries)

    def grok_session(
        self,
        session_uuid: str,
        entries: Iterable[JSONObject],
        cwd: str = "/work/project",
        summary: JSONObject | None = None,
    ) -> Path:
        directory = self.grok / quote(cwd, safe="") / session_uuid
        directory.mkdir(parents=True, exist_ok=True)
        if summary is not None:
            (directory / "summary.json").write_text(
                json.dumps(summary), encoding="utf-8"
            )
        return self.write(directory / "chat_history.jsonl", entries)

    def antigravity_session(
        self, session_uuid: str, entries: Iterable[JSONObject]
    ) -> Path:
        directory = self.antigravity / session_uuid / ".system_generated" / "logs"
        return self.write(directory / "transcript.jsonl", entries)

    def opencode_session(
        self,
        session_id: str,
        messages: list[tuple[str, list[str | JSONObject]]],
        *,
        cwd: str = "/work/project",
        title: str = "a session",
    ) -> str:
        created = OPENCODE_CREATED_MS
        conn = sqlite3.connect(str(self.opencode_db))
        try:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS session (
                    id TEXT PRIMARY KEY, directory TEXT, title TEXT,
                    time_created INTEGER, time_updated INTEGER);
                CREATE TABLE IF NOT EXISTS message (
                    id TEXT PRIMARY KEY, session_id TEXT, time_created INTEGER,
                    data TEXT);
                CREATE TABLE IF NOT EXISTS part (
                    id TEXT PRIMARY KEY, message_id TEXT, session_id TEXT,
                    time_created INTEGER, data TEXT);
            """)
            self._tick += 1
            conn.execute(
                "INSERT OR REPLACE INTO session VALUES (?, ?, ?, ?, ?)",
                (session_id, cwd, title, created, created + self._tick * 1000),
            )
            for m, (role, parts) in enumerate(messages):
                message_id = f"{session_id}-msg{m}"
                conn.execute(
                    "INSERT OR REPLACE INTO message VALUES (?, ?, ?, ?)",
                    (message_id, session_id, created + m, json.dumps({"role": role})),
                )
                for p, part in enumerate(parts):
                    conn.execute(
                        "INSERT OR REPLACE INTO part VALUES (?, ?, ?, ?, ?)",
                        (
                            f"{message_id}-part{p}",
                            message_id,
                            session_id,
                            created + p,
                            json.dumps(
                                {"type": "text", "text": part}
                                if isinstance(part, str)
                                else part
                            ),
                        ),
                    )
                conn.execute(
                    "INSERT OR REPLACE INTO part VALUES (?, ?, ?, ?, ?)",
                    (
                        f"{message_id}-reasoning",
                        message_id,
                        session_id,
                        created + 900,
                        json.dumps({"type": "reasoning", "text": "thinking out loud"}),
                    ),
                )
            conn.commit()
        finally:
            conn.close()
        return opencode_path(self.opencode_db, session_id)


OPENCODE_CREATED_MS = 1_800_000_000_000

Ran = tuple[str, str, int | str | None]


def settings_for(corpus: Corpus, db_path: Path | str) -> Settings:
    return Settings(
        config=corpus.root / "config.toml",
        hostname="this-machine",
        roots=SessionRoots(
            claude=corpus.claude,
            codex=corpus.codex,
            codex_archived=corpus.codex_archived,
            grok=corpus.grok,
            antigravity=corpus.antigravity,
            muse=corpus.muse,
            opencode_db=corpus.opencode_db,
        ),
        index=Path(db_path),
        gone=corpus.root / "gone",
        copies=corpus.copies,
        notes={},
        hosts=(),
        remote_shell=SSH,
    )


def run_with(settings: Settings, *argv: str) -> Ran:
    out, err = io.StringIO(), io.StringIO()
    code: int | str | None
    with redirect_stdout(out), redirect_stderr(err):
        try:
            code = run(argv, settings)
        except SystemExit as stopped:
            code = stopped.code
    return out.getvalue(), err.getvalue(), code


def run_cli(corpus: Corpus, db_path: Path | str, *argv: str) -> Ran:
    return run_with(settings_for(corpus, db_path), *argv)


def connect(db_path: Path | str) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA journal_mode=WAL")
    create_schema(conn)
    migrate_schema(conn)
    migrate_message_columns(conn)
    return conn


def index(corpus: Corpus, db_path: Path | str, *, force: bool = False) -> int:
    settings = settings_for(corpus, db_path)
    conn = connect(db_path)
    try:
        return index_sessions(conn, settings, force=force).indexed
    finally:
        conn.close()


SessionRow = tuple[str, str, str, str, int]


def contents(
    db_path: Path | str,
) -> tuple[dict[str, SessionRow], dict[str, Counter[Message]]]:
    conn = sqlite3.connect(str(db_path))
    try:
        sessions = {
            sql_text(file_path): (
                sql_text(session_id),
                sql_text(source),
                sql_text(project),
                sql_text(slug),
                sql_int(timestamp),
            )
            for file_path, session_id, source, project, slug, timestamp in fetch_all(
                conn,
                "SELECT file_path, session_id, source, project, slug, timestamp FROM sessions",
            )
        }
        messages: dict[str, Counter[Message]] = {}
        for session_id, role, text in fetch_all(
            conn, "SELECT session_id, role, text FROM messages"
        ):
            messages.setdefault(sql_text(session_id), Counter())[
                (sql_text(role), sql_text(text))
            ] += 1
        return sessions, messages
    finally:
        conn.close()


def assert_matches_full_rebuild(
    test: unittest.TestCase,
    corpus: Corpus,
    incremental_db: Path | str,
    rebuild_db: Path | str,
) -> None:
    index(corpus, rebuild_db, force=True)
    inc_sessions, inc_messages = contents(incremental_db)
    full_sessions, full_messages = contents(rebuild_db)
    test.assertEqual(
        inc_sessions, full_sessions, "session rows differ from a full rebuild"
    )
    test.assertEqual(inc_messages, full_messages, "messages differ from a full rebuild")
