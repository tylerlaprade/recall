from __future__ import annotations

import hashlib
import re
import sqlite3
from compression import zstd
from contextlib import closing
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from recall.values import JSONObject, Span, fetch_one, parse_json

if TYPE_CHECKING:
    from collections.abc import Iterator
    from io import BufferedIOBase

    from recall.messages import Message

COMPRESSED = ".zst"


OPENCODE_PATH_SEP = ".db#"


UNREADABLE = (
    OSError,
    EOFError,
    ValueError,
    OverflowError,
    RecursionError,
    sqlite3.Error,
    zstd.ZstdError,
)


Skip = tuple[str, str]


UNIQUE_ID = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", re.IGNORECASE)
PATH_DIGEST = re.compile(r"@[0-9a-f]{8}$")


TAIL_WINDOW = 4096


def open_transcript(path: str) -> BufferedIOBase:
    if path.endswith(COMPRESSED):
        return zstd.open(path, "rb")
    return Path(path).open("rb")


def transcript_stem(path: str) -> str:
    return Path(path.removesuffix(COMPRESSED)).stem


def read_complete_lines(path: str, start: int = 0) -> Iterator[tuple[str, int]]:
    with open_transcript(path) as f:
        f.seek(start)
        offset = start
        for raw in f:
            if not raw.endswith(b"\n"):
                return
            offset += len(raw)
            yield raw.decode("utf-8", errors="replace"), offset


def iter_entries(path: str, start: int = 0) -> Iterator[tuple[JSONObject, int]]:
    for line, offset in read_complete_lines(path, start):
        stripped = line.strip()
        if stripped == "":
            continue
        try:
            entry = parse_json(stripped)
        except ValueError:
            continue
        if isinstance(entry, dict):
            yield entry, offset


def tail_hash_at(path: str, offset: int) -> str | None:
    window = min(TAIL_WINDOW, offset)
    if window <= 0:
        return None
    try:
        with Path(path).open("rb") as f:
            f.seek(offset - window)
            data = f.read(window)
    except OSError:
        return None
    if len(data) != window:
        return None
    return hashlib.sha256(data).hexdigest()


class SessionMetadata(NamedTuple):
    session_id: str
    source: str
    file_path: str
    project: str
    slug: str
    span: Span


class ParsedSession(NamedTuple):
    metadata: SessionMetadata
    messages: list[Message]
    end_offset: int


def opencode_session_exists(path: str) -> bool:
    database, session_id = split_opencode_path(path)
    try:
        with closing(sqlite3.connect(database)) as conn:
            found = fetch_one(conn, "SELECT 1 FROM session WHERE id = ?", (session_id,))
    except sqlite3.Error:
        return True
    return found is not None


def transcript_exists(path: str) -> bool:
    inside_database = OPENCODE_PATH_SEP in path
    try:
        _ = Path(split_opencode_path(path)[0] if inside_database else path).stat()
    except FileNotFoundError, NotADirectoryError:
        return False
    except OSError, ValueError:
        return True
    return not inside_database or opencode_session_exists(path)


def opencode_path(database: Path, session_id: str) -> str:
    return f"{database}#{session_id}"


def split_opencode_path(path: str) -> tuple[str, str]:
    folder_and_name, _, session_id = path.rpartition(OPENCODE_PATH_SEP)
    db_path = f"{folder_and_name}.db"
    return db_path, session_id
