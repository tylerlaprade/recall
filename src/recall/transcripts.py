from __future__ import annotations

import hashlib
import json
from compression import zstd
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from recall.values import JSONObject, parse_json

if TYPE_CHECKING:
    from collections.abc import Iterator
    from io import BufferedIOBase

    from recall.messages import Message

COMPRESSED = ".zst"


OPENCODE_PATH_SEP = "#"


Skip = tuple[str, str]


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
        except json.JSONDecodeError:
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
    timestamp: int


class ParsedSession(NamedTuple):
    metadata: SessionMetadata
    messages: list[Message]
    end_offset: int


def transcript_exists(path: str) -> bool:
    file_part = split_opencode_path(path)[0] if OPENCODE_PATH_SEP in path else path
    return Path(file_part).exists()


def split_opencode_path(path: str) -> tuple[str, str]:
    db_path, _, session_id = path.rpartition(OPENCODE_PATH_SEP)
    return db_path, session_id
