from __future__ import annotations

import sqlite3
from pathlib import Path, PurePath
from typing import NamedTuple

from recall.settings import SessionRoots, Settings, roots_under
from recall.sources.registry import APPEND_ONLY_SOURCES
from recall.transcripts import COMPRESSED, OPENCODE_PATH_SEP, Skip
from recall.values import SqlValue, fetch_all, sql_int, sql_text

ANTIGRAVITY_TRANSCRIPT = PurePath("*", ".system_generated", "logs", "transcript.jsonl")


def resumable(scanned: ScannedFile) -> bool:
    return scanned.source in APPEND_ONLY_SOURCES and not scanned.path.endswith(
        COMPRESSED
    )


class ScannedFile(NamedTuple):
    path: str
    source: str
    mtime: float | None


def opencode_mtime(time_updated: SqlValue, time_created: SqlValue) -> float:
    updated = sql_int(time_updated)
    return (updated if updated != 0 else sql_int(time_created)) / 1000


def scan_opencode_sessions(database: Path, skipped: list[Skip]) -> list[ScannedFile]:
    if not database.exists():
        return []
    try:
        conn = sqlite3.connect(str(database))
        try:
            rows = fetch_all(conn, "SELECT id, time_updated, time_created FROM session")
        finally:
            conn.close()
        return [
            ScannedFile(
                f"{database}{OPENCODE_PATH_SEP}{sql_text(session_id)}",
                "opencode",
                opencode_mtime(time_updated, time_created),
            )
            for session_id, time_updated, time_created in rows
        ]
    except sqlite3.Error as e:
        skipped.append((str(database), str(e)))
        return []


def spelled_out(names: tuple[str, ...], pattern: PurePath) -> bool:
    if "**" in pattern.parts:
        split = pattern.parts.index("**")
        head, tail = pattern.parts[:split], pattern.parts[split + 1 :]
        recursed = len(names) - len(head) - len(tail)
        aligned = (*head, *("**",) * recursed, *tail)
    else:
        aligned = pattern.parts
    return all(
        name == part or not name.startswith(".")
        for name, part in zip(names, aligned, strict=True)
    )


def copied_roots(copies: Path) -> list[SessionRoots]:
    folders = sorted(copies.iterdir()) if copies.is_dir() else []
    return [roots_under(folder) for folder in folders if folder.is_dir()]


def scan_session_files(settings: Settings, skipped: list[Skip]) -> list[ScannedFile]:
    found: list[ScannedFile] = []
    for roots in (settings.roots, *copied_roots(settings.copies)):
        patterns = (
            (roots.claude, PurePath("**", "*.jsonl"), "claude"),
            (roots.codex, PurePath("**", "*.jsonl"), "codex"),
            (roots.codex, PurePath("**", f"*.jsonl{COMPRESSED}"), "codex"),
            (roots.grok, PurePath("**", "chat_history.jsonl"), "grok"),
            (roots.antigravity, ANTIGRAVITY_TRANSCRIPT, "antigravity"),
            (roots.muse, PurePath("*", "*", "*", "*", "session.jsonl"), "muse"),
        )
        found += [
            ScannedFile(str(fpath), source, None)
            for directory, pattern, source in patterns
            for fpath in directory.glob(str(pattern), recurse_symlinks=True)
            if spelled_out(fpath.parts[len(directory.parts) :], pattern)
        ]
        found += scan_opencode_sessions(roots.opencode_db, skipped)
    return found
