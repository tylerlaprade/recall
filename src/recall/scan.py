from __future__ import annotations

import os
import sqlite3
from fnmatch import fnmatchcase
from pathlib import Path, PurePath
from typing import TYPE_CHECKING, NamedTuple

from recall.settings import SessionRoots, Settings, roots_under
from recall.sources.registry import APPEND_ONLY_SOURCES
from recall.transcripts import COMPRESSED, Skip, opencode_path
from recall.values import SqlValue, fetch_all, sql_int, sql_text

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

ANTIGRAVITY_TRANSCRIPT = PurePath("*", ".system_generated", "logs", "transcript.jsonl")
MUSE_TRANSCRIPT = PurePath("*", "*", "*", "*", "session.jsonl")
MUSE_SUBAGENT_TRANSCRIPT = PurePath(
    "*", "*", "*", "*", "subagent", "*", "session.jsonl"
)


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
                opencode_path(database, sql_text(session_id)),
                "opencode",
                opencode_mtime(time_updated, time_created),
            )
            for session_id, time_updated, time_created in rows
        ]
    except sqlite3.Error as e:
        skipped.append((str(database), str(e)))
        return []


def is_folder(entry: os.DirEntry[str]) -> bool:
    try:
        return entry.is_dir()
    except OSError:
        return False


def name_matches(name: str, part: str) -> bool:
    if name.startswith(".") and not part.startswith("."):
        return False
    return fnmatchcase(name, part)


def real_path(entry: os.DirEntry[str]) -> str:
    try:
        return os.path.realpath(entry.path, strict=True)
    except OSError:
        return entry.path


class Folder(NamedTuple):
    path: str
    real: str
    linked: bool

    def inside(self, entry: os.DirEntry[str]) -> Folder:
        if entry.is_symlink():
            return Folder(entry.path, real_path(entry), linked=True)
        return Folder(entry.path, f"{self.real}{os.sep}{entry.name}", self.linked)


class Match(NamedTuple):
    path: str
    real: str
    linked: bool


def match_in(folder: Folder, entry: os.DirEntry[str]) -> Match:
    if entry.is_symlink():
        return Match(entry.path, real_path(entry), linked=True)
    return Match(entry.path, f"{folder.real}{os.sep}{entry.name}", folder.linked)


class Walk(NamedTuple):
    skipped: list[Skip]
    entered: set[tuple[str, tuple[str, ...]]]
    links: list[tuple[Folder, tuple[str, ...]]]

    def through(self, folder: Folder, parts: tuple[str, ...]) -> Iterator[Match]:
        if (folder.real, parts) in self.entered:
            return
        self.entered.add((folder.real, parts))
        try:
            with os.scandir(folder.path) as scanned:
                entries = list(scanned)
        except FileNotFoundError:
            return
        except OSError as error:
            self.skipped.append((folder.path, str(error)))
            return
        anywhere = parts[0] == "**"
        wanted, *rest = parts[1:] if anywhere else parts
        for entry in entries:
            matches = name_matches(entry.name, wanted)
            if matches and rest == []:
                yield match_in(folder, entry)
                continue
            enters = matches or (anywhere and name_matches(entry.name, "*"))
            if not enters or not is_folder(entry):
                continue
            below = folder.inside(entry)
            remaining = parts if anywhere else tuple(rest)
            if not entry.is_symlink():
                yield from self.through(below, remaining)
            elif not PurePath(folder.real).is_relative_to(below.real):
                self.links.append((below, remaining))


def files_matching(
    top: Folder, parts: tuple[str, ...], skipped: list[Skip]
) -> Iterator[Match]:
    walk = Walk(skipped, set(), [(top, parts)])
    while walk.links != []:
        yield from walk.through(*walk.links.pop(0))


def found_once(matches: Iterable[Match]) -> list[str]:
    links_first = sorted(matches, key=lambda match: not match.linked)
    return [*{match.real: match.path for match in links_first}.values()]


def files_under(root: Path, pattern: PurePath, skipped: list[Skip]) -> list[str]:
    top = Folder(str(root), os.path.realpath(root), linked=False)
    return found_once(files_matching(top, pattern.parts, skipped))


def copied_roots(copies: Path) -> list[SessionRoots]:
    folders = sorted(copies.iterdir()) if copies.is_dir() else []
    return [roots_under(folder) for folder in folders if folder.is_dir()]


def scan_session_files(settings: Settings, skipped: list[Skip]) -> list[ScannedFile]:
    found: list[ScannedFile] = []
    refused: list[Skip] = []
    for roots in (settings.roots, *copied_roots(settings.copies)):
        patterns = (
            (roots.claude, PurePath("**", "*.jsonl"), "claude"),
            (roots.codex, PurePath("**", "*.jsonl"), "codex"),
            (roots.codex, PurePath("**", f"*.jsonl{COMPRESSED}"), "codex"),
            (roots.codex_archived, PurePath("**", "*.jsonl"), "codex"),
            (roots.codex_archived, PurePath("**", f"*.jsonl{COMPRESSED}"), "codex"),
            (roots.grok, PurePath("**", "chat_history.jsonl"), "grok"),
            (roots.antigravity, ANTIGRAVITY_TRANSCRIPT, "antigravity"),
            (roots.muse, MUSE_TRANSCRIPT, "muse"),
            (roots.muse, MUSE_SUBAGENT_TRANSCRIPT, "muse"),
        )
        found += [
            ScannedFile(path, source, None)
            for directory, pattern, source in patterns
            for path in files_under(directory, pattern, refused)
        ]
        found += scan_opencode_sessions(roots.opencode_db, skipped)
    skipped += dict.fromkeys(refused)
    return found
