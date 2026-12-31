from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping
    from pathlib import Path


def notes_on(folders: Mapping[str, Path], *places: str) -> Iterator[str]:
    for label, folder in folders.items():
        for note in sorted(folder.iterdir()) if folder.is_dir() else ():
            if any(note.name in place for place in places):
                yield f"{label}: {note.read_text(encoding='utf-8').strip()}"
