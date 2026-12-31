from __future__ import annotations

from typing import TYPE_CHECKING

from recall.values import session_path

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping
    from pathlib import Path


def names_in(place: str) -> Iterator[str]:
    path = session_path(place)
    yield from path.parts
    yield path.name.partition(".")[0]


def notes_on(folders: Mapping[str, Path], *places: str) -> Iterator[str]:
    names = {name for place in places for name in names_in(place)}
    for label, folder in folders.items():
        for note in sorted(folder.iterdir()) if folder.is_dir() else ():
            if note.is_file() and any(
                name == note.name
                or (name.startswith("rollout-") and name.endswith(f"-{note.name}"))
                for name in names
            ):
                text = note.read_text(encoding="utf-8", errors="replace")
                yield f"{label}: {text.strip()}"
