from __future__ import annotations

import argparse
import os
import sys
from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING

from recall.settings import folder_from

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

SKILL_FILE = "SKILL.md"
OURS = "https://github.com/tylerlaprade/recall"


class Arguments(argparse.Namespace):
    action: str


def skill_text() -> str:
    return (resources.files("recall") / SKILL_FILE).read_text(encoding="utf-8")


def skill_folders(home: Path, environ: Mapping[str, str]) -> list[Path]:
    claude = folder_from(environ, "CLAUDE_CONFIG_DIR", home / ".claude")
    readers = [claude, home / ".agents"] if claude.is_dir() else [home / ".agents"]
    return [reader / "skills" / "recall" for reader in readers]


def belongs_to_another(folder: Path) -> bool:
    if folder.is_symlink():
        return True
    skill = folder / SKILL_FILE
    return skill.exists() and OURS not in skill.read_text(encoding="utf-8")


def install(folder: Path) -> str:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / SKILL_FILE).write_text(skill_text(), encoding="utf-8")
    return f"Installed {folder / SKILL_FILE}"


def uninstall(folder: Path) -> str:
    skill = folder / SKILL_FILE
    if not skill.exists():
        return f"Nothing at {skill}"
    skill.unlink()
    if not any(folder.iterdir()):
        folder.rmdir()
    return f"Removed {skill}"


def run(argv: Sequence[str] | None, home: Path, environ: Mapping[str, str]) -> int:
    parser = argparse.ArgumentParser(
        prog="recall-skill",
        description="Teach your coding agents to use recall, by adding a skill to ~/.claude/skills and ~/.agents/skills",
    )
    parser.add_argument("action", choices=("install", "uninstall"))
    args = parser.parse_args(argv, namespace=Arguments())
    folders = skill_folders(home, environ)
    others = [folder for folder in folders if belongs_to_another(folder)]
    for folder in folders:
        if folder in others:
            print(
                f"Left {folder} alone: it holds a different recall skill",
                file=sys.stderr,
            )
        else:
            print(install(folder) if args.action == "install" else uninstall(folder))
    return 1 if others != [] else 0


def main() -> None:
    sys.exit(run(None, Path.home(), os.environ))
