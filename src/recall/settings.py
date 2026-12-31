from __future__ import annotations

import os
import socket
import sys
import tomllib
from pathlib import Path, PurePath
from typing import TYPE_CHECKING, NamedTuple, NoReturn, cast

from recall import exits

if TYPE_CHECKING:
    from collections.abc import Mapping

type Table = dict[str, object]

CLAUDE_PROJECTS = PurePath(".claude", "projects")
CODEX_SESSIONS = PurePath(".codex", "sessions")
CODEX_ARCHIVED = PurePath(".codex", "archived_sessions")
GROK_SESSIONS = PurePath(".grok", "sessions")
ANTIGRAVITY_BRAIN = PurePath(".gemini", "antigravity-cli", "brain")
DATA_HOME = PurePath(".local", "share")
MUSE_SESSIONS = PurePath("muse", "sessions")
OPENCODE_DB = PurePath("opencode", "opencode.db")

HOST_WORD = "{host}"
COMMAND_WORD = "{command}"
SSH = (
    "ssh",
    "-o",
    "BatchMode=yes",
    "-o",
    "ConnectTimeout=10",
    HOST_WORD,
    COMMAND_WORD,
)


class SettingsError(Exception):
    pass


class SessionRoots(NamedTuple):
    claude: Path
    codex: Path
    codex_archived: Path
    grok: Path
    antigravity: Path
    muse: Path
    opencode_db: Path


class Host(NamedTuple):
    name: str
    hostname: str | None = None
    always: bool = False


class Settings(NamedTuple):
    config: Path
    hostname: str
    roots: SessionRoots
    index: Path
    gone: Path
    copies: Path
    notes: dict[str, Path]
    hosts: tuple[Host, ...]
    remote_shell: tuple[str, ...]


def roots_under(home: Path) -> SessionRoots:
    return SessionRoots(
        claude=home / CLAUDE_PROJECTS,
        codex=home / CODEX_SESSIONS,
        codex_archived=home / CODEX_ARCHIVED,
        grok=home / GROK_SESSIONS,
        antigravity=home / ANTIGRAVITY_BRAIN,
        muse=home / DATA_HOME / MUSE_SESSIONS,
        opencode_db=home / DATA_HOME / OPENCODE_DB,
    )


def folder_from(environ: Mapping[str, str], name: str, default: Path) -> Path:
    value = environ.get(name, "")
    return Path(value) if Path(value).is_absolute() else default


def own_roots(home: Path, environ: Mapping[str, str]) -> SessionRoots:
    data = folder_from(environ, "XDG_DATA_HOME", home / DATA_HOME)
    claude = folder_from(environ, "CLAUDE_CONFIG_DIR", home / CLAUDE_PROJECTS.parent)
    codex = folder_from(environ, "CODEX_HOME", home / CODEX_SESSIONS.parent)
    return roots_under(home)._replace(
        claude=claude / CLAUDE_PROJECTS.name,
        codex=codex / CODEX_SESSIONS.name,
        codex_archived=codex / CODEX_ARCHIVED.name,
        muse=data / MUSE_SESSIONS,
        opencode_db=data / OPENCODE_DB,
    )


def taken[T](table: Table, key: str, kind: type[T], *, default: T) -> T:
    value = table.pop(key, default)
    if not isinstance(value, kind):
        raise SettingsError(f"{key} must be a {kind.__name__}, not {value!r}")
    return value


def refuse_leftovers(table: Table, where: str) -> None:
    if table != {}:
        raise SettingsError(f"unknown setting{where}: {', '.join(sorted(table))}")


def path_setting(table: Table, key: str, default: Path, home: Path) -> Path:
    text = taken(table, key, str, default=str(default))
    path = home / text.removeprefix("~/") if text.startswith("~/") else Path(text)
    if not path.is_absolute():
        raise SettingsError(f"{key} must start with / or ~/, not {text!r}")
    return path


def words_setting(table: Table, key: str, default: tuple[str, ...]) -> tuple[str, ...]:
    value = table.pop(key, [*default])
    items = cast("list[object]", value) if isinstance(value, list) else []
    words = tuple(item for item in items if isinstance(item, str))
    if len(words) != len(items) or words.count(COMMAND_WORD) != 1:
        raise SettingsError(
            f"{key} must be a list of words with {COMMAND_WORD} as one of them"
        )
    return words


def table_setting(table: Table, key: str, where: str = "") -> Table:
    value = table.pop(key, {})
    if not isinstance(value, dict):
        raise SettingsError(f"{where}{key} must be a table, not {value!r}")
    return dict(cast("Table", value))


def host_setting(hosts: Table, name: str) -> Host:
    table = table_setting(hosts, name, "hosts.")
    hostname = taken(table, "hostname", str, default="")
    always = taken(table, "always", bool, default=False)
    refuse_leftovers(table, f" in hosts.{name}")
    return Host(name, hostname if hostname != "" else None, always)


def read_table(config: Path) -> Table:
    try:
        return tomllib.loads(config.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}


def this_hostname() -> str:
    return socket.gethostname().removesuffix(".local")


def settings_from(config: Path, home: Path, environ: Mapping[str, str]) -> Settings:
    data = folder_from(environ, "XDG_DATA_HOME", home / DATA_HOME) / "recall"
    table = read_table(config)
    notes = table_setting(table, "notes")
    hosts = table_setting(table, "hosts")
    settings = Settings(
        config=config,
        hostname=this_hostname(),
        roots=own_roots(home, environ),
        index=path_setting(table, "index", data / "index.db", home),
        gone=path_setting(table, "gone", data / "gone", home),
        copies=path_setting(table, "copies", data / "hosts", home),
        notes={label: path_setting(notes, label, home, home) for label in [*notes]},
        hosts=tuple(host_setting(hosts, name) for name in [*hosts]),
        remote_shell=words_setting(table, "remote_shell", SSH),
    )
    refuse_leftovers(table, "")
    return settings


def refuse(reason: str) -> NoReturn:
    print(f"recall: {reason}", file=sys.stderr)
    raise SystemExit(exits.USAGE)


def load_settings() -> Settings:
    home = Path.home()
    config_home = folder_from(os.environ, "XDG_CONFIG_HOME", home / ".config")
    named = os.environ.get("RECALL_CONFIG", "")
    if named != "" and not Path(named).is_absolute():
        refuse(f"RECALL_CONFIG must be a full path, not {named}")
    if named != "" and not Path(named).exists():
        refuse(f"RECALL_CONFIG names {named}, which does not exist")
    config = Path(named) if named != "" else config_home / "recall" / "config.toml"
    try:
        return settings_from(config, home, os.environ)
    except (OSError, tomllib.TOMLDecodeError, SettingsError) as error:
        refuse(f"{config}: {error}")
