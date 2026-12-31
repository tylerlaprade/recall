from __future__ import annotations

import json
import shlex
import subprocess
from typing import TYPE_CHECKING, NamedTuple, cast

from recall.settings import COMMAND_WORD, HOST_WORD

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from recall.settings import Settings

ALL_HOSTS = "all"
REMOTE_PATH = "$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"


class HostError(Exception):
    pass


class Ran(NamedTuple):
    exit_code: int
    lines: list[str]


def parse_object(text: str, what: str) -> dict[str, object]:
    try:
        value = cast("object", json.loads(text))
    except ValueError as error:
        raise HostError(f"{what} is not JSON: {error}") from error
    if not isinstance(value, dict):
        raise HostError(f"{what} is not a JSON object")
    return cast("dict[str, object]", value)


def objects(value: object) -> list[dict[str, object]]:
    items = cast("list[object]", value) if isinstance(value, list) else []
    return [cast("dict[str, object]", item) for item in items if isinstance(item, dict)]


def copy_folders(name: str, settings: Settings) -> set[str]:
    return {name} | {
        host.name for host in settings.hosts if name in {host.name, host.hostname}
    }


def hosts_elsewhere(settings: Settings) -> list[str]:
    return [host.name for host in settings.hosts if host.hostname != settings.hostname]


def hosts_always_searched(settings: Settings) -> list[str]:
    always = {host.name for host in settings.hosts if host.always}
    return [name for name in hosts_elsewhere(settings) if name in always]


def hosts_named(names: Sequence[str], settings: Settings) -> list[str]:
    if ALL_HOSTS in names and settings.hosts == ():
        raise HostError(f"no hosts are listed in {settings.config}")
    listed = [
        host
        for name in names
        for host in (hosts_elsewhere(settings) if name == ALL_HOSTS else [name])
    ]
    return list(dict.fromkeys(listed))


def remote_command(arguments: Sequence[str]) -> str:
    return f'env PATH="{REMOTE_PATH}" recall {shlex.join(arguments)}'


def filled(words: Sequence[str], values: Mapping[str, str]) -> list[str]:
    return [values.get(word, word) for word in words]


def run_on(host: str, arguments: Sequence[str], settings: Settings) -> Ran:
    if host.startswith("-"):
        raise HostError(f"{host} is not a host name")
    command = filled(
        settings.remote_shell,
        {HOST_WORD: host, COMMAND_WORD: remote_command(arguments)},
    )
    try:
        done = subprocess.run(
            command,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except OSError as error:
        raise HostError(f"{command[0]} did not start: {error}") from error
    return Ran(
        done.returncode,
        [*done.stderr.strip().splitlines(), *done.stdout.strip().splitlines()],
    )
