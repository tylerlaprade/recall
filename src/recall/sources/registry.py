from __future__ import annotations

from typing import TYPE_CHECKING

from recall.sources.antigravity import (
    antigravity_message,
    antigravity_tool_rows,
    parse_antigravity_session,
)
from recall.sources.claude import claude_message, claude_tool_rows, parse_claude_session
from recall.sources.codex import codex_message, codex_tool_rows, parse_codex_session
from recall.sources.grok import grok_message, grok_tool_rows, parse_grok_session
from recall.sources.muse import muse_message, muse_tool_rows, parse_muse_session
from recall.sources.opencode import parse_opencode_session
from recall.transcripts import UNREADABLE

if TYPE_CHECKING:
    from collections.abc import Callable

    from recall.messages import Message
    from recall.transcripts import ParsedSession, Skip
    from recall.values import JSONObject

APPEND_ONLY_SOURCES = {"claude", "codex", "antigravity", "muse"}


FILE_PARSERS: dict[str, Callable[[str, int], ParsedSession]] = {
    "claude": parse_claude_session,
    "codex": parse_codex_session,
    "grok": parse_grok_session,
    "antigravity": parse_antigravity_session,
    "muse": parse_muse_session,
}


SOURCES = sorted([*FILE_PARSERS, "opencode"])


TOOL_ROW_READERS: dict[str, Callable[[JSONObject], list[Message]]] = {
    "claude": claude_tool_rows,
    "codex": codex_tool_rows,
    "grok": grok_tool_rows,
    "antigravity": antigravity_tool_rows,
    "muse": muse_tool_rows,
}


MESSAGE_READERS: dict[str, Callable[[JSONObject], Message | None]] = {
    "claude": claude_message,
    "codex": codex_message,
    "grok": grok_message,
    "antigravity": antigravity_message,
    "muse": muse_message,
}


def parse_session(
    path: str, source: str, start: int, skipped: list[Skip]
) -> ParsedSession | None:
    try:
        _ = path.encode()
        if source == "opencode":
            return parse_opencode_session(path)
        return FILE_PARSERS[source](path, start)
    except UNREADABLE as error:
        skipped.append((path, str(error)))
        return None
