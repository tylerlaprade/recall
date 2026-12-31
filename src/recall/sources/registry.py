from __future__ import annotations

from typing import TYPE_CHECKING

from recall.sources.antigravity import antigravity_tool_rows, parse_antigravity_session
from recall.sources.claude import claude_tool_rows, parse_claude_session
from recall.sources.codex import codex_tool_rows, parse_codex_session
from recall.sources.grok import grok_tool_rows, parse_grok_session
from recall.sources.muse import muse_tool_rows, parse_muse_session
from recall.sources.opencode import parse_opencode_session

if TYPE_CHECKING:
    from collections.abc import Callable

    from recall.messages import Message
    from recall.transcripts import ParsedSession, Skip
    from recall.values import JSONObject

APPEND_ONLY_SOURCES = {"claude", "codex", "antigravity", "muse"}


FILE_PARSERS: dict[str, Callable[[str, int, list[Skip]], ParsedSession | None]] = {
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


def parse_session(
    path: str, source: str, start: int, skipped: list[Skip]
) -> ParsedSession | None:
    if source == "opencode":
        return parse_opencode_session(path, skipped)
    return FILE_PARSERS[source](path, start, skipped)
