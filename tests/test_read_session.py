from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from typing import TYPE_CHECKING, override
from urllib.parse import quote

from support import Corpus, claude_entry, run_with, settings_for

from recall import exits
from recall.read import detect_format, iter_messages, read
from recall.sources.claude import parse_claude_session
from recall.sources.codex import parse_codex_session
from recall.sources.grok import parse_grok_session

if TYPE_CHECKING:
    from recall.values import JSONObject


class SharedWithTheIndexer(unittest.TestCase):
    tmp: Path

    @override
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def write(self, name: str, entries: list[JSONObject]) -> Path:
        path = self.tmp / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            for entry in entries:
                handle.write(json.dumps(entry) + "\n")
        return path

    def test_windows_source_paths(self) -> None:
        self.assertEqual(
            detect_format(r"C:\Users\Sam\.grok\sessions\old\data.jsonl"),
            "grok",
        )
        self.assertEqual(
            detect_format(r"C:\Users\Sam\antigravity-cli\logs\data.jsonl"),
            "antigravity",
        )

    def test_claude_prints_what_the_indexer_stored(self) -> None:
        entries: list[JSONObject] = [
            {
                "type": "user",
                "cwd": "/w",
                "message": {
                    "content": "the real question<system-reminder>noise</system-reminder>"
                },
            },
            {"type": "assistant", "message": {"content": "the answer"}},
        ]
        path = self.write("proj/1111.jsonl", entries)
        parsed = parse_claude_session(str(path), 0)
        printed = list(iter_messages(str(path)))
        self.assertEqual(printed, parsed.messages)
        self.assertEqual(len(printed), 2)

    def test_claude_keeps_what_the_user_sent_mid_turn(self) -> None:
        entries: list[JSONObject] = [
            {"type": "user", "cwd": "/w", "message": {"content": "write a tagline"}},
            {"type": "queue-operation", "operation": "enqueue", "content": "too wordy"},
            {
                "type": "attachment",
                "attachment": {
                    "type": "queued_command",
                    "commandMode": "prompt",
                    "prompt": "too wordy",
                },
            },
            {
                "type": "attachment",
                "attachment": {
                    "type": "queued_command",
                    "commandMode": "task-notification",
                    "prompt": "<task-notification>done</task-notification>",
                },
            },
        ]
        path = self.write("proj/2222.jsonl", entries)
        parsed = parse_claude_session(str(path), 0)
        printed = list(iter_messages(str(path)))
        self.assertEqual(printed, parsed.messages)
        self.assertEqual(printed, [("user", "write a tagline"), ("user", "too wordy")])

    def test_codex_drops_the_same_injected_blocks(self) -> None:
        entries: list[JSONObject] = [
            {
                "timestamp": "2026-01-01T00:00:00.000Z",
                "type": "session_meta",
                "payload": {"id": "abc", "cwd": "/w"},
            },
            {
                "timestamp": "2026-01-01T00:01:00.000Z",
                "type": "response_item",
                "payload": {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "<environment_context>x"}
                    ],
                },
            },
            {
                "timestamp": "2026-01-01T00:02:00.000Z",
                "type": "response_item",
                "payload": {
                    "role": "user",
                    "content": [{"type": "input_text", "text": "a real question"}],
                },
            },
        ]
        path = self.write("sessions/rollout-2026-01-01T00-00-00-abc.jsonl", entries)
        parsed = parse_codex_session(str(path), 0)
        printed = list(iter_messages(str(path)))
        self.assertEqual(printed, parsed.messages)
        self.assertEqual(printed, [("user", "a real question")])

    def test_grok_drops_the_same_injected_blocks(self) -> None:
        directory = self.tmp / quote("/w", safe="") / "0199-abc"
        directory.mkdir(parents=True)
        entries: list[JSONObject] = [
            {"type": "user", "content": "<git_status>clean</git_status>"},
            {"type": "user", "content": "harness", "synthetic_reason": "context"},
            {"type": "user", "content": "a real question"},
        ]
        path = directory / "chat_history.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for entry in entries:
                handle.write(json.dumps(entry) + "\n")
        parsed = parse_grok_session(str(path), 0)
        printed = list(iter_messages(str(path)))
        self.assertEqual(printed, parsed.messages)
        self.assertEqual(printed, [("user", "a real question")])


class FormatDetection(unittest.TestCase):
    tmp: Path

    @override
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def test_claude(self) -> None:
        path = self.tmp / "s.jsonl"
        path.write_text(
            json.dumps(
                {"parentUuid": None, "type": "user", "message": {"content": "hi"}}
            )
            + "\n",
            encoding="utf-8",
        )
        self.assertEqual(detect_format(str(path)), "claude")

    def test_codex(self) -> None:
        path = self.tmp / "s.jsonl"
        path.write_text(
            json.dumps({"type": "session_meta", "payload": {"id": "a", "cwd": "/w"}})
            + "\n",
            encoding="utf-8",
        )
        self.assertEqual(detect_format(str(path)), "codex")

    def test_grok_by_filename(self) -> None:
        path = self.tmp / "chat_history.jsonl"
        path.write_text(
            json.dumps({"type": "user", "content": "hi"}) + "\n", encoding="utf-8"
        )
        self.assertEqual(detect_format(str(path)), "grok")


class MissingTranscript(unittest.TestCase):
    def read_after_deleting(self, path: Path | str, database: Path) -> tuple[str, int]:
        settings = settings_for(self.corpus, self.corpus.root / "index.db")
        _ = run_with(settings, "anything")
        database.unlink()
        err = io.StringIO()
        with redirect_stderr(err):
            code = read([str(path)], settings)
        return err.getvalue(), code

    corpus: Corpus

    @override
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.corpus = Corpus(folder.name)

    def test_a_gone_file_exits_five_with_a_reason(self) -> None:
        path = self.corpus.claude_session("gone", [claude_entry("a turn")])
        err, code = self.read_after_deleting(path, path)
        self.assertEqual(code, exits.TRANSCRIPT_GONE)
        self.assertEqual(exits.TRANSCRIPT_GONE, 5)
        self.assertIn(f"Transcript gone: {path}", err)

    def test_a_gone_opencode_database_exits_five(self) -> None:
        path = self.corpus.opencode_session("ses_1", [("user", ["a turn"])])
        _, code = self.read_after_deleting(path, self.corpus.opencode_db)
        self.assertEqual(code, exits.TRANSCRIPT_GONE)


if __name__ == "__main__":
    unittest.main()
