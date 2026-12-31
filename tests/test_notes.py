from __future__ import annotations

import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from typing import TYPE_CHECKING, override

from support import Corpus, claude_entry, run_with, settings_for

from recall.notes import notes_on
from recall.read import read

if TYPE_CHECKING:
    from pathlib import Path

    from recall.settings import Settings

SESSION = "55555555-5555-5555-5555-555555555555"
OTHER = "66666666-6666-6666-6666-666666666666"


class Notes(unittest.TestCase):
    path: Path
    settings: Settings

    @override
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        corpus = Corpus(folder.name)
        ended = corpus.root / "ended"
        ended.mkdir()
        (ended / SESSION).write_text("Sam ended this one.\n")
        self.path = corpus.claude_session(SESSION, [claude_entry("an ended claim")])
        corpus.claude_session(OTHER, [claude_entry("a standing claim")])
        self.settings = settings_for(corpus, corpus.root / "index.db")._replace(
            notes={"ENDED": ended, "UNUSED": corpus.root / "missing"}
        )

    def test_a_result_carries_the_note_on_its_session(self) -> None:
        out, _, _ = run_with(self.settings, "claim")
        self.assertIn(f"File: {self.path}\n    ENDED: Sam ended this one.\n", out)
        self.assertEqual(out.count("ENDED"), 1)

    def test_a_subagents_transcript_carries_its_sessions_note(self) -> None:
        subagent = self.path.with_suffix("") / "subagents" / "agent-1.jsonl"
        self.assertEqual(
            list(notes_on(self.settings.notes, "agent-1", str(subagent))),
            ["ENDED: Sam ended this one."],
        )

    def test_reading_the_session_says_so_apart_from_its_messages(self) -> None:
        out, err = StringIO(), StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            self.assertEqual(read([str(self.path)], self.settings), 0)
        self.assertEqual(err.getvalue(), "ENDED: Sam ended this one.\n")
        self.assertNotIn("ENDED", out.getvalue())


if __name__ == "__main__":
    unittest.main()
