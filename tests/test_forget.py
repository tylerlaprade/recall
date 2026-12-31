from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path
from typing import override
from unittest.mock import patch

from support import Corpus, Ran, claude_entry, codex_entry, codex_meta, run_cli

from recall import exits, index

PROBE = "11111111-1111-1111-1111-111111111111"
SECOND = "22222222-2222-2222-2222-222222222222"
WORK = "33333333-3333-3333-3333-333333333333"


class Forgetting(unittest.TestCase):
    _tmp: tempfile.TemporaryDirectory[str]
    corpus: Corpus
    db: Path
    gone: Path

    @override
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.corpus = Corpus(Path(self._tmp.name) / "corpus")
        self.db = Path(self._tmp.name) / "index.db"
        self.gone = self.corpus.root / "gone"

    def recall(self, *argv: str) -> Ran:
        return run_cli(self.corpus, self.db, *argv)

    def deleted_session(self, session: str, cwd: str, project: str = "proj") -> None:
        path = self.corpus.claude_session(
            session, [claude_entry("turnip", cwd=cwd)], project
        )
        self.recall()
        path.unlink()
        self.recall()

    def found(self) -> set[str]:
        out, _, _ = self.recall("turnip", "--limit", "50")
        return {session for session in (PROBE, SECOND, WORK) if session in out}

    def saved(self) -> str:
        return "".join(saved.read_text() for saved in self.gone.glob("*.md"))

    def test_a_folder_loses_its_deleted_sessions_for_good(self) -> None:
        self.deleted_session(PROBE, "/scratch/probe")
        self.deleted_session(SECOND, "/scratch/probe")
        self.deleted_session(WORK, "/scratch/probe-notes")
        out, _, code = self.recall("--forget", "/scratch/probe/")
        self.assertEqual((out, code), (f"Forgot {PROBE}\nForgot {SECOND}\n", 0))
        self.recall("--reindex")
        self.assertEqual(self.found(), {WORK})
        self.assertNotIn(PROBE, self.saved())
        self.assertIn(WORK, self.saved())

    def test_an_id_forgets_every_copy_of_that_session(self) -> None:
        first = self.corpus.claude_session(PROBE, [claude_entry("turnip")], "one")
        second = self.corpus.claude_session(PROBE, [claude_entry("turnip two")], "two")
        self.recall()
        first.unlink()
        second.unlink()
        self.recall()
        self.assertEqual(len(list(self.gone.glob("*.md"))), 2)
        self.assertEqual(self.recall("--forget", PROBE)[2], 0)
        self.assertEqual(self.found(), set())
        self.assertEqual(self.saved(), "")

    def test_a_saved_session_missing_from_the_index_is_forgotten(self) -> None:
        self.deleted_session(PROBE, "/scratch/probe")
        self.db.unlink()
        out, _, code = self.recall("--forget", PROBE)
        self.assertEqual((out, code), (f"Forgot {PROBE}\n", 0))
        self.assertEqual(self.saved(), "")

    def test_another_file_in_the_saved_folder_is_left_alone(self) -> None:
        self.deleted_session(PROBE, "/scratch/probe")
        note = self.gone / "note.md"
        note.write_text(f"# Session {PROBE}\n\nmy own note\n")
        (self.gone / "empty.md").touch()
        self.recall("--forget", PROBE)
        self.assertEqual(
            {left.name for left in self.gone.glob("*.md")}, {"note.md", "empty.md"}
        )

    def test_a_session_still_on_disk_is_kept(self) -> None:
        self.corpus.claude_session(PROBE, [claude_entry("turnip")])
        self.recall()
        out, err, code = self.recall("--forget", PROBE)
        self.assertEqual((out, code), ("", exits.NO_RESULTS))
        self.assertIn(f"Kept {PROBE}", err)
        self.assertEqual(self.found(), {PROBE})

    def test_source_and_project_narrow_it(self) -> None:
        self.deleted_session(PROBE, "/scratch/probe")
        path = self.corpus.codex_session(
            SECOND, [codex_meta(SECOND, "/scratch/probe"), codex_entry("turnip")]
        )
        self.recall()
        path.unlink()
        self.recall()
        self.recall("--forget", PROBE, "--project", "/scratch/pro")
        self.assertEqual(self.found(), {PROBE, SECOND})
        self.recall("--forget", "/scratch/probe", "--source", "codex")
        self.assertEqual(self.found(), {PROBE})
        self.recall("--forget", PROBE, "--project", "/scratch")
        self.assertEqual(self.found(), set())

    def test_an_unknown_target_says_that_nothing_is_held(self) -> None:
        self.deleted_session(PROBE, "/scratch/probe")
        out, err, code = self.recall("--forget", "no-such-session")
        self.assertEqual((out, code), ("", 0))
        self.assertIn("recall holds nothing from no-such-session", err)
        self.assertEqual(self.found(), {PROBE})

    def test_a_filter_it_would_ignore_is_refused(self) -> None:
        self.deleted_session(PROBE, "/scratch/probe")
        for ignored in (
            ("turnip",),
            ("--days", "7"),
            ("--limit", "1"),
            ("--host", "laptop"),
            ("--tools-only",),
            ("--json",),
        ):
            with self.subTest(ignored=ignored):
                _, err, code = self.recall("--forget", PROBE, *ignored)
                self.assertEqual(code, exits.USAGE)
                self.assertIn("only with --source and --project", err)
        self.assertEqual(self.recall("--forget", "")[2], exits.USAGE)
        self.assertEqual(self.found(), {PROBE})

    def test_nothing_is_forgotten_while_another_run_holds_the_index(self) -> None:
        self.deleted_session(PROBE, "/scratch/probe")
        with (
            index.index_lock(self.db),
            patch.object(index, "LOCK_WAIT_SECONDS", 0),
        ):
            _, err, code = self.recall("--forget", PROBE)
        self.assertEqual(code, exits.DEGRADED_INDEX)
        self.assertIn("Nothing was forgotten", err)
        self.assertEqual(self.found(), {PROBE})

    def test_a_saved_file_that_cannot_be_removed_keeps_the_index_row(self) -> None:
        self.deleted_session(PROBE, "/scratch/probe")
        with patch.object(Path, "unlink", side_effect=PermissionError("not allowed")):
            _, err, code = self.recall("--forget", PROBE)
        self.assertEqual(code, exits.BROKEN_INDEX)
        self.assertIn(f"Could not forget {PROBE}: not allowed", err)
        with sqlite3.connect(self.db) as conn:
            self.assertEqual(
                conn.execute("SELECT session_id FROM sessions").fetchall(), [(PROBE,)]
            )
        conn.close()


if __name__ == "__main__":
    unittest.main()
