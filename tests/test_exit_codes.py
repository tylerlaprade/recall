from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import override

from support import Corpus, Ran, claude_entry, run_cli


class ExitCodes(unittest.TestCase):
    _tmp: tempfile.TemporaryDirectory[str]
    tmp: Path
    corpus: Corpus
    db: str

    @override
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.corpus = Corpus(self.tmp / "corpus")
        self.db = str(self.tmp / "index.db")

    def run_main(self, *argv: str) -> Ran:
        return run_cli(self.corpus, self.db, *argv)

    def test_a_query_that_matches_exits_zero(self) -> None:
        self.corpus.claude_session(
            "11111111-1111-1111-1111-111111111111", [claude_entry("a distinctive turn")]
        )
        out, _, code = self.run_main("distinctive")
        self.assertEqual(code, 0)
        self.assertIn("Found 1 session", out)

    def test_a_query_that_matches_nothing_exits_one(self) -> None:
        self.corpus.claude_session(
            "22222222-2222-2222-2222-222222222222", [claude_entry("a distinctive turn")]
        )
        out, _, code = self.run_main("nothingmatchesxyz")
        self.assertEqual(code, 1)
        self.assertIn("No matching sessions found.", out)

    def test_an_empty_index_exits_one(self) -> None:
        out, _, code = self.run_main()
        self.assertEqual(code, 1)
        self.assertIn("No sessions in the time window.", out)

    def test_a_query_that_cannot_be_read_exits_two(self) -> None:
        for query in ("foo AND", "NOT deprecated", "AND"):
            with self.subTest(query=query):
                out, err, code = self.run_main(query)
                self.assertEqual((out, code), ("", 2))
                self.assertIn(f"recall: cannot search for {query}: ", err)

    def test_no_match_as_json_still_counts_the_index(self) -> None:
        self.corpus.claude_session(
            "55555555-5555-5555-5555-555555555555", [claude_entry("a distinctive turn")]
        )
        out, _, code = self.run_main("nothingmatchesxyz", "--json")
        self.assertEqual(code, 1)
        self.assertIn('"total_sessions": 1, "total_messages": 1, "shown": []', out)

    def test_a_corrupt_index_exits_three(self) -> None:
        Path(self.db).write_bytes(b"this is not a sqlite database")
        _, err, code = self.run_main("anything")
        self.assertEqual(code, 3)
        self.assertIn("Cannot use the index", err)

    def test_a_deleted_transcript_stays_listed_and_is_marked_gone(self) -> None:
        path = self.corpus.claude_session(
            "33333333-3333-3333-3333-333333333333", [claude_entry("a vanishing turn")]
        )
        self.run_main("vanishing")
        path.unlink()
        out, _, code = self.run_main("vanishing")
        self.assertEqual(code, 0)
        self.assertIn(f"File: {path}  (transcript gone)", out)

    def test_a_present_transcript_is_not_marked_gone(self) -> None:
        path = self.corpus.claude_session(
            "44444444-4444-4444-4444-444444444444", [claude_entry("a lasting turn")]
        )
        out, _, _ = self.run_main("lasting")
        self.assertIn(f"File: {path}\n", out)
        self.assertNotIn("transcript gone", out)


class DegradedIndex(unittest.TestCase):
    _tmp: tempfile.TemporaryDirectory[str]
    tmp: Path
    corpus: Corpus
    db: str

    @override
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.corpus = Corpus(self.tmp / "corpus")
        self.db = str(self.tmp / "index.db")

    def run_main(self, *argv: str) -> Ran:
        return run_cli(self.corpus, self.db, *argv)

    def break_symlink(self, name: str) -> str:
        path = self.corpus.claude / "proj" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.symlink_to("/nonexistent-recall-target")
        return str(path)

    def test_results_from_a_partial_index_exit_four(self) -> None:
        self.corpus.claude_session(
            "11111111-1111-1111-1111-111111111111", [claude_entry("a distinctive turn")]
        )
        broken = self.break_symlink("broken.jsonl")
        out, err, code = self.run_main("distinctive")
        self.assertEqual(code, 4)
        self.assertIn("Found 1 session", out)
        self.assertIn("Skipped 1 session file or folder during indexing:", err)
        self.assertIn(broken, err)

    def test_no_match_from_a_partial_index_exits_four_not_one(self) -> None:
        self.corpus.claude_session(
            "22222222-2222-2222-2222-222222222222", [claude_entry("a distinctive turn")]
        )
        self.break_symlink("broken.jsonl")
        out, _, code = self.run_main("nothingmatchesxyz")
        self.assertEqual(code, 4)
        self.assertIn("No matching sessions found.", out)

    def test_a_listing_from_a_partial_index_exits_four_not_one(self) -> None:
        self.break_symlink("broken.jsonl")
        out, _, code = self.run_main()
        self.assertEqual(code, 4)
        self.assertIn("No sessions in the time window.", out)

    @unittest.skipIf(
        sys.platform == "win32" or os.geteuid() == 0, "needs a folder it cannot open"
    )
    def test_a_folder_that_cannot_be_opened_exits_four(self) -> None:
        for folder in (self.corpus.codex, self.corpus.codex / "2026" / "01"):
            with self.subTest(folder=folder):
                self.corpus.codex_session("66666666-6666-6666-6666-666666666666", [])
                folder.chmod(0)
                try:
                    _, err, code = self.run_main("nothingmatchesxyz")
                finally:
                    folder.chmod(0o700)
                self.assertEqual(code, 4)
                self.assertIn("Skipped 1 session file or folder", err)
                self.assertEqual(err.count(f"  {folder}: "), 1)

    def test_skipped_files_are_named_up_to_ten_then_counted(self) -> None:
        self.corpus.claude_session(
            "33333333-3333-3333-3333-333333333333", [claude_entry("a distinctive turn")]
        )
        for n in range(12):
            self.break_symlink(f"broken-{n:02d}.jsonl")
        _, err, code = self.run_main("distinctive")
        self.assertEqual(code, 4)
        self.assertIn("Skipped 12 session files or folders during indexing:", err)
        named = [
            line
            for line in err.splitlines()
            if line.startswith("  ") and ".jsonl:" in line
        ]
        self.assertEqual(len(named), 10)
        self.assertIn("  ... and 2 more", err)

    def test_an_unreadable_file_keeps_its_rows_and_the_run_reports_degraded(
        self,
    ) -> None:
        path = self.corpus.claude_session(
            "44444444-4444-4444-4444-444444444444",
            [claude_entry("indexed before the error")],
        )
        self.run_main("indexed")
        path.unlink()
        path.mkdir()
        self.corpus.stamp(path)
        out, err, code = self.run_main("indexed")
        self.assertEqual(code, 4)
        self.assertIn("Found 1 session", out)
        self.assertIn(str(path), err)


if __name__ == "__main__":
    unittest.main()
