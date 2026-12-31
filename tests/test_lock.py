from __future__ import annotations

import sqlite3
import sys
import tempfile
import threading
import unittest
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, override
from unittest import mock

from support import Corpus, claude_entry, index, run_cli, settings_for

from recall.index import index_lock, index_sessions, try_index_lock
from recall.schema import create_schema, migrate_schema
from recall.values import fetch_all, fetch_one, sql_count, sql_int

if TYPE_CHECKING:
    from collections.abc import Generator

    from recall.settings import Settings

WAIT_SECONDS = 0.4


@contextmanager
def lock_held_elsewhere(lock_path: str) -> Generator[None]:
    with Path(lock_path).open("ab") as handle:
        handle.seek(0)
        try_index_lock(handle.fileno())
        yield


class LockBehavior(unittest.TestCase):
    def test_windows_lock_contention_enters_the_same_retry_path(self) -> None:
        locking = mock.Mock(side_effect=PermissionError)
        runtime = mock.Mock(LK_NBLCK=2, locking=locking)
        with (
            mock.patch.object(sys, "platform", "win32"),
            mock.patch("recall.index.msvcrt", runtime, create=True),
            self.assertRaises(BlockingIOError),
        ):
            try_index_lock(12)
        locking.assert_called_once_with(12, 2, 1)

    _tmp: tempfile.TemporaryDirectory[str]
    tmp: Path
    corpus: Corpus
    db: str
    lock: str
    settings: Settings

    @override
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        self.corpus = Corpus(self.tmp / "corpus")
        self.db = str(self.tmp / "index.db")
        self.lock = self.db + ".lock"

        self.settings = settings_for(self.corpus, self.db)
        self.enterContext(mock.patch("recall.index.LOCK_WAIT_SECONDS", WAIT_SECONDS))

    def run_main(self, *argv: str) -> str:
        return run_cli(self.corpus, self.db, *argv)[0]

    def session_count(self) -> int:
        conn = sqlite3.connect(self.db)
        try:
            return sql_count(conn, "SELECT COUNT(*) FROM sessions")
        finally:
            conn.close()

    def test_a_run_takes_the_lock_and_reports_holding_it(self) -> None:
        with index_lock(self.settings.index) as have_lock:
            self.assertTrue(have_lock)

    def test_a_waiter_gives_up_rather_than_hanging(self) -> None:
        self.corpus.claude_session(
            "11111111-1111-1111-1111-111111111111", [claude_entry("a turn")]
        )
        naps: list[float] = []

        def clock() -> float:
            return 100 + sum(naps)

        with (
            lock_held_elsewhere(self.lock),
            mock.patch("recall.index.time.monotonic", clock),
            mock.patch("recall.index.time.sleep", naps.append),
            index_lock(self.settings.index) as have_lock,
        ):
            self.assertFalse(have_lock)
        waited = sum(naps)
        self.assertGreaterEqual(waited, WAIT_SECONDS)
        self.assertLess(waited, WAIT_SECONDS + 0.2)

    def test_a_waiter_that_gave_up_still_searches(self) -> None:
        self.corpus.claude_session(
            "22222222-2222-2222-2222-222222222222", [claude_entry("findable text")]
        )
        self.run_main("findable")
        with lock_held_elsewhere(self.lock):
            out, err, code = run_cli(self.corpus, self.db, "findable")
        self.assertIn("Found 1 session", out)
        self.assertIn("Another recall is still indexing", err)
        self.assertEqual(code, 4)

    def test_a_waiter_without_an_index_yet_does_not_say_nothing_matched(self) -> None:
        with lock_held_elsewhere(self.lock):
            out, err, code = run_cli(self.corpus, self.db, "findable")
        self.assertEqual((out, code), ("", 3))
        self.assertIn("Another recall is building the first index", err)

    def test_a_waiter_that_gave_up_does_not_index(self) -> None:
        self.corpus.claude_session(
            "33333333-3333-3333-3333-333333333333", [claude_entry("a turn")]
        )
        with lock_held_elsewhere(self.lock):
            self.run_main("turn")
        conn = sqlite3.connect(self.db)
        try:
            tables = {
                row[0]
                for row in fetch_all(
                    conn,
                    "SELECT name FROM sqlite_master WHERE type IN ('table','view')",
                )
            }
        finally:
            conn.close()
        self.assertNotIn("sessions", tables)

    def test_reindex_does_not_rebuild_without_the_lock(self) -> None:
        self.corpus.claude_session(
            "44444444-4444-4444-4444-444444444444", [claude_entry("a turn")]
        )
        self.run_main("turn")
        before = self.session_count()
        with lock_held_elsewhere(self.lock):
            self.run_main("turn", "--reindex")
        self.assertEqual(self.session_count(), before)

    def test_a_waiter_reindexes_nothing_once_the_holder_has_finished(self) -> None:
        self.corpus.claude_session(
            "55555555-5555-5555-5555-555555555555", [claude_entry("a turn")]
        )
        self.run_main("turn")
        settings = settings_for(self.corpus, self.db)
        conn = sqlite3.connect(self.db)
        try:
            create_schema(conn)
            self.assertEqual(index_sessions(conn, settings).indexed, 0)
        finally:
            conn.close()


class ConcurrentIndexing(unittest.TestCase):
    _tmp: tempfile.TemporaryDirectory[str]
    tmp: Path
    corpus: Corpus
    db: str

    @override
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        self.corpus = Corpus(self.tmp / "corpus")
        self.db = str(self.tmp / "index.db")

    def marker_count(self, marker: str) -> int:
        conn = sqlite3.connect(self.db)
        try:
            row = fetch_one(
                conn, "SELECT COUNT(*) FROM messages WHERE text = ?", (marker,)
            )
            return sql_int(row[0]) if row is not None else 0
        finally:
            conn.close()

    def test_two_locked_runs_do_not_double_index_the_same_append(self) -> None:
        path = self.corpus.claude_session(
            "55555555-5555-5555-5555-555555555555", [claude_entry("opening turn")]
        )
        index(self.corpus, self.db)
        self.corpus.write(path, [claude_entry("appended once")])

        ready = threading.Barrier(2)
        settings = settings_for(self.corpus, self.db)

        def run() -> None:
            ready.wait()
            with index_lock(settings.index) as have_lock:
                if not have_lock:
                    return
                conn = sqlite3.connect(self.db)
                conn.execute("PRAGMA journal_mode=WAL")
                try:
                    create_schema(conn)
                    migrate_schema(conn)
                    index_sessions(conn, settings)
                finally:
                    conn.close()

        threads = [threading.Thread(target=run) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)
        for thread in threads:
            self.assertFalse(thread.is_alive(), "a thread did not finish")

        self.assertEqual(self.marker_count("appended once"), 1)


if __name__ == "__main__":
    unittest.main()
