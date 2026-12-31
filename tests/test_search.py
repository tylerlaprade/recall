from __future__ import annotations

import argparse
import io
import sqlite3
import tempfile
import time
import unittest
from contextlib import redirect_stderr
from datetime import UTC, datetime
from pathlib import Path
from typing import override

from support import Corpus, claude_entry, connect, index, run_cli, settings_for

from recall.cli import positive_int, search_index
from recall.index import IndexRun
from recall.query import fts_query
from recall.schema import create_schema, migrate_message_columns
from recall.search import (
    Result,
    Scope,
    list_sessions,
    search,
)
from recall.values import (
    fetch_all,
    fetch_one,
    format_timestamp,
    parse_iso_timestamp,
    sql_count,
    sql_text,
)

MS_PER_DAY = 86_400_000
DEFAULT_SCOPE = Scope()


def iso_days_ago(now_ms: float, age_days: int) -> str:
    moment = datetime.fromtimestamp((now_ms - age_days * MS_PER_DAY) / 1000, tz=UTC)
    return moment.isoformat().replace("+00:00", "Z")


def count(conn: sqlite3.Connection, sql: str) -> int:
    return sql_count(conn, sql)


def first_text(conn: sqlite3.Connection, sql: str) -> str:
    row = fetch_one(conn, sql)
    return sql_text(row[0]) if row is not None else ""


class SanitizeQuery(unittest.TestCase):
    def test_a_hyphenated_word_is_quoted(self) -> None:
        self.assertEqual(fts_query("claude-code"), '"claude-code"')

    def test_a_dotted_word_is_quoted(self) -> None:
        self.assertEqual(fts_query("recall.py"), '"recall.py"')

    def test_a_slash_is_quoted(self) -> None:
        self.assertEqual(fts_query("CI/CD"), '"CI/CD"')

    def test_an_apostrophe_is_quoted(self) -> None:
        self.assertEqual(fts_query("don't"), '"don\'t"')

    def test_plain_words_are_untouched(self) -> None:
        self.assertEqual(fts_query("gpg prewarm"), "gpg prewarm")

    def test_operators_are_untouched(self) -> None:
        self.assertEqual(fts_query("rust AND async"), "rust AND async")
        self.assertEqual(fts_query("tauri OR electron"), "tauri OR electron")

    def test_a_prefix_search_is_untouched(self) -> None:
        self.assertEqual(fts_query("buffer*"), "buffer*")

    def test_a_quoted_phrase_is_left_alone(self) -> None:
        self.assertEqual(fts_query('"exactly this-phrase"'), '"exactly this-phrase"')

    def test_punctuation_outside_a_quoted_phrase_is_still_quoted(self) -> None:
        self.assertEqual(
            fts_query('pre-commit "left alone"'),
            '"pre-commit" "left alone"',
        )

    def test_an_unbalanced_quote_is_closed_rather_than_left_dangling(self) -> None:
        self.assertEqual(fts_query('foo "bar'), 'foo "bar"')

    def test_parentheses_group(self) -> None:
        self.assertEqual(
            fts_query("retry AND (timeout OR backoff)"),
            "retry AND ( timeout OR backoff )",
        )
        self.assertEqual(fts_query("((a OR b) c)"), "( ( a OR b ) AND c )")

    def test_a_group_beside_a_word_means_both(self) -> None:
        self.assertEqual(fts_query("retry (a OR b)"), "retry AND ( a OR b )")
        self.assertEqual(fts_query('(a OR b) "c d"'), '( a OR b ) AND "c d"')

    def test_a_call_keeps_its_own_parentheses(self) -> None:
        self.assertEqual(fts_query("main()"), '"main()"')
        self.assertEqual(fts_query("(main() OR run(x))"), '( "main()" OR "run(x)" )')

    def test_parentheses_that_do_not_pair_up_are_dropped(self) -> None:
        self.assertEqual(fts_query("retry) (a"), "retry a")
        self.assertEqual(fts_query(":( retry"), '":(" retry')

    def test_empty_parentheses_are_dropped(self) -> None:
        self.assertEqual(fts_query("retry ()"), "retry")

    def test_a_word_in_an_unspaced_script_becomes_a_phrase(self) -> None:
        self.assertEqual(fts_query("潮汐"), '"潮 汐"')
        self.assertEqual(fts_query("潮汐*"), '"潮 汐"*')
        self.assertEqual(fts_query('"issue化"'), '"issue 化"')

    def test_an_empty_query_stays_empty(self) -> None:
        self.assertEqual(fts_query(""), "")
        self.assertEqual(fts_query("   "), "")


class SearchEndToEnd(unittest.TestCase):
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
        self.corpus.claude_session(
            "11111111-1111-1111-1111-111111111111",
            [
                claude_entry("we should look at the claude-code hooks docs"),
                claude_entry("running a pre-commit check now", role="assistant"),
                claude_entry("recall.py broke on CI/CD after v1.2.3, don't ask"),
                claude_entry("unrelated conversation about gardening"),
            ],
        )
        index(self.corpus, self.db)

    def search(self, query: str, scope: Scope = DEFAULT_SCOPE) -> list[Result]:
        conn = connect(self.db)
        try:
            return search(conn, query, scope)
        finally:
            conn.close()

    def test_a_hyphenated_term_finds_its_session(self) -> None:
        self.assertEqual(len(self.search("claude-code")), 1)

    def test_another_hyphenated_term(self) -> None:
        self.assertEqual(len(self.search("pre-commit")), 1)

    def test_terms_with_other_punctuation_find_their_session(self) -> None:
        for query in ("recall.py", "CI/CD", "v1.2.3", "don't"):
            with self.subTest(query=query):
                self.assertEqual(len(self.search(query)), 1)

    def test_an_ordinary_term_still_works(self) -> None:
        self.assertEqual(len(self.search("gardening")), 1)

    def test_search_counts_all_messages_without_scanning_the_fts_table(self) -> None:
        settings_for(self.corpus, self.db)
        conn = connect(self.db)
        try:
            statements: list[str] = []
            conn.set_trace_callback(statements.append)
            settings = settings_for(self.corpus, self.db)
            listing = search_index(
                "gardening", Scope(limit=3), conn, IndexRun(0, []), settings
            )
        finally:
            conn.close()
        self.assertEqual(len(listing.shown), 1)
        self.assertEqual(listing.total_messages, 4)
        self.assertNotIn("SELECT COUNT(*) FROM messages", statements)

    def test_a_term_that_is_not_there_finds_nothing(self) -> None:
        self.assertEqual(self.search("bicycle"), [])

    def test_parentheses_change_what_matches(self) -> None:
        self.corpus.claude_session(
            "abababab-0000-4000-8000-000000000001", [claude_entry("periwinkle tides")]
        )
        out, _, code = run_cli(
            self.corpus, self.db, "(periwinkle OR foo) AND nosuchword"
        )
        self.assertEqual((out, code), ("No matching sessions found.\n", 1))
        out, _, code = run_cli(self.corpus, self.db, "(periwinkle OR foo) AND tides")
        self.assertEqual(code, 0)
        self.assertIn("Found 1 session (", out)

    def test_a_word_inside_an_unspaced_sentence_is_found(self) -> None:
        for number, text in enumerate(
            ("今日は潮汐の表を直した", "修复了重试逻辑的问题", "오늘은재시도를고쳤다")
        ):
            self.corpus.claude_session(
                f"abababab-0000-4000-8000-00000000001{number}", [claude_entry(text)]
            )
        for word in ("潮汐", "重试", "재시도"):
            with self.subTest(word=word):
                out, _, code = run_cli(self.corpus, self.db, word)
                self.assertEqual(code, 0)
                self.assertIn("Found 1 session (", out)
        out, _, _ = run_cli(self.corpus, self.db, "潮汐")
        self.assertIn("**潮汐**", out)
        self.assertEqual(run_cli(self.corpus, self.db, "汐潮")[2], 1)

    def test_filtering_by_source(self) -> None:
        self.assertEqual(len(self.search("gardening", Scope(source="claude"))), 1)
        self.assertEqual(self.search("gardening", Scope(source="codex")), [])


class DatabasePermissions(unittest.TestCase):
    def test_the_index_is_created_readable_only_by_its_owner(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        corpus = Corpus(Path(tmp.name) / "corpus")
        corpus.claude_session(
            "22222222-2222-2222-2222-222222222222", [claude_entry("something private")]
        )
        db = Path(tmp.name) / "index.db"

        run_cli(corpus, db, "private")

        self.assertEqual(db.stat().st_mode & 0o777, 0o600)


class Ranking(unittest.TestCase):
    tmp: Path
    corpus: Corpus
    db: str

    @override
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.corpus = Corpus(self.tmp / "corpus")
        self.db = str(self.tmp / "index.db")

    def seed(self, ages_in_days: list[int]) -> None:
        now_ms = time.time() * 1000
        for i, age in enumerate(ages_in_days):
            self.corpus.claude_session(
                f"{i:08d}-0000-0000-0000-000000000000",
                [
                    claude_entry(
                        "distinctivetoken and some padding words",
                        ts=iso_days_ago(now_ms, age),
                    )
                ],
            )
        index(self.corpus, self.db)

    def search(self, query: str, scope: Scope = DEFAULT_SCOPE) -> list[Result]:
        conn = connect(self.db)
        try:
            return search(conn, query, scope)
        finally:
            conn.close()

    def test_the_most_recent_of_equal_matches_comes_first(self) -> None:
        self.seed([400, 200, 1])
        results = self.search("distinctivetoken", Scope(limit=3))
        self.assertEqual(len(results), 3)
        timestamps = [row[5] for row in results]
        self.assertEqual(timestamps, sorted(timestamps, reverse=True))

    def test_a_session_with_no_timestamp_is_treated_as_oldest(self) -> None:
        self.seed([1])
        self.corpus.claude_session(
            "99999999-9999-9999-9999-999999999999",
            [claude_entry("distinctivetoken and some padding words")],
        )
        index(self.corpus, self.db)
        results = self.search("distinctivetoken", Scope(limit=2))
        self.assertEqual(results[-1][5], 0)


class RolesAreNotSearchable(unittest.TestCase):
    tmp: Path
    corpus: Corpus
    db: str

    @override
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.corpus = Corpus(self.tmp / "corpus")
        self.db = str(self.tmp / "index.db")
        self.corpus.claude_session(
            "11111111-1111-1111-1111-111111111111",
            [
                claude_entry("a question about rust"),
                claude_entry("an answer about rust", role="assistant"),
            ],
        )
        self.corpus.claude_session(
            "22222222-2222-2222-2222-222222222222",
            [claude_entry("the word assistant appears here")],
        )
        index(self.corpus, self.db)

    def search(self, query: str) -> list[Result]:
        conn = connect(self.db)
        try:
            return search(conn, query, Scope(limit=10))
        finally:
            conn.close()

    def test_searching_a_role_name_finds_only_real_text(self) -> None:
        results = self.search("assistant")
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0][0], "22222222-2222-2222-2222-222222222222")

    def test_a_role_word_does_not_silently_narrow_a_query(self) -> None:
        self.assertEqual(len(self.search("rust")), 1)
        self.assertEqual(len(self.search("user rust")), 0)


class MessageColumnMigration(unittest.TestCase):
    def test_an_index_with_searchable_roles_is_rebuilt_in_place(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        db = str(Path(tmp.name) / "old.db")
        conn = sqlite3.connect(db)
        conn.executescript("""
            CREATE VIRTUAL TABLE messages USING fts5(
                session_id UNINDEXED, role, text, tokenize='porter unicode61');
        """)
        conn.execute(
            "INSERT INTO messages VALUES ('gone', 'assistant', 'irreplaceable text')"
        )
        conn.commit()
        self.assertEqual(
            count(
                conn, "SELECT COUNT(*) FROM messages WHERE messages MATCH 'assistant'"
            ),
            1,
        )

        with redirect_stderr(io.StringIO()):
            migrate_message_columns(conn)

        self.assertEqual(
            first_text(conn, "SELECT text FROM messages"), "irreplaceable text"
        )
        self.assertEqual(
            count(
                conn, "SELECT COUNT(*) FROM messages WHERE messages MATCH 'assistant'"
            ),
            0,
        )
        self.assertEqual(
            count(
                conn,
                "SELECT COUNT(*) FROM messages WHERE messages MATCH 'irreplaceable'",
            ),
            1,
        )
        conn.close()

    def test_an_already_migrated_index_is_left_alone(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        conn = sqlite3.connect(str(Path(tmp.name) / "new.db"))
        create_schema(conn)
        schema_sql = "SELECT sql FROM sqlite_master WHERE name = 'messages'"
        before = first_text(conn, schema_sql)
        migrate_message_columns(conn)
        self.assertEqual(first_text(conn, schema_sql), before)
        conn.close()


class Filters(unittest.TestCase):
    tmp: Path
    corpus: Corpus
    db: str

    @override
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.corpus = Corpus(self.tmp / "corpus")
        self.db = str(self.tmp / "index.db")
        now_ms = time.time() * 1000
        for i, (project, age) in enumerate(
            (("/work/alpha", 2), ("/work/alphabet", 2), ("/work/beta", 90))
        ):
            self.corpus.claude_session(
                f"{i:08d}-0000-0000-0000-000000000000",
                [
                    claude_entry(
                        "sharedtoken here", cwd=project, ts=iso_days_ago(now_ms, age)
                    )
                ],
            )
        index(self.corpus, self.db)

    def search(self, scope: Scope = DEFAULT_SCOPE) -> list[Result]:
        conn = connect(self.db)
        try:
            return search(conn, "sharedtoken", scope)
        finally:
            conn.close()

    def projects(self, results: list[Result]) -> list[str]:
        return sorted(row.project for row in results)

    def test_no_filter_finds_them_all(self) -> None:
        self.assertEqual(len(self.search()), 3)

    def test_project_matches_the_folder_and_not_a_longer_name(self) -> None:
        self.assertEqual(
            self.projects(self.search(Scope(project="/work/alpha"))), ["/work/alpha"]
        )
        self.assertEqual(len(self.search(Scope(project="/work"))), 3)

    def test_project_excludes_what_it_should(self) -> None:
        self.assertEqual(
            self.projects(self.search(Scope(project="/work/beta"))), ["/work/beta"]
        )

    def test_project_matching_an_unknown_path_finds_nothing(self) -> None:
        self.assertEqual(self.search(Scope(project="/nowhere")), [])

    def test_days_keeps_only_recent_sessions(self) -> None:
        self.assertEqual(
            self.projects(self.search(Scope(days=30))),
            ["/work/alpha", "/work/alphabet"],
        )

    def test_days_wide_enough_keeps_everything(self) -> None:
        self.assertEqual(len(self.search(Scope(days=365))), 3)

    def test_filters_combine(self) -> None:
        self.assertEqual(
            self.projects(self.search(Scope(project="/work/alpha", days=30))),
            ["/work/alpha"],
        )
        self.assertEqual(self.search(Scope(project="/work/beta", days=30)), [])

    def test_limit_is_honored(self) -> None:
        for limit in (1, 2, 3):
            with self.subTest(limit=limit):
                self.assertEqual(len(self.search(Scope(limit=limit))), limit)

    def test_limit_must_be_positive(self) -> None:
        for bad in ("0", "-1"):
            with self.subTest(value=bad), self.assertRaises(argparse.ArgumentTypeError):
                positive_int(bad)
        self.assertEqual(positive_int("5"), 5)


class ResultsAreReadable(unittest.TestCase):
    tmp: Path
    corpus: Corpus
    db: str

    @override
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.corpus = Corpus(self.tmp / "corpus")
        self.db = str(self.tmp / "index.db")
        self.corpus.claude_session(
            "11111111-1111-1111-1111-111111111111",
            [
                claude_entry("padding one", ts="2026-03-04T05:06:07.000Z"),
                claude_entry("the distinctivetoken appears in this line"),
                claude_entry("padding two"),
            ],
        )
        index(self.corpus, self.db)

    def test_the_excerpt_shows_the_matching_line_highlighted(self) -> None:
        conn = connect(self.db)
        try:
            results = search(conn, "distinctivetoken", Scope(limit=1))
        finally:
            conn.close()
        excerpt = results[0].excerpt
        self.assertIn("distinctivetoken", excerpt)
        self.assertIn("**distinctivetoken**", excerpt)

    def test_a_date_is_shown_rather_than_a_raw_number(self) -> None:
        self.assertEqual(
            format_timestamp(parse_iso_timestamp("2026-03-04T05:06:07.000Z")),
            "2026-03-04",
        )

    def test_a_session_with_no_timestamp_says_so(self) -> None:
        self.assertEqual(format_timestamp(0), "unknown")
        self.assertEqual(format_timestamp(None), "unknown")


class CorruptLines(unittest.TestCase):
    def test_a_line_that_is_not_json_costs_one_line(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        corpus = Corpus(Path(tmp.name) / "corpus")
        db = str(Path(tmp.name) / "index.db")
        path = corpus.claude_session(
            "11111111-1111-1111-1111-111111111111",
            [claude_entry("before the corruption")],
        )
        corpus.write_raw(path, '{"type": "user", "message": {"content": "trunca\n')
        corpus.write(path, [claude_entry("after the corruption")])
        index(corpus, db)

        conn = sqlite3.connect(db)
        try:
            texts = sorted(
                sql_text(row[0]) for row in fetch_all(conn, "SELECT text FROM messages")
            )
        finally:
            conn.close()
        self.assertEqual(texts, ["after the corruption", "before the corruption"])


class ListMode(unittest.TestCase):
    tmp: Path
    corpus: Corpus
    db: str

    @override
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.corpus = Corpus(self.tmp / "corpus")
        self.db = str(self.tmp / "index.db")
        now_ms = time.time() * 1000
        for i, (project, age) in enumerate(
            (("/work/alpha", 1), ("/work/beta", 5), ("/work/gamma", 200))
        ):
            self.corpus.claude_session(
                f"{i:08d}-0000-0000-0000-000000000000",
                [
                    claude_entry(
                        "nothing in common", cwd=project, ts=iso_days_ago(now_ms, age)
                    )
                ],
            )
        index(self.corpus, self.db)

    def listed(self, scope: Scope = DEFAULT_SCOPE) -> list[Result]:
        conn = connect(self.db)
        try:
            return list_sessions(conn, scope)
        finally:
            conn.close()

    def test_lists_every_session_newest_first(self) -> None:
        results = self.listed()
        self.assertEqual(
            [row.project for row in results],
            ["/work/alpha", "/work/beta", "/work/gamma"],
        )

    def test_matches_no_text_at_all(self) -> None:
        self.assertEqual(len(self.listed()), 3)

    def test_rows_are_the_shape_search_returns(self) -> None:
        conn = connect(self.db)
        try:
            searched = search(conn, "nothing", Scope(limit=1))
            listed = list_sessions(conn, Scope(limit=1))
        finally:
            conn.close()
        self.assertEqual(len(listed[0]), len(searched[0]))
        self.assertEqual(listed[0][:6], searched[0][:6])

    def test_the_filters_apply(self) -> None:
        self.assertEqual(
            [row.project for row in self.listed(Scope(days=30))],
            ["/work/alpha", "/work/beta"],
        )
        self.assertEqual(
            [row.project for row in self.listed(Scope(project="/work/beta"))],
            ["/work/beta"],
        )
        self.assertEqual(self.listed(Scope(source="codex")), [])

    def test_the_limit_applies(self) -> None:
        self.assertEqual(len(self.listed(Scope(limit=2))), 2)

    def test_an_empty_window_lists_nothing(self) -> None:
        self.assertEqual(self.listed(Scope(days=0, project="/nowhere")), [])

    def test_main_lists_when_given_no_query(self) -> None:
        out, _, _ = run_cli(self.corpus, self.db, "--limit", "2")
        self.assertIn("Listed 2 sessions", out)


if __name__ == "__main__":
    unittest.main()
