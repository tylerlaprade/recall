from __future__ import annotations

import json
import os
import sqlite3
import sys
import tempfile
import time
import unittest
from compression import zstd
from contextlib import closing, redirect_stderr, redirect_stdout
from datetime import UTC, datetime
from io import StringIO
from pathlib import Path
from typing import TYPE_CHECKING, override
from unittest import mock

from support import (
    Corpus,
    Ran,
    claude_entry,
    claude_tool_result,
    codex_entry,
    codex_meta,
    grok_entry,
    run_cli,
    settings_for,
)

from recall import exits
from recall.cli import from_home, project_folder
from recall.gone import MAX_STEM_BYTES
from recall.notes import notes_on
from recall.query import fts_query
from recall.read import iter_messages, read
from recall.settings import load_settings

if TYPE_CHECKING:
    from recall.settings import Settings
    from recall.values import JSONObject

UUID = "77777777-7777-4777-8777-77777777777"
SECONDS_PER_DAY = 86_400


def days_ago(days: float) -> str:
    return datetime.fromtimestamp(time.time() - days * SECONDS_PER_DAY, UTC).isoformat()


class HomeCase(unittest.TestCase):
    tmp: Path
    corpus: Corpus
    db: Path
    settings: Settings

    @override
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.corpus = Corpus(self.tmp / "corpus")
        self.db = self.tmp / "index.db"
        self.settings = settings_for(self.corpus, self.db)

    def recall(self, *argv: str) -> Ran:
        return run_cli(self.corpus, self.db, *argv)

    def read(self, path: Path | str, *argv: str) -> Ran:
        out, err = StringIO(), StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = read([str(path), *argv], self.settings)
        return out.getvalue(), err.getvalue(), code

    def found(self, *argv: str) -> bool:
        out, err, code = self.recall(*argv)
        self.assertIn(code, (0, exits.NO_RESULTS), err)
        return "Found" in out or "Listed" in out


class DamagedTranscripts(HomeCase):
    @override
    def setUp(self) -> None:
        super().setUp()
        self.corpus.claude_session(f"{UUID}0", [claude_entry("a healthy periwinkle")])

    def test_half_an_emoji_is_indexed_and_printed(self) -> None:
        path = self.corpus.write_raw(
            self.corpus.claude / "proj" / f"{UUID}1.jsonl",
            '{"type":"user","cwd":"/w","message":{"content":"cut zebrafish \\ud83d"}}\n'
            '{"type":"user","message":{"content":"whole \\ud83d\\ude00 emoji"}}\n',
        )
        self.assertTrue(self.found("zebrafish"))
        out, _, code = self.read(path, "--pretty")
        self.assertEqual(code, 0)
        self.assertIn("cut zebrafish ?", out)
        self.assertIn("whole \N{GRINNING FACE} emoji", out)

    def test_a_line_that_cannot_be_read_costs_one_line(self) -> None:
        for number, line in enumerate(("[" * 200_000, f'{{"n": {"9" * 5000}}}')):
            with self.subTest(number=number):
                self.corpus.write_raw(
                    self.corpus.claude / "proj" / f"{UUID}{number + 2}.jsonl",
                    f"{line}\n" + json.dumps(claude_entry(f"after{number}")) + "\n",
                )
                self.assertTrue(self.found(f"after{number}"))

    def test_a_time_beyond_the_calendar_is_left_out(self) -> None:
        self.corpus.write_raw(
            self.corpus.claude / "proj" / f"{UUID}4.jsonl",
            json.dumps({**claude_entry("faraway"), "timestamp": 10**30}) + "\n",
        )
        out, _, code = self.recall("faraway")
        self.assertEqual(code, 0)
        self.assertIn("[1] unknown", out)

    def test_a_damaged_compressed_transcript_is_named_and_the_rest_is_searched(
        self,
    ) -> None:
        lines = [codex_meta(f"{UUID}5"), codex_entry("compressed words" * 500)]
        whole = zstd.compress("".join(json.dumps(x) + "\n" for x in lines).encode())
        for number, damaged in enumerate((whole[: len(whole) // 2], b"not zstd")):
            with self.subTest(number=number):
                path = self.corpus.codex / f"rollout-{number}.jsonl.zst"
                path.write_bytes(damaged)
                out, err, code = self.recall("periwinkle")
                self.assertEqual(code, exits.DEGRADED_INDEX)
                self.assertIn("Found 1 session", out)
                self.assertIn(str(path), err)
                _, err, code = self.read(path)
                self.assertEqual(code, exits.DEGRADED_INDEX)
                self.assertIn(f"cannot read {path}", err)

    @unittest.skipUnless(sys.platform == "linux", "only Linux allows such a name")
    def test_a_name_that_is_not_text_is_named_and_the_rest_is_searched(self) -> None:
        folder = os.fsencode(self.corpus.claude / "proj")
        Path(os.fsdecode(folder + b"/\xff.jsonl")).write_text("{}\n")
        out, _, code = self.recall("periwinkle")
        self.assertEqual(code, exits.DEGRADED_INDEX)
        self.assertIn("Found 1 session", out)


class DeletedConversations(HomeCase):
    def test_an_unrelated_file_of_the_same_name_does_not_replace_one(self) -> None:
        runs = self.corpus.claude / "proj"
        first = self.corpus.write(
            runs / "one" / "journal.jsonl", [claude_entry("the zebrafish run")]
        )
        self.assertTrue(self.found("zebrafish"))
        first.unlink()
        self.corpus.write(
            runs / "two" / "journal.jsonl", [claude_entry("another run entirely")]
        )
        out, _, code = self.recall("zebrafish")
        self.assertEqual(code, 0)
        self.assertIn("(transcript gone)", out)
        [saved] = self.settings.gone.glob("*.md")
        self.assertIn("the zebrafish run", saved.read_text())
        self.assertTrue(self.found('"another run"'))

    def test_a_session_that_moved_and_went_on_is_one_session(self) -> None:
        name = f"rollout-2026-01-01T00-00-00-{UUID}6.jsonl"
        turns = [codex_meta(f"{UUID}6"), codex_entry("before the move")]
        path = self.corpus.write(self.corpus.codex / name, turns)
        self.recall("move")
        path.unlink()
        self.corpus.write(
            self.corpus.codex_archived / name, [*turns, codex_entry("after the move")]
        )
        out, _, _ = self.recall("move")
        self.assertIn("Found 1 session (index: 1 session, 2 messages)", out)

    @unittest.skipIf(
        sys.platform == "win32" or os.geteuid() == 0, "needs a folder it cannot open"
    )
    def test_one_in_a_folder_that_cannot_be_opened_is_not_called_deleted(self) -> None:
        path = self.corpus.claude_session(f"{UUID}7", [claude_entry("zebrafish")])
        self.recall("zebrafish")
        path.parent.chmod(0)
        try:
            out, _, code = self.recall("zebrafish")
        finally:
            path.parent.chmod(0o700)
        self.assertEqual(code, exits.DEGRADED_INDEX)
        self.assertNotIn("transcript gone", out)
        self.assertFalse(self.settings.gone.exists())

    def test_one_deleted_inside_opencode_is_saved_and_marked(self) -> None:
        path = self.corpus.opencode_session("ses_1", [("user", ["the zebrafish"])])
        self.corpus.opencode_session("ses_2", [("user", ["still here"])])
        self.recall("zebrafish")
        with closing(sqlite3.connect(self.corpus.opencode_db)) as conn:
            conn.execute("DELETE FROM session WHERE id = 'ses_1'")
            conn.commit()
        out, _, _ = self.recall("zebrafish")
        self.assertIn(f"{path}  (transcript gone)", out)
        self.assertEqual(len([*self.settings.gone.glob("*.md")]), 1)
        self.assertEqual(self.read(path)[2], exits.TRANSCRIPT_GONE)

    def test_a_long_project_name_does_not_stop_it_from_being_saved(self) -> None:
        for number, name in enumerate(("a" * 230, "潮" * 80)):
            with self.subTest(name=name[0]):
                path = self.corpus.claude_session(
                    f"{UUID}{number}",
                    [claude_entry(f"zebrafish{number}", cwd=f"/work/{name}")],
                )
                self.recall("zebrafish")
                path.unlink()
                out, err, code = self.recall(f"zebrafish{number}")
                self.assertEqual(code, 0, err)
                self.assertIn("(transcript gone)", out)
                saved = [*self.settings.gone.glob("*.md")]
                self.assertEqual(len(saved), number + 1)
                longest = max(len(os.fsencode(each.name)) for each in saved)
                self.assertLessEqual(longest, MAX_STEM_BYTES + len(".md"))

    def test_text_that_cannot_be_saved_does_not_stop_the_search(self) -> None:
        path = self.corpus.claude_session(f"{UUID}8", [claude_entry("zebrafish")])
        self.recall("zebrafish")
        path.unlink()
        self.settings.gone.write_text("a file where the folder belongs")
        out, err, code = self.recall("zebrafish")
        self.assertEqual(code, 0, err)
        self.assertIn("(transcript gone)", out)
        self.assertIn("Could not save the text of 1 deleted session to", err)

    def test_a_path_that_never_held_one_is_not_called_deleted(self) -> None:
        _, err, code = self.read("/nowhere/typo.jsonl")
        self.assertEqual(code, exits.USAGE)
        self.assertIn("there is no transcript at /nowhere/typo.jsonl", err)


class LongSessions(HomeCase):
    def test_days_and_order_go_by_the_last_message(self) -> None:
        self.corpus.claude_session(
            f"{UUID}1",
            [
                claude_entry("zebrafish begins", ts=days_ago(10)),
                claude_entry("zebrafish goes on", ts=days_ago(0.1)),
            ],
        )
        self.corpus.claude_session(
            f"{UUID}2", [claude_entry("zebrafish older", ts=days_ago(5))]
        )
        out, _, code = self.recall("--days", "1")
        self.assertEqual(code, 0)
        self.assertIn("Listed 1 session (", out)
        self.assertIn(f"{UUID}1", out)
        out, _, _ = self.recall()
        self.assertLess(out.index(f"{UUID}1"), out.index(f"{UUID}2"))

    def test_a_message_added_later_moves_the_session_forward(self) -> None:
        path = self.corpus.claude_session(
            f"{UUID}1", [claude_entry("zebrafish", ts=days_ago(10))]
        )
        self.assertFalse(self.found("zebrafish", "--days", "1"))
        self.corpus.write(path, [claude_entry("more", ts=days_ago(0.1))])
        self.assertTrue(self.found("zebrafish", "--days", "1"))

    def test_a_grok_title_written_last_is_picked_up(self) -> None:
        path = self.corpus.grok_session(f"{UUID}1", [grok_entry("zebrafish")])
        self.recall("zebrafish")
        summary = path.parent / "summary.json"
        summary.write_text(json.dumps({"generated_title": "Fix the tank"}))
        self.corpus.stamp(summary)
        self.assertIn("Fix the tank", self.recall("zebrafish")[0])


class ProjectFilter(HomeCase):
    @override
    def setUp(self) -> None:
        super().setUp()
        for number, folder in enumerate(
            ("/w/my_app", "/w/my_app/web", "/w/my_app-old", "/w/my-app")
        ):
            self.corpus.claude_session(
                f"{UUID}{number}", [claude_entry("zebrafish", cwd=folder)]
            )

    def test_only_the_folder_and_what_is_inside_it(self) -> None:
        for folder in ("/w/my_app", "/w/my_app/", "/w/other/../my_app"):
            with self.subTest(folder=folder):
                out, _, _ = self.recall("zebrafish", "--project", folder)
                self.assertIn("Found 2 sessions", out)
                self.assertNotIn("my_app-old", out)

    def test_the_top_folder_holds_everything(self) -> None:
        out, _, _ = self.recall("zebrafish", "--project", "/")
        self.assertIn("Found 4 sessions", out)

    def test_a_folder_in_this_home_travels_as_one_in_the_other_home(self) -> None:
        home = Path.home()
        self.assertEqual(from_home(str(home / "api")), "~/api")
        self.assertEqual(from_home(str(home)), "~")
        self.assertEqual(from_home(f"{home}-old/api"), f"{home}-old/api")
        self.assertEqual(project_folder("~/api"), str(home / "api"))


class HarnessText(HomeCase):
    def said(self, path: Path) -> list[str]:
        return [text for _, text in iter_messages(str(path))]

    def test_an_answer_that_mentions_a_marker_is_kept(self) -> None:
        path = self.corpus.codex_session(
            f"{UUID}1",
            [
                codex_meta(f"{UUID}1"),
                codex_entry("<environment_context>\n<cwd>/w</cwd>"),
                codex_entry("what does <environment_context> hold?"),
                codex_entry("The <environment_context> block", role="assistant"),
            ],
        )
        self.assertEqual(
            self.said(path),
            [
                "what does <environment_context> hold?",
                "The <environment_context> block",
            ],
        )

    def test_what_claude_code_adds_is_left_out(self) -> None:
        meta: JSONObject = {**claude_entry("a skill's text"), "isMeta": True}
        peer: JSONObject = {
            **claude_entry("from another session"),
            "isMeta": True,
            "origin": {"kind": "peer"},
        }
        path = self.corpus.claude_session(
            f"{UUID}1",
            [
                meta,
                peer,
                claude_entry("<system-reminder>today's date</system-reminder>"),
                claude_entry("<system-reminder>\na\n</system-reminder>\nmy question"),
                claude_entry("a <system-reminder> tag", role="assistant"),
                claude_entry("why is <system-reminder>x</system-reminder> here?"),
                claude_tool_result("no", is_error=True),
            ],
        )
        self.assertEqual(
            self.said(path),
            [
                "from another session",
                "my question",
                "a <system-reminder> tag",
                "why is <system-reminder>x</system-reminder> here?",
            ],
        )


class Links(HomeCase):
    def test_a_session_reached_two_ways_is_listed_once(self) -> None:
        path = self.corpus.claude_session(f"{UUID}1", [claude_entry("zebrafish")])
        project = path.parent
        (self.corpus.claude / "linked").symlink_to(project)
        (project / "itself").symlink_to(project)
        (project / "up").symlink_to(self.corpus.claude)
        out, _, _ = self.recall("zebrafish")
        self.assertIn("Found 1 session (index: 1 session, 1 message)", out)
        self.assertIn(f"File: {path}\n", out)

    def test_many_folders_that_link_to_each_other_are_read_once(self) -> None:
        folders = [self.corpus.claude / f"p{number}" for number in range(12)]
        for folder in folders:
            folder.mkdir(parents=True)
            for other in folders:
                (folder / f"to-{other.name}").symlink_to(other)
        self.corpus.write(folders[0] / "a.jsonl", [claude_entry("zebrafish")])
        out, _, _ = self.recall("zebrafish")
        self.assertIn("(index: 1 session,", out)
        self.assertIn(f"File: {folders[0] / 'a.jsonl'}\n", out)

    def test_folders_that_link_to_each_other_end(self) -> None:
        one, two = self.tmp / "one", self.tmp / "two"
        self.corpus.write(one / "a.jsonl", [claude_entry("zebrafish")])
        two.mkdir()
        (one / "two").symlink_to(two)
        (two / "one").symlink_to(one)
        (self.corpus.claude / "linked").symlink_to(one)
        self.assertIn("(index: 1 session,", self.recall("zebrafish")[0])


class Shown(HomeCase):
    def test_an_excerpt_keeps_the_spaces_it_had(self) -> None:
        for number, (text, query) in enumerate(
            (
                ("오늘 **재시도** 로직 을 고쳤다 그리고 retry 를 뺐다", "재시도"),
                ("今日は**潮汐**の表を直した", "潮汐"),
            )
        ):
            with self.subTest(query=query):
                self.corpus.claude_session(
                    f"{UUID}{number}", [claude_entry(text.replace("**", ""))]
                )
                self.assertIn(f"> {text}\n", self.recall(query)[0])

    def test_a_note_is_shown_with_an_opencode_session(self) -> None:
        notes = self.tmp / "notes"
        notes.mkdir()
        (notes / "ses_2").write_text("\x1b[31mabout two")
        self.settings = self.settings._replace(notes={"NOTE": notes})
        path = self.corpus.opencode_session("ses_2", [("user", ["hello"])])
        self.assertIn("NOTE: [31mabout two", self.read(path)[1])

    def test_a_note_belongs_to_a_whole_name(self) -> None:
        notes = self.tmp / "notes"
        (notes / "work").mkdir(parents=True)
        (notes / "api").write_text("about api")
        (notes / f"{UUID}1").write_text("about one")
        folders = {"NOTE": notes}
        rollout = f"/work/api-server/rollout-2026-01-01T00-00-00-{UUID}1.jsonl.zst"
        self.assertEqual([*notes_on(folders, rollout)], ["NOTE: about one"])
        self.assertEqual([*notes_on(folders, "/work/api/x.jsonl")], ["NOTE: about api"])

    def test_a_folder_with_a_hash_in_its_name_is_an_ordinary_folder(self) -> None:
        path = self.corpus.claude_session(
            f"{UUID}1", [claude_entry("zebrafish")], project="c#"
        )
        self.assertNotIn("transcript gone", self.recall("zebrafish")[0])
        self.assertEqual(self.read(path)[2], 0)

    def test_terminal_codes_in_a_transcript_do_not_reach_the_terminal(self) -> None:
        path = self.corpus.claude_session(
            f"{UUID}1",
            [
                claude_entry(
                    "\x1b[31mred\x1b]0;title\x07 zebrafish\x9b", cwd="/w/\x1b[31m"
                )
            ],
        )
        for out in (self.recall("zebrafish")[0], self.read(path, "--pretty")[0]):
            self.assertIn("zebrafish", out)
            self.assertEqual({"\x1b", "\x07", "\x9b"} & {*out}, set())


class NamedConfig(HomeCase):
    def test_a_config_file_that_is_named_must_be_there(self) -> None:
        for named, complaint in (
            ("config.toml", "must be a full path"),
            (str(self.tmp / "missing.toml"), "which does not exist"),
        ):
            with (
                self.subTest(named=named),
                mock.patch.dict(os.environ, {"RECALL_CONFIG": named}),
                redirect_stderr(StringIO()) as err,
                self.assertRaises(SystemExit) as stopped,
            ):
                load_settings()
            self.assertEqual(stopped.exception.code, exits.USAGE)
            self.assertIn(complaint, err.getvalue())

    def test_a_config_file_is_found_through_either_variable(self) -> None:
        config = self.tmp / "recall" / "config.toml"
        config.parent.mkdir()
        config.write_text('index = "/kept/index.db"\n')
        for name, value in (
            ("RECALL_CONFIG", config),
            ("XDG_CONFIG_HOME", self.tmp),
        ):
            environ = {name: str(value)}
            if name != "RECALL_CONFIG":
                environ["RECALL_CONFIG"] = ""
            with self.subTest(name=name), mock.patch.dict(os.environ, environ):
                self.assertEqual(load_settings().index, Path("/kept/index.db"))


class SearchesWrittenWrong(HomeCase):
    def test_a_parenthesis_without_its_pair_is_refused(self) -> None:
        for query in ("retry AND (timeout OR backoff", "(retry OR x) :)", ")", "("):
            with self.subTest(query=query):
                _, err, code = self.recall(query)
                self.assertEqual(code, exits.USAGE)
                self.assertIn("parenthesis has no", err)

    def test_pasted_code_keeps_its_parentheses(self) -> None:
        self.corpus.claude_session(f"{UUID}1", [claude_entry("call foo(a, b) twice")])
        for query in ("foo(a, b)", "twice AND (foo(a, b))", "foo(a, )", "()  foo"):
            with self.subTest(query=query):
                self.assertTrue(self.found(query))

    def test_not_covers_the_same_words_with_and_without_a_group(self) -> None:
        self.assertEqual(
            fts_query("retry NOT timeout (backoff)"),
            "retry NOT (timeout AND (backoff))",
        )

    def test_a_prefix_may_hold_punctuation(self) -> None:
        self.corpus.claude_session(f"{UUID}1", [claude_entry("open claude-code now")])
        self.assertTrue(self.found("claude-co*"))
        for query in ("*", "**", "-*"):
            with self.subTest(query=query):
                self.assertIn(self.recall(query)[2], (exits.NO_RESULTS, exits.USAGE))

    def test_text_that_is_not_utf_8_is_refused(self) -> None:
        for argv in (("caf\udce9",), ("words", "--project", "/caf\udce9")):
            with self.subTest(argv=argv):
                self.assertEqual(self.recall(*argv)[2], exits.USAGE)

    def test_a_crash_is_not_an_empty_answer(self) -> None:
        def crash() -> int:
            raise RuntimeError("a bug")

        err = StringIO()
        with redirect_stderr(err), self.assertRaises(SystemExit) as left:
            exits.leave_with(crash)
        self.assertEqual(left.exception.code, exits.BROKEN_INDEX)
        self.assertIn("a bug", err.getvalue())


class Upgraded(HomeCase):
    def older_parser(self) -> None:
        with closing(sqlite3.connect(self.db)) as conn:
            conn.execute("UPDATE sessions SET parser_version = 3")
            conn.execute("UPDATE messages SET text = 'as an older parser read it'")
            conn.commit()

    def test_a_session_that_moved_before_the_upgrade_is_one_session(self) -> None:
        name = f"rollout-2026-01-01T00-00-00-{UUID}6.jsonl"
        turns = [codex_meta(f"{UUID}6"), codex_entry("the zebrafish")]
        path = self.corpus.write(self.corpus.codex / name, turns)
        self.recall("zebrafish")
        self.older_parser()
        path.unlink()
        self.corpus.write(self.corpus.codex_archived / name, turns)
        out, _, _ = self.recall("zebrafish")
        self.assertIn("(index: 1 session, 1 message)", out)
        self.assertNotIn("@", out)
        self.assertFalse(self.settings.gone.exists())

    def test_a_session_already_listed_twice_becomes_one(self) -> None:
        path = self.corpus.claude_session(f"{UUID}1", [claude_entry("zebrafish")])
        self.recall("zebrafish")
        project = path.parent
        project.rename(project.with_name("renamed"))
        project.symlink_to(project.with_name("renamed"))
        with closing(sqlite3.connect(self.db)) as conn:
            conn.execute(
                "INSERT INTO sessions SELECT session_id || '@12345678', source, "
                "replace(file_path, '/proj/', '/renamed/'), project, slug, timestamp, "
                "mtime, byte_offset, tail_hash, parser_version, last_active FROM sessions"
            )
            conn.commit()
        out, _, _ = self.recall("zebrafish")
        self.assertIn("(index: 1 session, 1 message)", out)
        self.assertIn(f"ID: {UUID}1\n", out)
        self.assertIn("/renamed/", out)


if __name__ == "__main__":
    unittest.main()
