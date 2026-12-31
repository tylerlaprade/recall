from __future__ import annotations

import os
import shlex
import sys
import tempfile
import unittest
from pathlib import Path
from typing import TYPE_CHECKING, override
from unittest import mock

from support import Corpus, Ran, claude_entry, claude_tool_use, run_with, settings_for

from recall import exits
from recall.cli import parse_arguments, remote_arguments
from recall.listing import listing_from_json
from recall.settings import Host, roots_under, settings_from, this_hostname

if TYPE_CHECKING:
    from recall.settings import Settings

SOURCE = Path(__file__).resolve().parents[1] / "src"
SSH = """#!/bin/sh
while [ "$1" = -o ]; do shift 2; done
home="$MACHINES/$1"
if [ ! -d "$home" ]; then
    echo "ssh: Could not resolve hostname $1" >&2
    exit 255
fi
echo "$1" >> "$MACHINES/reached"
exec env -i HOME="$home" PATH=/usr/bin:/bin sh -c "$2"
"""
HERE = "11111111-1111-1111-1111-111111111111"
THERE = "22222222-2222-2222-2222-222222222222"


class MachineCase(unittest.TestCase):
    _tmp: tempfile.TemporaryDirectory[str]
    machines: Path
    corpus: Corpus
    settings: Settings

    @override
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        tmp = Path(self._tmp.name)
        self.corpus = Corpus(tmp / "corpus")
        self.settings = settings_for(self.corpus, tmp / "index.db")
        self.machines = tmp / "machines"
        programs = tmp / "bin"
        for folder in (self.machines, programs):
            folder.mkdir()
        (programs / "ssh").write_text(SSH)
        (programs / "ssh").chmod(0o755)
        self.enterContext(
            mock.patch.dict(
                os.environ,
                {
                    "PATH": f"{programs}:{os.environ['PATH']}",
                    "MACHINES": str(self.machines),
                },
            )
        )
        self.corpus.claude_session(HERE, [claude_entry("a distinctive turn here")])

    def machine(self, name: str, *said: str) -> Path:
        home = self.machines / name
        program = home / ".local" / "bin" / "recall"
        program.parent.mkdir(parents=True)
        program.write_text(
            f"#!/bin/sh\nPYTHONPATH={shlex.quote(str(SOURCE))} exec {shlex.quote(sys.executable)} "
            "-c 'from recall.cli import main; main()' \"$@\"\n"
        )
        program.chmod(0o755)
        if said != ():
            self.corpus.write(
                self.transcript(home),
                [claude_entry(text, cwd="/home/sam/it's here") for text in said],
            )
        return home

    def transcript(self, home: Path) -> Path:
        return roots_under(home).claude / "-home-sam" / f"{THERE}.jsonl"

    def reached(self) -> list[str]:
        log = self.machines / "reached"
        return log.read_text().splitlines() if log.exists() else []

    def configure(self, *hosts: Host) -> None:
        self.settings = self.settings._replace(hosts=hosts)

    def recall(self, *argv: str) -> Ran:
        return run_with(self.settings, *argv)


class OtherMachines(MachineCase):
    def test_another_machines_results_come_back_labeled_with_its_name(self) -> None:
        self.machine("laptop", "the distinctive word on the laptop")
        out, err, code = self.recall("distinctive", "--host", "laptop")
        self.assertEqual(code, 0, err)
        self.assertIn("Found 1 session on this-machine (index:", out)
        self.assertIn(f"Found 1 session on {this_hostname()} (index:", out)
        self.assertIn(f"[claude on {this_hostname()}]", out)
        self.assertIn("> the **distinctive** word on the laptop", out)
        self.assertIn("laptop: Indexed 1 session", err)

    def test_a_query_reaches_the_other_machine_exactly_as_typed(self) -> None:
        self.machine("laptop", "it's $5 & (beta); 100% | café `now`")
        out, err, code = self.recall(
            '"it\'s $5 & (beta); 100% | café `now`"',
            "--host",
            "laptop",
            "--project",
            "/home/sam/it's here",
        )
        self.assertEqual(code, 0, err)
        self.assertIn(THERE, out)

    def test_every_filter_travels_to_the_other_machine(self) -> None:
        for argv in (
            ["words"],
            ["words", "--project", "/work", "--days", "3", "--source", "codex"],
            ["words", "--limit", "4", "--reindex"],
            ["words", "--no-tools"],
            ["words", "--tools-only"],
            ["--days", "2"],
        ):
            with self.subTest(argv=argv):
                asked = parse_arguments([*argv, "--host", "laptop"])
                received = parse_arguments(remote_arguments(asked, asked.limit))
                self.assertEqual(
                    vars(received), vars(asked) | {"host": None, "json": True}
                )

    def test_a_query_that_starts_with_a_dash_travels(self) -> None:
        asked = parse_arguments(["--host", "laptop", "--", "--limit"])
        self.assertEqual(asked.query, "--limit")
        self.assertEqual(
            parse_arguments(remote_arguments(asked, asked.limit)).query, "--limit"
        )

    def test_the_tool_call_filter_applies_on_the_other_machine(self) -> None:
        home = self.machine("laptop")
        self.corpus.write(
            self.transcript(home),
            [
                claude_entry("the zebrafish report"),
                claude_tool_use("Bash", {"command": "open zebrafish.html"}),
            ],
        )
        out, _, _ = self.recall("zebrafish", "--host", "laptop", "--tools-only")
        self.assertIn("[tool] Bash: open **zebrafish**.html", out)
        self.assertNotIn("report", out)

    def test_all_searches_every_other_machine_once(self) -> None:
        for name in ("laptop", "server", "self"):
            self.machine(name)
        self.configure(
            Host("laptop"), Host("server"), Host("self", hostname="this-machine")
        )
        self.recall("distinctive", "--host", "all", "--host", "laptop")
        self.assertEqual(self.reached(), ["laptop", "server"])

    def test_all_without_a_configured_host_says_where_to_list_them(self) -> None:
        _, err, code = self.recall("distinctive", "--host", "all")
        self.assertEqual(code, exits.USAGE)
        self.assertIn(f"no hosts are listed in {self.settings.config}", err)

    def test_a_host_that_ssh_would_read_as_an_option_is_refused(self) -> None:
        _, err, code = self.recall("distinctive", "--host=-oProxyCommand=true")
        self.assertEqual(code, exits.DEGRADED_INDEX)
        self.assertIn("-oProxyCommand=true is not a host name", err)

    def test_a_machine_that_cannot_be_reached_makes_the_answer_partial(self) -> None:
        out, err, code = self.recall("distinctive", "--host", "nowhere")
        self.assertEqual(code, exits.DEGRADED_INDEX)
        self.assertIn(
            "could not search nowhere, so its sessions are missing from these results: ssh: Could not resolve hostname nowhere\n",
            err,
        )
        self.assertIn("Found 1 session on this-machine", out)

    def test_a_machine_without_recall_makes_the_answer_partial(self) -> None:
        (self.machines / "bare").mkdir()
        _, err, code = self.recall("distinctive", "--host", "bare")
        self.assertEqual(code, exits.DEGRADED_INDEX)
        self.assertIn("could not search bare", err)
        self.assertRegex(err, "could not search bare.*recall isn't installed there")

    def test_an_index_the_other_machine_cannot_read_leaves_the_answer_unknown(
        self,
    ) -> None:
        home = self.machine("laptop")
        index = home / ".local" / "share" / "recall" / "index.db"
        index.parent.mkdir(parents=True)
        index.write_bytes(b"this is not a sqlite database")
        _, err, code = self.recall("distinctive", "--host", "laptop")
        self.assertEqual(code, exits.BROKEN_INDEX)
        self.assertIn("laptop: Cannot use the index", err)

    def test_nothing_found_anywhere_exits_one_and_says_where(self) -> None:
        self.machine("laptop", "something else")
        out, _, code = self.recall("nothingmatchesxyz", "--host", "laptop")
        self.assertEqual(code, exits.NO_RESULTS)
        self.assertIn("No matching sessions found on this-machine.", out)
        self.assertIn(f"No matching sessions found on {this_hostname()}.", out)

    def test_this_machine_reached_again_through_a_host_is_shown_once(self) -> None:
        home = self.machine("laptop", "the distinctive word")
        self.settings = settings_from(home / "none", home, {})
        out, _, _ = self.recall("distinctive", "--host", "laptop")
        self.assertEqual(out.count("Found 1 session on"), 1)

    def test_two_machines_of_the_same_name_are_both_shown(self) -> None:
        self.machine("laptop", "the distinctive word")
        self.settings = self.settings._replace(hostname=this_hostname())
        out, _, _ = self.recall("distinctive", "--host", "laptop")
        self.assertEqual(out.count("Found 1 session on"), 2)

    def test_whether_a_transcript_is_gone_is_the_other_machines_answer(self) -> None:
        home = self.machine("laptop", "the distinctive word")
        self.recall("distinctive", "--host", "laptop")
        self.transcript(home).unlink()
        out, _, _ = self.recall("distinctive", "--host", "laptop")
        self.assertIn(f"{THERE}.jsonl  (transcript gone)\n", out)
        self.assertIn(f"{HERE}.jsonl\n", out)

    def test_json_is_the_form_host_reads_back(self) -> None:
        out, _, code = self.recall("distinctive", "--json")
        self.assertEqual(code, 0)
        listing = listing_from_json(out.strip(), "here")
        self.assertEqual(listing.host, "this-machine")
        self.assertEqual([each.result.session_id for each in listing.shown], [HERE])

    def test_json_reports_this_machine_only(self) -> None:
        _, err, code = self.recall("distinctive", "--json", "--host", "laptop")
        self.assertEqual(code, exits.USAGE)
        self.assertIn("--json reports this machine only", err)

    def test_an_always_searched_host_is_part_of_a_plain_search(self) -> None:
        self.machine("server", "words only the server knows")
        self.machine("laptop")
        self.configure(Host("server", always=True), Host("laptop"))
        out, _, code = self.recall("server")
        self.assertEqual(code, 0)
        self.assertIn(THERE, out)
        self.assertEqual(self.reached(), ["server"])

    def test_an_always_searched_host_does_not_search_itself(self) -> None:
        self.configure(Host("server", hostname="this-machine", always=True))
        out, _, code = self.recall("distinctive")
        self.assertEqual(code, 0)
        self.assertEqual(self.reached(), [])
        self.assertIn("Found 1 session (index:", out)

    def test_an_always_searched_host_that_is_away_is_named(self) -> None:
        self.configure(Host("server", always=True))
        out, err, code = self.recall("distinctive")
        self.assertEqual(code, exits.DEGRADED_INDEX)
        self.assertIn("could not search server, so its sessions are missing", err)
        self.assertIn(HERE, out)

    def test_another_remote_shell_can_take_the_place_of_ssh(self) -> None:
        self.machine("laptop", "the distinctive word")
        self.settings = self.settings._replace(
            remote_shell=(
                "env",
                f"HOME={self.machines / 'laptop'}",
                "sh",
                "-c",
                "{command}",
            )
        )
        out, err, code = self.recall("distinctive", "--host", "laptop")
        self.assertEqual(code, 0, err)
        self.assertIn(THERE, out)
        self.assertEqual(self.reached(), [])

    def test_a_remote_shell_that_does_not_exist_is_named(self) -> None:
        self.settings = self.settings._replace(
            remote_shell=("no-such-shell", "{command}")
        )
        _, err, code = self.recall("distinctive", "--host", "laptop")
        self.assertEqual(code, exits.DEGRADED_INDEX)
        self.assertIn("no-such-shell did not start", err)


class CopiesOfOtherMachines(MachineCase):
    @override
    def setUp(self) -> None:
        super().setUp()
        copy = self.transcript(self.settings.copies / "laptop")
        self.corpus.write(copy, [claude_entry("a distinctive turn from the copy")])

    def test_a_copied_session_is_found_while_its_machine_is_away(self) -> None:
        out, _, code = self.recall("copy")
        self.assertEqual(code, 0)
        self.assertIn("[claude on laptop]", out)
        self.assertIn(THERE, out)

    def test_a_copy_still_shows_when_its_machine_cannot_be_searched(self) -> None:
        home = self.machine("laptop")
        index = home / ".local" / "share" / "recall" / "index.db"
        index.parent.mkdir(parents=True)
        index.write_bytes(b"this is not a sqlite database")
        out, _, code = self.recall("copy", "--host", "laptop")
        self.assertEqual(code, exits.BROKEN_INDEX)
        self.assertIn("[claude on laptop]", out)
        out, _, code = self.recall("copy", "--host", "nowhere")
        self.assertEqual(code, exits.DEGRADED_INDEX)
        self.assertIn("[claude on laptop]", out)

    def copy_held_by(self, home: Path, machine: str, *said: str) -> None:
        copies = home / ".local" / "share" / "recall" / "hosts"
        self.said_on(copies / machine, machine, *said)

    def said_on(self, home: Path, machine: str, *said: str) -> None:
        for number, text in enumerate(said):
            self.corpus.write(
                roots_under(home).claude / "p" / f"{machine}-{number}.jsonl",
                [claude_entry(text)],
            )

    def test_a_copy_another_machine_holds_is_shown(self) -> None:
        self.copy_held_by(self.machine("server"), "tablet", "zebrafish on the tablet")
        out, _, code = self.recall("zebrafish", "--host", "server")
        self.assertEqual(code, 0)
        self.assertIn("[claude on tablet]", out)

    def test_a_copy_another_machine_holds_of_a_sleeping_one_is_shown(self) -> None:
        self.copy_held_by(self.machine("server"), "phone", "zebrafish on the phone")
        out, err, code = self.recall("zebrafish", "--host", "server", "--host", "phone")
        self.assertEqual(code, exits.DEGRADED_INDEX)
        self.assertIn("could not search phone", err)
        self.assertIn("[claude on phone]", out)

    def test_copies_of_a_machine_that_answers_do_not_crowd_out_the_rest(self) -> None:
        server = self.machine("server", "zebrafish of the server alone")
        said = ["zebrafish zebrafish"] * 7
        self.copy_held_by(server, "tablet", *said)
        self.said_on(self.machine("tablet"), "tablet", *said)
        out, _, _ = self.recall(
            "zebrafish", "--limit", "2", "--host", "server", "--host", "tablet"
        )
        self.assertIn("of the server alone", out)
        self.assertNotIn("[claude on tablet]", out)

    def test_a_copy_the_machine_itself_no_longer_has_still_shows(self) -> None:
        self.corpus.write(
            roots_under(self.settings.copies / "laptop").claude / "p" / "old.jsonl",
            [claude_entry("zebrafish from long ago")],
        )
        self.machine("laptop", "something else")
        out, _, code = self.recall("zebrafish", "--host", "laptop")
        self.assertEqual(code, 0)
        self.assertIn("[claude on laptop]", out)

    def test_copies_of_this_machine_do_not_crowd_out_the_server(self) -> None:
        server = self.machine("server", "zebrafish of the server alone")
        said = [f"zebrafish zebrafish {number}" for number in range(12)]
        self.copy_held_by(server, "alias", *said)
        for number, text in enumerate(said):
            self.corpus.write(
                self.corpus.claude / "p" / f"alias-{number}.jsonl",
                [claude_entry(text)],
            )
        for limit in ("1", "3", "4", "10"):
            with self.subTest(limit=limit):
                out, _, _ = self.recall(
                    "zebrafish", "--host", "server", "--limit", limit
                )
                self.assertIn("of the server alone", out)
                self.assertNotIn("[claude on alias]", out)

    def test_different_conversations_of_one_name_are_both_shown(self) -> None:
        self.copy_held_by(self.machine("server"), "tablet", "zebrafish on the tablet")
        self.corpus.write(
            self.corpus.claude / "p" / "tablet-0.jsonl",
            [claude_entry("zebrafish of another run")],
        )
        out, _, _ = self.recall("zebrafish", "--host", "server")
        self.assertIn("on the tablet", out)
        self.assertIn("of another run", out)

    def test_one_conversation_copied_to_two_places_is_shown_once(self) -> None:
        server = self.machine("server")
        for name in ("first", "second"):
            for copies in (
                self.settings.copies,
                server / ".local" / "share" / "recall" / "hosts",
            ):
                self.corpus.write(
                    roots_under(copies / "tablet").claude / name / "journal.jsonl",
                    [claude_entry(f"zebrafish {name}")],
                )
        out, _, _ = self.recall("zebrafish", "--host", "server")
        self.assertEqual(out.count("[claude on tablet]"), 2)

    def test_a_copy_ranked_below_the_cut_on_its_own_machine_is_left_out(self) -> None:
        server = self.machine("server", "alpha beta of the server alone")
        said = [f"alpha beta {'alpha ' * number}" for number in range(8)]
        self.copy_held_by(server, "alias", *said)
        for number, text in enumerate(said):
            self.corpus.write(
                self.corpus.claude / "p" / f"alias-{number}.jsonl",
                [claude_entry(text)],
            )
        for number in range(30):
            self.corpus.write(
                self.corpus.claude / "p" / f"filler-{number}.jsonl",
                [claude_entry("alpha")],
            )
        out, _, _ = self.recall("alpha beta", "--host", "server", "--limit", "1")
        self.assertNotIn("[claude on alias]", out)
        self.assertIn("of the server alone", out)

    def test_one_copy_kept_in_two_folders_is_shown_once(self) -> None:
        for name in ("tablet", "tablet-old"):
            self.said_on(self.settings.copies / name, "tablet", "zebrafish")
        self.machine("server", "zebrafish of the server")
        out, _, _ = self.recall("zebrafish", "--host", "server")
        self.assertEqual(out.count("[claude on tablet"), 1)

    def test_a_second_answer_that_fails_is_named(self) -> None:
        server = self.machine("server", "zebrafish of the server alone")
        said = ["zebrafish zebrafish"] * 4
        self.copy_held_by(server, "alias", *said)
        for number, text in enumerate(said):
            self.corpus.write(
                self.corpus.claude / "p" / f"alias-{number}.jsonl",
                [claude_entry(text)],
            )
        program = server / ".local" / "bin" / "recall"
        once = server / "asked"
        program.write_text(
            program.read_text().replace(
                "#!/bin/sh\n",
                f"#!/bin/sh\n[ -e {shlex.quote(str(once))} ] && exit 3\ntouch {shlex.quote(str(once))}\n",
            )
        )
        out, err, code = self.recall("zebrafish", "--host", "server", "--limit", "1")
        self.assertEqual(code, exits.DEGRADED_INDEX)
        self.assertIn("could not get every result", err)
        self.assertIn("No other sessions found on", out)

    def test_a_live_search_replaces_what_was_copied_from_that_machine(self) -> None:
        self.machine("laptop", "a distinctive turn from the machine itself")
        out, _, _ = self.recall("distinctive", "--host", "laptop")
        self.assertIn("from the machine itself", out)
        self.assertNotIn("from the copy", out)
        self.assertEqual(out.count(f"{THERE}.jsonl"), 1)


if __name__ == "__main__":
    unittest.main()
