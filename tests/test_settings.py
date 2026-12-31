from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import TYPE_CHECKING, override

from support import Corpus, run_cli

from recall.settings import SSH, Host, SettingsError, settings_from, this_hostname

if TYPE_CHECKING:
    from recall.settings import Settings


class SettingsCase(unittest.TestCase):
    home: Path

    @override
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.home = Path(folder.name)

    def settings(self, config: str | None = None, **environ: str) -> Settings:
        path = self.home / "config.toml"
        if config is not None:
            path.write_text(config, encoding="utf-8")
        return settings_from(path, self.home, environ)


class Defaults(SettingsCase):
    def test_without_a_config_file_everything_sits_in_the_usual_places(self) -> None:
        settings = self.settings()
        data = self.home / ".local" / "share"
        self.assertEqual(settings.index, data / "recall" / "index.db")
        self.assertEqual(settings.gone, data / "recall" / "gone")
        self.assertEqual(settings.copies, data / "recall" / "hosts")
        self.assertEqual(settings.roots.claude, self.home / ".claude" / "projects")
        self.assertEqual(settings.roots.codex, self.home / ".codex" / "sessions")
        self.assertEqual(settings.roots.opencode_db, data / "opencode" / "opencode.db")
        self.assertEqual(settings.hosts, ())
        self.assertEqual(settings.notes, {})
        self.assertEqual(settings.remote_shell, SSH)
        self.assertEqual(settings.hostname, this_hostname())

    def test_the_agents_own_folder_variables_are_followed(self) -> None:
        settings = self.settings(
            CLAUDE_CONFIG_DIR="/moved/claude",
            CODEX_HOME="/moved/codex",
            XDG_DATA_HOME="/moved/data",
        )
        self.assertEqual(settings.roots.claude, Path("/moved/claude/projects"))
        self.assertEqual(settings.roots.codex, Path("/moved/codex/sessions"))
        self.assertEqual(settings.roots.muse, Path("/moved/data/muse/sessions"))
        self.assertEqual(settings.index, Path("/moved/data/recall/index.db"))

    def test_an_empty_or_relative_variable_is_ignored(self) -> None:
        settings = self.settings(CODEX_HOME="", XDG_DATA_HOME="data")
        self.assertEqual(settings.roots.codex, self.home / ".codex" / "sessions")
        self.assertEqual(
            settings.index, self.home / ".local" / "share" / "recall" / "index.db"
        )


class ConfigFile(SettingsCase):
    def test_every_setting_is_read(self) -> None:
        settings = self.settings(
            """
            index = "~/.recall.db"
            gone = "/kept/gone"
            copies = "~/copies"
            remote_shell = ["other", "{host}", "{command}"]

            [notes]
            ENDED = "~/ended"

            [hosts.server]
            hostname = "build-box"
            always = true

            [hosts.laptop]
            """
        )
        self.assertEqual(settings.index, self.home / ".recall.db")
        self.assertEqual(settings.gone, Path("/kept/gone"))
        self.assertEqual(settings.copies, self.home / "copies")
        self.assertEqual(settings.remote_shell, ("other", "{host}", "{command}"))
        self.assertEqual(settings.notes, {"ENDED": self.home / "ended"})
        self.assertEqual(
            settings.hosts, (Host("server", "build-box", always=True), Host("laptop"))
        )

    def test_a_mistake_is_named_instead_of_ignored(self) -> None:
        for config, message in (
            ('indx = "~/a.db"', "unknown setting: indx"),
            ("index = 3", "index must be a str, not 3"),
            ('index = "a.db"', "index must start with / or ~/"),
            ("[hosts.server]\nalways = 1", "always must be a bool"),
            ("[hosts.server]\nport = 22", "unknown setting in hosts.server: port"),
            ("[hosts]\nserver = 1", "hosts.server must be a table"),
            ('remote_shell = ["ssh", "{host}"]', "{command} as one of them"),
            ('remote_shell = "ssh"', "remote_shell must be a list of words"),
        ):
            with (
                self.subTest(config=config),
                self.assertRaises(SettingsError) as raised,
            ):
                self.settings(config)
            self.assertIn(message, str(raised.exception))


class Paths(SettingsCase):
    def test_paths_names_every_place_and_creates_nothing(self) -> None:
        corpus = Corpus(self.home / "corpus")
        index = self.home / "index.db"
        out, _, code = run_cli(corpus, index, "--paths")
        self.assertEqual(code, 0)
        self.assertIn(f'"index": "{index}"', out)
        self.assertIn(f'"claude": "{corpus.claude}"', out)
        self.assertFalse(index.exists())


if __name__ == "__main__":
    unittest.main()
