from __future__ import annotations

import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from typing import override

from recall.skill import run, skill_text


class Skill(unittest.TestCase):
    home: Path
    claude: Path
    agents: Path

    @override
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.home = Path(folder.name)
        self.claude = self.home / ".claude" / "skills" / "recall"
        self.agents = self.home / ".agents" / "skills" / "recall"

    def skill(self, action: str, **environ: str) -> tuple[int, str]:
        out, err = StringIO(), StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = run([action], self.home, environ)
        return code, err.getvalue()

    def test_install_teaches_the_agents_that_are_here(self) -> None:
        self.assertEqual(self.skill("install"), (0, ""))
        self.assertEqual((self.agents / "SKILL.md").read_text(), skill_text())
        self.assertFalse(self.claude.exists())
        (self.home / ".claude").mkdir()
        self.assertEqual(self.skill("install"), (0, ""))
        self.assertEqual((self.claude / "SKILL.md").read_text(), skill_text())

    def test_a_moved_claude_folder_is_followed(self) -> None:
        moved = self.home / "moved"
        moved.mkdir()
        self.skill("install", CLAUDE_CONFIG_DIR=str(moved))
        self.assertTrue((moved / "skills" / "recall" / "SKILL.md").exists())

    def test_uninstall_removes_only_what_install_wrote(self) -> None:
        (self.home / ".claude").mkdir()
        self.skill("install")
        (self.agents / "mine.md").write_text("Sam's own file")
        self.assertEqual(self.skill("uninstall"), (0, ""))
        self.assertFalse(self.claude.exists())
        self.assertEqual([each.name for each in self.agents.iterdir()], ["mine.md"])
        self.assertEqual(self.skill("uninstall"), (0, ""))

    def test_someone_elses_recall_skill_is_left_alone(self) -> None:
        self.agents.mkdir(parents=True)
        (self.agents / "SKILL.md").write_text("Sam's own recall skill")
        for action in ("install", "uninstall"):
            with self.subTest(action=action):
                code, err = self.skill(action)
                self.assertEqual(code, 1)
                self.assertIn(f"Left {self.agents} alone", err)
                self.assertEqual(
                    (self.agents / "SKILL.md").read_text(), "Sam's own recall skill"
                )

    def test_a_linked_skill_folder_is_left_alone(self) -> None:
        elsewhere = self.home / "elsewhere"
        elsewhere.mkdir()
        (elsewhere / "SKILL.md").write_text(skill_text())
        self.agents.parent.mkdir(parents=True)
        self.agents.symlink_to(elsewhere)
        for action in ("install", "uninstall"):
            self.assertEqual(self.skill(action)[0], 1)
        self.assertEqual((elsewhere / "SKILL.md").read_text(), skill_text())


if __name__ == "__main__":
    unittest.main()
