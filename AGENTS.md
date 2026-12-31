# recall

- Run `./check` before a push. `./check lint` and `./check test` run one half.
- Explain code through names and structure. Never add comments or docstrings. Put the
  reason for a change in its commit message.
- recall runs with Python's standard library alone. Don't add a dependency.
- Tests build their own histories in a temporary folder. Never read a real one in a test,
  and never put a line from one in a fixture or a document.
- `src/recall/SKILL.md` is what `recall-skill install` gives to agents. Change it in the
  same commit as the command it describes.
