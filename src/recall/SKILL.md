---
name: recall
description: >
  Search and read past Claude Code, Codex, Grok, Antigravity, Muse Code and OpenCode
  sessions. Use whenever the answer depends on something said or done outside the current
  context: an earlier discussion, decision or promise, or another agent's session.
  Triggers on /recall.
metadata:
  homepage: https://github.com/tylerlaprade/recall
  license: MIT
---

# Search past agent sessions

`recall` searches what was said, and every tool call that was made, in all past coding
agent sessions on this machine. `recall-read` prints one of them.

```bash
recall "retry logic"                        # both words, in any form
recall '"exponential backoff"'              # the exact phrase
recall "retry AND (timeout OR backoff)"     # AND, OR, NOT
recall "back*"                              # any word that starts this way
recall "retry" --project ~/Code/api --days 7
recall "retry" --source codex               # claude, codex, grok, antigravity, muse, opencode
recall '"git push --force"' --tools-only    # only what agents ran
recall "retry" --no-tools                   # only what was said
recall --days 1                             # no query: list recent sessions
recall "retry" --host laptop                # also search another machine over SSH
```

## Read a session

Each result has a `File:` line. Pass it as it is, in quotes, because an OpenCode one
contains `#`:

```bash
recall-read --pretty "FILE"     # as text, each message cut short
recall-read "FILE"              # every message whole, as JSON
recall-read --tools "FILE"      # with each tool call
```

A long session is large. Use `--pretty` first, or filter the JSON with `jq`.

If the result came from another machine, run `recall-read` on that machine.

## Resume a session

Go to the project folder shown in the result, then use its ID:

| Tag             | Command                               |
| --------------- | ------------------------------------- |
| `[claude]`      | `claude --resume ID`                  |
| `[codex]`       | `codex resume ID`                     |
| `[grok]`        | `grok --resume ID`                    |
| `[antigravity]` | `agy --conversation ID`               |
| `[muse]`        | `muse resume ID`                      |
| `[opencode]`    | `opencode --session ID` (after the `#`) |

## Exit codes

- `0`: results found.
- `1`: nothing matched.
- `2`: the command or the search was written wrong. stderr says what to change.
- `3`: the index could not be read, or recall itself crashed. Report "unknown", never
  "nothing exists".
- `4`: some sessions or a machine could not be read, or another recall was still indexing.
  stderr says which. A missing
  result does not mean that nothing exists.
- `5`: `recall-read` only. The transcript was deleted. The session did happen: `recall`
  still finds it, and the message names the file its text is saved in.

## Good to know

- A tool call is searchable by its tool name and a short form of its input: the command,
  the path, the prompt or the message. A failed call has a row that says `error` or
  `denied`. Tool output is not indexed.
- Antigravity records no project folder, so `--project` leaves its sessions out.
- A word with punctuation, such as `claude-code`, is searched as a phrase.
- Every double quote and every grouping parenthesis needs its pair.
- Symbols are ignored: `a & b` finds the same sessions as `a b`.
- `NOT` goes between two searches, as in `retry NOT timeout`. It can't come first.
- `recall --forget ID` removes what recall still holds of a deleted session, for good. Give
  a folder instead to remove every deleted session that ran there. Run it only when the
  user asks.
- `recall --paths` prints every place recall reads from and writes to.
