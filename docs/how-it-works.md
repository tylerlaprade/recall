# How it works

recall keeps one SQLite database with an FTS5 full-text index. Only your user account can
read it.

## What it reads

| Agent       | Where                                                             |
| ----------- | ----------------------------------------------------------------- |
| Claude Code | `~/.claude/projects/**/*.jsonl`                                   |
| Codex       | `~/.codex/sessions/**/*.jsonl` and `~/.codex/archived_sessions/**/*.jsonl`, and `.jsonl.zst` once compressed |
| Grok        | `~/.grok/sessions/**/chat_history.jsonl`                          |
| Antigravity | `~/.gemini/antigravity-cli/brain/*/.system_generated/logs/transcript.jsonl` |
| Muse Code   | `~/.local/share/muse/sessions/YYYY/MM/DD/*/session.jsonl`, and `subagent/*/session.jsonl` beside it |
| OpenCode    | `~/.local/share/opencode/opencode.db`                             |

It indexes what you said and what the agent answered. Each tool call gets a row of its own:
the tool's name and a short form of its input, up to 1,000 characters. A call that failed
or was denied gets a row that says so. Tool output, thinking and the context that an agent's
harness adds are left out.

## Reading only what is new

recall remembers how far it read each session, with a hash of the 4 KB before that point.
If the hash still matches, it reads only the bytes after it. If it doesn't, the file was
cut short, replaced or edited, and recall reads it again from the start.

Grok rewrites its whole file on every save, a compressed Codex file can't be read from the
middle, and OpenCode keeps its sessions in a database. recall reads those again whenever
they change.

`PARSER_VERSION` in `src/recall/index.py` records which rules a session was read with. Raise
it when a parser starts to keep or drop something, and every session is read again.

## Several agents at once

One run at a time updates the index, behind a lock beside it. A run that waits 20 seconds
for the lock says so, searches the index as it is and exits 4.

## Ranking

Results are ranked with BM25 on stemmed words, so "discussing" finds "discuss". A session
whose last message is from today gets up to 20% more weight, and that bonus halves every 30
days. `--days` and the date beside each result go by the last message too.

Chinese, Japanese and Korean text often has no spaces between words, so recall also indexes
it one character at a time and searches for the characters side by side.

## Forgetting a conversation

A conversation stays searchable after its transcript is deleted. `recall --forget` takes a
session's ID, or the folder it ran in, and removes what recall still holds: the rows in the
index and the saved copy. A conversation whose transcript is still on disk is kept, because
the next search would index it again, and `--forget` then exits 1. It works on this
computer only.

## When something is missing

A search that couldn't read everything never looks like a search that found nothing:

| Exit code | Meaning                                                              |
| --------- | -------------------------------------------------------------------- |
| 0         | Results found                                                        |
| 1         | Nothing matched                                                      |
| 2         | The command or the search was written wrong                          |
| 3         | The index couldn't be read, or recall crashed                        |
| 4         | Some sessions, or another computer, couldn't be read; stderr names them |
| 5         | `recall-read` only: the transcript was deleted                       |
