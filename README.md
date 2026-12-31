# recall

recall searches everything you and your coding agents have said and done, across
Claude Code, Codex, Grok, Antigravity, Muse Code and OpenCode.

Every new session starts without knowing what the last one learned. Say Codex spent an
afternoon finding out why your API took ten minutes to recover from a restart. A week
later you ask Claude to clean up the same code, and it's about to delete the odd-looking
line that fixed it. The reason is in a conversation Claude has never seen.

With recall, Claude can look it up:

```console
$ recall "retry jitter"
Found 1 sessions (index: 2 sessions, 3 messages):

[1] 2026-12-22 | 019b46aa-11f | api [codex]
    /home/sam/api
    ID: 019b46aa-11f0-7c52-9d1e-3f5b0c7a2e64
    File: /home/sam/.codex/sessions/2026/12/22/rollout-2026-12-22T14-00-00-019b46aa-11f0-7c52-9d1e-3f5b0c7a2e64.jsonl
    > ...I added random **jitter** to the **retry** delay. It looks like a bug, but don't take it out.
```

You can run the same search yourself, read the whole conversation with `recall-read`, or
pick it up where it stopped with `codex resume` and the ID.

## Install

You need macOS or Linux, and [uv](https://docs.astral.sh/uv/getting-started/installation/),
which also gets Python 3.14 if you don't have it.

```sh
uv tool install git+https://github.com/tylerlaprade/recall
recall-skill install
```

The second command adds a skill that teaches your agents when and how to search. Start a
new session and ask it something like "find where we fixed the retries."

Your history stays on your computer. The first search reads every session you have, so it
takes the longest. After that, recall reads only what's new.

## Search

```sh
recall "retry backoff"                       # both words, in any form
recall '"exponential backoff"'               # the exact phrase
recall "retry AND (timeout OR backoff)"      # AND, OR and NOT
recall "retry" --project ~/api --days 7      # one project, the last week
recall '"git push --force"' --tools-only     # what your agents ran, not what they said
recall --days 1                              # everything from the last day
```

Recent sessions rank a little higher than old ones. `recall --help` lists the rest.

To read a session, give `recall-read` the `File:` line from a result:

```sh
recall-read --pretty "/home/sam/.codex/sessions/2026/12/22/rollout-….jsonl"
```

recall indexes the messages and a short form of each tool call, such as the command or the
file path. It leaves out what the tools printed.

## Deleted conversations

Claude Code deletes old transcripts, after 30 days unless you change it. recall keeps
finding the ones it has already read. It also saves the text of each one as a Markdown file
in `~/.local/share/recall/gone`.

## Your other computers

Install recall on each one, and make sure `ssh laptop` connects without asking for a
password. Then search it along with this one:

```sh
recall "retry jitter" --host laptop
```

To search a computer every time, list it in `~/.config/recall/config.toml`:

```toml
[hosts.laptop]
always = true
```

You can also keep a copy of a computer's history, so you can search it while that computer
is asleep. Give each one a folder laid out like its home folder:

```sh
mkdir -p ~/.local/share/recall/hosts/laptop
rsync -aR laptop:./.claude/projects laptop:./.codex/sessions ~/.local/share/recall/hosts/laptop/
```

[Settings](docs/settings.md) covers the rest of the config file.

## Uninstall

```sh
recall-skill uninstall
uv tool uninstall recall
```

Your index and the saved copies of deleted conversations stay in `~/.local/share/recall`.
Delete that folder if you don't want them.

## Credit

This started as a fork of [Arjun's recall](https://github.com/arjunkmrm/recall), and the
idea and the first version are his. Use his if you also want to search Pi, or if you want
a skill you can add with `npx`. [The changelog](CHANGELOG.md) says what has changed here
since, and [how it works](docs/how-it-works.md) explains the index.

## License

MIT. See [LICENSE](LICENSE).
