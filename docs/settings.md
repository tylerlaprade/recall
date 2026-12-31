# Settings

recall needs no config file. To change something, write `~/.config/recall/config.toml`, or
put the full path of another file in `RECALL_CONFIG`. A setting recall doesn't know is an error, so a typo
can't go unnoticed. `recall --paths` prints every place recall reads from and writes to.

```toml
index = "~/.local/share/recall/index.db"
gone = "~/.local/share/recall/gone"
copies = "~/.local/share/recall/hosts"
remote_shell = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "{host}", "{command}"]

[notes]
ENDED = "~/ended"

[hosts.server]
hostname = "build-box"
always = true

[hosts.laptop]
```

- `index`: the search index.
- `gone`: where recall saves conversations whose transcripts were deleted.
- `copies`: copies of other computers' histories, one folder for each computer, laid out
  like its home folder. A copy shows as `[claude on laptop]`. With `--host`, a copy is left
  out when the search also finds that conversation in a computer's own history. It still
  shows when its computer can't be reached or no longer has the conversation.
- `remote_shell`: how to run a command on another computer. recall replaces `{host}` with
  the name you gave to `--host`, and `{command}` with one shell command.
- `[notes]`: folders of notes about sessions. A file named after a session's ID appears
  under that session in the results, after the label. With the example above, the text of
  `~/ended/5c1f7a52-8a0e-4c0b-9b57-2f6f5a1f0d11` shows as `ENDED: …`.
- `[hosts.NAME]`: a computer that `--host all` searches. With `always = true`, a plain
  search includes it too. Give its `hostname` if you share one config file among your
  computers, so that computer doesn't search itself.

recall follows `CLAUDE_CONFIG_DIR`, `CODEX_HOME`, `XDG_CONFIG_HOME` and `XDG_DATA_HOME`
when they hold absolute paths.

## Coming from another recall

Arjun's recall keeps its index at `~/.recall.db`. This one starts its own index and doesn't
touch that file.
