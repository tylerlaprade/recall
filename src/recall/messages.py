from __future__ import annotations

from recall.values import JSONValue, compact_json, json_object, json_text

Message = tuple[str, str]


TEXT_BLOCK_TYPES = {"text", "input_text", "output_text"}


CONVERSATION_ROLES = ("user", "assistant")


def extract_text(content: JSONValue, markers: tuple[str, ...] = ()) -> str:
    if isinstance(content, str):
        return "" if content.lstrip().startswith(markers) else content
    if isinstance(content, list):
        parts = [
            json_text(block.get("text", ""))
            for block in content
            if isinstance(block, dict) and block.get("type", "") in TEXT_BLOCK_TYPES
        ]
        return "\n".join(
            part
            for part in parts
            if part != "" and not part.lstrip().startswith(markers)
        )
    return ""


def turn_role(entry_type: JSONValue) -> str | None:
    if entry_type in ("user", "human"):
        return "user"
    if entry_type == "assistant":
        return "assistant"
    return None


def turn_message(
    role: JSONValue, content: JSONValue, harness_markers: tuple[str, ...] = ()
) -> Message | None:
    if not isinstance(role, str) or role not in CONVERSATION_ROLES:
        return None
    text = extract_text(content, harness_markers if role == "user" else ())
    return (role, text) if text.strip() != "" else None


TOOL_ROLE = "tool"


MAX_TOOL_ROW_CHARS = 1000


TOOL_FIELDS: dict[str, tuple[str, ...]] = {
    "Bash": ("command",),
    "Read": ("file_path",),
    "Edit": ("file_path",),
    "MultiEdit": ("file_path",),
    "Write": ("file_path",),
    "NotebookEdit": ("notebook_path",),
    "SendMessage": ("to", "summary", "message"),
    "Agent": ("subagent_type", "description", "prompt"),
    "Task": ("subagent_type", "description", "prompt"),
    "Skill": ("skill", "args"),
    "AskUserQuestion": ("questions",),
    "shell": ("command",),
    "shell_command": ("command",),
    "exec_command": ("cmd",),
    "local_shell_call": ("command",),
    "CommandExecution": ("command",),
    "FileChange": ("paths",),
    "ImageView": ("path",),
    "run_terminal_command": ("command",),
    "read_file": ("target_file", "Path", "path"),
    "search_replace": ("file_path",),
    "write": ("file_path", "filePath"),
    "bash": ("command",),
    "read": ("filePath",),
    "edit": ("filePath",),
    "run_command": ("CommandLine",),
    "view_file": ("AbsolutePath",),
    "write_to_file": ("TargetFile",),
}


MAX_FIELD_CHARS = {"prompt": 500}


def field_text(field: str, value: JSONValue) -> str:
    if isinstance(value, str):
        text = value
    elif isinstance(value, list) and field == "questions":
        text = "\n".join(
            json_text(json_object(question).get("question")) for question in value
        )
    elif isinstance(value, list) and all(isinstance(word, str) for word in value):
        text = " ".join(json_text(word) for word in value)
    else:
        text = compact_json(value)
    return text[: MAX_FIELD_CHARS.get(field, MAX_TOOL_ROW_CHARS)]


def tool_call_row(name: str, tool_input: JSONValue) -> Message:
    fields = json_object(tool_input)
    kept = [
        field_text(field, fields[field])
        for field in TOOL_FIELDS.get(name, ())
        if field in fields
    ]
    if len(kept) > 0:
        detail = "\n".join(kept)
    elif isinstance(tool_input, str):
        detail = tool_input
    elif tool_input in (None, {}, []):
        detail = ""
    else:
        detail = compact_json(tool_input)
    text = f"{name}: {detail}" if detail != "" else name
    return TOOL_ROLE, text[:MAX_TOOL_ROW_CHARS]


def outcome_row(name: str, outcome: str) -> Message:
    return TOOL_ROLE, f"{name} {outcome}".strip()
