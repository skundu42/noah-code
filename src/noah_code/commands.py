"""Slash-command and host command helpers."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from noah_code.custom_commands import CustomCommand


@dataclass(frozen=True)
class CommandSpec:
    name: str
    description: str
    usage: str | None = None

    @property
    def invocation(self) -> str:
        return f"/{self.usage or self.name}"


@dataclass(frozen=True)
class CommandSuggestion:
    invocation: str
    description: str
    category: str = "Other"


BUILTIN_COMMANDS: list[CommandSpec] = [
    CommandSpec("help", "Show available commands"),
    CommandSpec("config", "Show every resolved setting or one path", "config [PATH]"),
    CommandSpec("theme", "Show or switch the interface theme", "theme [NAME]"),
    CommandSpec("animations", "Enable or disable interface motion", "animations [on|off]"),
    CommandSpec("mode", "Show or switch the active mode", "mode [build|plan]"),
    CommandSpec(
        "model",
        "Configure a provider or switch this session's model",
        "model [MODEL | --global MODEL]",
    ),
    CommandSpec(
        "reasoning",
        "Show, cycle, or set reasoning effort for compatible models",
        "reasoning [cycle | EFFORT | --global EFFORT]",
    ),
    CommandSpec(
        "providers",
        "Search and configure API providers",
        "providers [use PROVIDER MODEL]",
    ),
    CommandSpec("session", "Show current session"),
    CommandSpec("sessions", "List or switch sessions", "sessions [SESSION_ID]"),
    CommandSpec("new", "Start a new session"),
    CommandSpec(
        "worktree",
        "Create, list, or remove an isolated git worktree session",
        "worktree [create|list|remove]",
    ),
    CommandSpec(
        "pr",
        "List, view, create, push, checkout, or comment on a GitHub pull request",
        "pr [list|view|create|push|checkout|comment]",
    ),
    CommandSpec("plan", "Show or clear the pinned plan file", "plan [clear]"),
    CommandSpec(
        "memory",
        "Show, save, forget, or clear project conventions",
        "memory [save|forget|clear]",
    ),
    CommandSpec(
        "resume",
        "Choose from the last 3 chats in this repo to pick up where you left off",
        "resume [1|2|3|SESSION_ID]",
    ),
    CommandSpec("continue", "Choose from the latest ten workspace sessions"),
    CommandSpec("compact", "Trigger history summarization"),
    CommandSpec("todos", "Show todo list"),
    CommandSpec("status", "Show mode/model/session/context"),
    CommandSpec("context", "Inspect files, instructions, memory, and attachments in context"),
    CommandSpec("health", "Show durable runtime health"),
    CommandSpec("checkpoints", "List or restore rolling Git worktree checkpoints", "checkpoints [restore REF]"),
    CommandSpec("tokens", "Show token, cache, cost, and latency usage"),
    CommandSpec(
        "efficiency",
        "Show or switch the token/latency profile",
        "efficiency [fast|balanced|deep]",
    ),
    CommandSpec("diff", "Review staged and unstaged changes"),
    CommandSpec(
        "undo",
        "Undo last turn (or --checkpoint / --conversation)",
        "undo [--checkpoint|--conversation]",
    ),
    CommandSpec("redo", "Redo last undone turn"),
    CommandSpec("agents", "List built-in and markdown subagents"),
    CommandSpec("tasks", "Inspect, cancel, or continue a persistent child task",
                "tasks [ID | cancel ID | follow ID PROMPT]"),
    CommandSpec(
        "team",
        "Launch a coordinated build, review, or investigation team",
        "team [build|review|investigate] [OBJECTIVE]",
    ),
    CommandSpec("work", "Show live agent, terminal, and background-job work"),
    CommandSpec("timeline", "Inspect message timeline, jump, fork, or restore checkpoints"),
    CommandSpec("queue", "Inspect and manage queued prompts and attachments"),
    CommandSpec("terminals", "List persistent terminal sessions"),
    CommandSpec("attach", "Attach a workspace file or image to the next turn", "attach [PATH]"),
    CommandSpec("skills", "Search skills or add a compatible skill folder", "skills [add PATH]"),
    CommandSpec("mcp", "Search, connect, or add MCP servers", "mcp [connect|add]"),
    CommandSpec("trace", "Show tracing destination"),
    CommandSpec("fork", "Fork the session at HEAD or a specific turn", "fork [TURN]"),
    CommandSpec(
        "export",
        "Export the current session to Markdown or JSON",
        "export [md|json] [PATH]",
    ),
    CommandSpec(
        "stash",
        "Save, list, apply, pop, or drop prompt drafts",
        "stash [push|pop|list|apply|drop]",
    ),
    CommandSpec(
        "detach",
        "Detach from the background daemon session without cancelling active work",
    ),
    CommandSpec("update", "Check for and install Noah Code updates (alias: /upgrade)"),
    CommandSpec("exit", "Exit Noah Code"),
]


COMMAND_ALIASES: dict[str, str] = {
    "upgrade": "update",
}


_COMMAND_CATEGORIES = {
    "help": "General",
    "config": "Settings",
    "theme": "Settings",
    "animations": "Settings",
    "mode": "Agent",
    "model": "Model",
    "reasoning": "Model",
    "providers": "Model",
    "efficiency": "Model",
    "session": "Session",
    "sessions": "Session",
    "new": "Session",
    "resume": "Session",
    "continue": "Session",
    "compact": "Session",
    "worktree": "Git",
    "pr": "Git",
    "diff": "Git",
    "undo": "Git",
    "redo": "Git",
    "checkpoints": "Git",
    "plan": "Project",
    "memory": "Project",
    "todos": "Project",
    "attach": "Project",
    "status": "Runtime",
    "context": "Runtime",
    "health": "Runtime",
    "tokens": "Runtime",
    "trace": "Runtime",
    "agents": "Work",
    "tasks": "Work",
    "team": "Work",
    "work": "Work",
    "timeline": "Work",
    "queue": "Work",
    "terminals": "Work",
    "skills": "Extensions",
    "mcp": "Extensions",
    "fork": "Session",
    "export": "Session",
    "stash": "Project",
    "detach": "Session",
    "update": "General",
    "exit": "General",
}


_SECRET_CONFIG_KEYS = frozenset(
    {
        "access_key",
        "api_key",
        "auth",
        "authorization",
        "cookie",
        "credential",
        "credentials",
        "password",
        "passphrase",
        "private_key",
        "secret",
        "secret_key",
        "set_cookie",
        "token",
    }
)
_SECRET_CONFIG_CONTAINERS = frozenset({"env", "headers"})


def _config_mapping(config: Any) -> dict[str, Any]:
    if hasattr(config, "model_dump"):
        value = config.model_dump(mode="json")
    elif isinstance(config, dict):
        value = config
    else:
        raise TypeError("config must be a Pydantic model or mapping")
    if not isinstance(value, dict):
        raise TypeError("config did not resolve to a mapping")
    return value


def _normalized_config_key(key: str) -> str:
    # MCP/provider configuration is open-ended and commonly mixes snake_case,
    # kebab-case, and camelCase. Normalize all three before classifying keys.
    value = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", key)
    value = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", value)
    return "_".join(part for part in value.lower().replace("-", "_").split("_") if part)


def _is_secret_config_path(path: tuple[str, ...]) -> bool:
    normalized = tuple(_normalized_config_key(part) for part in path)
    if any(part in _SECRET_CONFIG_CONTAINERS for part in normalized):
        return True
    for part in normalized:
        if part.endswith("_env"):
            # Configuration commonly stores an environment variable's name
            # rather than its value (for example api_key_env).
            continue
        if part in _SECRET_CONFIG_KEYS or part.endswith(
            (
                "_api_key",
                "_access_key",
                "_auth",
                "_authorization",
                "_credential",
                "_credentials",
                "_passphrase",
                "_password",
                "_private_key",
                "_secret",
                "_secret_key",
                "_cookie",
                "_set_cookie",
                "_token",
            )
        ):
            return True
    return False


def _redact_config(value: Any, path: tuple[str, ...] = ()) -> Any:
    if isinstance(value, dict):
        return {str(key): _redact_config(child, (*path, str(key))) for key, child in value.items()}
    if isinstance(value, list):
        return [_redact_config(child, path) for child in value]
    if isinstance(value, tuple):
        return [_redact_config(child, path) for child in value]
    if _is_secret_config_path(path):
        return "***"
    if isinstance(value, str):
        from noah_code.redaction import (
            _BEARER_SECRET,
            _PREFIXED_SECRET,
            _URL_CREDENTIALS,
            _redact_named_secret,
        )

        scrubbed = _URL_CREDENTIALS.sub(r"\g<scheme>***@", value)
        scrubbed = _BEARER_SECRET.sub(_redact_named_secret, scrubbed)
        scrubbed = _PREFIXED_SECRET.sub(_redact_named_secret, scrubbed)
        return scrubbed
    return value


def redacted_config(config: Any) -> dict[str, Any]:
    """Return a JSON-safe config mapping with credentials recursively masked."""

    return _redact_config(_config_mapping(config))


def config_json(config: Any, *, indent: int = 2) -> str:
    """Serialize resolved configuration without exposing credential values."""

    return json.dumps(redacted_config(config), ensure_ascii=False, indent=indent)


def _flatten_config(value: Any, prefix: str = "") -> list[tuple[str, Any]]:
    if isinstance(value, dict) and value:
        rows: list[tuple[str, Any]] = []
        for key, child in value.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            rows.extend(_flatten_config(child, path))
        return rows
    return [(prefix, value)]


def config_entries(config: Any, path: str = "") -> list[tuple[str, str]]:
    """Return redacted leaf settings, optionally scoped to a dotted path."""

    rows = _flatten_config(redacted_config(config))
    query = path.strip().lower().strip(".")
    if query:
        rows = [
            (key, value)
            for key, value in rows
            if key.lower() == query or key.lower().startswith(f"{query}.")
        ]
    return [(key, json.dumps(value, ensure_ascii=False, sort_keys=True)) for key, value in rows]


def config_text(config: Any, path: str = "") -> str:
    rows = config_entries(config, path)
    if not rows:
        raise KeyError(path)
    width = max(len(key) for key, _value in rows)
    title = (
        f"Resolved configuration ({path.strip()}):" if path.strip() else "Resolved configuration:"
    )
    return "\n".join([title, "", *(f"  {key:<{width}}  {value}" for key, value in rows)])


def all_command_suggestions(
    custom: dict[str, CustomCommand] | None = None,
) -> list[CommandSuggestion]:
    suggestions = [
        CommandSuggestion(
            command.invocation,
            command.description,
            _COMMAND_CATEGORIES.get(command.name, "Other"),
        )
        for command in BUILTIN_COMMANDS
    ]
    if custom:
        reserved = {command.name for command in BUILTIN_COMMANDS} | set(COMMAND_ALIASES)
        suggestions.extend(
            CommandSuggestion(f"/{name} [ARGS]", command.description, "Custom")
            for name, command in sorted(custom.items())
            if name not in reserved
        )
    return suggestions


def config_command_suggestions(config: Any) -> list[CommandSuggestion]:
    suggestions = []
    for path, value in config_entries(config):
        display_value = value if len(value) <= 80 else f"{value[:77]}…"
        suggestions.append(
            CommandSuggestion(f"/config {path}", f"current: {display_value}", "Settings")
        )
    return suggestions


def help_text(custom: dict[str, CustomCommand] | None = None) -> str:
    lines = ["Noah Code commands:", ""]
    lines.extend(f"  {cmd.invocation:<38} {cmd.description}" for cmd in BUILTIN_COMMANDS)
    if custom:
        reserved = {command.name for command in BUILTIN_COMMANDS} | set(COMMAND_ALIASES)
        visible_custom = [
            (name, command)
            for name, command in sorted(custom.items())
            if name not in reserved
        ]
    else:
        visible_custom = []
    if visible_custom:
        for name, c in visible_custom:
            lines.append(f"  /{name + ' [ARGS]':<37} {c.description}")
    lines.append("")
    lines.append(
        "File-journal undo only covers WorkspaceTools edits, not arbitrary shell mutations."
    )
    return "\n".join(lines)


def parse_slash(text: str) -> tuple[str, str] | None:
    stripped = text.strip()
    if not stripped.startswith("/"):
        return None
    body = stripped[1:]
    if not body:
        return None
    parts = body.split(maxsplit=1)
    return parts[0].lower(), parts[1].strip() if len(parts) > 1 else ""
