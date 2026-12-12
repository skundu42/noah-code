"""Normalize CodeAct prose replies, recover non-FC tool calls, and handle truncation."""

from __future__ import annotations

import ast
import inspect
import json
import keyword
import re
from collections.abc import Collection, Mapping
from typing import Any
from uuid import uuid4

from nooa.llm_types import AssistantReasoning, AssistantText, LLMResponse, ToolCall
from nooa.unifiedllm.unifiedllm import UnifiedLLM

from noah_code import nooa_compat
from noah_code.tool_contracts import INTERACTION_PATHS

_RECOVERY_HEADER = "[Noah host recovery notice; not model output]"

# Exposed Noah skill roots that a model can call via ``self.<root>.<method>(...)``.
# Include ``proc`` as a common weak-model alias for ``processes``.
_AGENT_SKILL_ROOTS: frozenset[str] = frozenset(
    {
        "ws",
        "git",
        "github",
        "proc",
        "processes",
        "lsp",
        "browse",
        "computer",
        "web",
        "task",
        "tools",
        "todos",
        "plan",
        "memory",
        "ask",
        "media",
        "skills",
    }
)

# Canonical allowlisted callable skill paths mirroring _PermissionSandboxedExecutor._EXACT_PATHS
# (excluding scalar value attributes like ``mode`` and ``workspace_root``).
_KNOWN_NESTED_SKILL_PATHS: frozenset[tuple[str, ...]] = frozenset(
    {
        ("git", "diff"),
        ("git", "log"),
        ("git", "status"),
        ("github", "list"),
        ("github", "view"),
        ("github", "create"),
        ("github", "push"),
        ("github", "checkout"),
        ("github", "comment"),
        ("plan", "read"),
        ("plan", "write"),
        ("plan", "enter"),
        ("plan", "exit_to_build"),
        ("memory", "list"),
        ("memory", "save"),
        ("memory", "forget"),
        ("message",),
        ("tools", "list"),
        ("tools", "help"),
        ("tools", "search"),
        ("ws", "edit"),
        ("ws", "inspect"),
        ("ws", "checks"),
        ("ws", "apply_patch"),
        ("ws", "apply_unified_diff"),
        ("ws", "list"),
        ("ws", "list_files"),
        ("ws", "read"),
        ("ws", "read_output"),
        ("ws", "replace"),
        ("ws", "run"),
        ("ws", "search"),
        ("ws", "write"),
        ("ws", "write_file"),
        ("lsp", "call_hierarchy"),
        ("lsp", "changed_symbols"),
        ("lsp", "code_actions"),
        ("lsp", "definition"),
        ("lsp", "diagnostics"),
        ("lsp", "document_symbols"),
        ("lsp", "hover"),
        ("lsp", "implementation"),
        ("lsp", "incoming_calls"),
        ("lsp", "outgoing_calls"),
        ("lsp", "references"),
        ("lsp", "rename_apply"),
        ("lsp", "rename_preview"),
        ("lsp", "repository_map"),
        ("lsp", "status"),
        ("lsp", "type_definition"),
        ("lsp", "workspace_symbols"),
        ("media", "consume"),
        ("media", "pending"),
        ("ask", "question"),
        ("ask", "questions"),
        *INTERACTION_PATHS,
        ("web", "fetch"),
        ("web", "search"),
        ("task", "list"),
        ("task", "run"),
        ("task", "run_many"),
        ("task", "collaborate"),
        ("task", "orchestrate"),
        ("task", "team"),
        ("task", "start"),
        ("task", "follow_up"),
        ("task", "status"),
        ("task", "wait"),
        ("task", "cancel"),
        ("task", "diff"),
        ("task", "apply"),
        ("task", "cleanup"),
        ("skills", "list_skills"),
        ("skills", "activate"),
        ("processes", "input"),
        ("processes", "open_terminal"),
        ("processes", "terminal_run"),
        ("processes", "terminal_status"),
        ("processes", "close_terminal"),
        ("processes", "logs"),
        ("processes", "start"),
        ("processes", "status"),
        ("processes", "stop"),
        *(
            ("todos", name)
            for name in (
                "add",
                "get",
                "done",
                "complete",
                "reopen",
                "remove",
                "clear",
                "clear_done",
                "update",
                "activate",
                "deactivate",
                "active",
                "add_dep",
                "remove_dep",
                "set_var",
                "del_var",
                "get_var",
                "comment",
                "comments",
                "list_todos",
                "status",
                "to_dict",
                "from_dict",
            )
        ),
    }
)

# Synchronous skill roots/paths (everything else in _KNOWN_NESTED_SKILL_PATHS is async).
_SYNC_SKILL_ROOTS: frozenset[str] = frozenset({"tools", "todos", "skills", "media"})
_SYNC_SKILL_PATHS: frozenset[tuple[str, ...]] = frozenset(
    {
        ("message",),
        ("task", "list"),
        ("task", "status"),
    }
)

_FENCED_BLOCK_RE = re.compile(
    r"```([A-Za-z0-9_.+-]*)[ \t]*\r?\n(.*?)```",
    re.DOTALL,
)
_XML_TOOL_CALL_RE = re.compile(
    r"<(?:tool_call|function_call)\b[^>]*>(.*?)</(?:tool_call|function_call)>",
    re.DOTALL | re.IGNORECASE,
)
_XML_QWEN_FUNCTION_RE = re.compile(
    r"<function=([A-Za-z0-9_.-]+)>(.*?)</function>",
    re.DOTALL | re.IGNORECASE,
)
_XML_QWEN_PARAM_RE = re.compile(
    r"<parameter=([A-Za-z0-9_.-]+)>(.*?)</parameter>",
    re.DOTALL | re.IGNORECASE,
)
_XML_INVOKE_RE = re.compile(
    r"""<invoke\b[^>]*\bname\s*=\s*["']([^"']+)["'][^>]*>(.*?)</invoke>""",
    re.DOTALL | re.IGNORECASE,
)
_XML_PARAM_RE = re.compile(
    r"""<(?:parameter|arg)\b[^>]*\bname\s*=\s*["']([^"']+)["'][^>]*>(.*?)</(?:parameter|arg)>""",
    re.DOTALL | re.IGNORECASE,
)

_DIRECT_XML_TOOL_NAMES: tuple[str, ...] = (
    "execute_python",
    "read_file",
    "view_file",
    "edit_file",
    "str_replace",
    "write_file",
    "create_file",
    "bash",
    "run_command",
    "run_shell_command",
    "grep",
    "glob",
    "list_files",
    "apply_patch",
    "web_fetch",
    "web_search",
    "ws.read",
    "ws.edit",
    "ws.write",
    "ws.write_file",
    "ws.replace",
    "ws.run",
    "ws.search",
    "ws.list",
    "ws.inspect",
    "ws.apply_patch",
    "ws.apply_unified_diff",
    "ws_read",
    "ws_edit",
    "ws_write",
    "ws_run",
    "ws_search",
    "ws_list",
    "ws_checks",
    "tool_search",
    "git.status",
    "git.diff",
    "git.log",
    "git_status",
    "git_diff",
    "git_log",
)
_DIRECT_XML_TOOL_RE = re.compile(
    r"<("
    + "|".join(re.escape(name) for name in _DIRECT_XML_TOOL_NAMES)
    + r")\b[^>]*>(.*?)</\1>",
    re.DOTALL | re.IGNORECASE,
)
_XML_CHILD_TAG_RE = re.compile(
    r"<([A-Za-z_][A-Za-z0-9_-]*)>(.*?)</\1>",
    re.DOTALL,
)

_PYTHON_FENCE_LANGS: frozenset[str] = frozenset({"", "py", "python", "python3"})
_JSON_FENCE_LANGS: frozenset[str] = frozenset({"", "json", "tool_call", "tool-call"})


def _codeact_session(tools: Any) -> bool:
    return any(getattr(tool, "name", "") == "execute_python" for tool in tools or [])


def _reply_text(response: Any) -> str:
    content = getattr(response, "content", "")
    if content is None or hasattr(content, "model_dump"):
        return ""
    return str(content).strip()


def _reasoning_parts(response: Any) -> tuple[AssistantReasoning, ...]:
    parts = getattr(response, "parts", None)
    if isinstance(parts, tuple | list):
        kept = tuple(part for part in parts if isinstance(part, AssistantReasoning))
        if kept:
            return kept
    reasoning = getattr(response, "reasoning", None)
    if isinstance(reasoning, str) and reasoning:
        return (AssistantReasoning(text=reasoning),)
    return ()


def _first_str(
    args: Mapping[str, Any],
    *keys: str,
    allow_empty: bool = False,
) -> str | None:
    for key in keys:
        value = args.get(key)
        if isinstance(value, str) and (allow_empty or value != ""):
            return value
    return None


def _coerce_lines_arg(args: Mapping[str, Any]) -> tuple[int, int] | int | None:
    raw = args.get("lines")
    if isinstance(raw, int) and not isinstance(raw, bool):
        return raw
    if (
        isinstance(raw, list | tuple)
        and len(raw) == 2
        and all(isinstance(v, int) and not isinstance(v, bool) for v in raw)
    ):
        return (int(raw[0]), int(raw[1]))
    start = args.get("start_line")
    if start is None:
        start = args.get("start")
    end = args.get("end_line")
    if end is None:
        end = args.get("end")
    if (
        isinstance(start, int)
        and not isinstance(start, bool)
        and isinstance(end, int)
        and not isinstance(end, bool)
    ):
        return (int(start), int(end))
    offset = args.get("offset")
    limit = args.get("limit")
    if isinstance(offset, int) and not isinstance(offset, bool):
        start_num = max(1, int(offset))
        span = int(limit) if isinstance(limit, int) and not isinstance(limit, bool) else 200
        return (start_num, start_num + max(1, span) - 1)
    if isinstance(limit, int) and not isinstance(limit, bool):
        return max(1, int(limit))
    return None


def _format_kwargs(kwargs: Mapping[str, Any]) -> str | None:
    parts: list[str] = []
    for key, value in kwargs.items():
        if not isinstance(key, str) or not key.isidentifier() or keyword.iskeyword(key):
            return None
        parts.append(f"{key}={value!r}")
    return ", ".join(parts)


def _render_result_printer(path: tuple[str, ...], call_expr: str) -> str:
    if path in {("browse", "screenshot"), ("computer", "screenshot")}:
        return f"show({call_expr})"
    if path == ("message",):
        return call_expr
    if path == ("ws", "read"):
        return f"result = {call_expr}\nprint(getattr(result, 'text', result))"
    if path == ("ws", "search"):
        return (
            f"result = {call_expr}\nprint(result.stdout)\n"
            "if result.stderr: print(result.stderr)"
        )
    if path in {("ws", "list"), ("ws", "list_files")}:
        return f"result = {call_expr}\nprint('\\n'.join(result) if isinstance(result, list) else result)"
    if path == ("ws", "run"):
        return (
            f"result = {call_expr}\n"
            'print(f"returncode={result.returncode}\\n{result.stdout}"'
            ' + (f"\\nstderr:\\n{result.stderr}" if result.stderr else ""))'
        )
    return f"result = {call_expr}\nprint(result)"


def _normalize_nested_args(path: tuple[str, ...], args: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize common cross-agent parameter aliases for known Noah skills."""
    normalized = dict(args)
    if path == ("ws", "read"):
        if "path" not in normalized and (
            p := _first_str(normalized, "file_path", "file", "filename", "target_file")
        ):
            normalized["path"] = p
        for alias in ("file_path", "file", "filename", "target_file"):
            normalized.pop(alias, None)
        if "lines" not in normalized:
            coerced_lines = _coerce_lines_arg(normalized)
            if coerced_lines is not None:
                normalized["lines"] = coerced_lines
        for alias in ("start_line", "end_line", "start", "end", "offset", "limit"):
            normalized.pop(alias, None)
    elif path == ("ws", "edit"):
        if "path" not in normalized and (
            p := _first_str(normalized, "file_path", "file", "filename", "target_file")
        ):
            normalized["path"] = p
        if "old" not in normalized:
            old_val = _first_str(
                normalized,
                "old_string",
                "old_str",
                "old_text",
                "search",
                "target_content",
            )
            if old_val is not None:
                normalized["old"] = old_val
        if "new" not in normalized:
            new_val = _first_str(
                normalized,
                "new_string",
                "new_str",
                "new_text",
                "replace",
                "replacement",
                "replacement_content",
                allow_empty=True,
            )
            if new_val is not None:
                normalized["new"] = new_val
        for alias in (
            "file_path",
            "file",
            "filename",
            "target_file",
            "old_string",
            "old_str",
            "old_text",
            "search",
            "target_content",
            "new_string",
            "new_str",
            "new_text",
            "replace",
            "replacement",
            "replacement_content",
        ):
            normalized.pop(alias, None)
    elif path in {("ws", "write"), ("ws", "write_file")}:
        if "path" not in normalized and (
            p := _first_str(normalized, "file_path", "file", "filename", "target_file")
        ):
            normalized["path"] = p
        if "content" not in normalized:
            c = _first_str(normalized, "text", "contents", "code", "body", allow_empty=True)
            if c is not None:
                normalized["content"] = c
        for alias in (
            "file_path",
            "file",
            "filename",
            "target_file",
            "text",
            "contents",
            "code",
            "body",
        ):
            normalized.pop(alias, None)
    elif path in {("ws", "run"), ("processes", "start"), ("processes", "terminal_run")}:
        if "command" not in normalized and (
            cmd := _first_str(normalized, "cmd", "script", "shell_command")
        ):
            normalized["command"] = cmd
        for alias in ("cmd", "script", "shell_command"):
            normalized.pop(alias, None)
    elif path == ("ws", "search"):
        if "pattern" not in normalized and (
            pat := _first_str(normalized, "pat", "query", "text", "search_pattern")
        ):
            normalized["pattern"] = pat
        if (
            "path" not in normalized
            and "paths" not in normalized
            and (d := _first_str(normalized, "directory", "dir", "search_path"))
        ):
            normalized["path"] = d
        for alias in ("pat", "query", "text", "search_pattern", "directory", "dir", "search_path"):
            normalized.pop(alias, None)
    elif path in {("ws", "list"), ("ws", "list_files")}:
        if "pattern" not in normalized and (glob_pat := _first_str(normalized, "pat", "glob")):
            normalized["pattern"] = glob_pat
        if "path" not in normalized and (d := _first_str(normalized, "directory", "dir")):
            normalized["path"] = d
        for alias in ("pat", "glob", "directory", "dir"):
            normalized.pop(alias, None)
    elif path == ("ws", "apply_unified_diff"):
        if "diff_text" not in normalized:
            diff = _first_str(normalized, "diff", "patch", "unified_diff")
            if diff is not None:
                normalized["diff_text"] = diff
        for alias in ("diff", "patch", "unified_diff"):
            normalized.pop(alias, None)
    elif path == ("skills", "activate") and "names" in normalized:
        normalized.setdefault("patterns", normalized.pop("names"))
    elif path == ("web", "fetch"):
        if "url" not in normalized and (u := _first_str(normalized, "uri")):
            normalized["url"] = u
        normalized.pop("uri", None)
    elif path == ("web", "search"):
        if "query" not in normalized and (q := _first_str(normalized, "q")):
            normalized["query"] = q
        normalized.pop("q", None)
    elif path == ("message",):
        if "text" not in normalized:
            msg = _first_str(normalized, "message", "content", allow_empty=True)
            if msg is not None:
                normalized["text"] = msg
        for alias in ("message", "content"):
            normalized.pop(alias, None)
    return normalized


def _resolve_nested_skill_path(
    cleaned_name: str,
    *,
    allowed_paths: Collection[tuple[str, ...]],
    approved_roots: Collection[str],
) -> tuple[str, ...] | None:
    """Resolve ``ws.read``, ``ws_read``, ``proc.status``, or approved skill calls."""
    if not cleaned_name:
        return None
    if "." in cleaned_name:
        parts = tuple(part for part in cleaned_name.split(".") if part)
        if not parts or any(part.startswith("_") for part in parts):
            return None
        if parts[0] == "proc":
            parts = ("processes", *parts[1:])
        if parts in allowed_paths:
            return parts
        if len(parts) == 2 and parts[0] in approved_roots:
            return parts
        return None

    # Underscore-flattened form: e.g. ws_read, ws_apply_patch, git_status, proc_status
    candidate_roots = sorted(
        {*(p[0] for p in allowed_paths if len(p) == 2), "proc", *approved_roots},
        key=len,
        reverse=True,
    )
    for root in candidate_roots:
        prefix = f"{root}_"
        if cleaned_name.startswith(prefix):
            method = cleaned_name[len(prefix) :]
            if not method or method.startswith("_"):
                continue
            target_root = "processes" if root == "proc" else root
            parts = (target_root, method)
            if parts in allowed_paths or (target_root in approved_roots):
                return parts
    return None


def _is_skill_path_async(path: tuple[str, ...], agent: Any = None) -> bool:
    if agent is not None:
        owner: Any = agent
        for part in path:
            owner = getattr(owner, part, None)
            if owner is None:
                break
        if callable(owner):
            return inspect.iscoroutinefunction(owner)
    return path not in _SYNC_SKILL_PATHS and path[0] not in _SYNC_SKILL_ROOTS


def translate_tool_call_to_python(
    tool_name: str,
    args: Mapping[str, Any] | None,
    *,
    allowed_paths: Collection[tuple[str, ...]] | None = None,
    agent: Any = None,
) -> str | None:
    """Translate common coding-agent or nested Noah skill calls into ``execute_python`` code.

    Supports:
    - Direct Python execution aliases (``execute_python``, ``python``, ``run_python``)
    - Claude Code / OpenCode / Codex tool names (``read_file``, ``edit_file``,
      ``write_file``, ``bash``, ``run_command``, ``grep``, ``glob``, ``apply_patch``, etc.)
    - Nested Noah skill paths in dot or underscore notation (``ws.read``, ``ws_read``,
      ``git.diff``, ``lsp.definition``, ``proc.status``, ``tools.help``, etc.)

    Returns executable Python source string if translatable, or ``None`` otherwise.
    """
    if not isinstance(tool_name, str) or not tool_name.strip():
        return None
    if args is None:
        args = {}
    if not isinstance(args, Mapping):
        return None

    raw = tool_name.strip()
    for prefix in ("functions.", "default_api.", "self."):
        if raw.startswith(prefix):
            raw = raw[len(prefix) :]
    lowered = raw.lower()

    if lowered == "tool_search":
        raw = lowered = "tools_search"

    # 1. Direct Python execution aliases
    if lowered in {"execute_python", "python", "run_python", "python_repl", "code_execution"}:
        code = _first_str(args, "code", "script", "source", "python_code")
        return code if code and code.strip() else None

    # 2. Completion aliases (used when non-FC models emit return_result as pseudo-tool JSON/XML)
    if lowered in {"return_result", "final_answer"}:
        explanation = _first_str(args, "explanation", "summary", "reason")
        message = _first_str(args, "message", "answer", "response", "text")
        result_val = args.get("result")
        if isinstance(result_val, Mapping):
            explanation = explanation or _first_str(result_val, "explanation", "summary", "reason")
            message = message or _first_str(result_val, "message", "answer", "response", "text")
        if explanation is None and isinstance(result_val, str) and result_val.strip():
            message = message or result_val.strip()
            explanation = " ".join(result_val.split())[:80]
        if explanation is None and message:
            explanation = " ".join(message.split())[:80]
        if not explanation:
            return None
        lines: list[str] = []
        if message and message.strip():
            lines.append(f"self.message({message!r})")
        lines.append(f"return_result(Done(explanation={explanation!r}))")
        return "\n".join(lines)

    # 3. Common coding-agent tool names (Claude Code / OpenCode / Codex / Cursor)
    if lowered in {"read_file", "read", "view_file", "open_file", "cat", "file_read"}:
        path = _first_str(args, "path", "file_path", "file", "filename", "target_file")
        if not path:
            return None
        call_kwargs: dict[str, Any] = {"path": path}
        lines_arg = _coerce_lines_arg(args)
        if lines_arg is not None:
            call_kwargs["lines"] = lines_arg
        kw = _format_kwargs(call_kwargs)
        return _render_result_printer(("ws", "read"), f"await self.ws.read({kw})") if kw else None

    if lowered in {
        "edit_file",
        "edit",
        "str_replace",
        "str_replace_editor",
        "replace_in_file",
        "replace_file_content",
        "file_edit",
    }:
        path = _first_str(args, "path", "file_path", "file", "filename", "target_file")
        old = _first_str(
            args, "old", "old_string", "old_str", "old_text", "search", "target_content"
        )
        new = _first_str(
            args,
            "new",
            "new_string",
            "new_str",
            "new_text",
            "replace",
            "replacement",
            "replacement_content",
            allow_empty=True,
        )
        if not path or old is None or new is None:
            return None
        kw = _format_kwargs({"path": path, "old": old, "new": new})
        return _render_result_printer(("ws", "edit"), f"await self.ws.edit({kw})") if kw else None

    if lowered in {"write_file", "write", "create_file", "save_file", "write_to_file", "file_write"}:
        path = _first_str(args, "path", "file_path", "file", "filename", "target_file")
        content = _first_str(args, "content", "text", "contents", "code", "body", allow_empty=True)
        if not path or content is None:
            return None
        kw = _format_kwargs({"path": path, "content": content})
        return _render_result_printer(("ws", "write"), f"await self.ws.write({kw})") if kw else None

    if lowered in {
        "bash",
        "run_command",
        "shell",
        "run_shell_command",
        "execute_command",
        "terminal",
        "sh",
    }:
        command = _first_str(args, "command", "cmd", "script", "shell_command")
        if not command:
            return None
        run_kwargs: dict[str, Any] = {"command": command}
        if isinstance(args.get("stdin"), str):
            run_kwargs["stdin"] = args["stdin"]
        if isinstance(args.get("timeout"), int | float) and not isinstance(
            args.get("timeout"), bool
        ):
            run_kwargs["timeout"] = float(args["timeout"])
        if isinstance(args.get("read_only"), bool):
            run_kwargs["read_only"] = args["read_only"]
        kw = _format_kwargs(run_kwargs)
        return _render_result_printer(("ws", "run"), f"await self.ws.run({kw})") if kw else None

    if lowered in {"grep", "ripgrep", "rg", "search_files", "grep_search", "search", "find_in_files"}:
        pattern = _first_str(args, "pattern", "pat", "query", "text", "search_pattern")
        if not pattern:
            return None
        search_kwargs: dict[str, Any] = {"pattern": pattern}
        if p := _first_str(args, "path", "directory", "dir", "search_path"):
            search_kwargs["path"] = p
        if isinstance(args.get("paths"), str | list):
            search_kwargs["paths"] = args["paths"]
        for option in ("regex", "glob", "context_lines", "case_sensitive", "files_only"):
            if option in args:
                search_kwargs[option] = args[option]
        kw = _format_kwargs(search_kwargs)
        return _render_result_printer(("ws", "search"), f"await self.ws.search({kw})") if kw else None

    if lowered in {"glob", "find_files", "list_files", "ls", "list_dir"}:
        list_kwargs: dict[str, Any] = {}
        if pat := _first_str(args, "pattern", "pat", "glob"):
            list_kwargs["pattern"] = pat
        if p := _first_str(args, "path", "directory", "dir"):
            list_kwargs["path"] = p
        kw = _format_kwargs(list_kwargs)
        if kw is None:
            return None
        return _render_result_printer(("ws", "list"), f"await self.ws.list({kw})")

    if lowered in {"apply_patch", "patch", "apply_diff"}:
        changes = args.get("changes")
        if isinstance(changes, list):
            kw = _format_kwargs({"changes": changes})
            return (
                _render_result_printer(("ws", "apply_patch"), f"await self.ws.apply_patch({kw})")
                if kw
                else None
            )
        diff_text = _first_str(args, "diff_text", "diff", "patch", "unified_diff")
        if diff_text:
            kw = _format_kwargs({"diff_text": diff_text})
            return (
                _render_result_printer(
                    ("ws", "apply_unified_diff"), f"await self.ws.apply_unified_diff({kw})"
                )
                if kw
                else None
            )
        return None

    if lowered in {"web_fetch", "webfetch", "fetch_url"}:
        url = _first_str(args, "url", "uri")
        if not url:
            return None
        kw = _format_kwargs({"url": url})
        return _render_result_printer(("web", "fetch"), f"await self.web.fetch({kw})") if kw else None

    if lowered in {"web_search", "websearch"}:
        query = _first_str(args, "query", "q")
        if not query:
            return None
        options = {k: args[k] for k in ("limit", "source") if k in args}
        kw = _format_kwargs({"query": query, **options})
        return (
            _render_result_printer(("web", "search"), f"await self.web.search({kw})") if kw else None
        )

    if lowered in {"message", "send_message"}:
        text = _first_str(args, "text", "message", "content", allow_empty=True)
        if text is None:
            return None
        kw = _format_kwargs({"text": text})
        return _render_result_printer(("message",), f"self.message({kw})") if kw else None

    # 4. Nested Noah skill calls: ws.read, ws_read, git.diff, lsp.definition, proc.status, etc.
    effective_allowed = (
        allowed_paths if allowed_paths is not None else _KNOWN_NESTED_SKILL_PATHS
    )
    approved_roots: set[str] = (
        set(getattr(agent, "_sandbox_approved_roots", set()) or ()) if agent is not None else set()
    )
    resolved_path = _resolve_nested_skill_path(
        raw,
        allowed_paths=effective_allowed,
        approved_roots=approved_roots,
    )
    if resolved_path is None and raw != lowered:
        resolved_path = _resolve_nested_skill_path(
            lowered,
            allowed_paths=effective_allowed,
            approved_roots=approved_roots,
        )
    if resolved_path is None:
        return None

    # The path form of replace() uses positional names match/new_text/new.
    # Route named path/old/new calls through the equivalent edit() contract.
    if resolved_path == ("ws", "replace") and set(args) == {"path", "old", "new"}:
        if ("ws", "edit") not in effective_allowed:
            return None
        resolved_path = ("ws", "edit")
    normalized_args = _normalize_nested_args(resolved_path, args)
    kw = _format_kwargs(normalized_args)
    if kw is None:
        return None
    target = "self." + ".".join(resolved_path)
    is_async = _is_skill_path_async(resolved_path, agent=agent)
    call_expr = f"await {target}({kw})" if is_async else f"{target}({kw})"
    return _render_result_printer(resolved_path, call_expr)


def _coerce_xml_scalar(raw: str) -> Any:
    stripped = raw.strip()
    if stripped in {"true", "false", "null"} or (
        stripped and stripped[0] in "[{0123456789-" and stripped[-1] in "]}0123456789"
    ):
        try:
            return json.loads(stripped)
        except ValueError:
            pass
    # Trim at most one surrounding newline introduced by multi-line XML formatting
    # without destroying meaningful code indentation.
    value = raw
    if value.startswith("\r\n"):
        value = value[2:]
    elif value.startswith("\n"):
        value = value[1:]
    if value.endswith("\r\n"):
        value = value[:-2]
    elif value.endswith("\n"):
        value = value[:-1]
    return value


def _parse_tool_call_json_obj(obj: Any) -> list[tuple[str, dict[str, Any]]]:
    """Extract (tool_name, args) pairs from a decoded JSON object or array."""
    if isinstance(obj, list):
        calls: list[tuple[str, dict[str, Any]]] = []
        for item in obj:
            calls.extend(_parse_tool_call_json_obj(item))
        return calls
    if not isinstance(obj, dict):
        return []

    # OpenAI-style nested function envelope: {"function": {"name": ..., "arguments": ...}}
    func = obj.get("function")
    if isinstance(func, dict):
        obj = func

    name = None
    has_explicit_tool_key = False
    for key in ("tool_name", "tool", "name"):
        val = obj.get(key)
        if isinstance(val, str) and val.strip():
            name = val.strip()
            has_explicit_tool_key = key in {"tool_name", "tool"} or func is not None
            break
    if not name:
        return []

    raw_args: Any = None
    has_args_key = False
    for key in ("arguments", "parameters", "input", "args", "params"):
        if key in obj:
            raw_args = obj[key]
            has_args_key = True
            break

    if not has_args_key and not has_explicit_tool_key:
        # Reject ordinary JSON objects such as {"name": "my-package", "version": "1.0"}.
        return []

    if raw_args is None:
        parsed_args: dict[str, Any] = {}
    elif isinstance(raw_args, dict):
        parsed_args = raw_args
    elif isinstance(raw_args, str):
        try:
            decoded = json.loads(raw_args)
        except ValueError:
            return []
        if not isinstance(decoded, dict):
            return []
        parsed_args = decoded
    else:
        return []

    return [(name, parsed_args)]


def _extract_json_tool_calls_from_text(blob: str) -> list[tuple[str, dict[str, Any]]]:
    """Scan ``blob`` for valid JSON tool-call envelopes."""
    decoder = json.JSONDecoder()
    calls: list[tuple[str, dict[str, Any]]] = []
    index = 0
    length = len(blob)
    while index < length:
        char = blob[index]
        if char not in "{[":
            index += 1
            continue
        try:
            obj, end = decoder.raw_decode(blob, index)
        except ValueError:
            index += 1
            continue
        extracted = _parse_tool_call_json_obj(obj)
        if extracted:
            calls.extend(extracted)
        index = max(end, index + 1)
    return calls


def _extract_pseudo_tool_calls(text: str) -> list[str]:
    """Extract pseudo-tool XML/JSON calls from text and translate them to Python code."""
    raw_calls: list[tuple[str, dict[str, Any]]] = []

    # 1. <tool_call>...</tool_call> / <function_call>...</function_call>
    for match in _XML_TOOL_CALL_RE.finditer(text):
        inner = match.group(1).strip()
        if not inner:
            continue
        json_calls = _extract_json_tool_calls_from_text(inner)
        if json_calls:
            raw_calls.extend(json_calls)
            continue
        # Qwen3-Coder style: <function=read_file><parameter=path>foo.py</parameter></function>
        for fn_match in _XML_QWEN_FUNCTION_RE.finditer(inner):
            fn_name = fn_match.group(1).strip()
            fn_body = fn_match.group(2)
            params: dict[str, Any] = {}
            for p_match in _XML_QWEN_PARAM_RE.finditer(fn_body):
                params[p_match.group(1).strip()] = _coerce_xml_scalar(p_match.group(2))
            raw_calls.append((fn_name, params))

    # 2. <invoke name="..."><parameter name="...">...</parameter></invoke>
    if not raw_calls:
        for match in _XML_INVOKE_RE.finditer(text):
            fn_name = match.group(1).strip()
            fn_body = match.group(2)
            params = {}
            for p_match in _XML_PARAM_RE.finditer(fn_body):
                params[p_match.group(1).strip()] = _coerce_xml_scalar(p_match.group(2))
            raw_calls.append((fn_name, params))

    # 3. Direct tool-name XML tags: <read_file><path>a.py</path></read_file>, <bash>...</bash>
    if not raw_calls:
        for match in _DIRECT_XML_TOOL_RE.finditer(text):
            tag_name = match.group(1).strip()
            body = match.group(2)
            lowered_tag = tag_name.lower()
            child_matches = list(_XML_CHILD_TAG_RE.finditer(body))
            if lowered_tag == "execute_python":
                code_children = [m for m in child_matches if m.group(1).lower() == "code"]
                code_val = (
                    _coerce_xml_scalar(code_children[0].group(2))
                    if code_children
                    else _coerce_xml_scalar(body)
                )
                if isinstance(code_val, str) and code_val.strip():
                    raw_calls.append(("execute_python", {"code": code_val}))
            elif child_matches:
                params = {
                    m.group(1).strip(): _coerce_xml_scalar(m.group(2))
                    for m in child_matches
                }
                raw_calls.append((tag_name, params))
            else:
                stripped = body.strip()
                if stripped:
                    if lowered_tag in {"bash", "run_command", "run_shell_command", "ws.run", "ws_run"}:
                        raw_calls.append((tag_name, {"command": stripped}))
                    elif lowered_tag in {"read_file", "view_file", "ws.read", "ws_read"}:
                        raw_calls.append((tag_name, {"path": stripped}))
                    elif lowered_tag in {
                        "grep",
                        "ws.search",
                        "ws_search",
                        "glob",
                        "list_files",
                        "ws.list",
                        "ws_list",
                    }:
                        raw_calls.append((tag_name, {"pattern": stripped}))
                    elif lowered_tag in {"apply_patch", "ws.apply_unified_diff"}:
                        raw_calls.append((tag_name, {"diff_text": stripped}))
                    elif lowered_tag in {"web_fetch"}:
                        raw_calls.append((tag_name, {"url": stripped}))
                    elif lowered_tag in {"web_search"}:
                        raw_calls.append((tag_name, {"query": stripped}))

    # 4. Fenced JSON tool-call blocks or standalone tool-call JSON outside non-JSON fences
    if not raw_calls:
        for match in _FENCED_BLOCK_RE.finditer(text):
            lang = match.group(1).strip().lower()
            if lang not in _JSON_FENCE_LANGS:
                continue
            raw_calls.extend(_extract_json_tool_calls_from_text(match.group(2)))
    if not raw_calls:
        unfenced = _FENCED_BLOCK_RE.sub("", text)
        raw_calls.extend(_extract_json_tool_calls_from_text(unfenced))

    translated: list[str] = []
    for name, call_args in raw_calls:
        code = translate_tool_call_to_python(name, call_args)
        if code:
            translated.append(code)
    return translated


def _contains_agent_tool_call_ast(tree: ast.AST) -> bool:
    """Return True if ``tree`` invokes a Noah agent tool outside class/method definitions."""

    def _walk(node: ast.AST, *, in_self_scope: bool) -> bool:
        if isinstance(node, ast.ClassDef):
            return False
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            params = [
                *(arg.arg for arg in node.args.posonlyargs),
                *(arg.arg for arg in node.args.args),
            ]
            if params and params[0] == "self":
                return False
        if isinstance(node, ast.Call) and not in_self_scope:
            func = node.func
            if isinstance(func, ast.Name) and func.id == "return_result":
                return True
            if isinstance(func, ast.Attribute):
                if (
                    isinstance(func.value, ast.Name)
                    and func.value.id == "self"
                    and func.attr == "message"
                ):
                    return True
                if (
                    isinstance(func.value, ast.Attribute)
                    and isinstance(func.value.value, ast.Name)
                    and func.value.value.id == "self"
                    and func.value.attr in _AGENT_SKILL_ROOTS
                    and not func.attr.startswith("_")
                ):
                    return True
        return any(_walk(child, in_self_scope=in_self_scope) for child in ast.iter_child_nodes(node))

    return _walk(tree, in_self_scope=False)


def _extract_agent_python_blocks(text: str) -> str | None:
    """Extract executable fenced Python blocks that call Noah agent tools."""
    blocks: list[str] = []
    for match in _FENCED_BLOCK_RE.finditer(text):
        lang = match.group(1).strip().lower()
        if lang not in _PYTHON_FENCE_LANGS:
            continue
        code = match.group(2).strip("\r\n")
        if not code.strip():
            continue
        try:
            tree = compile(
                code,
                "<coerced-python>",
                "exec",
                ast.PyCF_ALLOW_TOP_LEVEL_AWAIT | ast.PyCF_ONLY_AST,
            )
        except SyntaxError:
            continue
        if _contains_agent_tool_call_ast(tree):
            blocks.append(code)
    if not blocks:
        return None
    return "\n\n".join(blocks)


def _tool_call_response(
    response: Any,
    codes: list[str],
    *,
    id_prefix: str,
) -> LLMResponse:
    reasoning_parts = _reasoning_parts(response)
    calls = tuple(
        ToolCall(
            id=f"{id_prefix}-{uuid4().hex[:8]}",
            name="execute_python",
            arguments=json.dumps({"code": code}),
        )
        for code in codes
    )
    return LLMResponse(
        raw_response=getattr(response, "raw_response", None),
        parts=(*reasoning_parts, *calls),
        replay_scope=getattr(response, "replay_scope", None),
        finish_reason="tool_calls",
        usage=getattr(response, "usage", None),
        model_name=getattr(response, "model_name", "") or "",
        generation_id=getattr(response, "generation_id", "") or "",
    )


def recover_empty_truncated_response(response: Any) -> Any:
    """Let CodeAct's existing bounded continuation path handle empty truncation.

    NOOA otherwise aborts immediately when reasoning consumes the output limit.
    Keep ``length`` so this notice cannot become DONE: its synthetic-comment
    route counts an iteration and stops after repeated incomplete responses.
    There is no extra provider call here; the session and budget wrappers retain
    control of every continuation. Preserve the provider payload and accounting,
    and label the replacement content so persisted traces cannot mistake it for
    model output.
    """
    content = getattr(response, "content", None)
    if (
        getattr(response, "finish_reason", None) != "length"
        or getattr(response, "tool_calls", None)
        or (content is not None and (not isinstance(content, str) or content.strip()))
    ):
        return response
    notice = (
        f"{_RECOVERY_HEADER}\n"
        "The previous response reached its output limit without any answer or tool call. "
        "Continue the same task with shorter reasoning and one concrete execute_python "
        "action within the unchanged output limit. The task is not complete.\n"
        f"Original response: finish_reason=length; content={json.dumps(content)}; tool_calls=[]"
    )
    reasoning_parts = _reasoning_parts(response)
    return LLMResponse(
        raw_response=getattr(response, "raw_response", None),
        parts=(*reasoning_parts, AssistantText(text=notice)),
        replay_scope=getattr(response, "replay_scope", None),
        finish_reason="length",
        usage=getattr(response, "usage", None),
        model_name=getattr(response, "model_name", "") or "",
        generation_id=getattr(response, "generation_id", "") or "",
    )


def recover_truncated_prose_response(response: Any) -> Any:
    """Preserve partial truncated prose and append an explicit max-tokens notice."""

    content = getattr(response, "content", None)
    if (
        getattr(response, "finish_reason", None) != "length"
        or getattr(response, "tool_calls", None)
        or not isinstance(content, str)
        or not content.strip()
        or _RECOVERY_HEADER in content
    ):
        return response
    notice = (
        f"{content.rstrip()}\n\n"
        f"{_RECOVERY_HEADER}\n"
        "The previous response hit its output token limit (finish_reason=length) "
        "without completing a tool call. "
        "Do not repeat the partial text above; continue concisely with one concrete "
        "execute_python action (or self.message(...) and return_result(...) if ready "
        "to finish) within the unchanged output limit. The task is not complete."
    )
    reasoning_parts = _reasoning_parts(response)
    return LLMResponse(
        raw_response=getattr(response, "raw_response", None),
        parts=(*reasoning_parts, AssistantText(text=notice)),
        replay_scope=getattr(response, "replay_scope", None),
        finish_reason="length",
        usage=getattr(response, "usage", None),
        model_name=getattr(response, "model_name", "") or "",
        generation_id=getattr(response, "generation_id", "") or "",
    )


def coerce_text_only_response(response: Any) -> Any:
    """Convert text-only replies into ``execute_python`` actions or conversational ``Done``.

    For models without reliable native function calling (e.g., local Ollama models
    or ``deepseek-reasoner``), detects pseudo-tool JSON/XML calls and fenced Python
    blocks invoking Noah agent tools and executes them rather than prematurely
    ending the turn as ``Done``. Normal prose (including illustrative code snippets
    that do not invoke Noah tools) is wrapped as ``self.message`` + ``Done``.
    """

    # A token-limited reply is incomplete. Let CodeAct request continuation
    # instead of silently reporting a partial answer as successfully finished.
    if getattr(response, "tool_calls", None) or getattr(response, "finish_reason", None) != "stop":
        return response
    text = _reply_text(response)
    if not text:
        return response

    pseudo_codes = _extract_pseudo_tool_calls(text)
    if pseudo_codes:
        return _tool_call_response(response, pseudo_codes, id_prefix="coerced-tool")

    agent_python = _extract_agent_python_blocks(text)
    if agent_python is not None:
        return _tool_call_response(response, [agent_python], id_prefix="coerced-py")

    explanation = " ".join(text.split())[:80] or "answered"
    code = (
        f"self.message({text!r})\n"
        f"return_result(Done(explanation={explanation!r}))"
    )
    return _tool_call_response(response, [code], id_prefix="reply")


class ConversationalReplyLLM(UnifiedLLM):
    """Wrap a UnifiedLLM so text-only CodeAct turns still answer the user."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        nooa_compat.init_llm_wrapper(self, inner)

    @property
    def model(self) -> Any:
        return getattr(self._inner, "model", None)

    @property
    def context_window(self) -> Any:
        return getattr(self._inner, "context_window", None)

    def get_context_limits(
        self, overrides: dict[str, Any] | None = None, *, fallback_reserve: int = 0
    ) -> Any:
        get_limits = getattr(self._inner, "get_context_limits", None)
        if callable(get_limits):
            return get_limits(overrides, fallback_reserve=fallback_reserve)
        return super().get_context_limits(overrides, fallback_reserve=fallback_reserve)

    def _media_recovery_attempts(self) -> int:
        # Delegate rejected-media recovery to the wrapped client.
        return 0

    def _coerce(self, response: Any, tools: Any) -> Any:
        if not _codeact_session(tools) or nooa_compat.in_summary_fork():
            return response
        recovered_empty = recover_empty_truncated_response(response)
        if recovered_empty is not response:
            # Empty finish_reason="length" turns (e.g. reasoning models that
            # exhausted output tokens before emitting visible text) route
            # through Noah's explicit empty-output recovery notice and the
            # text-only retry counter.
            return (
                recovered_empty.model_copy(update={"finish_reason": "stop"})
                if hasattr(recovered_empty, "model_copy")
                else recovered_empty
            )
        response = recover_truncated_prose_response(response)
        if getattr(response, "finish_reason", None) == "length":
            # Preserve finish_reason="length" so NOOA 0.0.13's native CodeAct
            # length auto-continuation (MAX_LENGTH_RECOVERIES=2) runs and
            # records length-continuation metrics before failing.
            return response
        return coerce_text_only_response(response)

    async def _acall_once(
        self, messages: list[dict], tools=None, output_model=None, **kwargs
    ) -> Any:
        response = await self._inner.acall(
            messages, tools=tools, output_model=output_model, **kwargs
        )
        return self._coerce(response, tools)

    def _call_once(self, messages: list[dict], tools=None, output_model=None, **kwargs) -> Any:
        response = self._inner.call(messages, tools=tools, output_model=output_model, **kwargs)
        return self._coerce(response, tools)

    def count_tokens(self, text: str) -> int:
        return self._inner.count_tokens(text)

    def get_model_info(self) -> Any:
        return self._inner.get_model_info()

    async def aclose(self) -> None:
        aclose = getattr(self._inner, "aclose", None)
        if callable(aclose):
            await aclose()
        else:
            await super().aclose()

    def close(self) -> None:
        close = getattr(self._inner, "close", None)
        if callable(close):
            close()
        else:
            super().close()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def wrap_conversational_replies(client: Any) -> Any:
    """Identity when already wrapped; otherwise add the CodeAct reply shim."""

    if client is None:
        return client
    seen: set[int] = set()
    current = client
    while current is not None and id(current) not in seen:
        if isinstance(current, ConversationalReplyLLM):
            return client
        seen.add(id(current))
        current = getattr(current, "_inner", None)
    return ConversationalReplyLLM(client)
