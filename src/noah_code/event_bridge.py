"""Bridge NOOA EventManager events into HostEvent for UI streaming."""

from __future__ import annotations

import contextlib
import difflib
import json
import re
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from noah_code.direct_tools import DIRECT_TOOLS
from noah_code.events import HostEvent, HostEventKind, StatusNoticeKind
from noah_code.permissions import is_secret_path
from noah_code.redaction import redact_secrets

Unsubscribe = Callable[[], None]
EmitFn = Callable[[HostEvent], None]

_STRING = r"(?P<q>['\"])(?P<val>(?:(?!(?P=q)).){0,240})(?P=q)"
_KW_TARGET = r"(?:(?:path|file_path|pattern|pat|query)\s*=\s*)?"
_PATH_CALL = re.compile(
    rf"self\.ws\.(?P<method>read|inspect|write(?:_file)?|edit|replace|apply_unified_diff|"
    rf"list(?:_files)?|search)\s*\(\s*"
    rf"(?:{_KW_TARGET}{_STRING}"
    rf"|[^()\n]{{0,120}}?\b(?:path|file_path|pattern|pat|query)\s*=\s*"
    rf"(?P<q2>['\"])(?P<val2>(?:(?!(?P=q2)).){{0,240}})(?P=q2))",
    re.IGNORECASE,
)
_UNIFIED_DIFF_CALL = re.compile(
    r"self\.ws\.apply_unified_diff\s*\(",
    re.IGNORECASE,
)
_UNIFIED_DIFF_HEADER = re.compile(r"^\+\+\+\s+(?:b/)?([^\s'\"]+)", re.MULTILINE)
_RUN_CALL = re.compile(
    r"self\.ws\.(?:run|run_stream|run_trusted_readonly)\s*\(\s*"
    r"(?:(?:(?:command|cmd)\s*=\s*)?(?P<q>['\"])(?P<cmd>(?:(?!(?P=q)).){1,200})(?P=q)"
    r"|[^()\n]{0,120}?\b(?:command|cmd)\s*=\s*(?P<q2>['\"])(?P<cmd2>(?:(?!(?P=q2)).){1,200})(?P=q2)"
    r"|(?P<var>[A-Za-z_][\w.]*))",
    re.IGNORECASE,
)
_PATCH_PATH = re.compile(r"""['\"]path['\"]\s*:\s*['\"]([^'\"]+)['\"]""")
_GIT_CALL = re.compile(
    r"self\.git\.(?P<method>status|diff|log|review|revert)\s*\(\s*"
    r"(?:(?P<q>['\"])(?P<path>(?:(?!(?P=q)).){1,160})(?P=q))?",
    re.IGNORECASE,
)
_WEB_FETCH = re.compile(
    r"self\.web\.fetch\s*\(\s*(?P<q>['\"])(?P<url>(?:(?!(?P=q)).){1,200})(?P=q)",
    re.IGNORECASE,
)
_WEB_SEARCH = re.compile(
    r"self\.web\.search\s*\(\s*(?P<q>['\"])(?P<query>(?:(?!(?P=q)).){1,160})(?P=q)",
    re.IGNORECASE,
)
_TASK_CALL = re.compile(
    r"self\.task\.(?P<method>run|run_many|collaborate|team|start|follow_up|diff|apply|cleanup)\s*\(\s*"
    r"(?:(?P<q>['\"])(?P<name>(?:(?!(?P=q)).){1,80})(?P=q))?",
    re.IGNORECASE,
)
_MULTILINE_STRING = re.compile(r"('''[\s\S]*?'''|\"\"\"[\s\S]*?\"\"\")")
_TODO_CALL = re.compile(
    r"self\.todos\.(?P<method>[A-Za-z_]\w*)\s*\((?P<args>[^)\n]{0,240})",
    re.IGNORECASE,
)
_TODO_READONLY_METHODS = frozenset({"list_todos", "status", "get", "active", "comments", "context_block"})
_LSP_CALL = re.compile(
    r"self\.lsp\.(?P<method>[A-Za-z_]\w*)\s*\((?P<args>[^)\n]{0,240})",
    re.IGNORECASE,
)
_LSP_METHOD_VERBS: dict[str, str] = {
    "diagnostics": "diagnostics",
    "diagnostics_for_paths": "diagnostics",
    "references": "references",
    "definition": "definition",
    "implementation": "implementation",
    "hover": "hover",
    "document_symbols": "symbols",
    "workspace_symbols": "symbols",
    "changed_symbols": "symbols",
    "rename_preview": "rename",
    "rename_apply": "rename",
    "call_hierarchy": "calls",
    "repository_map": "map",
    "sync_paths": "sync",
}
_PROCESS_CALL = re.compile(
    r"self\.processes\.(?P<method>[A-Za-z_]\w*)\s*\((?P<args>[^)\n]{0,240})",
    re.IGNORECASE,
)
_MCP_CALL = re.compile(
    r"self\.(?!(?:ws|git|git_tools|github|lsp|web|browse|computer|ask|media|task|todos|processes|skills|"
    r"plan|memory|tools|message|context|engine|v|approvals|journal)\.)(?P<server>[A-Za-z_][\w]*)\."
    r"(?P<tool>[A-Za-z_]\w*)\s*\(",
)
_FILE_VERBS = {
    "read": "Read",
    "inspect": "Read",
    "diff": "Read",
    "write": "Write",
    "write_file": "Write",
    "edit": "Edit",
    "replace": "Edit",
    "apply_unified_diff": "Edit",
    "list": "Glob",
    "list_files": "Glob",
    "search": "Grep",
}
_GROUPABLE = frozenset({"Read", "Write", "Edit", "Glob", "Grep"})
_KNOWN_ROOTS = frozenset(
    {
        "ws",
        "git",
        "git_tools",
        "github",
        "lsp",
        "web",
        "browse",
        "computer",
        "ask",
        "media",
        "task",
        "todos",
        "processes",
        "skills",
        "plan",
        "memory",
        "tools",
        "message",
        "context",
        "engine",
        "v",
        "approvals",
        "journal",
    }
)


def _shorten(text: str, limit: int = 72) -> str:
    compact = " ".join(text.split())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 1].rstrip() + "…"


def _format_url(url: str) -> str:
    parsed = urlparse(url)
    if parsed.netloc:
        path = parsed.path.rstrip("/") or "/"
        if len(path) > 36:
            path = "…" + path[-35:]
        return _shorten(f"{parsed.netloc}{path}", 64)
    return _shorten(url, 64)


def _format_path_group(verb: str, paths: list[str]) -> str:
    if len(paths) == 1:
        return f"{verb} {paths[0]}"
    if len(paths) == 2:
        return f"{verb} {paths[0]}, {paths[1]}"
    return f"{verb} {paths[0]}, {paths[1]} +{len(paths) - 2}"


def _collect_actions(code: str) -> list[tuple[int, str, str]]:
    """Return (offset, verb, target) tuples in source order."""

    # Cap length and blank triple-quoted string bodies (preserving offsets for
    # surrounding statements) so large file writes neither stall the event loop
    # nor fabricate UI action cards from quoted code examples.
    bounded = code[:16_000]
    code = _MULTILINE_STRING.sub(lambda m: m.group(0)[:3] + (" " * max(len(m.group(0)) - 6, 0)) + m.group(0)[-3:], bounded)

    found: list[tuple[int, str, str]] = []
    seen: set[tuple[str, str]] = set()

    def add(start: int, verb: str, target: str = "") -> None:
        key = (verb, target)
        if key in seen:
            return
        seen.add(key)
        found.append((start, verb, target))

    matched_unified_offsets: set[int] = set()
    for match in _PATH_CALL.finditer(code):
        method = match.group("method").lower()
        verb = _FILE_VERBS.get(method)
        path = (match.group("val") or match.group("val2") or "").strip()
        if verb and path:
            add(match.start(), verb, path)
            if method == "apply_unified_diff":
                matched_unified_offsets.add(match.start())
    for diff_match in _UNIFIED_DIFF_CALL.finditer(code):
        if diff_match.start() in matched_unified_offsets:
            continue
        header_match = _UNIFIED_DIFF_HEADER.search(bounded, diff_match.start())
        if header_match:
            dpath = header_match.group(1).strip()
            if dpath and dpath != "/dev/null":
                add(diff_match.start(), "Edit", dpath)
                continue
        add(diff_match.start(), "Edit", "")
    if re.search(r"self\.ws\.apply_patch\s*\(", code, re.IGNORECASE):
        for path_match in _PATCH_PATH.finditer(code):
            path = path_match.group(1).strip()
            if path:
                add(path_match.start(), "Edit", path)
    for match in _RUN_CALL.finditer(code):
        command = (match.group("cmd") or match.group("cmd2") or "").strip()
        add(match.start(), "Bash", _shorten(command) if command else "")
    for match in _GIT_CALL.finditer(code):
        method = match.group("method").lower()
        path = (match.group("path") or "").strip()
        add(match.start(), "Git", _shorten(f"{method} {path}".strip()))
    for match in _WEB_FETCH.finditer(code):
        add(match.start(), "Fetch", _format_url(match.group("url")))
    for match in _WEB_SEARCH.finditer(code):
        add(match.start(), "Search", _shorten(match.group("query"), 56))
    for match in re.finditer(r"self\.(browse|computer)\.([a-z_]+)\s*\(", code):
        label = "Browser" if match[1] == "browse" else "Computer"
        add(match.start(), label, match[2].replace("_", " "))
    for match in _TASK_CALL.finditer(code):
        method = match.group("method").lower()
        raw_name = (match.group("name") or "").strip()
        label = raw_name if method in {"run", "start"} and raw_name else method
        add(match.start(), "Task", _shorten(label, 48))
    todo_mut_start: int | None = None
    todo_read_start: int | None = None
    todo_titles: list[str] = []
    for match in _TODO_CALL.finditer(code):
        method = match.group("method").lower()
        raw_args = match.group("args") or ""
        if method in _TODO_READONLY_METHODS:
            if todo_read_start is None:
                todo_read_start = match.start()
            continue
        if todo_mut_start is None:
            todo_mut_start = match.start()
        title_match = re.search(
            r"\btitle\s*=\s*(?P<q>['\"])(?P<val>(?:(?!(?P=q)).){1,120})(?P=q)",
            raw_args,
        )
        if title_match:
            title_val = title_match.group("val").strip()
            if title_val:
                todo_titles.append(title_val)
        elif method == "add":
            first_match = re.match(
                r"\s*(?P<q>['\"])(?P<val>(?:(?!(?P=q)).){1,120})(?P=q)",
                raw_args,
            )
            if first_match:
                title_val = first_match.group("val").strip()
                if title_val:
                    todo_titles.append(title_val)
    if todo_mut_start is not None:
        if len(todo_titles) == 1:
            add(todo_mut_start, "Update todos", f"· {_shorten(todo_titles[0], 48)}")
        elif len(todo_titles) > 1:
            add(
                todo_mut_start,
                "Update todos",
                f"· {_shorten(todo_titles[0], 40)} +{len(todo_titles) - 1}",
            )
        else:
            add(todo_mut_start, "Update todos", "")
    elif todo_read_start is not None:
        add(todo_read_start, "Check todos", "")
    for match in _LSP_CALL.finditer(code):
        method = match.group("method").lower()
        subverb = _LSP_METHOD_VERBS.get(method, method.replace("_", " ").strip() or "query")
        raw_args = match.group("args") or ""
        target_match = re.search(
            r"(?:(?:path|file_path|query|symbol|name)\s*=\s*)?"
            r"(?P<q>['\"])(?P<val>(?:(?!(?P=q)).){1,160})(?P=q)",
            raw_args,
        )
        target = target_match.group("val").strip() if target_match else ""
        label = _shorten(f"{subverb} {target}".strip(), 64)
        add(match.start(), "LSP", label)
    for match in _PROCESS_CALL.finditer(code):
        method = match.group("method").lower()
        raw_args = match.group("args") or ""
        name_match = re.search(
            r"\b(?:name|job_id|id)\s*=\s*(?P<q>['\"])(?P<val>(?:(?!(?P=q)).){1,80})(?P=q)",
            raw_args,
        )
        if name_match:
            target = name_match.group("val").strip()
        else:
            first_match = re.search(
                r"(?:(?:command|cmd)\s*=\s*)?(?P<q>['\"])(?P<val>(?:(?!(?P=q)).){1,80})(?P=q)",
                raw_args,
            )
            target = first_match.group("val").strip() if first_match else ""
        label = _shorten(f"{method} {target}".strip(), 56)
        add(match.start(), "Process", label)
    for match in _MCP_CALL.finditer(code):
        server = match.group("server")
        if server.lower() in _KNOWN_ROOTS:
            continue
        add(match.start(), "MCP", f"{server}.{match.group('tool')}")
    found.sort(key=lambda item: item[0])
    return [(start, verb, target) for start, verb, target in found]


def _compress_actions(actions: list[tuple[int, str, str]]) -> list[str]:
    grouped: list[tuple[str, list[str]]] = []
    for _start, verb, target in actions:
        if grouped and grouped[-1][0] == verb and verb in _GROUPABLE and target:
            grouped[-1][1].append(target)
            continue
        grouped.append((verb, [target] if target else []))
    lines: list[str] = []
    for verb, targets in grouped:
        targets = [item for item in targets if item]
        if not targets:
            lines.append(verb)
        elif verb in _GROUPABLE:
            lines.append(_format_path_group(verb, targets))
        elif len(targets) == 1:
            lines.append(f"{verb} {targets[0]}")
        else:
            lines.append(f"{verb} {targets[0]} +{len(targets) - 1}")
    if len(lines) > 4:
        extra = len(lines) - 3
        lines = [*lines[:3], f"+{extra}"]
    return lines


def _describe_code_activity(code: str) -> str:
    """Describe generated tool code using OpenCode-style action labels."""

    actions = _compress_actions(_collect_actions(code))
    if actions:
        return " · ".join(actions)
    lowered = code.lower()
    if "self.message(" in lowered or "return_result(" in lowered:
        return "Preparing response"
    if "inspecting inputs" in lowered:
        return "Think"
    if re.search(r"self\.(?:ws|git|lsp)\.", lowered):
        return "Inspect"
    return "Working"


_EDIT_TOOL_NAMES = frozenset(
    {
        "ws_edit",
        "ws_write",
        "write_file",
        "write",
        "edit",
        "replace",
        "apply_patch",
        "apply_unified_diff",
    }
)
_MAX_INLINE_DIFF_LINES = 60
_MAX_INLINE_DIFF_CHARS = 4_000


def _bound_diff_text(
    diff_text: str,
    *,
    max_lines: int = _MAX_INLINE_DIFF_LINES,
    max_chars: int = _MAX_INLINE_DIFF_CHARS,
) -> str:
    lines = diff_text.splitlines()
    if len(lines) > max_lines:
        omitted = len(lines) - max_lines
        lines = [*lines[:max_lines], f"... ({omitted} more diff lines)"]
    rendered = "\n".join(lines)
    if len(rendered) > max_chars:
        rendered = rendered[: max_chars - 24].rstrip() + "\n... (diff truncated)"
    return rendered


def _count_diff_changes(diff_text: str) -> tuple[int, int]:
    added = 0
    removed = 0
    for line in diff_text.splitlines():
        if line.startswith("+") and not line.startswith("+++"):
            added += 1
        elif line.startswith("-") and not line.startswith("---"):
            removed += 1
    return added, removed


def _diff_entry_from_bytes(
    rel_path: str,
    before_bytes: bytes | None,
    after_bytes: bytes | None,
) -> dict[str, Any] | None:
    if not rel_path or is_secret_path(rel_path):
        return None
    if (before_bytes is not None and b"\0" in before_bytes) or (
        after_bytes is not None and b"\0" in after_bytes
    ):
        return None
    before_text = (
        before_bytes.decode("utf-8", errors="replace") if before_bytes is not None else ""
    )
    after_text = (
        after_bytes.decode("utf-8", errors="replace") if after_bytes is not None else ""
    )
    diff_lines = list(
        difflib.unified_diff(
            before_text.splitlines(),
            after_text.splitlines(),
            fromfile=f"a/{rel_path}" if before_bytes is not None else "/dev/null",
            tofile=f"b/{rel_path}" if after_bytes is not None else "/dev/null",
            lineterm="",
            n=2,
        )
    )
    if not diff_lines:
        return None
    raw_diff = "\n".join(diff_lines)
    added, removed = _count_diff_changes(raw_diff)
    return {
        "path": rel_path,
        "edit_diff": _bound_diff_text(raw_diff),
        "added_lines": added,
        "removed_lines": removed,
    }


def _relative_display_path(raw_path: str, agent: Any) -> str:
    candidate = Path(raw_path)
    roots: list[Path] = []
    ws = getattr(agent, "ws", None)
    ws_root = getattr(getattr(ws, "_workspace", None), "root", None)
    if isinstance(ws_root, Path):
        roots.append(ws_root)
    journal_root = getattr(getattr(agent, "_journal", None), "_root", None)
    if isinstance(journal_root, Path):
        roots.append(journal_root)
    for root in roots:
        with contextlib.suppress(ValueError, OSError):
            return candidate.resolve().relative_to(root.resolve()).as_posix()
    return raw_path


def _extract_direct_result_diff(
    tool_name: str,
    args: dict[str, Any],
    result: Any,
    agent: Any,
) -> list[dict[str, Any]]:
    normalized_name = tool_name.strip().lower()
    if isinstance(result, dict):
        diff_raw = result.get("edit_diff") or result.get("diff")
        path_raw = result.get("diff_path") or result.get("path") or args.get("path")
        if isinstance(diff_raw, str) and diff_raw.strip() and isinstance(path_raw, str) and path_raw.strip():
            rel = _relative_display_path(path_raw.strip(), agent)
            if is_secret_path(rel):
                return []
            added_val = result.get("added_lines")
            removed_val = result.get("removed_lines")
            if isinstance(added_val, int) and isinstance(removed_val, int):
                added, removed = added_val, removed_val
            else:
                added, removed = _count_diff_changes(diff_raw)
            if added == 0 and removed == 0 and "@@" not in diff_raw:
                return []
            return [
                {
                    "path": rel,
                    "edit_diff": _bound_diff_text(diff_raw),
                    "added_lines": added,
                    "removed_lines": removed,
                }
            ]
        return []

    diff_attr = getattr(result, "diff", None)
    path_attr = getattr(result, "path", None) or args.get("path")
    if (
        normalized_name in _EDIT_TOOL_NAMES
        and isinstance(diff_attr, str)
        and diff_attr.strip()
        and isinstance(path_attr, str)
        and path_attr.strip()
    ):
        rel = _relative_display_path(path_attr.strip(), agent)
        if is_secret_path(rel):
            return []
        added, removed = _count_diff_changes(diff_attr)
        if added == 0 and removed == 0 and "@@" not in diff_attr:
            return []
        return [
            {
                "path": rel,
                "edit_diff": _bound_diff_text(diff_attr),
                "added_lines": added,
                "removed_lines": removed,
            }
        ]
    return []


def _combine_edit_diff_meta(entries: list[dict[str, Any]]) -> dict[str, Any]:
    if not entries:
        return {}
    total_added = sum(int(entry.get("added_lines", 0)) for entry in entries)
    total_removed = sum(int(entry.get("removed_lines", 0)) for entry in entries)
    combined_chunks = [
        str(entry.get("edit_diff", ""))
        for entry in entries
        if str(entry.get("edit_diff", "")).strip()
    ]
    combined_diff = _bound_diff_text("\n".join(combined_chunks)) if combined_chunks else ""
    meta: dict[str, Any] = {
        "diff_path": str(entries[0]["path"]),
        "edit_diff": combined_diff,
        "added_lines": total_added,
        "removed_lines": total_removed,
    }
    if len(entries) > 1:
        meta["diff_paths"] = [str(entry["path"]) for entry in entries]
        meta["edit_diffs"] = [
            {
                "path": str(entry["path"]),
                "edit_diff": str(entry.get("edit_diff", "")),
                "added_lines": int(entry.get("added_lines", 0)),
                "removed_lines": int(entry.get("removed_lines", 0)),
            }
            for entry in entries[:8]
        ]
    return meta


_MCP_TRANSPORT_MARKERS = (
    "[transport_error]",
    "transport",
    "connection closed",
    "connection reset",
    "connection refused",
    "broken pipe",
    "end of file",
    "eof",
    "timed out",
    "timeout",
    "disconnect",
    "stdio",
    "closedresourceerror",
    "stream closed",
)


def _format_mcp_preview(value: Any, *, max_chars: int = 160) -> str:
    """Format a bounded single-line preview for structured MCP dict/list results."""

    with contextlib.suppress(ImportError):
        from noah_code.mcp_setup import format_mcp_result_preview

        return format_mcp_result_preview(value, max_chars=max_chars)
    if value is None:
        return ""
    if isinstance(value, (dict, list, tuple)):
        try:
            raw = json.dumps(value, ensure_ascii=False, separators=(", ", ": "), sort_keys=True, default=str)
        except Exception:  # noqa: BLE001
            raw = str(value)
    else:
        raw = str(value)
    return _shorten(raw, max_chars)


def _classify_mcp_activity_error(
    error: Any,
    *,
    is_mcp: bool,
    agent: Any = None,
    server: str = "",
) -> str:
    """Distinguish NOOA 0.0.13 MCPToolError (app-level, pool alive) vs transport failure."""

    if not error:
        return ""
    if isinstance(error, BaseException):
        with contextlib.suppress(ImportError):
            from noah_code.mcp_setup import is_mcp_tool_error

            if is_mcp_tool_error(error):
                return "tool_error"
        if type(error).__name__ == "MCPToolError":
            return "tool_error"
        return "transport_error" if is_mcp else ""

    text = str(error).strip()
    if not text:
        return ""
    lowered = text.lower()
    if (
        "mcptoolerror" in lowered
        or "[tool_error]" in lowered
        or ("mcp tool" in lowered and "returned an error" in lowered)
    ):
        return "tool_error"
    if "[transport_error]" in lowered:
        return "transport_error"
    if not is_mcp:
        return ""
    if server and agent is not None:
        health_map = getattr(agent, "_mcp_health", None)
        if isinstance(health_map, dict):
            record = health_map.get(server)
            last_kind = str(getattr(record, "last_error_kind", "") or "").lower()
            if last_kind in {"tool_error", "transport_error"}:
                return last_kind
    if any(marker in lowered for marker in _MCP_TRANSPORT_MARKERS):
        return "transport_error"
    return ""


def _extract_captured_media(event: Any) -> tuple[list[dict[str, str]], str]:
    """Extract safe metadata and a concise badge for captured show(Image(...)) media."""

    raw_images: Any = None
    if isinstance(event, dict):
        raw_images = event.get("images") or event.get("media")
    else:
        raw_images = getattr(event, "images", None) or getattr(event, "media", None)
    if not isinstance(raw_images, (list, tuple)) or not raw_images:
        return [], ""

    items: list[dict[str, str]] = []
    counts_by_kind: dict[str, int] = {}
    formats_by_kind: dict[str, set[str]] = {}

    for block in raw_images:
        kind = "image"
        fmt = ""
        if isinstance(block, dict):
            btype = str(block.get("type", "") or "").lower()
            if btype == "input_audio":
                kind = "audio"
                audio_info = block.get("input_audio")
                if isinstance(audio_info, dict):
                    fmt = str(audio_info.get("format", "") or "")
            elif btype == "video_url":
                kind = "video"
                vid_info = block.get("video_url")
                if isinstance(vid_info, dict):
                    fmt = str(vid_info.get("format", "") or "")
            elif btype == "file":
                kind = "file"
                file_info = block.get("file")
                if isinstance(file_info, dict):
                    fmt = str(file_info.get("format", "") or file_info.get("filename", "") or "")
            else:
                kind = "image"
                img_info = block.get("image_url")
                if isinstance(img_info, dict):
                    fmt = str(img_info.get("format", "") or "")
                    if not fmt:
                        url = str(img_info.get("url", "") or "")
                        match = re.match(r"^data:image/([A-Za-z0-9.+-]+);", url, re.IGNORECASE)
                        if match:
                            fmt = match.group(1).lower()
        clean_fmt = fmt.split("/", 1)[-1].lower().strip() if fmt else ""
        if len(clean_fmt) > 16:
            clean_fmt = clean_fmt[:16]
        items.append({"kind": kind, "format": clean_fmt})
        counts_by_kind[kind] = counts_by_kind.get(kind, 0) + 1
        if clean_fmt:
            formats_by_kind.setdefault(kind, set()).add(clean_fmt)

    if not items:
        return [], ""

    parts: list[str] = []
    for kind, count in counts_by_kind.items():
        noun = kind if count == 1 else f"{kind}s"
        fmts = sorted(formats_by_kind.get(kind, set()))
        fmt_tag = f" ({'/'.join(fmts[:2])})" if fmts else ""
        parts.append(f"{count} {noun}{fmt_tag}")
    return items, ", ".join(parts)


def _is_mcp_tool_name(name: str, agent: Any) -> tuple[bool, str]:
    """Return (is_mcp, server_name) for direct non-Python tool calls."""

    raw = (name or "").strip()
    if not raw or raw == "execute_python":
        return False, ""
    if "." in raw:
        server = raw.split(".", 1)[0]
        if server.lower() not in _KNOWN_ROOTS:
            return True, server
    health_map = getattr(agent, "_mcp_health", None)
    if isinstance(health_map, dict):
        for server_name in health_map:
            prefix = f"{server_name}."
            alt_prefix = f"{server_name}_"
            if raw.startswith(prefix) or raw.startswith(alt_prefix):
                return True, str(server_name)
    if raw.startswith("mcp_"):
        rest = raw.removeprefix("mcp_")
        server = rest.split("_", 1)[0] if "_" in rest else rest
        return True, server
    return False, ""


def serialize_agent_todos(agent: Any) -> list[dict[str, str]]:
    """Return a JSON-safe snapshot of ``agent.todos`` with effective active/blocked status."""

    todos_obj = getattr(agent, "todos", None)
    list_todos = getattr(todos_obj, "list_todos", None)
    if not callable(list_todos):
        return []
    try:
        raw_todos = list_todos()
    except Exception:  # noqa: BLE001
        return []
    if not isinstance(raw_todos, list):
        return []
    active_id = ""
    active_fn = getattr(todos_obj, "active", None)
    if callable(active_fn):
        with contextlib.suppress(Exception):
            active_todo = active_fn()
            if active_todo is not None:
                active_id = str(getattr(active_todo, "id", "") or "")
    eff_fn = getattr(todos_obj, "_effective_status", None)
    payload: list[dict[str, str]] = []
    for item in raw_todos:
        if isinstance(item, Mapping):
            tid = str(item.get("id", "") or "")
            title = str(item.get("title", "") or "")
            raw_status = str(item.get("status", "pending") or "pending").lower()
            notes = str(item.get("notes", item.get("description", "")) or "")
            priority = str(item.get("priority", "") or "")
        else:
            tid = str(getattr(item, "id", "") or "")
            title = str(getattr(item, "title", "") or "")
            raw_status = str(getattr(item, "status", "pending") or "pending").lower()
            notes = str(getattr(item, "notes", getattr(item, "description", "")) or "")
            priority = str(getattr(item, "priority", "") or "")
        status = raw_status
        if callable(eff_fn) and not isinstance(item, Mapping):
            with contextlib.suppress(Exception):
                eff = str(eff_fn(item) or raw_status).lower()
                if eff == "blocked" and raw_status != "done":
                    status = "blocked"
        if active_id and tid == active_id and status not in {"done", "blocked"}:
            status = "in_progress"
        payload.append(
            {
                "id": tid,
                "title": title,
                "status": status,
                "notes": notes,
                "priority": priority,
            }
        )
    return payload


def todos_digest(todos: Any) -> tuple[tuple[str, str, str], ...]:
    """Return a cheap, hashable change-detection digest for serialized todo payloads."""

    if not isinstance(todos, (list, tuple)):
        return ()
    rows: list[tuple[str, str, str]] = []
    for item in todos:
        if isinstance(item, Mapping):
            rows.append(
                (
                    str(item.get("id", "") or ""),
                    str(item.get("title", "") or ""),
                    str(item.get("status", "") or "").lower(),
                )
            )
    return tuple(rows)


def install_event_bridge(
    agent: Any,
    emit: EmitFn,
    usage: Any | None = None,
    budget_guard: Any | None = None,
    telemetry: Any | None = None,
) -> list[Unsubscribe]:
    """Subscribe to agent.event_manager and forward useful events to the UI.

    Returns unsubscribe callables (call all on host close / session switch).
    """
    em = agent.event_manager
    unsubs: list[Unsubscribe] = []
    pending_watermarks: dict[str, tuple[int | None, int | None, dict[str, Any]]] = {}
    pending_mcp_servers: dict[str, str] = {}
    last_watermark: tuple[int | None, int | None, dict[str, Any]] | None = None
    last_todos_digest: tuple[tuple[str, str, str], ...] = todos_digest(serialize_agent_todos(agent))

    def _emit_todos_if_changed() -> None:
        nonlocal last_todos_digest
        todos_payload = serialize_agent_todos(agent)
        digest = todos_digest(todos_payload)
        if digest != last_todos_digest:
            last_todos_digest = digest
            emit(
                HostEvent(
                    HostEventKind.STATUS,
                    "",
                    meta={"kind": "todos", "todos": todos_payload},
                )
            )

    def _capture_watermark(args: dict[str, Any]) -> tuple[int | None, int | None, dict[str, Any]]:
        ws = getattr(agent, "ws", None)
        ws_seq = getattr(ws, "_edit_seq", None)
        if not isinstance(ws_seq, int):
            ws_seq = None
        journal = getattr(agent, "_journal", None)
        current_turn = getattr(journal, "_current", None)
        mutations = getattr(current_turn, "mutations", None)
        journal_len = len(mutations) if isinstance(mutations, list) else None
        return ws_seq, journal_len, dict(args) if isinstance(args, dict) else {}

    def _collect_edit_diff_meta(
        activity_id: str,
        tool_name: str,
        result: Any = None,
    ) -> dict[str, Any]:
        nonlocal last_watermark
        mark = pending_watermarks.pop(activity_id, None) if activity_id else None
        if mark is None and not activity_id:
            mark = last_watermark
            last_watermark = None
        start_ws_seq, start_journal_len, start_args = (
            mark if mark is not None else (None, None, {})
        )

        entries: list[dict[str, Any]] = []
        ws = getattr(agent, "ws", None)
        recent_edits = getattr(ws, "_recent_edits", None)
        if start_ws_seq is not None and recent_edits is not None:
            for item in list(recent_edits):
                if isinstance(item, dict) and int(item.get("seq", 0)) > start_ws_seq:
                    path = str(item.get("path", ""))
                    if path and not is_secret_path(path):
                        entries.append(item)

        if not entries and start_journal_len is not None:
            journal = getattr(agent, "_journal", None)
            current_turn = getattr(journal, "_current", None)
            mutations = getattr(current_turn, "mutations", None)
            if isinstance(mutations, list) and len(mutations) > start_journal_len:
                for mut in mutations[start_journal_len:]:
                    mut_path = getattr(mut, "path", None)
                    if not isinstance(mut_path, str):
                        continue
                    existed = bool(getattr(mut, "existed_before", False))
                    pre = getattr(mut, "pre_bytes", None)
                    post = getattr(mut, "post_bytes", None)
                    if existed and pre is None:
                        continue
                    rel = _relative_display_path(mut_path, agent)
                    entry = _diff_entry_from_bytes(rel, pre if existed else None, post)
                    if entry is not None:
                        entries.append(entry)

        if not entries and result is not None:
            entries = _extract_direct_result_diff(tool_name, start_args, result, agent)

        return _combine_edit_diff_meta(entries)

    def observe(method: str, *args: Any) -> None:
        if telemetry is None:
            return
        with contextlib.suppress(Exception):
            getattr(telemetry, method)(*args)

    def on_tool_call(event: Any) -> None:
        nonlocal last_watermark
        # Fresh ToolCallEvent has result=None; paired completion arrives later
        # with result populated. Direct non-Python tools (e.g. return_result)
        # do not emit PythonOutput, so close their activity on that update.
        result = getattr(event, "result", None)
        name = str(getattr(event, "name", "tool") or "tool")
        activity_id = str(getattr(event, "tool_call_id", "") or getattr(event, "id", ""))
        if result is not None:
            if name != "execute_python":
                tracked_server = pending_mcp_servers.pop(activity_id, "") if activity_id else ""
                is_mcp_name, inferred_server = _is_mcp_tool_name(name, agent)
                is_mcp = bool(tracked_server) or is_mcp_name
                mcp_server = tracked_server or inferred_server
                status_raw = (
                    result.get("result_status") or result.get("status")
                    if isinstance(result, dict)
                    else getattr(result, "result_status", None) or getattr(result, "status", None)
                )
                error = (
                    result.get("error")
                    if isinstance(result, dict)
                    else getattr(result, "error", None)
                )
                if status_raw == "error" and not error:
                    error = getattr(result, "content", None)
                if error is None and isinstance(result, BaseException):
                    error = result
                status = str(status_raw or ("failed" if error else "success")).lower()
                observe("tool_finish", name, activity_id, status)
                finish_meta: dict[str, Any] = {
                    "activity_id": activity_id,
                    "tool": name,
                    "state": "finished",
                    "result_status": status,
                }
                mcp_error_kind = _classify_mcp_activity_error(
                    error,
                    is_mcp=is_mcp,
                    agent=agent,
                    server=mcp_server,
                )
                finish_text = status
                if name in DIRECT_TOOLS:
                    preview = redact_secrets(str(getattr(result, "content", "") or ""))
                    if preview and not error:
                        finish_meta["result_preview"] = _truncate(preview, 4000)
                        finish_text = f"{status} · {_shorten(preview, 140)}"
                if error:
                    detail = redact_secrets(str(error).strip())
                    finish_meta["error_detail"] = _truncate(detail, 4000)
                    finish_text = f"{status} · {_error_summary(detail)}"
                if mcp_error_kind:
                    finish_meta["mcp_error_kind"] = mcp_error_kind
                    finish_meta["mcp_pool_alive"] = mcp_error_kind == "tool_error"
                    if mcp_server:
                        finish_meta["mcp_server"] = mcp_server
                    err_label = (
                        "MCP tool error (pool alive)"
                        if mcp_error_kind == "tool_error"
                        else "MCP transport error"
                    )
                    err_snippet = _shorten(redact_secrets(str(error)), 140)
                    finish_text = f"{status} · {err_label}" + (
                        f" · {err_snippet}" if err_snippet else ""
                    )
                elif isinstance(result, dict):
                    structured: Any = None
                    if isinstance(result.get("structuredContent"), dict):
                        structured = result["structuredContent"]
                    elif (
                        is_mcp
                        and not error
                        and "diff" not in result
                        and "edit_diff" not in result
                    ):
                        structured = result
                    if structured is not None:
                        preview = _format_mcp_preview(structured, max_chars=160)
                        if preview:
                            finish_meta["structured_content"] = True
                            finish_meta["result_preview"] = preview
                            finish_text = f"{status} · {preview}"
                media_items, media_summary = _extract_captured_media(result)
                if media_items:
                    finish_meta["media_count"] = len(media_items)
                    finish_meta["media_summary"] = media_summary
                    finish_meta["captured_media"] = media_items
                    finish_text = f"{finish_text} · media: {media_summary}"
                finish_meta.update(_collect_edit_diff_meta(activity_id, name, result=result))
                emit(
                    HostEvent(
                        HostEventKind.TOOL_FINISH,
                        finish_text,
                        meta=finish_meta,
                    )
                )
                _emit_todos_if_changed()
            return
        args = getattr(event, "arguments", {}) or {}
        watermark = _capture_watermark(args)
        if activity_id:
            if len(pending_watermarks) >= 128:
                oldest = next(iter(pending_watermarks))
                del pending_watermarks[oldest]
            pending_watermarks[activity_id] = watermark
        else:
            last_watermark = watermark
        if name == "execute_python":
            code = str(args.get("code", ""))
            actions = _collect_actions(code)
            mcp_actions = [target for _start, verb, target in actions if verb == "MCP" and target]
            if mcp_actions and activity_id:
                if len(pending_mcp_servers) >= 128:
                    oldest_mcp = next(iter(pending_mcp_servers))
                    del pending_mcp_servers[oldest_mcp]
                pending_mcp_servers[activity_id] = mcp_actions[0].partition(".")[0]
            text = _describe_code_activity(code)
        elif name in DIRECT_TOOLS:
            action, key = {
                "ws_read": ("Read", "path"), "ws_edit": ("Edit", "path"),
                "ws_list": ("Glob", "pattern"), "ws_search": ("Search", "pattern"),
                "ws_checks": ("Check verification", ""), "tool_search": ("Find tool", "query"),
            }[name]
            target = args.get(key) or args.get("file_path") or args.get("pat") or ""
            text = f"{action} {_shorten(redact_secrets(str(target)), 72)}".strip()
        else:
            is_mcp_name, inferred_server = _is_mcp_tool_name(name, agent)
            if is_mcp_name and activity_id:
                if len(pending_mcp_servers) >= 128:
                    oldest_mcp = next(iter(pending_mcp_servers))
                    del pending_mcp_servers[oldest_mcp]
                pending_mcp_servers[activity_id] = inferred_server
            cleaned = name.replace("_", " ").strip().capitalize() or "Working"
            text = f"{cleaned}{(' · ' + _brief_args(args)) if args else ''}"
        observe("tool_start", name, activity_id)
        emit(
            HostEvent(
                HostEventKind.TOOL_START,
                text,
                meta={
                    "activity_id": activity_id,
                    "tool": name,
                    "state": "running",
                    "detail": _action_detail(name, args),
                },
            )
        )

    def on_python_output(event: Any) -> None:
        if usage is not None:
            usage.tool_output(event)
        raw_status = getattr(event, "execution_status", None)
        status = str(raw_status or "")
        status_value = getattr(raw_status, "value", status)
        status_lower = str(status_value or "").lower().strip()
        is_cancelled = status_lower == "cancelled" or bool(getattr(event, "cancelled", False))
        if is_cancelled:
            status_value = "cancelled"
            status_lower = "cancelled"
        raw_error = getattr(event, "error", "")
        err = redact_secrets(str(raw_error).strip()) if raw_error else ""
        stdout = (getattr(event, "stdout", "") or "").strip()
        stderr = (getattr(event, "stderr", "") or "").strip()
        activity_id = str(getattr(event, "tool_call_id", "") or getattr(event, "id", ""))
        mcp_server = pending_mcp_servers.pop(activity_id, "") if activity_id else ""
        is_mcp = bool(mcp_server)
        mcp_error_kind = _classify_mcp_activity_error(
            raw_error if isinstance(raw_error, BaseException) else err,
            is_mcp=is_mcp,
            agent=agent,
            server=mcp_server,
        )
        media_items, media_summary = _extract_captured_media(event)

        result_value = getattr(event, "value", None)
        structured_preview = ""
        if (
            isinstance(result_value, dict)
            and not err
            and not is_cancelled
            and (is_mcp or isinstance(result_value.get("structuredContent"), dict))
        ):
            payload = (
                result_value["structuredContent"]
                if isinstance(result_value.get("structuredContent"), dict)
                else result_value
            )
            structured_preview = _format_mcp_preview(payload, max_chars=160)

        parts = [str(status_value or "complete")]
        if is_cancelled:
            if stdout or stderr:
                parts.append("partial output")
                first_line = (stderr or stdout).splitlines()[0][:80]
                if first_line:
                    parts.append(first_line)
        elif err:
            if mcp_error_kind == "tool_error":
                parts.append("MCP tool error (pool alive)")
            elif mcp_error_kind == "transport_error":
                parts.append("MCP transport error")
            parts.append(_error_summary(err))
        elif stderr:
            parts.append(stderr[:200])
        elif stdout:
            line = stdout.splitlines()[0][:80]
            parts.append(line)
        elif structured_preview:
            parts.append(structured_preview)
        if media_summary:
            parts.append(f"media: {media_summary}")

        observe("tool_finish", "execute_python", activity_id, status_lower or "complete")
        # Stream truncated stdout/stderr as shell-like chunks when present
        # (including partial output captured before a ResultStatus.CANCELLED interrupt).
        if stdout:
            stdout_meta: dict[str, Any] = {
                "activity_id": activity_id,
                "stream": "stdout",
                "source": "codeact",
            }
            if is_cancelled:
                stdout_meta["partial"] = True
            emit(
                HostEvent(
                    HostEventKind.SHELL_CHUNK,
                    _truncate(stdout, 4000),
                    meta=stdout_meta,
                )
            )
        if stderr:
            stderr_meta: dict[str, Any] = {
                "activity_id": activity_id,
                "stream": "stderr",
                "source": "codeact",
            }
            if is_cancelled:
                stderr_meta["partial"] = True
            emit(
                HostEvent(
                    HostEventKind.SHELL_CHUNK,
                    _truncate(stderr, 2000),
                    meta=stderr_meta,
                )
            )
        finish_meta: dict[str, Any] = {
            "activity_id": activity_id,
            "kind": "python_output",
            "tool": "execute_python",
            "state": "finished",
            "result_status": status_lower or "complete",
        }
        if err and not is_cancelled:
            finish_meta["error_detail"] = _truncate(err, 4000)
        if is_cancelled:
            finish_meta["cancelled"] = True
            finish_meta["partial_output"] = bool(stdout or stderr)
            if stdout:
                finish_meta["partial_stdout"] = _truncate(stdout, 1000)
            if stderr:
                finish_meta["partial_stderr"] = _truncate(stderr, 1000)
        if mcp_error_kind:
            finish_meta["mcp_error_kind"] = mcp_error_kind
            finish_meta["mcp_pool_alive"] = mcp_error_kind == "tool_error"
            if mcp_server:
                finish_meta["mcp_server"] = mcp_server
        if structured_preview:
            finish_meta["structured_content"] = True
            finish_meta["result_preview"] = structured_preview
        if media_items:
            finish_meta["media_count"] = len(media_items)
            finish_meta["media_summary"] = media_summary
            finish_meta["captured_media"] = media_items
        finish_meta.update(_collect_edit_diff_meta(activity_id, "execute_python"))
        emit(
            HostEvent(
                HostEventKind.TOOL_FINISH,
                " · ".join(p for p in parts if p),
                meta=finish_meta,
            )
        )
        _emit_todos_if_changed()

    def on_loop_guard(event: Any) -> None:
        action = str(getattr(event, "action", "") or "nudged").strip().lower()
        tool_name = str(getattr(event, "tool_name", "") or "").strip()
        tool_call_id = str(getattr(event, "tool_call_id", "") or "").strip()
        repeats = int(getattr(event, "repeats", 0) or 0)
        window = int(getattr(event, "window", 0) or 0)
        content = str(getattr(event, "content", "") or "").strip()
        summary_parts = [f"Loop guard {action}"]
        if tool_name:
            summary_parts.append(f"repeated {tool_name}")
        if repeats > 0 and window > 0:
            summary_parts.append(f"{repeats}/{window} calls")
        elif repeats > 0:
            summary_parts.append(f"{repeats} repeats")
        summary = " · ".join(summary_parts)
        observe(
            "event",
            "noah.loop_guard",
            {
                "loop_guard.action": action,
                "loop_guard.tool": tool_name,
                "loop_guard.repeats": repeats,
                "loop_guard.window": window,
            },
        )
        emit(
            HostEvent.status_notice(
                summary,
                notice_kind=StatusNoticeKind.LOOP_GUARD,
                detail=content or summary,
                action=action,
                tool_name=tool_name,
                tool_call_id=tool_call_id,
                repeats=repeats,
                window=window,
            )
        )

    def on_error(event: Any) -> None:
        content = str(getattr(event, "content", event) or "")
        if _is_protocol_nudge(content):
            return
        if content:
            emit(HostEvent(HostEventKind.ERROR, _truncate(content, 1200)))

    def on_llm_start(event: Any) -> None:
        if usage is not None:
            usage.llm_start(event)
        observe("llm_start", event)
        method = getattr(event, "method_name", "")
        turn = getattr(event, "turn_number", "")
        emit(
            HostEvent(
                HostEventKind.STATUS,
                f"llm · {method} turn {turn}",
                meta={"kind": "llm_start"},
            )
        )

    def on_llm_end(event: Any) -> None:
        if usage is not None:
            usage.llm_end(event)
        observe("llm_end", event)
        ok = getattr(event, "success", True)
        emit(
            HostEvent(
                HostEventKind.STATUS,
                f"llm · {'ok' if ok else 'failed'}",
                meta={"kind": "llm_end"},
            )
        )

    def on_llm_complete(event: Any) -> None:
        if usage is not None:
            llm_client = getattr(agent, "_llm", None)
            raw_window = getattr(llm_client, "context_window", None)
            if raw_window is None:
                raw_window = getattr(llm_client, "_context_window", None)
            context_window = (
                int(raw_window) if isinstance(raw_window, int) and raw_window > 0 else None
            )
            usage.llm_complete(event, context_window=context_window)
            if budget_guard is not None and budget_guard.active:
                # EventManager treats subscribers as telemetry and swallows
                # their exceptions. Record a sticky breach here; the outer
                # BudgetedLLM rejects the next call before it reaches a provider.
                budget_guard.observe_cost_usd(usage.snapshot().cost_usd)
        observe("llm_complete", event)

    def on_reasoning(event: Any) -> None:
        text = str(getattr(event, "content", "") or "").strip()
        if text:
            emit(HostEvent(HostEventKind.REASONING, _truncate(text, 2000)))

    def on_summary(event: Any) -> None:
        text = str(getattr(event, "content", "") or getattr(event, "summary", "") or "")
        if text:
            emit(HostEvent(HostEventKind.SUMMARY, _truncate(text, 2000)))

    for etype, handler in (
        ("ToolCallEvent", on_tool_call),
        ("PythonOutput", on_python_output),
        ("LoopGuardTriggered", on_loop_guard),
        ("Error", on_error),
        ("LLMCallStart", on_llm_start),
        ("LLMCallEnd", on_llm_end),
        ("LLMResponse", on_llm_complete),
        ("Reasoning", on_reasoning),
        ("Summary", on_summary),
    ):
        try:
            unsubs.append(em.on(etype, handler))
        except Exception:  # noqa: BLE001 - event type may be unregistered
            continue

    return unsubs


def _brief_args(args: dict[str, Any]) -> str:
    if not args:
        return ""
    keys = list(args.keys())[:3]
    return ", ".join(f"{k}=…" for k in keys)


def _action_detail(name: str, args: dict[str, Any], *, limit: int = 1200) -> str:
    """Bounded raw action payload for the expandable activity inspector."""

    if name == "execute_python":
        return str(args.get("code", ""))[:limit]
    rows = []
    for key, value in list(args.items())[:6]:
        rendered = " ".join(str(value).split())
        rows.append(f"{key}: {rendered[:200]}")
    return "\n".join(rows)[:limit]


def _is_protocol_nudge(text: str) -> bool:
    """Hide CodeAct self-corrections that are not user-facing failures."""

    lowered = text.lower()
    return "plain text with no tool call" in lowered or "bare message cannot end the turn" in lowered


def _error_summary(text: str) -> str:
    """Keep the exception visible even after a long traceback or before a tool hint."""
    lines = text.splitlines()
    for line in reversed(lines):
        if re.match(r"^[\w.]*(?:Error|Exception):", line):
            return _shorten(line, 200)
    return _shorten(text, 200)


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[: limit // 2] + "\n…\n" + text[-(limit // 2) :]
