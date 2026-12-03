"""Bridge NOOA EventManager events into HostEvent for UI streaming."""

from __future__ import annotations

import contextlib
import difflib
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from noah_code.events import HostEvent, HostEventKind
from noah_code.permissions import is_secret_path

Unsubscribe = Callable[[], None]
EmitFn = Callable[[HostEvent], None]

_STRING = r"(?P<q>['\"])(?P<val>(?:(?!(?P=q)).){0,240})(?P=q)"
_PATH_CALL = re.compile(
    rf"self\.ws\.(?P<method>read|inspect|write(?:_file)?|edit|replace|"
    rf"list(?:_files)?|search)\s*\(\s*{_STRING}",
    re.IGNORECASE,
)
_RUN_CALL = re.compile(
    r"self\.ws\.(?:run|run_stream|run_trusted_readonly)\s*\(\s*"
    r"(?:(?P<q>['\"])(?P<cmd>(?:(?!(?P=q)).){1,200})(?P=q)|(?P<var>[A-Za-z_][\w.]*))",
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
_TODO_CALL = re.compile(r"self\.todos\.\w+", re.IGNORECASE)
_LSP_CALL = re.compile(r"self\.lsp\.\w+", re.IGNORECASE)
_PROCESS_CALL = re.compile(r"self\.processes\.\w+", re.IGNORECASE)
_MCP_CALL = re.compile(
    r"self\.(?!(?:ws|git|git_tools|github|lsp|web|ask|media|task|todos|processes|skills|"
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

    for match in _PATH_CALL.finditer(code):
        verb = _FILE_VERBS.get(match.group("method").lower())
        path = (match.group("val") or "").strip()
        if verb and path:
            add(match.start(), verb, path)
    if re.search(r"self\.ws\.apply_patch\s*\(", code, re.IGNORECASE):
        for path_match in _PATCH_PATH.finditer(code):
            path = path_match.group(1).strip()
            if path:
                add(path_match.start(), "Edit", path)
    for match in _RUN_CALL.finditer(code):
        command = (match.group("cmd") or "").strip()
        add(match.start(), "Bash", _shorten(command) if command else "")
    for match in _GIT_CALL.finditer(code):
        method = match.group("method").lower()
        path = (match.group("path") or "").strip()
        add(match.start(), "Git", _shorten(f"{method} {path}".strip()))
    for match in _WEB_FETCH.finditer(code):
        add(match.start(), "Fetch", _format_url(match.group("url")))
    for match in _WEB_SEARCH.finditer(code):
        add(match.start(), "Search", _shorten(match.group("query"), 56))
    for match in _TASK_CALL.finditer(code):
        method = match.group("method").lower()
        raw_name = (match.group("name") or "").strip()
        label = raw_name if method in {"run", "start"} and raw_name else method
        add(match.start(), "Task", _shorten(label, 48))
    for match in _TODO_CALL.finditer(code):
        add(match.start(), "Todos", "")
        break
    for match in _LSP_CALL.finditer(code):
        add(match.start(), "LSP", "")
        break
    for match in _PROCESS_CALL.finditer(code):
        add(match.start(), "Process", "")
        break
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
    last_watermark: tuple[int | None, int | None, dict[str, Any]] | None = None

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
                status_raw = (
                    result.get("result_status") or result.get("status")
                    if isinstance(result, dict)
                    else getattr(result, "status", None)
                )
                error = (
                    result.get("error")
                    if isinstance(result, dict)
                    else getattr(result, "error", None)
                )
                status = str(status_raw or ("failed" if error else "success")).lower()
                observe("tool_finish", name, activity_id, status)
                finish_meta: dict[str, Any] = {
                    "activity_id": activity_id,
                    "tool": name,
                    "state": "finished",
                    "result_status": status,
                }
                finish_meta.update(_collect_edit_diff_meta(activity_id, name, result=result))
                emit(
                    HostEvent(
                        HostEventKind.TOOL_FINISH,
                        status,
                        meta=finish_meta,
                    )
                )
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
            text = _describe_code_activity(code)
        else:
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
        status = str(getattr(event, "execution_status", "") or "")
        status_value = getattr(getattr(event, "execution_status", None), "value", status)
        err = (getattr(event, "error", "") or "").strip()
        stdout = (getattr(event, "stdout", "") or "").strip()
        stderr = (getattr(event, "stderr", "") or "").strip()
        parts = [str(status_value or "complete")]
        if err:
            parts.append(err[:200])
        elif stderr:
            parts.append(stderr[:200])
        elif stdout:
            line = stdout.splitlines()[0][:80]
            parts.append(line)
        activity_id = str(getattr(event, "tool_call_id", "") or getattr(event, "id", ""))
        observe("tool_finish", "execute_python", activity_id, str(status_value).lower())
        # Stream truncated stdout/stderr as shell-like chunks when present.
        if stdout:
            emit(
                HostEvent(
                    HostEventKind.SHELL_CHUNK,
                    _truncate(stdout, 4000),
                    meta={
                        "activity_id": activity_id,
                        "stream": "stdout",
                        "source": "codeact",
                    },
                )
            )
        if stderr:
            emit(
                HostEvent(
                    HostEventKind.SHELL_CHUNK,
                    _truncate(stderr, 2000),
                    meta={
                        "activity_id": activity_id,
                        "stream": "stderr",
                        "source": "codeact",
                    },
                )
            )
        finish_meta: dict[str, Any] = {
            "activity_id": activity_id,
            "kind": "python_output",
            "tool": "execute_python",
            "state": "finished",
            "result_status": str(status_value).lower(),
        }
        finish_meta.update(_collect_edit_diff_meta(activity_id, "execute_python"))
        emit(
            HostEvent(
                HostEventKind.TOOL_FINISH,
                " · ".join(p for p in parts if p),
                meta=finish_meta,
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


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[: limit // 2] + "\n…\n" + text[-(limit // 2) :]
