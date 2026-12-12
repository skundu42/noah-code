"""Small typed provider surface. Only fixed broker paths are dispatchable here."""

from __future__ import annotations

import asyncio
import difflib
import json
from collections import OrderedDict
from dataclasses import dataclass
from typing import Annotated, Any

from nooa.context_blocks import ResultStatus, ToolCallEvent, ToolResult
from nooa.unifiedllm import Tool
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, ValidationError

from noah_code.redaction import redact_secrets


class _Args(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


class _File(_Args):
    path: str = Field(
        validation_alias=AliasChoices("path", "file_path", "file", "filename", "target_file")
    )


class _Read(_File):
    full: bool = False
    lines: int | Annotated[list[int], Field(min_length=2, max_length=2)] | None = None


class _List(_Args):
    pattern: str = Field(default="**/*", validation_alias=AliasChoices("pattern", "pat", "glob"))
    path: str = Field(default=".", validation_alias=AliasChoices("path", "directory", "dir"))


class _Search(_Args):
    pattern: str = Field(
        validation_alias=AliasChoices("pattern", "pat", "query", "text", "search_pattern")
    )
    path: str = Field(
        default=".", validation_alias=AliasChoices("path", "directory", "dir", "search_path")
    )
    paths: str | list[str] | None = None
    regex: bool = True
    glob: str | None = None
    context_lines: int = Field(default=0, ge=0)
    case_sensitive: bool | None = None
    files_only: bool = False


class _Edit(_File):
    old: str = Field(
        min_length=1,
        validation_alias=AliasChoices(
            "old", "old_string", "old_str", "old_text", "search", "target_content"
        ),
    )
    new: str = Field(
        validation_alias=AliasChoices(
            "new",
            "new_string",
            "new_str",
            "new_text",
            "replace",
            "replacement",
            "replacement_content",
        )
    )


class _Discover(_Args):
    query: str = Field(min_length=1, max_length=160)


@dataclass(frozen=True)
class DirectTool:
    path: tuple[str, str]
    model: type[_Args]
    description: str


DIRECT_TOOLS = {
    "ws_read": DirectTool(
        ("ws", "read"),
        _Read,
        "Read text or changes since last read. full=true resets. lines: count or [first,last], 1-based.",
    ),
    "ws_list": DirectTool(("ws", "list"), _List, "List workspace paths by glob."),
    "ws_search": DirectTool(
        ("ws", "search"), _Search, "Search files by regex or literal (regex=false)."
    ),
    "ws_edit": DirectTool(("ws", "edit"), _Edit, "Replace unique text in a file you have read."),
    "ws_checks": DirectTool(
        ("ws", "checks"), _Args, "Show recorded verification results for current files."
    ),
    "tool_search": DirectTool(
        ("tools", "search"), _Discover, "Find Python tools by topic or get usage by exact name."
    ),
}


def provider_tools(*, readonly: bool) -> list[Tool]:
    # NOOA consumes the schema here. Execution always goes through the strategy.
    return [
        Tool(
            name=name,
            description=entry.description,
            callable=entry.model,
            parameters_model=entry.model,
        )
        for name, entry in DIRECT_TOOLS.items()
        if not (readonly and name == "ws_edit")
    ]


class ReadHistory:
    """Session-local previews, never returned as Python edit anchors."""

    def __init__(self) -> None:
        self._entries: OrderedDict[tuple[str, object], tuple[str, str]] = OrderedDict()

    def clear(self) -> None:
        self._entries.clear()

    def render(
        self,
        match: Any,
        lines: Any,
        *,
        full: bool,
        tag: str,
        manager: Any,
    ) -> str:
        text = str(getattr(match, "text", match))
        # A bounded preview has no contiguous source position. Never diff it.
        if not hasattr(match, "start"):
            self.clear()
            return text
        key = (match.path, (1, lines) if isinstance(lines, int) else lines)
        previous = self._entries.pop(key, None)
        if len(text) > 32_000:
            return text
        baseline_tag = tag
        rendered = text
        if previous and not full and previous[0] in manager.keys():  # noqa: SIM118 - active tags only
            original_tag, old = previous
            if old == text:
                rendered = "[unchanged since last read; full=true for text]"
                baseline_tag = original_tag
            elif old.endswith("\n") == text.endswith("\n"):
                diff = "\n".join(
                    difflib.unified_diff(
                        old.split("\n"), text.split("\n"), "previous", "current", n=2, lineterm=""
                    )
                )
                header = f"[changes since last read, relative to line {match.start}]"
                if (
                    diff
                    and len(diff) + len(header) + 1 < len(text)
                    and diff.count("\n") + 2 <= len(text.splitlines())
                ):
                    rendered = f"{header}\n{diff}"
                    baseline_tag = original_tag
        self._entries[key] = baseline_tag, text
        if len(self._entries) > 16:
            self._entries.popitem(last=False)
        return rendered


async def _invoke(agent: Any, executor: Any, entry: DirectTool, args: dict[str, Any]) -> Any:
    root, method = entry.path
    if getattr(agent, "_readonly", False) and entry.path == ("ws", "edit"):
        raise PermissionError("Read-only child cannot edit files")
    if executor is not None:
        reply = await executor._dispatch_tool_call(
            {
                "kind": "call",
                "path": list(entry.path),
                "args": (),
                "kwargs": args,
            }
        )
        if not reply["ok"]:
            raise ValueError(f"{reply['error_type']}: {reply['error']}")
        value = reply["result"]
    elif root == "tools":
        value = agent.tools.search(**args)
    else:
        # Explicit in-process mode still uses the permission-gated workspace.
        value = await getattr(agent.ws, method)(**args)

    if method == "read":
        return value
    if method == "list":
        return "\n".join(value) or "(no files)"
    if entry.path == ("ws", "search"):
        if value.returncode not in (0, 1):
            raise ValueError(value.stderr or f"Search exited with {value.returncode}")
        return "\n".join(filter(None, (value.stdout, value.stderr))) or "(no matches)"
    return str(value)


async def run_direct(
    tool_call: Any, runtime: Any, session: Any, llm_response_id: str | None
) -> bool:
    """Keep one replayable event per call, including failures and cancellation."""
    entry = DIRECT_TOOLS[tool_call.name]
    manager = runtime.event_manager
    agent = runtime.agent
    try:
        raw = json.loads(tool_call.arguments)
    except (ValueError, TypeError, RecursionError):
        raw = None
    event = ToolCallEvent(
        tool_call_id=tool_call.id,
        name=tool_call.name,
        arguments=raw if isinstance(raw, dict) else {},
        llm_response_id=llm_response_id,
    )
    tag = manager.add(event)
    status = ResultStatus.ERROR
    text = "Tool call interrupted"
    try:
        if not isinstance(raw, dict):
            raise ValueError("Expected a JSON object")
        if tool_call.name == "ws_read" and "lines" not in raw:
            from noah_code.llm_replies import _coerce_lines_arg

            lines = _coerce_lines_arg(raw)
            if lines is not None:
                keys = {"start", "end", "start_line", "end_line", "offset", "limit"}
                raw = {k: v for k, v in raw.items() if k not in keys}
                raw["lines"] = list(lines) if isinstance(lines, tuple) else lines
        args = entry.model.model_validate(raw).model_dump()
        if tool_call.name == "ws_read" and isinstance(args.get("lines"), list):
            args["lines"] = tuple(args["lines"])
        full = args.pop("full", False)
        value = await _invoke(agent, session.sandbox_executor, entry, args)
        if tool_call.name == "ws_read":
            if agent._config.efficiency.incremental_reads:
                text = agent._read_history.render(
                    value, args.get("lines"), full=full, tag=tag, manager=manager
                )
            else:
                text = str(getattr(value, "text", value))
        else:
            text = value
        original = text
        try:
            text = agent.ws._bound(text)
        except (OSError, RuntimeError):
            # A completed edit must never be reported as failed just because its
            # output could not be stored. Repeating it could change another match.
            text = text[:1000] + "\n[Output truncated. Full result could not be stored.]"
        if tool_call.name == "ws_read" and text != original:
            agent._read_history.clear()
        status = ResultStatus.COMPLETE
    except asyncio.CancelledError:
        status = ResultStatus.CANCELLED
        raise
    except ValidationError as exc:
        problems = [
            f"{'.'.join(map(str, err['loc']))}: {err['msg']}"
            for err in exc.errors(include_input=False)[:4]
        ]
        text = "Invalid arguments: " + ", ".join(problems)
    except Exception as exc:
        text = f"{type(exc).__name__}: {exc}"
    finally:
        if status == ResultStatus.ERROR:
            session.record_error()
            text = redact_secrets(text)[:2000]
        result = ToolResult(tool_call_id=tool_call.id, content=text, result_status=status)
        manager.update(tag, result=result)
        # EventManager.update persists silently. Notify activity subscribers once.
        manager.add(event.model_copy(update={"result": result}), record=False)
    return status == ResultStatus.COMPLETE
