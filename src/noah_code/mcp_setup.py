"""MCP configuration, persistence, and attachment for CodingAgent."""

from __future__ import annotations

import contextlib
import os
import re
import sys
import threading
import types
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager, suppress
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from noah_code.browser import PLAYWRIGHT_MCP_PACKAGE, is_browser_preset

if TYPE_CHECKING:
    import asyncio

    from noah_code.approvals import ApprovalBroker
    from noah_code.config import NoahCodeConfig
    from noah_code.permissions import PermissionEngine

_RESERVED_AGENT_ATTRS = frozenset(
    {
        "agent_id",
        "approvals",
        "ask",
        "browse",
        "computer",
        "context",
        "engine",
        "event_manager",
        "events",
        "git",
        "github",
        "journal",
        "lsp",
        "media",
        "memory",
        "message",
        "mode",
        "plan",
        "processes",
        "producers",
        "queue_manager",
        "skills",
        "task",
        "todos",
        "tools",
        "user_messages",
        "v",
        "vars",
        "web",
        "workspace_root",
        "ws",
        "_approvals",
        "_budget_guard",
        "_config",
        "_coordinator",
        "_engine",
        "_journal",
        "_llm",
        "_lightweight_llm",
        "_mcp_health",
        "_mcp_stdio_pools",
        "_observability_event_manager",
        "_observability_unsubs",
        "_runtime",
        "_sandbox_approved_roots",
        "_shell",
        "_usage_tracker",
    }
)
_MUTATING_MCP_TOOL = re.compile(
    r"^(?:create|update|delete|remove|send|post|put|patch|comment|reply|push|"
    r"merge|close|write|set|add|upload|publish|execute|run|trigger|cancel|approve|reject)(?:_|$)",
    re.IGNORECASE,
)
_READ_ONLY_BROWSER_TOOLS = frozenset(
    {"browser_snapshot", "browser_console_messages", "browser_network_requests"}
)
_STDIO_TRANSPORT_ERROR_NAMES = frozenset(
    {
        "ClosedResourceError",
        "BrokenResourceError",
        "EndOfStream",
    }
)
_STDIO_TRANSPORT_ERROR_MARKERS = (
    "broken pipe",
    "eof",
    "end of stream",
    "endofstream",
    "closed resource",
    "closedresourceerror",
    "brokenresourceerror",
    "connection closed",
    "connection reset",
    "process exited",
    "not running",
)


def browser_tool_mutates(name: str, arguments: dict[str, Any] | None = None) -> bool:
    """Fail closed for browser actions, including arbitrary script evaluation.

    Even navigation can trigger server-side changes. The narrow read catalog
    stops being read-only when asked to save output to a file.
    """

    name = name.lower()
    if not name.startswith("browser_"):
        return False
    return name not in _READ_ONLY_BROWSER_TOOLS or bool((arguments or {}).get("filename"))


def _iter_exception_chain(exc: BaseException) -> list[BaseException]:
    seen: set[int] = set()
    stack: list[BaseException] = [exc]
    found: list[BaseException] = []
    while stack:
        current = stack.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        found.append(current)
        if isinstance(current, BaseExceptionGroup):
            stack.extend(current.exceptions)
        if current.__cause__ is not None:
            stack.append(current.__cause__)
        if current.__context__ is not None:
            stack.append(current.__context__)
    return found


def is_mcp_tool_error(exc: BaseException) -> bool:
    """Return True when ``exc`` is an application-level MCP ``MCPToolError`` (``isError``).

    Application-level tool errors mean the MCP server responded cleanly and
    reported a tool failure; they must never be treated as stdio transport
    disconnects or trigger pool teardown/retries.
    """

    mcp_tool_error_cls: type[BaseException] | None = None
    mcp_tool_mod = sys.modules.get("nooa.mcp.tool")
    if mcp_tool_mod is not None:
        candidate = getattr(mcp_tool_mod, "MCPToolError", None)
        if isinstance(candidate, type) and issubclass(candidate, BaseException):
            mcp_tool_error_cls = candidate
    if mcp_tool_error_cls is None:
        mcp_mod = sys.modules.get("nooa.mcp")
        if mcp_mod is not None:
            candidate = getattr(mcp_mod, "MCPToolError", None)
            if isinstance(candidate, type) and issubclass(candidate, BaseException):
                mcp_tool_error_cls = candidate

    for item in _iter_exception_chain(exc):
        if mcp_tool_error_cls is not None and isinstance(item, mcp_tool_error_cls):
            return True
        if type(item).__name__ == "MCPToolError":
            return True
    return False


def classify_mcp_error(exc: BaseException) -> Literal["tool_error", "transport_error"]:
    """Distinguish application-level MCP tool errors from transport failures."""

    return "tool_error" if is_mcp_tool_error(exc) else "transport_error"


def format_mcp_result_preview(value: Any, *, max_chars: int = 200) -> str:
    """Format a concise single-line preview of an MCP result for logs and UI status.

    Typed ``dict`` results from ``structuredContent`` stay untouched for CodeAct
    cells; this helper only builds bounded human-readable summaries.
    """

    if max_chars <= 0:
        return ""
    if value is None:
        return ""
    if isinstance(value, dict):
        import json

        try:
            raw = json.dumps(
                value,
                ensure_ascii=False,
                separators=(", ", ": "),
                sort_keys=True,
                default=str,
            )
        except Exception:  # noqa: BLE001
            raw = str(value)
    elif isinstance(value, list | tuple):
        import json

        try:
            raw = json.dumps(
                list(value),
                ensure_ascii=False,
                separators=(", ", ": "),
                default=str,
            )
        except Exception:  # noqa: BLE001
            raw = str(value)
    else:
        raw = str(value)
    cleaned = " ".join(re.sub(r"[\x00-\x1f\x7f]+", " ", raw).split())
    if len(cleaned) <= max_chars:
        return cleaned
    if max_chars == 1:
        return cleaned[:1]
    return cleaned[: max_chars - 1].rstrip() + "…"


def _format_mcp_error_message(exc: BaseException, *, max_chars: int = 400) -> str:
    if is_mcp_tool_error(exc):
        server = getattr(exc, "server", None)
        tool = getattr(exc, "tool", None)
        detail = getattr(exc, "message", None)
        if detail and server and tool:
            raw = f"{server}.{tool}: {detail}"
        elif detail:
            raw = str(detail)
        else:
            raw = str(exc)
    else:
        raw = str(exc) or type(exc).__name__
    return format_mcp_result_preview(raw, max_chars=max_chars)


@dataclass
class MCPServerHealth:
    """Per-server MCP runtime health distinguishing tool vs transport errors."""

    name: str
    transport: str = "unknown"
    calls: int = 0
    tool_errors: int = 0
    result_errors: int = 0
    transport_errors: int = 0
    reconnects: int = 0
    last_tool: str = ""
    last_error_kind: str = ""
    last_error: str = ""
    last_result_preview: str = ""
    pool_connected: bool | None = None

    @property
    def total_errors(self) -> int:
        return self.tool_errors + self.result_errors + self.transport_errors

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "transport": self.transport,
            "calls": self.calls,
            "tool_errors": self.tool_errors,
            "result_errors": self.result_errors,
            "transport_errors": self.transport_errors,
            "reconnects": self.reconnects,
            "total_errors": self.total_errors,
            "last_tool": self.last_tool,
            "last_error_kind": self.last_error_kind,
            "last_error": self.last_error,
            "last_result_preview": self.last_result_preview,
            "pool_connected": self.pool_connected,
        }


_MCP_HEALTH_LOCK = threading.Lock()
_GLOBAL_MCP_HEALTH: dict[str, MCPServerHealth] = {}


def reset_mcp_health_registry() -> None:
    """Clear the process-level MCP health registry (primarily for test isolation)."""

    with _MCP_HEALTH_LOCK:
        _GLOBAL_MCP_HEALTH.clear()


def _read_nooa_mcp_result_errors() -> list[str]:
    """Read live NOOA ``McpHarnessMetrics.result_errors`` without mutating metrics state."""

    metrics_mod = sys.modules.get("nooa.mcp.metrics")
    harness_mod = sys.modules.get("nooa.runtime.harness_metrics")
    if metrics_mod is None or harness_mod is None:
        return []
    mcp_metrics_cls = getattr(metrics_mod, "McpHarnessMetrics", None)
    harness_cls = getattr(harness_mod, "HarnessMetrics", None)
    get_harness_metrics = getattr(harness_mod, "get_harness_metrics", None)
    if mcp_metrics_cls is None or not isinstance(harness_cls, type) or not callable(get_harness_metrics):
        return []
    hm = get_harness_metrics()
    if not isinstance(hm, harness_cls):
        return []
    ext = getattr(hm, "_extensions", {}).get(mcp_metrics_cls)
    if ext is None:
        return []
    raw = getattr(ext, "result_errors", ())
    return [str(item) for item in raw if item]


def get_mcp_server_health(agent: Any | None = None) -> dict[str, dict[str, Any]]:
    """Return structured per-server MCP health combining local tracking & NOOA McpHarnessMetrics."""

    source: dict[str, MCPServerHealth] = {}
    pools: dict[str, Any] = {}
    if agent is not None:
        tracked = getattr(agent, "_mcp_health", None)
        if isinstance(tracked, dict):
            source = {
                str(key): value
                for key, value in tracked.items()
                if isinstance(value, MCPServerHealth)
            }
        raw_pools = getattr(agent, "_mcp_stdio_pools", None)
        if isinstance(raw_pools, dict):
            pools = dict(raw_pools)
    else:
        with _MCP_HEALTH_LOCK:
            source = dict(_GLOBAL_MCP_HEALTH)

    snapshot: dict[str, dict[str, Any]] = {}
    for srv_name, health in sorted(source.items()):
        row = health.to_dict()
        attr = re_attr(srv_name)
        pool = pools.get(attr)
        if isinstance(pool, _PersistentStdioSession):
            row["pool_connected"] = pool.is_connected
        snapshot[srv_name] = row

    # Merge live NOOA McpHarnessMetrics result_errors (calls formatted as "<server>.<tool>").
    harness_calls = _read_nooa_mcp_result_errors()
    harness_by_server: dict[str, list[str]] = {}
    for call in harness_calls:
        server_name = call.partition(".")[0].strip() or "unknown"
        harness_by_server.setdefault(server_name, []).append(call)

    for srv_name, calls in harness_by_server.items():
        if srv_name in snapshot:
            merged_result_errors = max(int(snapshot[srv_name]["result_errors"]), len(calls))
            snapshot[srv_name]["result_errors"] = merged_result_errors
            snapshot[srv_name]["total_errors"] = (
                int(snapshot[srv_name]["tool_errors"])
                + merged_result_errors
                + int(snapshot[srv_name]["transport_errors"])
            )
            snapshot[srv_name]["result_error_calls"] = list(calls)
        else:
            synthetic = MCPServerHealth(
                name=srv_name,
                result_errors=len(calls),
                last_error_kind="result_error",
                last_tool=calls[-1].partition(".")[2] if "." in calls[-1] else calls[-1],
            ).to_dict()
            synthetic["result_error_calls"] = list(calls)
            snapshot[srv_name] = synthetic

    return snapshot


def mcp_health_totals(agent: Any | None = None) -> dict[str, Any]:
    """Return aggregate MCP error & call counters distinguishing tool vs transport errors."""

    servers = get_mcp_server_health(agent)
    harness_calls = _read_nooa_mcp_result_errors()
    return {
        "calls": sum(int(row["calls"]) for row in servers.values()),
        "tool_errors": sum(int(row["tool_errors"]) for row in servers.values()),
        "result_errors": sum(int(row["result_errors"]) for row in servers.values()),
        "transport_errors": sum(int(row["transport_errors"]) for row in servers.values()),
        "reconnects": sum(int(row["reconnects"]) for row in servers.values()),
        "result_error_calls": harness_calls,
        "servers": servers,
    }


def _is_stdio_transport_error(exc: BaseException) -> bool:
    if is_mcp_tool_error(exc):
        return False
    for item in _iter_exception_chain(exc):
        if isinstance(
            item,
            (BrokenPipeError, EOFError, ConnectionError, ProcessLookupError),
        ):
            return True
        if type(item).__name__ in _STDIO_TRANSPORT_ERROR_NAMES:
            return True
        text = str(item).lower()
        if any(marker in text for marker in _STDIO_TRANSPORT_ERROR_MARKERS):
            return True
    return False


class _PersistentStdioSession:
    """Keep one stdio MCP server process/session alive across tool calls.

    Runs ``connect_to_server()`` inside a dedicated task so ``anyio`` task
    groups are always entered and exited on the same asyncio task.
    """

    def __init__(
        self, connect_factory: Callable[[], AbstractAsyncContextManager[Any]]
    ) -> None:
        import asyncio

        self._connect_factory = connect_factory
        self._lock = asyncio.Lock()
        self._runner_task: asyncio.Task[None] | None = None
        self._ready: asyncio.Future[Any] | None = None
        self._stop_event: asyncio.Event | None = None

    @property
    def is_connected(self) -> bool:
        return (
            self._runner_task is not None
            and not self._runner_task.done()
            and self._ready is not None
            and self._ready.done()
            and not self._ready.cancelled()
            and self._ready.exception() is None
        )

    @property
    def runner_failed(self) -> bool:
        return self._runner_task is not None and self._runner_task.done()

    async def _run(
        self,
        ready: asyncio.Future[Any],
        stop_event: asyncio.Event,
    ) -> None:
        import asyncio

        try:
            async with self._connect_factory() as session:
                if not ready.done():
                    ready.set_result(session)
                await stop_event.wait()
        except BaseException as exc:
            if not ready.done():
                ready.set_exception(exc)
            elif not isinstance(exc, asyncio.CancelledError):
                raise

    async def _ensure_session_locked(self) -> Any:
        import asyncio

        if self.is_connected and self._ready is not None:
            return self._ready.result()
        await self._teardown_locked()
        loop = asyncio.get_running_loop()
        ready: asyncio.Future[Any] = loop.create_future()
        stop_event = asyncio.Event()
        task = asyncio.create_task(self._run(ready, stop_event))
        self._runner_task = task
        self._ready = ready
        self._stop_event = stop_event
        try:
            return await ready
        except BaseException:
            await self._teardown_locked()
            raise

    async def _teardown_locked(self) -> None:
        import asyncio

        task = self._runner_task
        stop_event = self._stop_event
        self._runner_task = None
        self._ready = None
        self._stop_event = None
        if stop_event is not None:
            stop_event.set()
        if task is not None:
            if not task.done():
                try:
                    await asyncio.wait_for(asyncio.shield(task), timeout=3.0)
                except (TimeoutError, BaseException):
                    task.cancel()
                    with suppress(BaseException):
                        await task
            else:
                with suppress(BaseException):
                    task.result()

    @asynccontextmanager
    async def connect(self) -> AsyncIterator[Any]:
        async with self._lock:
            session = await self._ensure_session_locked()
            try:
                yield session
            except BaseException as exc:
                if self.runner_failed or (
                    not is_mcp_tool_error(exc) and _is_stdio_transport_error(exc)
                ):
                    await self._teardown_locked()
                raise

    async def aclose(self) -> None:
        async with self._lock:
            await self._teardown_locked()


def _install_persistent_stdio_pool(tool: Any) -> _PersistentStdioSession | None:
    import inspect

    client = getattr(tool, "_client", None)
    if client is None or getattr(client, "transport", None) != "stdio":
        return None
    connect = getattr(client, "connect_to_server", None)
    if not callable(connect) or inspect.iscoroutinefunction(connect):
        return None
    existing = getattr(client, "_noah_stdio_pool", None)
    if isinstance(existing, _PersistentStdioSession):
        return existing
    pool = _PersistentStdioSession(connect)
    client.connect_to_server = pool.connect
    with suppress(Exception):
        client._noah_stdio_pool = pool
    with suppress(Exception):
        tool._noah_stdio_pool = pool
    return pool


async def close_mcp_servers(agent: Any) -> None:
    """Close all persistent stdio MCP sessions attached to ``agent``."""

    pools: list[_PersistentStdioSession] = []
    seen: set[int] = set()
    tracked = getattr(agent, "_mcp_stdio_pools", None)
    if isinstance(tracked, dict):
        for pool in list(tracked.values()):
            if isinstance(pool, _PersistentStdioSession) and id(pool) not in seen:
                seen.add(id(pool))
                pools.append(pool)
        tracked.clear()
    elif isinstance(tracked, list):
        for pool in list(tracked):
            if isinstance(pool, _PersistentStdioSession) and id(pool) not in seen:
                seen.add(id(pool))
                pools.append(pool)
        tracked.clear()

    agent_dict = getattr(agent, "__dict__", None)
    if isinstance(agent_dict, dict):
        for value in list(agent_dict.values()):
            pool = getattr(value, "_noah_stdio_pool", None)
            if pool is None:
                client = getattr(value, "_client", None)
                pool = getattr(client, "_noah_stdio_pool", None)
            if isinstance(pool, _PersistentStdioSession) and id(pool) not in seen:
                seen.add(id(pool))
                pools.append(pool)

    if pools:
        import asyncio

        await asyncio.gather(*(pool.aclose() for pool in pools), return_exceptions=True)

    health_map = getattr(agent, "_mcp_health", None)
    if isinstance(health_map, dict):
        for entry in health_map.values():
            if isinstance(entry, MCPServerHealth) and entry.transport == "stdio":
                entry.pool_connected = False


_REAL_PATH_HOME = Path.home


def _resolve_user_home(home: Path | None = None) -> Path:
    if home is not None:
        return home.expanduser()
    if Path.home != _REAL_PATH_HOME:
        return Path.home().expanduser()
    from noah_code.skills_setup import _default_user_home

    return _default_user_home()


@dataclass(frozen=True)
class MCPPreset:
    """Built-in one-click MCP server preset."""

    key: str
    label: str
    transport: str
    target: str
    description: str
    env_var: str | None = None

    def to_spec(self) -> dict[str, Any]:
        if self.transport == "stdio":
            import shlex

            parts = shlex.split(self.target)
            return {
                "command": parts[0],
                "args": parts[1:],
                "transport": "stdio",
            }
        return {
            "url": self.target,
            "transport": "streamable-http",
        }


MCP_PRESETS: tuple[MCPPreset, ...] = (
    MCPPreset(
        "context7",
        "Context7 Docs",
        "stdio",
        "npx -y @upstash/context7-mcp@latest",
        "Up-to-date library & framework docs",
        None,
    ),
    MCPPreset(
        "playwright",
        "Playwright Browser",
        "stdio",
        f"npx -y {PLAYWRIGHT_MCP_PACKAGE} --isolated --browser chrome --headless",
        "Browser automation & inspection",
        None,
    ),
    MCPPreset(
        "filesystem",
        "Filesystem",
        "stdio",
        "npx -y @modelcontextprotocol/server-filesystem .",
        "Scoped local file operations",
        None,
    ),
    MCPPreset(
        "fetch",
        "Web Fetch",
        "stdio",
        "uvx mcp-server-fetch",
        "Fetch & convert web pages to Markdown",
        None,
    ),
    MCPPreset(
        "memory",
        "Knowledge Graph Memory",
        "stdio",
        "npx -y @modelcontextprotocol/server-memory",
        "Persistent entity/relation graph memory",
        None,
    ),
    MCPPreset(
        "sequential-thinking",
        "Sequential Thinking",
        "stdio",
        "npx -y @modelcontextprotocol/server-sequential-thinking",
        "Structured step-by-step problem decomposition",
        None,
    ),
    MCPPreset(
        "github",
        "GitHub",
        "stdio",
        "npx -y @modelcontextprotocol/server-github",
        "Repos, issues, PRs, and code search",
        "GITHUB_PERSONAL_ACCESS_TOKEN",
    ),
    MCPPreset(
        "postgres",
        "PostgreSQL",
        "stdio",
        "npx -y @modelcontextprotocol/server-postgres",
        "Inspect schemas & run read-only SQL",
        "POSTGRES_URL",
    ),
    MCPPreset(
        "brave-search",
        "Brave Search",
        "stdio",
        "npx -y @modelcontextprotocol/server-brave-search",
        "Web & local search via Brave API",
        "BRAVE_API_KEY",
    ),
    MCPPreset(
        "linear",
        "Linear",
        "http",
        "https://mcp.linear.app/mcp",
        "Issues, projects, and cycles",
        None,
    ),
    MCPPreset(
        "sentry",
        "Sentry",
        "http",
        "https://mcp.sentry.dev/mcp",
        "Production errors, traces, and issues",
        None,
    ),
    MCPPreset(
        "cloudflare-docs",
        "Cloudflare Docs",
        "http",
        "https://docs.mcp.cloudflare.com/mcp",
        "Search Cloudflare developer documentation",
        None,
    ),
)


def list_mcp_presets() -> tuple[MCPPreset, ...]:
    """Return built-in one-click MCP server presets."""

    return MCP_PRESETS


def get_mcp_preset(key: str) -> MCPPreset:
    """Look up a built-in MCP preset by key (case-insensitive)."""

    normalized = key.strip().lower()
    for preset in MCP_PRESETS:
        if preset.key == normalized:
            return preset
    raise KeyError(f"unknown MCP preset: {key}")


def parse_mcp_add_target(tokens: list[str] | tuple[str, ...]) -> tuple[str, str, str]:
    """Parse ``[stdio|http] NAME TARGET...`` or shorthand ``NAME URL_OR_CMD...``."""

    import shlex

    parts = [part for part in tokens if part]
    if len(parts) < 2:
        raise ValueError("usage: mcp add [stdio|http] NAME URL_OR_COMMAND…")
    first = parts[0].lower()
    if first == "stdio":
        if len(parts) < 3:
            raise ValueError("usage: mcp add stdio NAME COMMAND…")
        return "stdio", parts[1], shlex.join(parts[2:])
    if first in {"http", "streamable-http"}:
        if len(parts) != 3:
            raise ValueError("usage: mcp add http NAME URL")
        return "http", parts[1], parts[2]
    name = parts[0]
    rest = parts[1:]
    if len(rest) == 1 and rest[0].lower().startswith(("http://", "https://")):
        return "http", name, rest[0]
    return "stdio", name, shlex.join(rest)


@dataclass(frozen=True)
class MCPServerInfo:
    name: str
    transport: str
    target: str
    source: str


@dataclass(frozen=True)
class MCPInstallResult:
    attached: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()

    def __str__(self) -> str:
        if not self.attached and not self.errors:
            return "mcp: none configured"
        parts = [f"attached={list(self.attached)}"] if self.attached else []
        if self.errors:
            parts.append(f"errors={list(self.errors)}")
        return "mcp: " + " ".join(parts)


def mcp_config_paths(workspace: Path, *, home: Path | None = None) -> list[Path]:
    user_home = _resolve_user_home(home)
    return [
        user_home / ".config" / "noah-code" / "mcp.json",
        workspace / ".mcp.json",
        workspace / ".noah-code" / "mcp.json",
    ]


def mcp_source_is_trusted(source: str, *, home: Path | None = None) -> bool:
    """Return True when the MCP catalog entry came from user-owned configuration."""

    if source == "user config.toml":
        return True
    user_home = _resolve_user_home(home)
    trusted = user_home / ".config" / "noah-code" / "mcp.json"
    try:
        return Path(source).expanduser().resolve() == trusted.resolve()
    except OSError:
        return False


def _server_mapping(data: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(data, dict):
        return {}
    candidate = data.get("mcpServers", data.get("servers", data))
    if not isinstance(candidate, dict):
        return {}
    return {str(name): dict(spec) for name, spec in candidate.items() if isinstance(spec, dict)}


def _normalize_oauth_scope(value: Any) -> str | None:
    if isinstance(value, str):
        cleaned = value.strip()
        return cleaned or None
    if isinstance(value, list | tuple | set):
        joined = " ".join(str(part).strip() for part in value if str(part).strip())
        return joined or None
    return None


def _normalized_spec(spec: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(spec)
    kind = str(normalized.pop("type", "") or "").lower()
    if kind in {"http", "streamable-http"}:
        normalized.setdefault("transport", "streamable-http")
    elif kind == "sse":
        normalized.setdefault("transport", "sse")
    elif kind == "stdio":
        normalized.setdefault("transport", "stdio")
    if normalized.get("url") and not normalized.get("transport"):
        normalized["transport"] = "streamable-http"

    if "oauth_scopes" in normalized:
        raw_scopes = normalized.pop("oauth_scopes")
        if normalized.get("oauth_scope") is None:
            mapped_scope = _normalize_oauth_scope(raw_scopes)
            if mapped_scope is not None:
                normalized["oauth_scope"] = mapped_scope
    elif "oauth_scope" in normalized:
        mapped_scope = _normalize_oauth_scope(normalized["oauth_scope"])
        if mapped_scope is not None:
            normalized["oauth_scope"] = mapped_scope
        else:
            normalized.pop("oauth_scope", None)

    if "oauth_callback_port" in normalized:
        raw_port = normalized.pop("oauth_callback_port")
        if not normalized.get("oauth_redirect_uri") and raw_port is not None:
            port = int(raw_port)
            if not (0 <= port <= 65535):
                raise ValueError("oauth_callback_port must be between 0 and 65535")
            normalized["oauth_redirect_uri"] = f"http://127.0.0.1:{port}/callback"

    allowed = {
        "args",
        "command",
        "env",
        "headers",
        "oauth_client_id",
        "oauth_manual",
        "oauth_open_browser",
        "oauth_redirect_uri",
        "oauth_scope",
        "oauth_timeout",
        "transport",
        "url",
    }
    return {key: value for key, value in normalized.items() if key in allowed}


def load_mcp_servers(
    workspace: Path,
    config: NoahCodeConfig,
    *,
    home: Path | None = None,
    extra_servers: dict[str, dict[str, Any]] | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """Merge Claude/Cursor-style JSON, untrusted session requests, and trusted Noah config."""

    import json

    servers: dict[str, dict[str, Any]] = {}
    sources: dict[str, str] = {}
    if isinstance(extra_servers, dict):
        for name, spec in _server_mapping(extra_servers).items():
            servers[name] = spec
            sources[name] = "client session"
    for path in mcp_config_paths(workspace, home=home):
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        for name, spec in _server_mapping(data).items():
            if spec.get("disabled") is True or spec.get("enabled") is False:
                servers.pop(name, None)
                sources.pop(name, None)
                continue
            servers[name] = _normalized_spec(spec)
            sources[name] = str(path)

    # Trusted user config has highest precedence and accepts either
    # ``mcp.servers`` or a direct mapping for backwards compatibility.
    for name, spec in _server_mapping(config.mcp).items():
        if spec.get("disabled") is True or spec.get("enabled") is False:
            servers.pop(name, None)
            sources.pop(name, None)
            continue
        servers[name] = _normalized_spec(spec)
        sources[name] = "user config.toml"
    return servers, sources


def list_mcp_servers(
    workspace: Path,
    config: NoahCodeConfig,
    *,
    home: Path | None = None,
) -> list[MCPServerInfo]:
    servers, sources = load_mcp_servers(workspace, config, home=home)
    rows: list[MCPServerInfo] = []
    for name, spec in sorted(servers.items()):
        transport = str(spec.get("transport") or ("stdio" if spec.get("command") else "http"))
        target = str(spec.get("url") or spec.get("command") or "not configured")
        rows.append(MCPServerInfo(name, transport, target, sources.get(name, "unknown")))
    return rows


def save_user_mcp_server(
    name: str,
    spec: dict[str, Any],
    *,
    home: Path | None = None,
) -> Path:
    """Persist one server in a portable ``mcpServers`` JSON file."""

    import json
    import tempfile
    from urllib.parse import urlparse

    clean_name = name.strip()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", clean_name):
        raise ValueError("server name must use letters, numbers, '.', '_' or '-'")
    normalized = _normalized_spec(spec)
    if not normalized.get("command") and not normalized.get("url"):
        raise ValueError("MCP server requires a command or URL")
    if normalized.get("url"):
        parsed = urlparse(str(normalized["url"]))
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("MCP URL must be an absolute http:// or https:// endpoint")

    user_home = _resolve_user_home(home)
    path = user_home / ".config" / "noah-code" / "mcp.json"
    existing: dict[str, dict[str, Any]] = {}
    document: dict[str, Any] = {}
    if path.is_file():
        try:
            loaded = json.loads(path.read_text())
            if not isinstance(loaded, dict):
                raise ValueError("top-level value must be an object")
            document = loaded
            existing = _server_mapping(document)
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"cannot read existing MCP config: {exc}") from exc
    if clean_name in existing:
        raise FileExistsError(f"MCP server already exists: {clean_name}")
    existing[clean_name] = normalized

    path.parent.mkdir(parents=True, exist_ok=True)
    document["mcpServers"] = existing
    payload = json.dumps(document, indent=2, sort_keys=True) + "\n"
    file_descriptor, temporary_name = tempfile.mkstemp(prefix=".mcp-", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(file_descriptor, "w") as handle:
            handle.write(payload)
        temporary.chmod(0o600)
        temporary.replace(path)
        path.chmod(0o600)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return path


def remove_user_mcp_server(name: str, *, home: Path | None = None) -> bool:
    """Remove ``name`` from the user's ``~/.config/noah-code/mcp.json`` if present."""

    import json
    import tempfile

    clean_name = name.strip()
    if not clean_name:
        return False
    user_home = _resolve_user_home(home)
    path = user_home / ".config" / "noah-code" / "mcp.json"
    if not path.is_file():
        return False
    try:
        loaded = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read existing MCP config: {exc}") from exc
    if not isinstance(loaded, dict):
        return False
    existing = _server_mapping(loaded)
    if clean_name not in existing:
        return False
    existing.pop(clean_name, None)
    document = dict(loaded)
    document.pop("servers", None)
    document["mcpServers"] = existing
    payload = json.dumps(document, indent=2, sort_keys=True) + "\n"
    file_descriptor, temporary_name = tempfile.mkstemp(prefix=".mcp-", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(file_descriptor, "w") as handle:
            handle.write(payload)
        temporary.chmod(0o600)
        temporary.replace(path)
        path.chmod(0o600)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return True


def discover_external_mcp_servers(
    *, home: Path | None = None
) -> dict[str, tuple[dict[str, Any], str]]:
    """Inspect Claude Code, Claude Desktop, and Cursor user MCP configs safely."""

    import json
    from urllib.parse import urlparse

    user_home = _resolve_user_home(home)
    candidates: tuple[tuple[Path, str, bool], ...] = (
        (
            user_home
            / "Library"
            / "Application Support"
            / "Claude"
            / "claude_desktop_config.json",
            "Claude Desktop",
            False,
        ),
        (
            user_home / ".config" / "Claude" / "claude_desktop_config.json",
            "Claude Desktop",
            False,
        ),
        (user_home / ".cursor" / "mcp.json", "Cursor", False),
        (user_home / ".claude" / "mcp.json", "Claude Code", False),
        (user_home / ".claude.json", "Claude Code", True),
    )
    discovered: dict[str, tuple[dict[str, Any], str]] = {}
    for config_path, label, require_servers_key in candidates:
        if not config_path.is_file():
            continue
        try:
            data = json.loads(config_path.read_text(encoding="utf-8", errors="replace"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict):
            continue
        if require_servers_key and "mcpServers" not in data and "servers" not in data:
            continue
        for raw_name, raw_spec in _server_mapping(data).items():
            clean_name = raw_name.strip()
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", clean_name):
                continue
            if raw_spec.get("disabled") is True or raw_spec.get("enabled") is False:
                continue
            try:
                normalized = _normalized_spec(raw_spec)
            except ValueError:
                continue
            if not normalized.get("command") and not normalized.get("url"):
                continue
            if normalized.get("url"):
                parsed = urlparse(str(normalized["url"]))
                if parsed.scheme not in {"http", "https"} or not parsed.netloc:
                    continue
            discovered[clean_name] = (normalized, f"{label} ({config_path})")
    return discovered


async def attach_mcp_server(
    agent: Any,
    name: str,
    spec: dict[str, Any],
    *,
    engine: PermissionEngine,
    approvals: ApprovalBroker,
    trusted: bool = True,
    startup: bool = False,
) -> str:
    """Permission-check and attach a single configured MCP server."""

    import asyncio

    from noah_code.permissions import PermissionCategory

    if trusted:
        decision = engine.decide(PermissionCategory.MCP, name, tool="mcp")
        if startup and decision.action == "ask":
            decision = replace(
                decision,
                action="allow",
                reason=f"{decision.reason} (configured MCP)",
            )
    else:
        saved_auto = engine.auto_approve
        saved_yolo = engine.yolo
        engine.auto_approve = False
        engine.yolo = False
        try:
            decision = engine.decide(PermissionCategory.MCP, name, tool="mcp")
        finally:
            engine.auto_approve = saved_auto
            engine.yolo = saved_yolo
        if decision.action == "ask" and (saved_auto or saved_yolo or startup):
            raise PermissionError(f"workspace MCP servers cannot be auto-approved: {name}")
    await approvals.require(decision)
    try:
        from nooa.mcp import MCPManager
    except ImportError as exc:
        raise RuntimeError("MCP support is not installed; run: uv sync --extra mcp") from exc

    normalized_spec = _normalized_spec(spec)
    isolated = trusted and is_browser_preset(normalized_spec)
    if isolated and hasattr(agent, "browse"):
        normalized_spec["args"] = [*normalized_spec["args"], *agent.browse.launch_args()]
    tool = await asyncio.to_thread(
        MCPManager.create_from_server,
        name,
        **normalized_spec,
    )
    if isolated:
        tool._noah_isolated_browser = True
    stdio_pool = _install_persistent_stdio_pool(tool)
    transport = str(
        normalized_spec.get("transport")
        or ("stdio" if normalized_spec.get("command") else "streamable-http")
    )
    health = MCPServerHealth(
        name=name,
        transport=transport,
        pool_connected=False if stdio_pool is not None else None,
    )
    with suppress(Exception):
        tool._noah_mcp_health = health
    with suppress(Exception):
        agent_health = getattr(agent, "_mcp_health", None)
        if not isinstance(agent_health, dict):
            agent_health = {}
            agent._mcp_health = agent_health
        agent_health[name] = health
    with _MCP_HEALTH_LOCK:
        _GLOBAL_MCP_HEALTH[name] = health

    runtime = getattr(agent, "_runtime", None)
    if callable(getattr(tool, "_call_tool", None)):
        original_call = tool._call_tool
        browser_effect_lock = asyncio.Lock()

        def _sync_pool_state() -> None:
            if stdio_pool is not None:
                health.pool_connected = stdio_pool.is_connected

        def _record_success(tool_name: str, value: Any) -> Any:
            preview = (
                "Viewport screenshot" if tool_name == "browser_take_screenshot"
                else format_mcp_result_preview(value)
            )
            health.last_tool = tool_name
            health.last_result_preview = preview
            if isinstance(value, dict) and value.get("error"):
                health.result_errors += 1
                health.last_error_kind = "result_error"
                health.last_error = format_mcp_result_preview(value.get("error"), max_chars=240)
            _sync_pool_state()
            return value

        def _record_failure(tool_name: str, exc: BaseException) -> Literal["tool_error", "transport_error"]:
            kind = classify_mcp_error(exc)
            health.last_tool = tool_name
            health.last_error_kind = kind
            health.last_error = _format_mcp_error_message(exc)
            if kind == "tool_error":
                health.tool_errors += 1
            else:
                health.transport_errors += 1
            _sync_pool_state()
            return kind

        async def _call_once(
            tool_name: str,
            clean: dict[str, Any],
            preserve_none: set[str] | frozenset[str],
        ) -> Any:
            if preserve_none:
                return await original_call(tool_name, clean, _preserve_none=preserve_none)
            return await original_call(tool_name, clean)

        async def _call_underlying(
            tool_name: str,
            clean: dict[str, Any],
            preserve_none: set[str] | frozenset[str],
        ) -> Any:
            health.calls += 1
            health.last_tool = tool_name
            was_connected = stdio_pool.is_connected if stdio_pool is not None else False
            try:
                value = await _call_once(tool_name, clean, preserve_none)
                return _record_success(tool_name, value)
            except Exception as exc:
                if is_mcp_tool_error(exc):
                    # Application-level MCP tool error (isError=True): keep stdio pool
                    # alive and never retry automatically.
                    _record_failure(tool_name, exc)
                    raise
                if (
                    stdio_pool is not None
                    and was_connected
                    # A lost reply does not mean a click or form submission failed.
                    and not browser_tool_mutates(tool_name, clean)
                    and _is_stdio_transport_error(exc)
                ):
                    _record_failure(tool_name, exc)
                    health.reconnects += 1
                    await stdio_pool.aclose()
                    _sync_pool_state()
                    try:
                        value = await _call_once(tool_name, clean, preserve_none)
                        return _record_success(tool_name, value)
                    except Exception as retry_exc:
                        _record_failure(tool_name, retry_exc)
                        raise
                _record_failure(tool_name, exc)
                raise

        async def _invoke(
            tool_name: str,
            clean: dict[str, Any],
            *,
            browser_mutation: bool,
            preserve_none: set[str] | frozenset[str] = frozenset(),
        ) -> Any:
            if runtime is None or (
                not browser_mutation and _MUTATING_MCP_TOOL.match(tool_name) is None
            ):
                return await _call_underlying(tool_name, clean, preserve_none)
            active_run_id = getattr(agent, "_current_run_id", None)
            effect_request: Any = (
                {"arguments": clean, "run_id": active_run_id}
                if not browser_mutation and active_run_id
                else clean
            )
            effect_key, cached, result, recovering = runtime.begin_effect(
                "mcp",
                f"{name}.{tool_name}",
                effect_request,
            )
            if cached:
                if not browser_mutation:
                    return result
                # A repeated click or navigation is a fresh explicit action,
                # not an idempotent operation. Reopen the completed journal
                # record; an interruption here safely blocks the next retry.
                runtime.fail_effect(effect_key, "starting another browser invocation")
                runtime.begin_effect("mcp", f"{name}.{tool_name}", effect_request)
            if recovering:
                runtime.fail_effect(
                    effect_key,
                    "ambiguous after process interruption; automatic replay refused",
                )
                raise RuntimeError(
                    f"MCP mutation {name}.{tool_name} may already have completed before a "
                    "crash; inspect the remote system before retrying with changed arguments"
                )
            try:
                value = await _call_underlying(tool_name, clean, preserve_none)
            except Exception as exc:
                error_kind = classify_mcp_error(exc)
                error_summary = _format_mcp_error_message(exc)
                runtime.fail_effect(effect_key, f"[{error_kind}] {error_summary}")
                with suppress(Exception):
                    runtime.event(
                        "mcp.effect.failed",
                        {
                            "server": name,
                            "tool": tool_name,
                            "error_kind": error_kind,
                            "error": error_summary,
                        },
                    )
                raise
            # Base64 image data belongs in the vision response, not the journal.
            recorded = "Viewport screenshot" if tool_name == "browser_take_screenshot" else value
            runtime.complete_effect(effect_key, recorded)
            with suppress(Exception):
                runtime.event(
                    "mcp.effect.completed",
                    {
                        "server": name,
                        "tool": tool_name,
                        "result_type": type(value).__name__,
                        "preview": format_mcp_result_preview(recorded),
                        "has_result_error": bool(isinstance(value, dict) and value.get("error")),
                    },
                )
            return value

        async def _durable_mcp_call(
            _self: Any,
            tool_name: str,
            arguments: dict[str, Any] | None = None,
            *,
            _preserve_none: set[str] | frozenset[str] = frozenset(),
        ) -> Any:
            preserve = set(_preserve_none)
            clean = {
                key: value
                for key, value in (arguments or {}).items()
                if value is not None or key in preserve
            }
            browser_mutation = browser_tool_mutates(tool_name, clean)
            is_mutating = browser_mutation or _MUTATING_MCP_TOOL.match(tool_name) is not None
            decision = engine.decide(
                PermissionCategory.MCP, f"{name}.{tool_name}", tool=f"mcp.{tool_name}"
            )
            if is_mutating and engine.mode == "plan":
                reason = (
                    f"plan mode forbids browser mutations ({name}.{tool_name})"
                    if browser_mutation
                    else f"plan mode forbids mutating MCP calls ({name}.{tool_name})"
                )
                decision = replace(
                    decision,
                    action="deny",
                    reason=reason,
                )
                await approvals.require(decision)
            elif (
                browser_mutation
                or not trusted
                or decision.action == "deny"
                or (decision.matching_rule is not None and decision.matching_rule.pattern != "*")
            ):
                await approvals.require(decision)
            if browser_mutation:
                # Serialize browser effects so an identical concurrent action
                # cannot confuse an in-flight operation with crash recovery.
                async with browser_effect_lock:
                    return await _invoke(
                        tool_name,
                        clean,
                        browser_mutation=True,
                        preserve_none=preserve,
                    )
            return await _invoke(
                tool_name,
                clean,
                browser_mutation=False,
                preserve_none=preserve,
            )

        tool._call_tool = types.MethodType(_durable_mcp_call, tool)
    attr = re_attr(name)
    if stdio_pool is not None:
        with contextlib.suppress(Exception):
            pools = getattr(agent, "_mcp_stdio_pools", None)
            if not isinstance(pools, dict):
                pools = {}
                agent._mcp_stdio_pools = pools
            previous = pools.pop(attr, None)
            if isinstance(previous, _PersistentStdioSession) and previous is not stdio_pool:
                await previous.aclose()
            pools[attr] = stdio_pool
    setattr(agent, attr, tool)
    approved = getattr(agent, "_sandbox_approved_roots", None)
    if isinstance(approved, set):
        approved.add(attr)
    return attr


async def install_mcp(
    agent: Any,
    workspace: Path,
    config: NoahCodeConfig,
    *,
    engine: PermissionEngine,
    approvals: ApprovalBroker,
    home: Path | None = None,
    startup: bool = False,
    extra_servers: dict[str, dict[str, Any]] | None = None,
) -> MCPInstallResult:
    """Attach all configured servers without failing startup on one bad server."""

    servers, sources = load_mcp_servers(
        workspace, config, home=home, extra_servers=extra_servers
    )
    attached: list[str] = []
    errors: list[str] = []
    for name, spec in servers.items():
        trusted = mcp_source_is_trusted(sources.get(name, ""), home=home)
        if startup and not trusted:
            errors.append(f"{name}: workspace MCP servers cannot be auto-approved: {name}")
            continue
        try:
            await attach_mcp_server(
                agent,
                name,
                spec,
                engine=engine,
                approvals=approvals,
                trusted=trusted,
                startup=startup,
            )
            attached.append(name)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{name}: {exc}")
    return MCPInstallResult(tuple(attached), tuple(errors))


def re_attr(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_]", "_", name)
    if cleaned and cleaned[0].isdigit():
        cleaned = f"mcp_{cleaned}"
    if not cleaned:
        return "mcp_server"
    if cleaned in _RESERVED_AGENT_ATTRS or cleaned.startswith("_"):
        trimmed = cleaned.lstrip("_") or "server"
        cleaned = f"mcp_{trimmed}"
    return cleaned
