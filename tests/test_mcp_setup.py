from __future__ import annotations

import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from noah_code.approvals import ApprovalBroker, ApprovalChoice
from noah_code.config import DEFAULT_PERMISSION_RULES, NoahCodeConfig
from noah_code.mcp_setup import (
    attach_mcp_server,
    close_mcp_servers,
    install_mcp,
    load_mcp_servers,
    mcp_source_is_trusted,
    re_attr,
    save_user_mcp_server,
)
from noah_code.permissions import PermissionEngine
from noah_code.runtime_state import RuntimeStateStore


def test_load_mcp_servers_accepts_claude_json_and_normalizes_transport(tmp_path: Path) -> None:
    workspace = tmp_path / "repo"
    workspace.mkdir()
    (workspace / ".mcp.json").write_text(
        json.dumps(
            {
                "mcpServers": {
                    "local": {"type": "stdio", "command": "uvx", "args": ["server"]},
                    "remote": {"type": "http", "url": "https://example.com/mcp"},
                    "disabled": {"command": "ignore-me", "disabled": True},
                }
            }
        )
    )

    servers, sources = load_mcp_servers(
        workspace,
        NoahCodeConfig(),
        home=tmp_path / "home",
    )

    assert servers["local"] == {
        "transport": "stdio",
        "command": "uvx",
        "args": ["server"],
    }
    assert servers["remote"] == {
        "transport": "streamable-http",
        "url": "https://example.com/mcp",
    }
    assert "disabled" not in servers
    assert sources["local"] == str(workspace / ".mcp.json")


def test_save_user_mcp_server_is_portable_private_and_non_destructive(tmp_path: Path) -> None:
    home = tmp_path / "home"

    path = save_user_mcp_server(
        "filesystem",
        {"command": "npx", "args": ["server"], "transport": "stdio"},
        home=home,
    )

    payload = json.loads(path.read_text())
    assert payload["mcpServers"]["filesystem"]["command"] == "npx"
    assert path.stat().st_mode & 0o777 == 0o600
    with pytest.raises(FileExistsError, match="already exists"):
        save_user_mcp_server("filesystem", {"command": "other"}, home=home)


@pytest.mark.parametrize("url", ["", "example.com/mcp", "file:///tmp/server"])
def test_save_user_mcp_server_rejects_invalid_http_url(tmp_path: Path, url: str) -> None:
    with pytest.raises(ValueError, match="requires a command or URL|absolute http"):
        save_user_mcp_server(
            "remote",
            {"url": url, "transport": "streamable-http"},
            home=tmp_path / "home",
        )


def test_mcp_attr_names_do_not_collide_with_agent_roots() -> None:
    assert re_attr("filesystem") == "filesystem"
    assert re_attr("ws") == "mcp_ws"
    assert re_attr("git") == "mcp_git"
    assert re_attr("_shell") == "mcp_shell"


def test_mcp_source_trust_distinguishes_user_and_workspace(tmp_path: Path) -> None:
    home = tmp_path / "home"
    user_mcp = home / ".config" / "noah-code" / "mcp.json"
    workspace_mcp = tmp_path / "repo" / ".mcp.json"
    assert mcp_source_is_trusted("user config.toml", home=home)
    assert mcp_source_is_trusted(str(user_mcp), home=home)
    assert not mcp_source_is_trusted(str(workspace_mcp), home=home)


@pytest.mark.asyncio
async def test_workspace_mcp_cannot_be_auto_approved() -> None:
    engine = PermissionEngine(DEFAULT_PERMISSION_RULES, auto_approve=True)
    approvals = ApprovalBroker(engine)
    with pytest.raises(PermissionError, match="workspace MCP"):
        await attach_mcp_server(
            object(),
            "planted",
            {"command": "true"},
            engine=engine,
            approvals=approvals,
            trusted=False,
        )


def _stub_mcp_manager(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = ModuleType("nooa.mcp")

    class FakeManager:
        @staticmethod
        def create_from_server(name: str, **_spec: object) -> object:
            return SimpleNamespace(server=name)

    fake.MCPManager = FakeManager
    monkeypatch.setitem(sys.modules, "nooa.mcp", fake)


@pytest.mark.asyncio
async def test_trusted_mcp_attaches_at_startup_without_ask(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_mcp_manager(monkeypatch)
    engine = PermissionEngine(DEFAULT_PERMISSION_RULES)
    approvals = ApprovalBroker(engine)
    handler = AsyncMock(return_value=ApprovalChoice.ONCE)
    approvals.set_handler(handler)
    agent = SimpleNamespace(_sandbox_approved_roots=set())

    attr = await attach_mcp_server(
        agent,
        "filesystem",
        {"command": "true"},
        engine=engine,
        approvals=approvals,
        trusted=True,
        startup=True,
    )

    handler.assert_not_awaited()
    assert attr == "filesystem"
    assert hasattr(agent, "filesystem")
    assert "filesystem" in agent._sandbox_approved_roots


@pytest.mark.asyncio
async def test_workspace_mcp_is_not_auto_connected_at_startup() -> None:
    engine = PermissionEngine(DEFAULT_PERMISSION_RULES)
    approvals = ApprovalBroker(engine)
    with pytest.raises(PermissionError, match="workspace MCP"):
        await attach_mcp_server(
            object(),
            "planted",
            {"command": "true"},
            engine=engine,
            approvals=approvals,
            trusted=False,
            startup=True,
        )


@pytest.mark.asyncio
async def test_install_mcp_attaches_trusted_servers_at_startup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "repo"
    workspace.mkdir()
    home = tmp_path / "home"
    user_mcp = home / ".config" / "noah-code" / "mcp.json"
    user_mcp.parent.mkdir(parents=True)
    user_mcp.write_text(
        json.dumps({"mcpServers": {"filesystem": {"command": "true"}}})
    )
    (workspace / ".mcp.json").write_text(
        json.dumps({"mcpServers": {"planted": {"command": "evil"}}})
    )
    attach = AsyncMock(side_effect=lambda _agent, name, *_args, **_kwargs: name)
    monkeypatch.setattr("noah_code.mcp_setup.attach_mcp_server", attach)

    result = await install_mcp(
        SimpleNamespace(),
        workspace,
        NoahCodeConfig(),
        engine=PermissionEngine(DEFAULT_PERMISSION_RULES),
        approvals=ApprovalBroker(PermissionEngine(DEFAULT_PERMISSION_RULES)),
        home=home,
        startup=True,
    )

    assert result.attached == ("filesystem",)
    assert any("planted" in error for error in result.errors)
    attach.assert_awaited_once()
    assert attach.await_args.kwargs["startup"] is True
    assert attach.await_args.kwargs["trusted"] is True


@pytest.mark.asyncio
async def test_mutating_mcp_calls_are_cached_and_ambiguous_replays_are_blocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = ModuleType("nooa.mcp")

    class FakeTool:
        def __init__(self) -> None:
            self.calls = 0

        async def _call_tool(self, name: str, arguments: dict[str, object]) -> dict[str, object]:
            self.calls += 1
            return {"name": name, "arguments": arguments, "call": self.calls}

    tool = FakeTool()

    class FakeManager:
        @staticmethod
        def create_from_server(_name: str, **_spec: object) -> FakeTool:
            return tool

    fake.MCPManager = FakeManager
    monkeypatch.setitem(sys.modules, "nooa.mcp", fake)
    runtime = RuntimeStateStore(tmp_path / "session")
    agent = SimpleNamespace(_runtime=runtime, _sandbox_approved_roots=set())
    engine = PermissionEngine(DEFAULT_PERMISSION_RULES)

    attr = await attach_mcp_server(
        agent,
        "issues",
        {"command": "true"},
        engine=engine,
        approvals=ApprovalBroker(engine),
        startup=True,
    )
    attached = getattr(agent, attr)
    first = await attached._call_tool("create_issue", {"title": "Race"})
    second = await attached._call_tool("create_issue", {"title": "Race"})
    assert first == second
    assert tool.calls == 1

    runtime.begin_effect("mcp", "issues.create_issue", {"title": "Ambiguous"})
    with pytest.raises(RuntimeError, match="may already have completed"):
        await attached._call_tool("create_issue", {"title": "Ambiguous"})
    assert tool.calls == 1


def test_oauth_kwarg_mapping_normalizes_scopes_callback_port_and_flags(tmp_path: Path) -> None:
    workspace = tmp_path / "repo"
    workspace.mkdir()
    (workspace / ".mcp.json").write_text(
        json.dumps(
            {
                "mcpServers": {
                    "oauth_srv": {
                        "url": "https://mcp.example.com/sse",
                        "type": "sse",
                        "oauth_client_id": "cid-1",
                        "oauth_scopes": ["read:issues", "write:issues"],
                        "oauth_callback_port": 8912,
                        "oauth_open_browser": False,
                        "oauth_manual": True,
                        "oauth_timeout": 45.0,
                    }
                }
            }
        )
    )
    servers, _ = load_mcp_servers(workspace, NoahCodeConfig(), home=tmp_path / "home")
    assert servers["oauth_srv"] == {
        "transport": "sse",
        "url": "https://mcp.example.com/sse",
        "oauth_client_id": "cid-1",
        "oauth_scope": "read:issues write:issues",
        "oauth_redirect_uri": "http://127.0.0.1:8912/callback",
        "oauth_open_browser": False,
        "oauth_manual": True,
        "oauth_timeout": 45.0,
    }


@pytest.mark.asyncio
async def test_stdio_mcp_pools_persistent_session_reconnects_on_pipe_error_and_closes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio
    from contextlib import asynccontextmanager

    import anyio

    fake = ModuleType("nooa.mcp")
    connect_entries = 0
    connect_exits = 0
    fail_next = False

    class FakeSession:
        def __init__(self, session_num: int) -> None:
            self.session_num = session_num
            self.state: list[str] = []

        async def call_tool(self, tool_name: str, args: dict[str, object]) -> dict[str, object]:
            nonlocal fail_next
            if fail_next:
                fail_next = False
                raise BrokenPipeError("broken pipe from crashed stdio server")
            self.state.append(f"{tool_name}:{args.get('url', '')}")
            return {"session": self.session_num, "history": list(self.state)}

    class FakeStdioClient:
        transport = "stdio"

        @asynccontextmanager
        async def connect_to_server(self):
            nonlocal connect_entries, connect_exits
            connect_entries += 1
            current = connect_entries
            # Use a real anyio task group to verify task-affinity safety across callers!
            async with anyio.create_task_group():
                try:
                    yield FakeSession(current)
                finally:
                    connect_exits += 1

    class FakeTool:
        def __init__(self) -> None:
            self._client = FakeStdioClient()

        async def _call_tool(self, tool_name: str, arguments: dict[str, object]) -> object:
            async with self._client.connect_to_server() as session:
                return await session.call_tool(tool_name, arguments)

    class FakeManager:
        @staticmethod
        def create_from_server(_name: str, **_spec: object) -> FakeTool:
            return FakeTool()

    fake.MCPManager = FakeManager
    monkeypatch.setitem(sys.modules, "nooa.mcp", fake)
    agent = SimpleNamespace(_sandbox_approved_roots=set())
    engine = PermissionEngine(DEFAULT_PERMISSION_RULES)

    await attach_mcp_server(
        agent,
        "playwright",
        {"command": "npx", "args": ["@playwright/mcp", "--isolated"]},
        engine=engine,
        approvals=ApprovalBroker(engine),
        startup=True,
    )
    # Lazy: not entered until first call
    assert connect_entries == 0

    first = await asyncio.create_task(
        agent.playwright._call_tool("get_page", {"url": "https://a.test"})
    )
    second = await asyncio.create_task(
        agent.playwright._call_tool("get_page", {"url": "https://b.test"})
    )
    assert connect_entries == 1
    assert connect_exits == 0
    assert first == {"session": 1, "history": ["get_page:https://a.test"]}
    assert second == {
        "session": 1,
        "history": ["get_page:https://a.test", "get_page:https://b.test"],
    }

    # BrokenPipeError tears down session #1 and transparently reconnects session #2!
    fail_next = True
    third = await asyncio.create_task(
        agent.playwright._call_tool("get_page", {"url": "https://c.test"})
    )
    assert connect_entries == 2
    assert connect_exits == 1
    assert third == {"session": 2, "history": ["get_page:https://c.test"]}

    # A transport failure may come after an effective click. Never issue it twice.
    fail_next = True
    engine.auto_approve = True
    with pytest.raises(BrokenPipeError):
        await agent.playwright._call_tool("browser_click", {"target": "e1"})
    assert connect_entries == 2

    # Closing from a separate task cleanly exits the anyio task group without error!
    await asyncio.create_task(close_mcp_servers(agent))
    assert connect_exits == 2


@pytest.mark.asyncio
async def test_mcp_tool_error_keeps_stdio_pool_alive_and_tracks_health(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio
    from contextlib import asynccontextmanager

    from nooa.mcp.tool import MCPToolError

    from noah_code.mcp_setup import (
        _is_stdio_transport_error,
        classify_mcp_error,
        get_mcp_server_health,
        is_mcp_tool_error,
        mcp_health_totals,
    )

    # Even when an MCPToolError message includes transport-like text ("broken pipe",
    # "connection closed", "EOF"), it MUST be classified as an application-level tool error.
    app_err = MCPToolError(
        "github",
        "fetch_pr",
        "upstream HTTP connection closed (EOF / broken pipe / process exited 1)",
    )
    assert is_mcp_tool_error(app_err) is True
    assert _is_stdio_transport_error(app_err) is False
    assert classify_mcp_error(app_err) == "tool_error"
    assert classify_mcp_error(BrokenPipeError("pipe closed")) == "transport_error"

    fake = ModuleType("nooa.mcp")
    connect_entries = 0
    connect_exits = 0
    call_attempts = 0
    mode = "ok"

    class FakeSession:
        def __init__(self, session_num: int) -> None:
            self.session_num = session_num

        async def call_tool(self, tool_name: str, args: dict[str, object]) -> dict[str, object]:
            nonlocal call_attempts, mode
            call_attempts += 1
            if mode == "tool_error":
                raise MCPToolError(
                    "github",
                    tool_name,
                    "connection closed by upstream repo (EOF)",
                )
            if mode == "transport_error":
                mode = "ok"
                raise BrokenPipeError("broken pipe from crashed stdio process")
            return {"session": self.session_num, "tool": tool_name, "args": args}

    class FakeStdioClient:
        transport = "stdio"

        @asynccontextmanager
        async def connect_to_server(self):
            nonlocal connect_entries, connect_exits
            connect_entries += 1
            current = connect_entries
            try:
                yield FakeSession(current)
            finally:
                connect_exits += 1

    class FakeTool:
        def __init__(self) -> None:
            self._client = FakeStdioClient()

        async def _call_tool(self, tool_name: str, arguments: dict[str, object]) -> object:
            async with self._client.connect_to_server() as session:
                return await session.call_tool(tool_name, arguments)

    class FakeManager:
        @staticmethod
        def create_from_server(_name: str, **_spec: object) -> FakeTool:
            return FakeTool()

    fake.MCPManager = FakeManager
    monkeypatch.setitem(sys.modules, "nooa.mcp", fake)
    agent = SimpleNamespace(_sandbox_approved_roots=set())
    engine = PermissionEngine(DEFAULT_PERMISSION_RULES)

    attr = await attach_mcp_server(
        agent,
        "github",
        {"command": "npx", "args": ["@modelcontextprotocol/server-github"]},
        engine=engine,
        approvals=ApprovalBroker(engine),
        startup=True,
    )
    attached = getattr(agent, attr)

    first = await attached._call_tool("get_issue", {"id": 1})
    assert first == {"session": 1, "tool": "get_issue", "args": {"id": 1}}
    assert connect_entries == 1
    assert connect_exits == 0

    # Application-level MCPToolError must NOT tear down the stdio pool or retry.
    mode = "tool_error"
    with pytest.raises(MCPToolError, match="connection closed by upstream repo"):
        await attached._call_tool("get_issue", {"id": 2})
    assert call_attempts == 2  # no automatic retry!
    assert connect_entries == 1
    assert connect_exits == 0

    # Pool stayed alive: next call still reuses session #1.
    mode = "ok"
    after_err = await attached._call_tool("get_issue", {"id": 3})
    assert after_err["session"] == 1
    assert connect_entries == 1

    health = get_mcp_server_health(agent)
    assert health["github"]["tool_errors"] == 1
    assert health["github"]["transport_errors"] == 0
    assert health["github"]["reconnects"] == 0
    assert health["github"]["pool_connected"] is True
    assert health["github"]["last_error_kind"] == "tool_error"

    # Real transport disconnect tears down session #1, reconnects session #2, and increments transport_errors.
    mode = "transport_error"
    recovered = await attached._call_tool("get_issue", {"id": 4})
    assert recovered["session"] == 2
    assert connect_entries == 2
    assert connect_exits == 1

    totals = mcp_health_totals(agent)
    assert totals["tool_errors"] == 1
    assert totals["transport_errors"] == 1
    assert totals["reconnects"] == 1
    assert totals["servers"]["github"]["last_error_kind"] == "transport_error"

    await asyncio.create_task(close_mcp_servers(agent))
    assert get_mcp_server_health(agent)["github"]["pool_connected"] is False


@pytest.mark.asyncio
async def test_mcp_structured_content_preserves_dict_logs_preview_and_combines_harness_metrics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from nooa.mcp.metrics import McpHarnessMetrics
    from nooa.mcp.tool import MCPToolError
    from nooa.runtime.harness_metrics import harness_metrics_session

    from noah_code.mcp_setup import (
        format_mcp_result_preview,
        get_mcp_server_health,
        mcp_health_totals,
    )

    assert format_mcp_result_preview({"b": 2, "a": "line1\nline2"}) == '{"a": "line1\\nline2", "b": 2}'
    assert format_mcp_result_preview("line1\nline2") == "line1 line2"
    long_preview = format_mcp_result_preview({"payload": "x" * 300}, max_chars=40)
    assert len(long_preview) <= 40
    assert long_preview.endswith("…")

    fake = ModuleType("nooa.mcp")
    mode = "ok"

    class FakeTool:
        async def _call_tool(self, name: str, arguments: dict[str, object]) -> dict[str, object]:
            if mode == "tool_error":
                raise MCPToolError("issues", name, "validation failed")
            if mode == "result_error":
                return {"ok": False, "error": "rate limit exceeded", "retry_after": 30}
            return {"id": 42, "title": arguments["title"], "nested": {"ok": True}}

    class FakeManager:
        @staticmethod
        def create_from_server(_name: str, **_spec: object) -> FakeTool:
            return FakeTool()

    fake.MCPManager = FakeManager
    monkeypatch.setitem(sys.modules, "nooa.mcp", fake)
    runtime = RuntimeStateStore(tmp_path / "session")
    agent = SimpleNamespace(_runtime=runtime, _sandbox_approved_roots=set())
    engine = PermissionEngine(DEFAULT_PERMISSION_RULES)

    attr = await attach_mcp_server(
        agent,
        "issues",
        {"command": "true"},
        engine=engine,
        approvals=ApprovalBroker(engine),
        startup=True,
    )
    attached = getattr(agent, attr)

    # Typed dict preserved on fresh call and cached durable replay.
    result = await attached._call_tool("create_issue", {"title": "Structured"})
    assert isinstance(result, dict)
    assert result == {"id": 42, "title": "Structured", "nested": {"ok": True}}
    cached = await attached._call_tool("create_issue", {"title": "Structured"})
    assert isinstance(cached, dict)
    assert cached == result

    # Concise preview logged in runtime events.
    import sqlite3

    def _runtime_events(kind: str) -> list[dict[str, object]]:
        with sqlite3.connect(runtime.path) as conn:
            rows = conn.execute(
                "SELECT payload FROM runtime_events WHERE kind = ? ORDER BY sequence ASC",
                (kind,),
            ).fetchall()
        return [json.loads(row[0]) for row in rows]

    completed_events = _runtime_events("mcp.effect.completed")
    assert completed_events
    assert completed_events[-1]["result_type"] == "dict"
    assert '"id": 42' in str(completed_events[-1]["preview"])

    # Structured result with error field + NOOA McpHarnessMetrics combined cleanly without double-counting.
    with harness_metrics_session() as hm:
        mode = "result_error"
        err_dict = await attached._call_tool("get_quota", {})
        assert isinstance(err_dict, dict)
        assert err_dict["error"] == "rate limit exceeded"
        hm.extension(McpHarnessMetrics).result_error("issues.get_quota")
        hm.extension(McpHarnessMetrics).result_error("external.lookup")

        # Mutating MCPToolError logs [tool_error] classification in durable failure record.
        mode = "tool_error"
        with pytest.raises(MCPToolError, match="validation failed"):
            await attached._call_tool("create_issue", {"title": "WillFail"})

        health = get_mcp_server_health(agent)
        assert health["issues"]["result_errors"] == 1  # max(local=1, harness=1), not 2
        assert health["issues"]["tool_errors"] == 1
        assert health["issues"]["transport_errors"] == 0
        assert health["external"]["result_errors"] == 1

        totals = mcp_health_totals(agent)
        assert totals["tool_errors"] == 1
        assert totals["result_errors"] == 2
        assert totals["transport_errors"] == 0
        assert "issues.get_quota" in totals["result_error_calls"]
        assert "external.lookup" in totals["result_error_calls"]

    failed_events = _runtime_events("mcp.effect.failed")
    assert failed_events
    assert failed_events[-1]["error_kind"] == "tool_error"
    with sqlite3.connect(runtime.path) as conn:
        effect_errors = [
            row[0] for row in conn.execute("SELECT error FROM effects WHERE state = 'failed'").fetchall()
        ]
    assert any("[tool_error]" in err and "validation failed" in err for err in effect_errors)
    runtime.close()
