"""NOOA 0.0.13 runtime adoption tests: MCPToolError, subagent OTel tracing, harness metrics & sessions."""

from __future__ import annotations

import builtins
import json
import os
import socket
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
from nooa.mcp.metrics import McpHarnessMetrics
from nooa.mcp.tool import MCPToolError, _create_tool_instance
from nooa.runtime.harness_metrics import HarnessMetrics, harness_metrics_session
from nooa.runtime.media_recovery import MediaHarnessMetrics
from nooa.unifiedllm import FakeLLMClient, LLMResponse, ToolCall

from noah_code.approvals import ApprovalBroker
from noah_code.config import DEFAULT_PERMISSION_RULES, NoahCodeConfig, TracingConfig
from noah_code.mcp_setup import (
    MCPServerHealth,
    attach_mcp_server,
    close_mcp_servers,
    get_mcp_server_health,
    reset_mcp_health_registry,
)
from noah_code.permissions import PermissionEngine
from noah_code.sessions import SessionError, SessionLockedError, SessionStore
from noah_code.telemetry import (
    AgentTelemetry,
    ResolvedOtlpEndpoint,
    _SessionRoutingSpanExporter,
    harness_metrics_snapshot,
    resolve_otlp_target,
    setup_agent_telemetry,
)
from noah_code.workspace import Workspace


def test_resolve_otlp_target_upgrades_http_to_https_and_wires_setup_telemetry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", raising=False)
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_LOGS_ENDPOINT", raising=False)
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_METRICS_ENDPOINT", raising=False)

    probed_urls: list[str] = []

    def fake_resolve(endpoint: str, timeout: float | None = None) -> str | None:
        del timeout
        probed_urls.append(endpoint)
        if endpoint.startswith("http://localhost:5001"):
            return endpoint.replace("http://", "https://", 1)
        return None

    monkeypatch.setattr("nooa.tracing.resolve_otlp_endpoint", fake_resolve)

    resolved = resolve_otlp_target("http://localhost:5001")
    assert resolved == ResolvedOtlpEndpoint(
        configured="http://localhost:5001",
        resolved="https://localhost:5001",
        reachable=True,
        upgraded_to_https=True,
    )

    unreachable = resolve_otlp_target("http://localhost:5999")
    assert unreachable == ResolvedOtlpEndpoint(
        configured="http://localhost:5999",
        resolved="http://localhost:5999",
        reachable=False,
        upgraded_to_https=False,
    )

    captured_trace_endpoints: list[str | None] = []

    class FakeOTLPSpanExporter:
        def __init__(self, endpoint: str | None = None, **_kwargs: Any) -> None:
            captured_trace_endpoints.append(endpoint)
            self.endpoint = endpoint

        def export(self, _spans: Any) -> Any:
            from opentelemetry.sdk.trace.export import SpanExportResult

            return SpanExportResult.SUCCESS

        def shutdown(self) -> None:
            pass

        def describe(self) -> str:
            return f"fake-otlp({self.endpoint})"

    monkeypatch.setattr(
        "opentelemetry.exporter.otlp.proto.http.trace_exporter.OTLPSpanExporter",
        FakeOTLPSpanExporter,
    )

    config = TracingConfig(
        enabled=True,
        jsonl_enabled=False,
        logs_enabled=False,
        metrics_enabled=False,
        otlp_endpoint="http://localhost:5001",
    )
    telemetry = setup_agent_telemetry(
        config,
        session_id="sess-https-fb",
        model="openai/gpt-test",
        jsonl_dir=str(tmp_path),
    )
    try:
        assert telemetry.enabled is True
        assert telemetry.resolved_otlp_endpoint == "https://localhost:5001"
        assert telemetry.otlp_endpoints["traces"] == "https://localhost:5001/v1/traces"
        assert telemetry.otlp_reachable is True
        assert telemetry.otlp_upgraded_to_https is True
        assert captured_trace_endpoints == ["https://localhost:5001/v1/traces"]
        assert "https://localhost:5001" in telemetry.info
        assert "https-fallback" in telemetry.info

        snap = telemetry.harness_metrics_snapshot()
        assert snap["otlp_endpoint"] == "https://localhost:5001"
        assert snap["otlp_reachable"] is True
        assert snap["otlp_upgraded_to_https"] is True
        assert snap["tracing_enabled"] is True
    finally:
        telemetry.shutdown()


def test_resolve_otlp_target_and_harness_snapshot_safe_without_tracing_extras(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reset_mcp_health_registry()
    real_import = builtins.__import__

    def block_optional_imports(name: str, *args: Any, **kwargs: Any) -> Any:
        if name in {"nooa.tracing", "nooa.runtime.harness_metrics"}:
            raise ImportError(f"simulated missing extra: {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", block_optional_imports)

    resolved = resolve_otlp_target("http://localhost:4318")
    assert resolved == ResolvedOtlpEndpoint(
        configured="http://localhost:4318",
        resolved="http://localhost:4318",
        reachable=None,
        upgraded_to_https=False,
    )

    snap = harness_metrics_snapshot(config=TracingConfig(otlp_endpoint="http://localhost:4318"))
    assert snap["available"] is False
    assert snap["active_session"] is False
    assert snap["length_recoveries"] == 0
    assert snap["loop_guard_events"] == 0
    assert snap["media_recoveries"] == 0
    assert snap["mcp_tool_errors"] == 0
    assert snap["mcp_transport_errors"] == 0
    assert snap["otlp_endpoint"] == "http://localhost:4318"


def test_harness_metrics_snapshot_combines_core_media_mcp_and_otlp_counters() -> None:
    reset_mcp_health_registry()
    telemetry = AgentTelemetry()
    telemetry.enabled = True
    telemetry.info = "otlp=https://collector.example; content=off"
    telemetry.resolved_otlp_endpoint = "https://collector.example"
    telemetry.otlp_endpoints = {"traces": "https://collector.example/v1/traces"}
    telemetry.otlp_reachable = True
    telemetry.otlp_upgraded_to_https = False

    agent = SimpleNamespace(
        _llm=SimpleNamespace(media_recovery_count=2),
        _mcp_health={
            "github": MCPServerHealth(
                name="github",
                transport="stdio",
                calls=6,
                tool_errors=2,
                result_errors=1,
                transport_errors=1,
                reconnects=1,
                last_tool="create_issue",
                last_error_kind="tool_error",
                last_error="validation failed",
                pool_connected=True,
            )
        },
        _mcp_stdio_pools={},
    )

    with harness_metrics_session() as hm:
        hm.length_continuation("claude-sonnet-4-6")
        hm.length_continuation("claude-sonnet-4-6")
        hm.loop_guard_nudge()
        hm.loop_guard_stop()
        hm.extension(MediaHarnessMetrics).rejected_retry("image/svg+xml")
        hm.extension(MediaHarnessMetrics).image_limit_collapsed(20, 4)
        hm.extension(McpHarnessMetrics).result_error("github.create_issue")
        hm.return_result_invalid("ValidationError")
        hm.exec_python(success=True)
        hm.exec_python(success=False)
        hm.exec_error("ValueError", "bad arg")
        hm.record_turn()

        snap = harness_metrics_snapshot(telemetry=telemetry, agent=agent)
        assert snap["available"] is True
        assert snap["active_session"] is True
        assert snap["tracing_enabled"] is True
        assert snap["otlp_endpoint"] == "https://collector.example"
        assert snap["otlp_reachable"] is True
        assert snap["length_recoveries"] == 2
        assert snap["length_continuation_models"] == ["claude-sonnet-4-6", "claude-sonnet-4-6"]
        assert snap["loop_guard_nudges"] == 1
        assert snap["loop_guard_stops"] == 1
        assert snap["loop_guard_events"] == 2
        assert snap["media_rejected_retries"] == 2  # merged max(1, agent._llm.media_recovery_count=2)
        assert snap["media_rejected_kinds"] == ["image/svg+xml"]
        assert snap["media_image_limit_collapses"] == 1
        assert snap["media_image_limit_events_collapsed"] == 4
        assert snap["media_recoveries"] == 3
        assert snap["mcp_calls"] == 6
        assert snap["mcp_tool_errors"] == 2
        assert snap["mcp_result_errors"] == 1
        assert snap["mcp_transport_errors"] == 1
        assert snap["mcp_reconnects"] == 1
        assert snap["mcp_result_error_calls"] == ["github.create_issue"]
        assert snap["return_result_invalid_retries"] == 1
        assert snap["exec_python_total"] == 2
        assert snap["exec_python_success"] == 1
        assert snap["exec_errors"] == 1
        assert snap["turn_count"] == 1

    # Outside the active session, snapshot stays clean and never raises.
    idle = harness_metrics_snapshot(telemetry=telemetry, agent=agent)
    assert idle["active_session"] is False
    assert idle["mcp_tool_errors"] == 2
    assert idle["mcp_transport_errors"] == 1
    assert idle["otlp_endpoint"] == "https://collector.example"


def test_harness_metrics_snapshot_accumulates_flushed_spans_and_completed_metrics() -> None:
    from noah_code import telemetry as telemetry_mod

    telemetry = AgentTelemetry()
    telemetry.session_id = "sess-accum"

    # 1) Direct recording of a completed HarnessMetrics instance.
    completed = HarnessMetrics()
    completed.length_continuation("gpt-5.2")
    completed.loop_guard_nudge()
    telemetry.record_harness_metrics(completed)

    # 2) Flushed harness.* attributes observed via _SessionRoutingSpanExporter.
    class DummyExporter:
        def export(self, _spans: Any) -> Any:
            from opentelemetry.sdk.trace.export import SpanExportResult

            return SpanExportResult.SUCCESS

        def shutdown(self) -> None:
            pass

    router = _SessionRoutingSpanExporter()
    with telemetry_mod._ROUTER_LOCK:
        telemetry_mod._SESSION_EXPORTERS["sess-accum"] = [DummyExporter()]
    try:
        flushed_span = SimpleNamespace(
            context=SimpleNamespace(trace_id=0),
            attributes={
                "session.id": "sess-accum",
                "harness.length_continuation.count": 2,
                "harness.loop_guard_stops.count": 1,
                "harness.media.rejected_retry.count": 1,
                "harness.media.rejected_retry.kinds": ["image/heic"],
                "harness.mcp.result_error.count": 2,
                "harness.mcp.result_error.calls": ["docs.search", "docs.fetch"],
            },
        )
        router.export([flushed_span])

        snap = telemetry.harness_metrics_snapshot()
        assert snap["length_recoveries"] == 3
        assert snap["loop_guard_nudges"] == 1
        assert snap["loop_guard_stops"] == 1
        assert snap["loop_guard_events"] == 2
        assert snap["media_rejected_retries"] == 1
        assert snap["media_rejected_kinds"] == ["image/heic"]
        assert snap["mcp_result_errors"] == 2
        assert snap["mcp_result_error_calls"] == ["docs.search", "docs.fetch"]
    finally:
        telemetry.shutdown()


@pytest.mark.asyncio
async def test_real_nooa_mcp_tool_structured_content_and_mcp_tool_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise real nooa 0.0.13 MCPTool._invoke / _call_tool through attach_mcp_server."""

    reset_mcp_health_registry()
    connect_entries = 0
    connect_exits = 0

    class FakeSession:
        async def call_tool(self, tool_name: str, args: dict[str, Any]) -> Any:
            if tool_name == "get_weather":
                return SimpleNamespace(
                    isError=False,
                    structuredContent={"city": args["city"], "temp_c": 21},
                    content=[SimpleNamespace(text='{"city": "Tokyo", "temp_c": 21}')],
                )
            if tool_name == "soft_fail":
                return SimpleNamespace(
                    isError=False,
                    structuredContent={"error": "rate_limited", "retry_after": 15},
                    content=[SimpleNamespace(text='{"error": "rate_limited"}')],
                )
            if tool_name == "hard_fail":
                return SimpleNamespace(
                    isError=True,
                    structuredContent=None,
                    content=[SimpleNamespace(text="upstream connection closed (EOF)")],
                )
            raise AssertionError(f"unexpected tool {tool_name}")

    class FakeStdioClient:
        transport = "stdio"

        @asynccontextmanager
        async def connect_to_server(self):
            nonlocal connect_entries, connect_exits
            connect_entries += 1
            try:
                yield FakeSession()
            finally:
                connect_exits += 1

    tools_result = SimpleNamespace(
        tools=[
            SimpleNamespace(
                name="get_weather",
                description="Get weather",
                inputSchema={
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
                outputSchema={
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "temp_c": {"type": "integer"},
                    },
                },
            ),
            SimpleNamespace(
                name="soft_fail",
                description="Soft error dict",
                inputSchema={"type": "object", "properties": {}},
                outputSchema={
                    "type": "object",
                    "properties": {"error": {"type": "string"}},
                },
            ),
            SimpleNamespace(
                name="hard_fail",
                description="Hard isError failure",
                inputSchema={"type": "object", "properties": {}},
                outputSchema=None,
            ),
        ]
    )

    real_tool = _create_tool_instance("weather", FakeStdioClient(), tools_result)
    fake_mcp_mod = ModuleType("nooa.mcp")

    class FakeManager:
        @staticmethod
        def create_from_server(_name: str, **_spec: Any) -> Any:
            return real_tool

    fake_mcp_mod.MCPManager = FakeManager
    monkeypatch.setitem(sys.modules, "nooa.mcp", fake_mcp_mod)

    agent = SimpleNamespace(_sandbox_approved_roots=set())
    engine = PermissionEngine(DEFAULT_PERMISSION_RULES)
    await attach_mcp_server(
        agent,
        "weather",
        {"command": "fake-weather-mcp", "transport": "stdio"},
        engine=engine,
        approvals=ApprovalBroker(engine),
        startup=True,
    )

    with harness_metrics_session():
        # 1) structuredContent returns a real Python dict to CodeAct cells.
        res = await agent.weather.get_weather(city="Tokyo")
        assert isinstance(res, dict)
        assert res == {"city": "Tokyo", "temp_c": 21}
        assert connect_entries == 1
        assert connect_exits == 0

        # 2) structuredContent with "error" returns the dict AND increments McpHarnessMetrics + health.
        soft = await agent.weather.soft_fail()
        assert isinstance(soft, dict)
        assert soft["error"] == "rate_limited"

        # 3) isError=True raises real MCPToolError and keeps the stdio pool alive (no teardown/retry!).
        with pytest.raises(MCPToolError) as exc_info:
            await agent.weather.hard_fail()
        assert exc_info.value.server == "weather"
        assert exc_info.value.tool == "hard_fail"
        assert connect_entries == 1
        assert connect_exits == 0

        # 4) Follow-up call still reuses session #1.
        res2 = await agent.weather.get_weather(city="Kyoto")
        assert res2 == {"city": "Kyoto", "temp_c": 21}
        assert connect_entries == 1

        health = get_mcp_server_health(agent)
        assert health["weather"]["tool_errors"] == 1
        assert health["weather"]["result_errors"] == 1
        assert health["weather"]["transport_errors"] == 0
        assert health["weather"]["pool_connected"] is True

        snap = harness_metrics_snapshot(agent=agent)
        assert snap["mcp_tool_errors"] == 1
        assert snap["mcp_result_errors"] == 1
        assert snap["mcp_transport_errors"] == 0
        assert "weather.soft_fail" in snap["mcp_result_error_calls"]

    await close_mcp_servers(agent)
    assert connect_exits == 1


@pytest.mark.asyncio
async def test_nooa_013_session_hardening_and_subagent_smoke(tmp_path: Path) -> None:
    """Combined smoke check for must_exist, lock owner diagnostics, and subagent AgentMessage."""

    from noah_code.agent import CodingAgent
    from noah_code.agents import builtin_agents
    from noah_code.tools.task_tools import run_subagent

    store = SessionStore(tmp_path / "sessions")
    ws = Workspace(root=tmp_path.resolve())
    with pytest.raises(SessionError, match="session database not found"):
        store.open_existing_storage("123456abcdef")
    assert not (store.session_dir / "123456abcdef").exists()

    meta = store.create(ws, model="fake-model")
    with store.open_storage(meta.session_id):
        owner = store.session_lock_owner(meta.session_id, check_active=True)
        assert owner is not None
        assert owner.label == f"{os.getpid()}@{socket.gethostname()}"
        with pytest.raises(SessionLockedError):
            store.open_existing_storage(meta.session_id)

    llm = FakeLLMClient(
        scripted_responses=[
            LLMResponse(
                raw_response=None,
                content="",
                tool_calls=[
                    ToolCall(
                        id="0",
                        name="execute_python",
                        arguments=json.dumps(
                            {
                                "code": (
                                    'self.message("subagent hello")\n'
                                    'return_result(Done(explanation="ok"))'
                                )
                            }
                        ),
                    )
                ],
                finish_reason="tool_calls",
            )
        ]
    )
    parent = CodingAgent(
        ws,
        NoahCodeConfig(auto_approve=True, unsafe_inprocess_code_execution=True),
        llm=llm,
        nested=True,
    )
    explore = next(spec for spec in builtin_agents() if spec.name == "explore")
    try:
        text = await run_subagent(parent, explore, "say hello")
    finally:
        await parent.close_tools()
    assert "subagent hello" in text
    assert "ok" in text
