"""Unit, host integration, and headless Textual Pilot tests for NOOA 0.0.13 Wave 2B."""

from __future__ import annotations

import importlib
import os
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from nooa.unifiedllm import FakeLLMClient
from textual.widgets import OptionList, RichLog, Static

from noah_code.config import load_config
from noah_code.event_bridge import install_event_bridge
from noah_code.events import HostEvent, HostEventKind, StatusNoticeKind
from noah_code.host import (
    AgentHost,
    _friendly_agent_error,
    _turn_outcome,
)
from noah_code.llm import ResilientLLM
from noah_code.mcp_setup import MCPServerHealth
from noah_code.sessions import SessionLockedError, SessionMeta, SessionStore
from noah_code.skills_setup import SkillConflict, SkillDiagnostics, SkillInfo
from noah_code.ui.modals import (
    ActivityHistoryScreen,
    FilteredPicker,
    ResumeSessionPicker,
    SessionPickerScreen,
    _completed_activity_label,
)
from noah_code.ui.textual_app import (
    AgentDisplayState,
    NoahCodeApp,
    TextualUI,
)
from noah_code.workspace import Workspace

_tui_test_helpers: Any = importlib.import_module("test_textual_tui")
_fake_host: Any = _tui_test_helpers._fake_host
_log_text: Any = _tui_test_helpers._log_text
_rendered_text: Any = _tui_test_helpers._rendered_text


@pytest.fixture(autouse=True)
def _disable_live_update_checks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "noah_code.ui.textual_app.maybe_check_for_update",
        lambda **_kwargs: None,
    )


class _FakeEventManager:
    def __init__(self, *, reject_types: set[str] | None = None) -> None:
        self.handlers: dict[str, Any] = {}
        self._reject = reject_types or set()

    def on(self, event_type: str, handler: Any) -> Any:
        if event_type in self._reject:
            raise ValueError(f"unsupported event type: {event_type}")
        self.handlers[event_type] = handler
        return lambda: self.handlers.pop(event_type, None)


# ---------------------------------------------------------------------------
# 1. EventBridge: LoopGuardTriggered, MCPToolError vs transport, structuredContent,
#    ResultStatus.CANCELLED partial output, and captured-media badges
# ---------------------------------------------------------------------------


def test_event_bridge_handles_loop_guard_and_missing_event_type() -> None:
    manager = _FakeEventManager()
    emitted: list[HostEvent] = []
    telemetry = MagicMock()
    install_event_bridge(
        SimpleNamespace(event_manager=manager),
        emitted.append,
        telemetry=telemetry,
    )

    assert "LoopGuardTriggered" in manager.handlers
    manager.handlers["LoopGuardTriggered"](
        SimpleNamespace(
            action="nudged",
            tool_name="execute_python",
            tool_call_id="call-lg-1",
            repeats=3,
            window=5,
            content="Repeated identical execute_python call detected; try a different approach.",
        )
    )

    assert len(emitted) == 1
    ev = emitted[0]
    assert ev.kind == HostEventKind.STATUS
    assert ev.meta["kind"] == StatusNoticeKind.LOOP_GUARD
    assert ev.meta["action"] == "nudged"
    assert ev.meta["tool_name"] == "execute_python"
    assert ev.meta["repeats"] == 3
    assert ev.meta["window"] == 5
    assert "Loop guard nudged" in ev.text
    assert "execute_python" in ev.text
    assert "3/5" in ev.text
    assert "different approach" in ev.meta["detail"]
    telemetry.event.assert_called_once()

    # Must not crash when LoopGuardTriggered is absent/unregistered in a mocked EventManager.
    strict_manager = _FakeEventManager(reject_types={"LoopGuardTriggered"})
    unsubs = install_event_bridge(SimpleNamespace(event_manager=strict_manager), emitted.append)
    assert len(unsubs) >= 1


def test_event_bridge_distinguishes_mcp_tool_error_vs_transport_error_and_structured_content() -> None:
    from nooa.mcp.tool import MCPToolError

    manager = _FakeEventManager()
    emitted: list[HostEvent] = []
    agent = SimpleNamespace(
        event_manager=manager,
        _mcp_health={"docs": MCPServerHealth(name="docs", transport="stdio")},
    )
    install_event_bridge(agent, emitted.append)

    # 1. Direct MCP tool call returning structuredContent dict.
    manager.handlers["ToolCallEvent"](
        SimpleNamespace(
            id="e1",
            tool_call_id="mcp-1",
            name="docs.search",
            arguments={"q": "sandboxing"},
            result=None,
        )
    )
    manager.handlers["ToolCallEvent"](
        SimpleNamespace(
            id="e2",
            tool_call_id="mcp-1",
            name="docs.search",
            arguments={"q": "sandboxing"},
            result={"structuredContent": {"hits": 3, "top": "docs/security.md"}},
        )
    )
    finish_ok = [ev for ev in emitted if ev.kind == HostEventKind.TOOL_FINISH][-1]
    assert finish_ok.meta["structured_content"] is True
    assert '"hits": 3' in finish_ok.meta["result_preview"]
    assert "docs/security.md" in finish_ok.text

    # 2. Direct MCP tool call raising MCPToolError (application-level, pool stays alive).
    emitted.clear()
    manager.handlers["ToolCallEvent"](
        SimpleNamespace(
            id="e3",
            tool_call_id="mcp-2",
            name="docs.fetch",
            arguments={"id": "missing"},
            result=None,
        )
    )
    manager.handlers["ToolCallEvent"](
        SimpleNamespace(
            id="e4",
            tool_call_id="mcp-2",
            name="docs.fetch",
            arguments={"id": "missing"},
            result={"error": MCPToolError("docs", "fetch", "document not found")},
        )
    )
    finish_tool_err = [ev for ev in emitted if ev.kind == HostEventKind.TOOL_FINISH][-1]
    assert finish_tool_err.meta["mcp_error_kind"] == "tool_error"
    assert finish_tool_err.meta["mcp_pool_alive"] is True
    assert "MCP tool error (pool alive)" in finish_tool_err.text

    # 3. CodeAct cell invoking MCP hitting transport disconnect.
    emitted.clear()
    manager.handlers["ToolCallEvent"](
        SimpleNamespace(
            id="e5",
            tool_call_id="mcp-3",
            name="execute_python",
            arguments={"code": 'await self.docs.fetch({"id": "123"})'},
            result=None,
        )
    )
    manager.handlers["PythonOutput"](
        SimpleNamespace(
            id="e6",
            tool_call_id="mcp-3",
            execution_status=SimpleNamespace(value="error"),
            error="ConnectionError: stdio transport connection closed (EOF)",
            stdout="",
            stderr="",
        )
    )
    finish_transport = [ev for ev in emitted if ev.kind == HostEventKind.TOOL_FINISH][-1]
    assert finish_transport.meta["mcp_error_kind"] == "transport_error"
    assert finish_transport.meta["mcp_pool_alive"] is False
    assert "MCP transport error" in finish_transport.text

    # 4. CodeAct cell invoking MCP hitting MCPToolError formatted into PythonOutput.error.
    emitted.clear()
    manager.handlers["ToolCallEvent"](
        SimpleNamespace(
            id="e7",
            tool_call_id="mcp-4",
            name="execute_python",
            arguments={"code": 'await self.docs.fetch({"id": "bad"})'},
            result=None,
        )
    )
    manager.handlers["PythonOutput"](
        SimpleNamespace(
            id="e8",
            tool_call_id="mcp-4",
            execution_status=SimpleNamespace(value="error"),
            error="MCPToolError: MCP tool 'fetch' on 'docs' returned an error: invalid id",
            stdout="",
            stderr="",
        )
    )
    finish_cell_tool_err = [ev for ev in emitted if ev.kind == HostEventKind.TOOL_FINISH][-1]
    assert finish_cell_tool_err.meta["mcp_error_kind"] == "tool_error"
    assert finish_cell_tool_err.meta["mcp_pool_alive"] is True
    assert "MCP tool error (pool alive)" in finish_cell_tool_err.text


def test_event_bridge_preserves_cancelled_partial_output_and_captured_media_badges() -> None:
    from nooa.events import ResultStatus

    manager = _FakeEventManager()
    emitted: list[HostEvent] = []
    install_event_bridge(SimpleNamespace(event_manager=manager), emitted.append)

    # 1. Cancelled cell preserves both partial stdout and partial stderr.
    manager.handlers["ToolCallEvent"](
        SimpleNamespace(
            id="c1",
            tool_call_id="call-cancel",
            name="execute_python",
            arguments={"code": 'await self.ws.run("pytest -q")'},
            result=None,
        )
    )
    manager.handlers["PythonOutput"](
        SimpleNamespace(
            id="c2",
            tool_call_id="call-cancel",
            execution_status=ResultStatus.CANCELLED,
            error="",
            stdout="collecting tests...\n3 passed so far",
            stderr="warning: slow fixture",
        )
    )
    chunks = [ev for ev in emitted if ev.kind == HostEventKind.SHELL_CHUNK]
    assert len(chunks) == 2
    assert chunks[0].meta["stream"] == "stdout"
    assert chunks[0].meta["partial"] is True
    assert "3 passed so far" in chunks[0].text
    assert chunks[1].meta["stream"] == "stderr"
    assert chunks[1].meta["partial"] is True
    assert "slow fixture" in chunks[1].text

    finish = [ev for ev in emitted if ev.kind == HostEventKind.TOOL_FINISH][-1]
    assert finish.meta["result_status"] == "cancelled"
    assert finish.meta["cancelled"] is True
    assert finish.meta["partial_output"] is True
    assert "3 passed so far" in finish.meta["partial_stdout"]
    assert "slow fixture" in finish.meta["partial_stderr"]
    assert "partial output" in finish.text

    # 2. Captured show(Image(...)) emits concise media badge without leaking base64 payload.
    emitted.clear()
    secret_b64 = "SECRET_BASE64_PAYLOAD_SHOULD_NOT_APPEAR"
    manager.handlers["ToolCallEvent"](
        SimpleNamespace(
            id="m1",
            tool_call_id="call-media",
            name="execute_python",
            arguments={"code": "show(img)"},
            result=None,
        )
    )
    manager.handlers["PythonOutput"](
        SimpleNamespace(
            id="m2",
            tool_call_id="call-media",
            execution_status=ResultStatus.COMPLETE,
            error="",
            stdout="rendered preview",
            stderr="",
            images=[
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{secret_b64}",
                        "format": "image/png",
                    },
                },
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{secret_b64}",
                        "format": "image/png",
                    },
                },
            ],
        )
    )
    media_finish = [ev for ev in emitted if ev.kind == HostEventKind.TOOL_FINISH][-1]
    assert media_finish.meta["media_count"] == 2
    assert media_finish.meta["media_summary"] == "2 images (png)"
    assert "media: 2 images (png)" in media_finish.text
    assert secret_b64 not in repr(media_finish)


# ---------------------------------------------------------------------------
# 2. Host Lifecycle, Typed Exceptions, Callbacks, open_existing_storage & Lock Handling
# ---------------------------------------------------------------------------


def test_typed_nooa_errors_and_need_input_explanation_fallback() -> None:
    from nooa.errors import CodeSyntaxError, IterationLimitExceeded, RetryLimitExceeded
    from nooa.interactive import NeedInput

    iter_msg = _friendly_agent_error(IterationLimitExceeded("stopped early"))
    assert "iteration limit" in iter_msg.lower()
    assert "--max-iterations" in iter_msg

    retry_msg = _friendly_agent_error(RetryLimitExceeded("too many invalid tool calls"))
    assert "retry limit" in retry_msg.lower()
    assert "/model" in retry_msg

    syn_err = SyntaxError("invalid syntax")
    syn_err.lineno = 14
    syntax_msg = _friendly_agent_error(CodeSyntaxError(syn_err))
    assert "syntax error" in syntax_msg.lower()
    assert "line 14" in syntax_msg
    assert "/model" in syntax_msg

    locked_msg = _friendly_agent_error(
        SessionLockedError(
            "locked",
            session_id="abc123456789",
            owner_pid=4242,
            owner_host="devbox",
        )
    )
    assert "4242@devbox" in locked_msg
    assert "/worktree create" in locked_msg

    ni = NeedInput(question="Which branch?", reason=None, explanation="Need branch target")
    kind, explanation, message = _turn_outcome(ni)
    assert kind == "NEED_INPUT"
    assert explanation == "Need branch target"
    assert message == "Which branch?"


@pytest.mark.asyncio
async def test_host_lifecycle_aclose_session_events_callbacks_and_commands(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace = Workspace(root=tmp_path.resolve())
    config = load_config(
        workspace.root,
        cli_overrides={"session_dir": str(tmp_path / "sessions")},
    )
    store = SessionStore(config.session_dir)
    host = AgentHost(workspace, config, llm=FakeLLMClient(), store=store)
    rendered: list[HostEvent] = []
    host.ui.render = rendered.append

    # Capture NOOA 0.0.13 SessionResumed / SessionCleared events emitted during start/new/resume.
    seen_session_events: list[tuple[str, str | None, bool | None]] = []
    orig_emit = __import__("noah_code.host", fromlist=["_emit_nooa_session_event"])._emit_nooa_session_event

    def _spy_emit(agent: Any, event_kind: str, *, session_id: str | None = None, restored: bool = False) -> None:
        seen_session_events.append((event_kind, session_id, restored if event_kind == "resumed" else None))
        orig_emit(agent, event_kind, session_id=session_id, restored=restored)

    monkeypatch.setattr("noah_code.host._emit_nooa_session_event", _spy_emit)

    meta1 = await host.start()
    try:
        # 1. SessionResumed(restored=False) emitted on fresh start (never in conversation events).
        assert ("resumed", meta1.session_id, False) in seen_session_events
        assert not any(
            type(ev).__name__ in {"SessionResumed", "SessionCleared"}
            for ev in host.agent.event_manager.all_events()
        )

        # 2. ResilientLLM.set_on_media_recovery is wired on start() and emits MEDIA_RECOVERY notice.
        rendered.clear()
        current_llm: Any = host.agent._llm
        resilient: ResilientLLM | None = None
        while current_llm is not None:
            if isinstance(current_llm, ResilientLLM):
                resilient = current_llm
                break
            current_llm = getattr(current_llm, "_inner", None)
        assert resilient is not None
        assert resilient._on_media_recovery is not None
        resilient._on_media_recovery(
            {
                "model": "openai/gpt-5",
                "kind": "image/svg+xml",
                "replaced_count": 1,
                "total_recoveries": 1,
                "error": "BadRequestError",
            }
        )
        media_events = [
            ev for ev in rendered if ev.meta.get("kind") == StatusNoticeKind.MEDIA_RECOVERY
        ]
        assert len(media_events) == 1
        assert "image/svg+xml" in media_events[0].text

        # 3. WorkspaceTools.set_deadline_handover_handler is wired and emits DEADLINE_HANDOVER with /work hint.
        rendered.clear()
        assert host.agent.ws._on_deadline_handover is not None
        host.agent.ws._on_deadline_handover(
            {
                "job_id": "job-42",
                "name": "pytest",
                "command": "pytest -q",
                "reason": "cell_deadline",
                "timeout": 90.0,
                "summary": "Handed off to background job job-42 (pytest)",
            }
        )
        handover_events = [
            ev for ev in rendered if ev.meta.get("kind") == StatusNoticeKind.DEADLINE_HANDOVER
        ]
        assert len(handover_events) == 1
        assert "job-42" in handover_events[0].text
        assert "/work" in handover_events[0].text

        # 4. /health, /status, /trace, /tokens surface sandbox posture & NOOA 0.0.13 harness telemetry.
        host._telemetry.resolved_otlp_endpoint = "https://otel.local:4318"
        host._telemetry.otlp_reachable = True
        host._telemetry.otlp_upgraded_to_https = True
        host._telemetry._harness_totals["length_recoveries"] = 2
        host._telemetry._harness_totals["loop_guard_nudges"] = 1
        host._telemetry._harness_totals["media_rejected_retries"] = 1
        host.agent._mcp_health = {
            "docs": MCPServerHealth(
                name="docs",
                transport="stdio",
                calls=4,
                tool_errors=2,
                transport_errors=1,
                last_error_kind="tool_error",
            )
        }

        rendered.clear()
        assert await host.handle_line("/health") == "handled"
        health_out = rendered[-1].text
        assert "Sandbox isolation" in health_out
        assert "env_scrubbing" in health_out
        assert "filesystem_guard   True" in health_out
        assert "network_guard      True" in health_out
        assert "NOOA 0.0.13 harness telemetry" in health_out
        assert "https://otel.local:4318 (upgraded to HTTPS, reachable)" in health_out
        assert "length_recoveries  2" in health_out
        assert "loop_guard_events  1" in health_out
        assert "tool_errors=2" in health_out
        assert "transport_errors=1" in health_out

        # Unsafe in-process mode must report filesystem_guard=False and network_guard=False.
        orig_sandbox_status = host.sandbox_isolation_status
        monkeypatch.setattr(
            host,
            "sandbox_isolation_status",
            lambda: {
                **orig_sandbox_status(),
                "enabled": False,
                "mode": "inprocess (unsafe)",
                "filesystem": True,
                "network": False,
                "env_scrubbing": False,
            },
        )
        rendered.clear()
        assert await host.handle_line("/health") == "handled"
        unsafe_health_out = rendered[-1].text
        assert "enabled            False" in unsafe_health_out
        assert "filesystem_guard   False" in unsafe_health_out
        assert "network_guard      False" in unsafe_health_out
        monkeypatch.setattr(host, "sandbox_isolation_status", orig_sandbox_status)

        rendered.clear()
        assert await host.handle_line("/status") == "handled"
        status_out = rendered[-1].text
        assert "sandbox=" in status_out
        assert "env_scrub=" in status_out
        assert "length_recoveries=2" in status_out
        assert "loop_guard=1" in status_out
        assert "mcp_errors=tool:2/transport:1" in status_out

        rendered.clear()
        assert await host.handle_line("/trace") == "handled"
        trace_out = rendered[-1].text
        assert "https://otel.local:4318 (upgraded to HTTPS, reachable)" in trace_out
        assert "length_recoveries=2" in trace_out
        assert "loop_guard=1" in trace_out

        rendered.clear()
        assert await host.handle_line("/tokens") == "handled"
        assert len(rendered) == 1
        tokens_out = rendered[-1].text
        assert "Token and latency usage" in tokens_out
        assert "NOOA 0.0.13 harness telemetry" in tokens_out
        assert "upgraded to HTTPS" in tokens_out
        assert "tool_errors=2" in tokens_out

        # 5. /mcp displays MCPServerHealth distinguishing tool_errors vs transport_errors.
        rendered.clear()
        monkeypatch.setattr(
            host,
            "list_mcp_infos",
            lambda: [
                SimpleNamespace(
                    name="docs",
                    transport="stdio",
                    target="npx docs-mcp",
                    source="user",
                )
            ],
        )
        monkeypatch.setattr(host, "list_importable_mcp_servers", lambda: [])
        host._mcp_attached.add("docs")
        assert await host.handle_line("/mcp") == "handled"
        mcp_out = rendered[-1].text
        assert "docs" in mcp_out
        assert "tool_errors=2" in mcp_out
        assert "transport_errors=1" in mcp_out

        # 6. /skills displays conflict & notice badges from SkillRegistry.diagnostics().
        rendered.clear()
        monkeypatch.setattr(
            host,
            "skill_diagnostics",
            lambda: SkillDiagnostics(
                conflicts=(
                    SkillConflict(
                        registry_name="cmd.review",
                        name="review",
                        message="skill 'review' shadowed existing skill",
                        source="/tmp/dup/SKILL.md",
                    ),
                ),
                notices=("skipped symlinked workspace skill",),
            ),
        )
        assert await host.handle_line("/skills") == "handled"
        skills_out = rendered[-1].text
        assert "1 conflict" in skills_out
        assert "1 notice" in skills_out

        # 7. Verify await agent.aclose() runs via EventManager.on_close during start_new_session(),
        #    switch_session(), and close(), and verify SessionCleared fires.
        aclose_calls: list[str] = []
        host.agent.event_manager.on_close(lambda: aclose_calls.append("meta1-close"))
        meta2 = await host.start_new_session()
        assert aclose_calls == ["meta1-close"]
        assert ("cleared", None, None) in seen_session_events
        assert ("cleared", meta2.session_id, None) in seen_session_events
        assert ("resumed", meta2.session_id, False) in seen_session_events

        # 8. Lock-owner badge in /sessions + SessionLockedError leaves current session intact!
        lock_file = store._lock_path(meta1.session_id)
        lock_file.write_text("98765 remote-worker.local\n", encoding="utf-8")

        rendered.clear()
        assert await host.handle_line("/sessions") == "handled"
        assert "[locked by 98765@remote-worker.local]" in rendered[-1].text

        rendered.clear()
        assert await host.handle_line(f"/sessions {meta1.session_id}") == "handled"
        assert any(
            ev.kind == HostEventKind.ERROR and "98765@remote-worker.local" in ev.text
            for ev in rendered
        )
        assert host.meta is not None and host.meta.session_id == meta2.session_id

        # 9. Unlocking meta1 and switching uses open_existing_storage() and emits SessionResumed(restored=True)!
        lock_file.unlink()
        host.agent.event_manager.on_close(lambda: aclose_calls.append("meta2-close"))
        opened_existing: list[str] = []
        orig_open_existing = store.open_existing_storage

        def _spy_open_existing(sid: str) -> Any:
            opened_existing.append(sid)
            return orig_open_existing(sid)

        monkeypatch.setattr(store, "open_existing_storage", _spy_open_existing)
        await host.switch_session(meta1.session_id)
        assert opened_existing == [meta1.session_id]
        assert aclose_calls == ["meta1-close", "meta2-close"]
        assert ("resumed", meta1.session_id, True) in seen_session_events
        host.agent.event_manager.on_close(lambda: aclose_calls.append("final-close"))
    finally:
        await host.close()
        assert "final-close" in aclose_calls


# ---------------------------------------------------------------------------
# 3. Headless Textual Pilot Tests across (120, 36) & (80, 24) and
#    both `tokyo-night` (dark) & `daylight` (light) themes
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("size", "theme_name"),
    [
        ((120, 36), "tokyo-night"),
        ((80, 24), "daylight"),
    ],
)
async def test_tui_live_notices_cancelled_partial_output_mcp_errors_and_media_badges(
    tmp_path: Path,
    size: tuple[int, int],
    theme_name: str,
) -> None:
    host = _fake_host(tmp_path)
    host.config.ui.theme = theme_name
    app = NoahCodeApp(host, TextualUI())

    async with app.run_test(size=size) as pilot:
        await pilot.pause()
        assert app.theme_palette.name == theme_name
        app._session_has_prompt = True

        # 1. Loop-guard nudge updates notice banner + status state + transcript.
        app._process_host_event(
            HostEvent.status_notice(
                "Loop guard nudged · repeated execute_python · 3/5 calls",
                notice_kind=StatusNoticeKind.LOOP_GUARD,
                detail="Repeated execute_python call detected.",
                action="nudged",
                tool_name="execute_python",
                repeats=3,
                window=5,
            )
        )
        await pilot.pause()
        banner = app.query_one("#notice-banner", Static)
        assert banner.styles.display == "block"
        assert "Loop guard nudged" in _rendered_text(banner.content)
        assert app._agent_state == AgentDisplayState.RETRYING

        # 2. Media-recovery notice updates banner cleanly.
        app._process_host_event(
            HostEvent.status_notice(
                "Media recovery: replaced 1 unsupported image/svg+xml attachment(s) for gpt-5 and retried",
                notice_kind=StatusNoticeKind.MEDIA_RECOVERY,
                detail="Replaced unsupported SVG",
            )
        )
        await pilot.pause()
        assert "Media recovery" in _rendered_text(banner.content)

        # 3. Cell-deadline background handover toast points to /work and logs activity.
        app._process_host_event(
            HostEvent.status_notice(
                "Handed off job-9 (cargo test) after 90s to background · open /work",
                notice_kind=StatusNoticeKind.DEADLINE_HANDOVER,
                job_id="job-9",
                name="cargo test",
            )
        )
        await pilot.pause()
        banner_text = _rendered_text(banner.content)
        assert "/work" in banner_text
        assert "job-9" in banner_text

        # 4. Cancelled cell preserves partial output in transcript & F2 ActivityHistoryScreen.
        app._process_host_event(
            HostEvent(
                HostEventKind.TOOL_START,
                "Bash pytest -q",
                meta={"activity_id": "act-cancel", "tool": "execute_python"},
            )
        )
        app._process_host_event(
            HostEvent(
                HostEventKind.SHELL_CHUNK,
                "2 passed before Ctrl+C\n",
                meta={"activity_id": "act-cancel", "stream": "stdout", "partial": True},
            )
        )
        app._process_host_event(
            HostEvent(
                HostEventKind.TOOL_FINISH,
                "cancelled · partial output · 2 passed before Ctrl+C",
                meta={
                    "activity_id": "act-cancel",
                    "tool": "execute_python",
                    "result_status": "cancelled",
                    "cancelled": True,
                    "partial_output": True,
                },
            )
        )

        # 5. MCP tool error (pool alive) vs MCP transport error vs captured-media badge.
        app._process_host_event(
            HostEvent(
                HostEventKind.TOOL_START,
                "MCP docs.fetch",
                meta={"activity_id": "act-mcp-tool", "tool": "execute_python"},
            )
        )
        app._process_host_event(
            HostEvent(
                HostEventKind.TOOL_FINISH,
                "error · MCP tool error (pool alive) · invalid id",
                meta={
                    "activity_id": "act-mcp-tool",
                    "tool": "execute_python",
                    "result_status": "error",
                    "mcp_error_kind": "tool_error",
                    "mcp_pool_alive": True,
                },
            )
        )
        app._process_host_event(
            HostEvent(
                HostEventKind.TOOL_START,
                "MCP docs.search",
                meta={"activity_id": "act-mcp-xport", "tool": "execute_python"},
            )
        )
        app._process_host_event(
            HostEvent(
                HostEventKind.TOOL_FINISH,
                "error · MCP transport error · EOF",
                meta={
                    "activity_id": "act-mcp-xport",
                    "tool": "execute_python",
                    "result_status": "error",
                    "mcp_error_kind": "transport_error",
                    "mcp_pool_alive": False,
                },
            )
        )
        app._process_host_event(
            HostEvent(
                HostEventKind.TOOL_START,
                "Working",
                meta={"activity_id": "act-media", "tool": "execute_python"},
            )
        )
        app._process_host_event(
            HostEvent(
                HostEventKind.TOOL_FINISH,
                "complete · media: 1 image (png)",
                meta={
                    "activity_id": "act-media",
                    "tool": "execute_python",
                    "result_status": "complete",
                    "media_count": 1,
                    "media_summary": "1 image (png)",
                },
            )
        )
        await pilot.pause()

        transcript = _log_text(app.query_one("#conversation", RichLog))
        assert "⊘ Bash pytest -q · cancelled (partial output)" in transcript
        assert "MCP tool error (pool alive)" in transcript
        assert "MCP transport error" in transcript
        assert "[media: 1 image (png)]" in transcript

        # Open F2 ActivityHistoryScreen and verify cancelled partial output + media badge appear cleanly.
        app.action_activity_history("act-cancel")
        await pilot.pause()
        assert isinstance(app.screen, ActivityHistoryScreen)
        detail_text = " ".join(_log_text(app.screen.query_one("#activity-detail", RichLog)).split())
        assert "partial output preserved" in detail_text
        assert "2 passed before Ctrl+C" in detail_text
        option_list = app.screen.query_one("#activity-list", OptionList)
        option_texts = [str(opt.prompt) for opt in option_list.options]
        assert any("CANCELLED" in txt for txt in option_texts)
        assert any("1 image (png)" in txt for txt in option_texts)
        await pilot.press("escape")
        await pilot.pause()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("size", "theme_name"),
    [
        ((120, 36), "tokyo-night"),
        ((80, 24), "daylight"),
    ],
)
async def test_tui_modals_surface_mcp_health_skill_diagnostics_and_session_lock_badges(
    tmp_path: Path,
    size: tuple[int, int],
    theme_name: str,
) -> None:
    host = _fake_host(tmp_path)
    host.config.ui.theme = theme_name
    host._mcp_attached = {"docs"}
    host.list_mcp_infos.return_value = [
        SimpleNamespace(
            name="docs",
            transport="stdio",
            target="npx docs-mcp",
            source="user",
        )
    ]
    host.list_importable_mcp_servers = MagicMock(return_value=[])
    host.mcp_server_health = MagicMock(
        return_value={
            "docs": {
                "name": "docs",
                "calls": 5,
                "tool_errors": 2,
                "result_errors": 0,
                "transport_errors": 1,
            }
        }
    )
    host.list_skill_infos.return_value = [
        SkillInfo(
            registry_name="cmd.review",
            name="review",
            description="Review diffs",
            source="/repo/.claude/skills/review",
            active=True,
            document_skill=True,
        )
    ]
    host.skill_diagnostics = MagicMock(
        return_value=SkillDiagnostics(
            conflicts=(
                SkillConflict(
                    registry_name="cmd.review",
                    name="review",
                    message="duplicate skill 'review'",
                    source="/home/.agents/skills/review",
                ),
            ),
            notices=("ignored broken skill manifest",),
        )
    )

    now = time.time()
    meta_current = SessionMeta(
        session_id="111111111111",
        workspace_path=str(tmp_path),
        workspace_identity="id",
        model="openai/gpt-5",
        mode="build",
        title="Current work",
        updated_at=now,
    )
    meta_locked = SessionMeta(
        session_id="222222222222",
        workspace_path=str(tmp_path),
        workspace_identity="id",
        model="openai/gpt-5",
        mode="build",
        title="Locked session",
        updated_at=now - 60,
    )
    host.meta = meta_current
    host.list_session_metas.return_value = [meta_current, meta_locked]
    host.recent_repo_sessions = MagicMock(
        return_value=[(meta_current, "current msg"), (meta_locked, "locked msg")]
    )
    host.session_lock_owner_label = MagicMock(
        side_effect=lambda sid, **_kw: "54321@buildhost" if sid == "222222222222" else ""
    )

    app = NoahCodeApp(host, TextualUI())
    async with app.run_test(size=size) as pilot:
        await pilot.pause()

        # 1. /mcp picker surfaces tool_errors vs transport_errors from MCPServerHealth.
        app.action_mcp()
        for _ in range(15):
            if isinstance(app.screen, FilteredPicker):
                break
            await pilot.pause()
        assert isinstance(app.screen, FilteredPicker)
        mcp_opts = [str(opt.prompt) for opt in app.screen.query_one("#picker-list", OptionList).options]
        assert any("tool_errors=2" in txt and "transport_errors=1" in txt for txt in mcp_opts)
        await pilot.press("escape")
        await pilot.pause()

        # 2. /skills picker surfaces conflict & notice badges from diagnostics().
        app.action_skills()
        for _ in range(15):
            if isinstance(app.screen, FilteredPicker):
                break
            await pilot.pause()
        assert isinstance(app.screen, FilteredPicker)
        assert "1 conflict" in app.screen.picker_title
        assert "1 notice" in app.screen.picker_title
        skill_opts = [str(opt.prompt) for opt in app.screen.query_one("#picker-list", OptionList).options]
        assert any("! Conflict: review" in txt for txt in skill_opts)
        assert any("⚠ Skill notice" in txt for txt in skill_opts)
        assert any("[conflict]" in txt for txt in skill_opts)
        # Selecting the conflict row surfaces its full diagnostic notice cleanly.
        await pilot.press("down", "enter")
        await pilot.pause()
        assert "duplicate skill" in _rendered_text(
            app.query_one("#notice-banner", Static).content
        )

        # 3. SessionPickerScreen (Ctrl+O) displays `locked by pid@host` badge.
        app.action_sessions()
        for _ in range(15):
            if isinstance(app.screen, SessionPickerScreen):
                break
            await pilot.pause()
        assert isinstance(app.screen, SessionPickerScreen)
        session_opts = [
            str(opt.prompt) for opt in app.screen.query_one("#picker-list", OptionList).options
        ]
        assert any("locked by 54321@buildhost" in txt for txt in session_opts)
        assert not any(
            "Current work" in txt and "locked by" in txt for txt in session_opts
        )
        await pilot.press("escape")
        await pilot.pause()

        # 4. ResumeSessionPicker (/resume) also displays `locked by pid@host` badge.
        app.action_resume_session()
        for _ in range(15):
            if isinstance(app.screen, ResumeSessionPicker):
                break
            await pilot.pause()
        assert isinstance(app.screen, ResumeSessionPicker)
        resume_opts = [
            str(opt.prompt) for opt in app.screen.query_one("#picker-list", OptionList).options
        ]
        assert any("locked by 54321@buildhost" in txt for txt in resume_opts)
        await pilot.press("escape")
        await pilot.pause()


def test_completed_activity_label_supports_cancelled_mcp_and_media_badges() -> None:
    assert (
        _completed_activity_label(
            "Bash pytest -q",
            failed=False,
            cancelled=True,
            partial_output=True,
        )
        == "⊘ Bash pytest -q · cancelled (partial output) · F2 details"
    )
    assert (
        _completed_activity_label(
            "MCP docs.fetch",
            failed=True,
            mcp_error_kind="tool_error",
        )
        == "✗ MCP docs.fetch · MCP tool error (pool alive) · F2 details"
    )
    assert (
        _completed_activity_label(
            "MCP docs.fetch",
            failed=True,
            mcp_error_kind="transport_error",
        )
        == "✗ MCP docs.fetch · MCP transport error · F2 details"
    )
    assert (
        _completed_activity_label(
            "Working",
            failed=False,
            media_summary="1 image (png)",
        )
        == "✓ Working · [media: 1 image (png)]"
    )


@pytest.mark.asyncio
async def test_host_run_user_turn_catches_typed_nooa_errors_and_switch_model_wires_media_recovery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from nooa.errors import CodeSyntaxError, IterationLimitExceeded, RetryLimitExceeded

    workspace = Workspace(root=tmp_path.resolve())
    config = load_config(
        workspace.root,
        cli_overrides={"session_dir": str(tmp_path / "sessions")},
    )
    host = AgentHost(workspace, config, llm=FakeLLMClient())
    rendered: list[HostEvent] = []
    host.ui.render = rendered.append
    await host.start()
    try:
        syn = SyntaxError("bad token")
        syn.lineno = 7
        for exc_obj, expected_word in (
            (IterationLimitExceeded("cap hit"), "iteration limit"),
            (RetryLimitExceeded("retries exhausted"), "retry limit"),
            (CodeSyntaxError(syn), "line 7"),
        ):
            rendered.clear()

            async def _boom(
                _agent: Any,
                _notification: Any,
                *,
                render: Any = None,
                _exc: Exception = exc_obj,
            ) -> Any:
                _ = render
                raise _exc

            monkeypatch.setattr("noah_code.host._handle_with_overflow_recovery", _boom)
            res = await host.submit_prompt("run check")
            assert res is not None
            assert res.status == "failed"
            assert res.exit_code == 1
            err_events = [ev for ev in rendered if ev.kind == HostEventKind.ERROR]
            assert err_events
            assert err_events[-1].meta.get("error_type") == type(exc_obj).__name__
            assert expected_word in err_events[-1].text.lower()

        # Verify _switch_model also wires ResilientLLM.set_on_media_recovery.
        monkeypatch.setattr("noah_code.llm.get_llm_client", lambda *_a, **_kw: FakeLLMClient())
        await host._switch_model("openai/gpt-5-mini")
        cur: Any = host.agent._llm
        found_resilient: ResilientLLM | None = None
        while cur is not None:
            if isinstance(cur, ResilientLLM):
                found_resilient = cur
                break
            cur = getattr(cur, "_inner", None)
        assert found_resilient is not None
        assert found_resilient._on_media_recovery is not None
    finally:
        await host.close()


@pytest.mark.asyncio
async def test_tui_startup_session_locked_error_reports_owner_without_provider_hint(
    tmp_path: Path,
) -> None:
    host = _fake_host(tmp_path)
    host._agent = None
    host.start = AsyncMock(
        side_effect=SessionLockedError(
            "locked",
            session_id="deadbeef1234",
            owner_pid=os.getpid() + 1,
            owner_host="otherhost",
        )
    )
    app = NoahCodeApp(host, TextualUI())
    async with app.run_test(size=(100, 30)) as pilot:
        banner_text = ""
        for _ in range(25):
            banner_text = _rendered_text(app.query_one("#notice-banner", Static).content)
            if f"{os.getpid() + 1}@otherhost" in banner_text:
                break
            await pilot.pause()
        assert f"{os.getpid() + 1}@otherhost" in banner_text
        assert "/worktree create" in banner_text
        assert "configure a provider" not in banner_text
