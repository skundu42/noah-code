"""Tests for parallel sandbox worker pre-warming, adoption, invalidation, and lifecycle."""

from __future__ import annotations

import asyncio
import json
import multiprocessing as mp
import os
import platform
import sqlite3
import subprocess
import sys
import threading
import time
from multiprocessing.reduction import ForkingPickler
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from nooa.config.truncation_config import DEFAULT_TRUNCATION_CONFIG
from nooa.interactive import Done, NeedInput, Waiting
from nooa.runtime.sandbox import wire
from nooa.runtime.sandbox.config import ResolvedSpec, SandboxConfig
from nooa.runtime.sandbox.errors import SandboxExecutionError
from nooa.strategies.codeact import _ReturnResultSignal
from nooa.strategies.current_call import CurrentCall
from nooa.tools.shell_tools import FileWrite
from nooa.tools.todo import Todo
from nooa.unifiedllm import FakeLLMClient, LLMResponse, ToolCall

from noah_code.agent import (
    SANDBOX_ENV_ALLOWLIST,
    CodingAgent,
    _build_sandbox_fingerprint,
    _codeact_config,
    _linux_prewarm_worker_main,
    _MacOSPermissionSandboxedExecutor,
    _PermissionCodeActStrategy,
    _PermissionSandboxedExecutor,
    _PrewarmedWorker,
    _sandbox_codec_types,
)
from noah_code.config import NoahCodeConfig
from noah_code.host import AgentHost
from noah_code.tools.workspace_tools import WorkspaceMatch, WorkspaceText
from noah_code.ui.protocol import HostEvent
from noah_code.workspace import Workspace


def _pid_alive(pid: int | None) -> bool:
    if pid is None or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    # Check zombie status on POSIX: a reaped process raises ProcessLookupError,
    # while an unreaped zombie still responds to kill(pid, 0).
    try:
        res = subprocess.run(
            ["ps", "-o", "stat=", "-p", str(pid)],
            capture_output=True,
            text=True,
            check=False,
        )
        stat = res.stdout.strip()
        if not stat or stat.startswith("Z"):
            return False
    except OSError:
        pass
    return True


def _child_pids_of_self() -> set[int]:
    """Return non-resource-tracker child PIDs owned by the current process."""
    try:
        res = subprocess.run(
            ["pgrep", "-P", str(os.getpid())],
            capture_output=True,
            text=True,
            check=False,
        )
        pids = {int(line) for line in res.stdout.splitlines() if line.strip().isdigit()}
    except OSError:
        return set()
    worker_pids: set[int] = set()
    for pid in pids:
        try:
            cmd = subprocess.run(
                ["ps", "-o", "command=", "-p", str(pid)],
                capture_output=True,
                text=True,
                check=False,
            ).stdout.strip()
        except OSError:
            cmd = ""
        if "multiprocessing.resource_tracker" in cmd:
            continue
        worker_pids.add(pid)
    return worker_pids


def _make_agent(
    tmp_path: Path,
    *,
    mode: str = "build",
    unsafe_inprocess: bool = False,
    llm: Any = None,
) -> CodingAgent:
    ws = Workspace(root=tmp_path.resolve())
    cfg = NoahCodeConfig(
        session_dir=tmp_path / "sessions",
        auto_approve=True,
        mode="plan" if mode == "plan" else "build",
        unsafe_inprocess_code_execution=unsafe_inprocess,
    )
    return CodingAgent(ws, cfg, llm=llm or FakeLLMClient())


class _SilentUI:
    def __init__(self) -> None:
        self.events: list[HostEvent] = []

    def render(self, event: HostEvent) -> None:
        self.events.append(event)

    def set_status(self, _text: str) -> None:
        return None

    def set_busy(self, _busy: bool) -> None:
        return None

    async def prompt(self, _prompt_text: str) -> str | None:
        return None

    async def ask_approval(self, _request: Any) -> Any:
        from noah_code.approvals import ApprovalChoice

        return ApprovalChoice.ONCE

    async def ask_questions(self, _questions: Any) -> dict[str, str]:
        return {}


# ---------------------------------------------------------------------------
# 1. Cold-start import hygiene (host, macos_sandbox, agent)
# ---------------------------------------------------------------------------


def test_host_and_macos_sandbox_defer_heavy_top_level_imports() -> None:
    host_forbidden = [
        "textual",
        "noah_code.ui.textual_app",
        "noah_code.ui.console",
        "pygments",
        "litellm",
        "httpx",
        "click",
        "rich",
        "nooa",
        "noah_code.mcp_setup",
        "noah_code.telemetry",
        "nooa.tracing",
    ]
    res_host = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, noah_code.host; "
                f"loaded = [m for m in {host_forbidden!r} if m in sys.modules]; "
                "assert not loaded, f'unexpected host imports: {loaded}'"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_host.returncode == 0, res_host.stderr

    sandbox_forbidden = [
        "noah_code.credentials",
        "noah_code.providers",
        "yaml",
        "nooa",
        "litellm",
        "httpx",
        "textual",
        "pygments",
    ]
    res_sb = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, noah_code.macos_sandbox; "
                f"loaded = [m for m in {sandbox_forbidden!r} if m in sys.modules]; "
                "assert not loaded, f'unexpected macos_sandbox imports: {loaded}'"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_sb.returncode == 0, res_sb.stderr

    agent_forbidden = [
        "textual",
        "noah_code.ui.textual_app",
        "noah_code.ui.console",
        "noah_code.mcp_setup",
        "noah_code.telemetry",
        "nooa.tracing",
        "noah_code.predict",
        "noah_code.tools.web_tools",
    ]
    res_agent = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, noah_code.agent; "
                f"loaded = [m for m in {agent_forbidden!r} if m in sys.modules]; "
                "assert not loaded, f'unexpected agent imports: {loaded}'"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_agent.returncode == 0, res_agent.stderr


# ---------------------------------------------------------------------------
# 2. Pre-warmed latency vs cold spawn, ready & in-flight adoption
# ---------------------------------------------------------------------------


@pytest.mark.skipif(platform.system() != "Darwin", reason="requires native macOS sandbox")
@pytest.mark.asyncio
async def test_prewarmed_first_cell_is_fast_and_beats_cold_spawn(tmp_path: Path) -> None:
    agent = _make_agent(tmp_path)
    ca_cfg = _codeact_config(agent._config)
    strat = _PermissionCodeActStrategy(config=ca_cfg)
    call = CurrentCall.from_method(
        CodingAgent.handle,
        kwargs={"notification": {"user_messages": ["latency-check"]}},
    )
    runtime = SimpleNamespace(agent=agent, truncation_config=DEFAULT_TRUNCATION_CONFIG)
    builtins = {
        "Done": Done,
        "NeedInput": NeedInput,
        "Waiting": Waiting,
        "notification": {"user_messages": ["latency-check"]},
    }
    try:
        # Measure real cold spawn + first cell
        cold_exec = _MacOSPermissionSandboxedExecutor(
            agent,
            ca_cfg.sandbox,
            cell_timeout=15.0,
            framework_builtins={**builtins, "_call": call},
            restrictions=ca_cfg.restrictions,
            max_error=DEFAULT_TRUNCATION_CONFIG.capture.max_error,
            error_tail=DEFAULT_TRUNCATION_CONFIG.capture.tail,
            max_media_attachments=(
                DEFAULT_TRUNCATION_CONFIG.media_capture.max_attachments_per_execution
            ),
        )
        t_cold0 = time.perf_counter()
        cold_res = await cold_exec.run_cell("1 + 1")
        cold_ms = (time.perf_counter() - t_cold0) * 1000.0
        await cold_exec.aclose()
        assert cold_res.error is None, cold_res.error
        assert cold_res.returned_value == 2

        # Pre-warm worker, wait for ready, then measure adoption + first cell
        handle = agent.prewarm_sandbox_worker()
        assert bool(handle) is True
        assert await handle is True
        warm_pid = handle.pid
        assert warm_pid is not None and _pid_alive(warm_pid)

        t_warm0 = time.perf_counter()
        warm_exec = strat._create_sandbox_executor(runtime, call, builtins)
        warm_res = await warm_exec.run_cell("1 + 1")
        warm_ms = (time.perf_counter() - t_warm0) * 1000.0
        adopted_pid = getattr(warm_exec._proc, "pid", None)
        await warm_exec.aclose()

        assert warm_res.error is None, warm_res.error
        assert warm_res.returned_value == 2
        assert warm_exec._adopted_prewarmed_worker is True
        assert adopted_pid == warm_pid
        assert not _pid_alive(warm_pid)
        assert warm_ms < 50.0, f"expected prewarmed first cell <50ms, got {warm_ms:.1f}ms"
        assert warm_ms * 3.0 < cold_ms, (
            f"expected clear speedup over cold spawn: warm={warm_ms:.1f}ms cold={cold_ms:.1f}ms"
        )
    finally:
        await agent.close_tools()
        await agent.aclose()


@pytest.mark.skipif(platform.system() != "Darwin", reason="requires native macOS sandbox")
@pytest.mark.asyncio
async def test_prewarm_adopts_ready_and_inflight_without_double_spawn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent = _make_agent(tmp_path)
    ca_cfg = _codeact_config(agent._config)
    strat = _PermissionCodeActStrategy(config=ca_cfg)
    call = CurrentCall.from_method(
        CodingAgent.handle,
        kwargs={"notification": {"user_messages": ["inflight"]}},
    )
    runtime = SimpleNamespace(agent=agent, truncation_config=DEFAULT_TRUNCATION_CONFIG)
    builtins = {
        "Done": Done,
        "NeedInput": NeedInput,
        "Waiting": Waiting,
        "notification": {"user_messages": ["inflight"]},
    }

    cold_starts = 0
    orig_start = _MacOSPermissionSandboxedExecutor._start_worker

    def _counting_start(self_exec: _MacOSPermissionSandboxedExecutor) -> None:
        nonlocal cold_starts
        cold_starts += 1
        orig_start(self_exec)

    monkeypatch.setattr(_MacOSPermissionSandboxedExecutor, "_start_worker", _counting_start)

    try:
        # 1. Idempotent prewarm while already ready: no double spawn
        h1 = agent.prewarm_sandbox_worker()
        assert await h1 is True
        h2 = agent.prewarm_sandbox_worker()
        assert h2.pid == h1.pid
        assert agent._sandbox_prewarm_pool.spawn_count == 1

        ex1 = strat._create_sandbox_executor(runtime, call, builtins)
        res1 = await ex1.run_cell("20 + 22")
        assert res1.error is None, res1.error
        assert res1.returned_value == 42
        assert ex1._adopted_prewarmed_worker is True
        assert cold_starts == 0
        await ex1.aclose()

        # 2. In-flight prewarm: claim and run_cell immediately without awaiting handle
        h3 = agent.prewarm_sandbox_worker()
        assert bool(h3) is True
        # Calling prewarm again while in-flight reuses the same in-flight boot
        h4 = agent.prewarm_sandbox_worker()
        assert h4._worker is h3._worker
        assert agent._sandbox_prewarm_pool.spawn_count == 2

        ex2 = strat._create_sandbox_executor(runtime, call, builtins)
        res2 = await ex2.run_cell("notification['user_messages'][0]")
        assert res2.error is None, res2.error
        assert res2.returned_value == "inflight"
        assert ex2._adopted_prewarmed_worker is True
        assert cold_starts == 0
        await ex2.aclose()
    finally:
        await agent.close_tools()
        await agent.aclose()


# ---------------------------------------------------------------------------
# 3. Security, codec, _call, and zero inter-turn state leakage parity
# ---------------------------------------------------------------------------


@pytest.mark.skipif(platform.system() != "Darwin", reason="requires native macOS sandbox")
@pytest.mark.asyncio
async def test_prewarmed_worker_preserves_security_codec_and_call_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "demo.py").write_text("value = 'original'\n")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-prewarm-openai-secret")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-prewarm-secret")
    monkeypatch.setenv("NOAH_CODE_SERVER_TOKEN", "prewarm-server-token")
    monkeypatch.setenv("NO_COLOR", "1")

    agent = _make_agent(tmp_path)
    ca_cfg = _codeact_config(agent._config)
    strat = _PermissionCodeActStrategy(config=ca_cfg)
    conn = sqlite3.connect(":memory:")
    real_call = CurrentCall.from_method(
        CodingAgent.handle,
        kwargs={"notification": {"user_messages": ["check parity"]}},
    )
    real_call.execution_locals = {"Out": SimpleNamespace(db=conn)}
    runtime = SimpleNamespace(agent=agent, truncation_config=DEFAULT_TRUNCATION_CONFIG)
    builtins = {
        "Done": Done,
        "NeedInput": NeedInput,
        "Waiting": Waiting,
        "notification": {"user_messages": ["check parity"]},
    }

    try:
        handle = agent.prewarm_sandbox_worker()
        assert await handle is True

        executor = strat._create_sandbox_executor(runtime, real_call, builtins)
        try:
            # 1. Env allowlist scrubbing + no temporary bootstrap stubs left in sys.modules
            env_res = await executor.run_cell(
                "import os, sys\n"
                "{\n"
                "  'openai': os.environ.get('OPENAI_API_KEY'),\n"
                "  'anthropic': os.environ.get('ANTHROPIC_API_KEY'),\n"
                "  'server': os.environ.get('NOAH_CODE_SERVER_TOKEN'),\n"
                "  'no_color': os.environ.get('NO_COLOR'),\n"
                "  'has_path': bool(os.environ.get('PATH')),\n"
                "  'has_litellm': 'litellm' in sys.modules,\n"
                "  'has_httpx': 'httpx' in sys.modules,\n"
                "}"
            )
            assert executor._adopted_prewarmed_worker is True
            assert env_res.error is None, env_res.error
            assert env_res.returned_value == {
                "openai": None,
                "anthropic": None,
                "server": None,
                "no_color": "1",
                "has_path": True,
                "has_litellm": False,
                "has_httpx": False,
            }
            assert "OPENAI_API_KEY" not in SANDBOX_ENV_ALLOWLIST

            # 2. Seatbelt filesystem & network confinement active
            blocked_file = await executor.run_cell("open('/etc/hosts').read()")
            blocked_net = await executor.run_cell(
                "import socket\ns = socket.socket()\ns.connect(('1.1.1.1', 80))"
            )
            for blocked in (blocked_file, blocked_net):
                assert isinstance(blocked.error, SandboxExecutionError)
                assert blocked.error.original_type == "PermissionError"

            # 3. Wire codec active for WorkspaceText / FileWrite / WorkspaceMatch / Todo
            r_inspect = await executor.run_cell("await self.ws.inspect(files=['demo.py'])")
            assert r_inspect.error is None, r_inspect.error
            assert isinstance(r_inspect.returned_value, WorkspaceText)
            assert "original" in r_inspect.returned_value

            r_edit = await executor.run_cell(
                "await self.ws.edit('demo.py', \"value = 'original'\", \"value = 'updated'\")"
            )
            assert r_edit.error is None, r_edit.error
            assert isinstance(r_edit.returned_value, FileWrite)

            r_read = await executor.run_cell("await self.ws.read('demo.py')")
            assert r_read.error is None, r_read.error
            assert isinstance(r_read.returned_value, WorkspaceMatch)
            assert "updated" in r_read.returned_value.text

            r_todo = await executor.run_cell("self.todos.add('Verify prewarm')")
            assert r_todo.error is None, r_todo.error
            assert isinstance(r_todo.returned_value, Todo)
            assert r_todo.returned_value.title == "Verify prewarm"

            # 4. _call preserved and return_result rebound cleanly
            r_call = await executor.run_cell(
                "(doc(_call.return_type), str(_call.return_type), notification['user_messages'][0])"
            )
            assert r_call.error is None, r_call.error
            doc_str, rt_str, msg = r_call.returned_value
            assert doc_str
            assert "Done" in rt_str and "NeedInput" in rt_str and "Waiting" in rt_str
            assert msg == "check parity"

            r_ret = await executor.run_cell("return_result(Done(explanation='prewarm-ok'))")
            assert r_ret.error is None, r_ret.error
            assert r_ret.signal is not None
            assert r_ret.signal.result == {"result": Done(explanation="prewarm-ok")}
        finally:
            await executor.aclose()
    finally:
        conn.close()
        await agent.close_tools()
        await agent.aclose()


@pytest.mark.skipif(platform.system() != "Darwin", reason="requires native macOS sandbox")
@pytest.mark.asyncio
async def test_prewarmed_workers_isolate_python_state_across_turns(tmp_path: Path) -> None:
    agent = _make_agent(tmp_path)
    ca_cfg = _codeact_config(agent._config)
    strat = _PermissionCodeActStrategy(config=ca_cfg)
    call = CurrentCall.from_method(
        CodingAgent.handle,
        kwargs={"notification": {"user_messages": ["turn"]}},
    )
    runtime = SimpleNamespace(agent=agent, truncation_config=DEFAULT_TRUNCATION_CONFIG)
    builtins = {"Done": Done, "NeedInput": NeedInput, "Waiting": Waiting}
    try:
        # Turn 1: mutate Python globals in pre-warmed worker #1
        h1 = agent.prewarm_sandbox_worker()
        assert await h1 is True
        pid1 = h1.pid
        ex1 = strat._create_sandbox_executor(runtime, call, builtins)
        r1 = await ex1.run_cell("turn_secret = 'from-turn-1'\nturn_secret")
        assert r1.error is None and r1.returned_value == "from-turn-1"
        await ex1.aclose()
        assert not _pid_alive(pid1)

        # Turn 2: fresh pre-warmed worker #2 has zero state from Turn 1
        h2 = agent.prewarm_sandbox_worker()
        assert await h2 is True
        pid2 = h2.pid
        assert pid2 != pid1
        ex2 = strat._create_sandbox_executor(runtime, call, builtins)
        r2 = await ex2.run_cell("'turn_secret' in globals()")
        assert r2.error is None and r2.returned_value is False
        assert ex2._adopted_prewarmed_worker is True
        await ex2.aclose()
        assert not _pid_alive(pid2)
    finally:
        await agent.close_tools()
        await agent.aclose()


# ---------------------------------------------------------------------------
# 4. Fingerprint invalidation & zero leaked PIDs on aclose / CancelledError
# ---------------------------------------------------------------------------


@pytest.mark.skipif(platform.system() != "Darwin", reason="requires native macOS sandbox")
@pytest.mark.asyncio
async def test_fingerprint_invalidation_discards_and_terminates_stale_worker(
    tmp_path: Path,
) -> None:
    agent = _make_agent(tmp_path, mode="build")
    ca_cfg = _codeact_config(agent._config)
    strat = _PermissionCodeActStrategy(config=ca_cfg)
    call = CurrentCall.from_method(
        CodingAgent.handle,
        kwargs={"notification": {"user_messages": ["mode-switch"]}},
    )
    builtins = {"Done": Done, "NeedInput": NeedInput, "Waiting": Waiting}

    try:
        # 1. Explicit build -> plan switch immediately terminates standby worker
        h_build = agent.prewarm_sandbox_worker()
        assert await h_build is True
        pid_build = h_build.pid
        assert pid_build is not None and _pid_alive(pid_build)

        agent.set_mode("plan")
        assert agent._sandbox_prewarm_pool.standby is None
        assert not _pid_alive(pid_build)

        # 2. Claim-time fingerprint mismatch (max_media changed) discards & terminates worker
        h_plan = agent.prewarm_sandbox_worker()
        assert await h_plan is True
        pid_plan = h_plan.pid
        assert pid_plan is not None and _pid_alive(pid_plan)

        mismatched_runtime = SimpleNamespace(
            agent=agent,
            truncation_config=SimpleNamespace(
                capture=DEFAULT_TRUNCATION_CONFIG.capture,
                media_capture=SimpleNamespace(max_attachments_per_execution=99),
            ),
        )
        ex = strat._create_sandbox_executor(mismatched_runtime, call, builtins)
        assert ex._pending_prewarmed is None
        assert not _pid_alive(pid_plan)
        await ex.aclose()

        # 3. Approved-root mutation invalidates standby at claim time
        h_roots = agent.prewarm_sandbox_worker()
        assert await h_roots is True
        pid_roots = h_roots.pid
        assert pid_roots is not None and _pid_alive(pid_roots)

        agent._sandbox_approved_roots.add("extra_mcp")
        normal_runtime = SimpleNamespace(agent=agent, truncation_config=DEFAULT_TRUNCATION_CONFIG)
        ex2 = strat._create_sandbox_executor(normal_runtime, call, builtins)
        assert ex2._pending_prewarmed is None
        assert not _pid_alive(pid_roots)
        await ex2.aclose()
    finally:
        await agent.close_tools()
        await agent.aclose()


@pytest.mark.asyncio
async def test_unsafe_inprocess_mode_never_prewarms_sandbox(tmp_path: Path) -> None:
    agent = _make_agent(tmp_path, unsafe_inprocess=True)
    try:
        handle = agent.prewarm_sandbox_worker()
        assert bool(handle) is False
        assert handle.started is False
        assert handle.pid is None
        assert await handle is False
        assert agent._sandbox_prewarm_pool.spawn_count == 0
    finally:
        await agent.close_tools()
        await agent.aclose()


@pytest.mark.skipif(platform.system() != "Darwin", reason="requires native macOS sandbox")
@pytest.mark.asyncio
async def test_zero_leaked_pids_after_aclose_and_cancelled_prewarm(tmp_path: Path) -> None:
    # A. Ready worker reaped cleanly by await agent.aclose()
    agent1 = _make_agent(tmp_path / "a1")
    h1 = agent1.prewarm_sandbox_worker()
    assert await h1 is True
    pid1 = h1.pid
    assert pid1 is not None and _pid_alive(pid1)
    await agent1.aclose()
    await agent1.close_tools()
    assert not _pid_alive(pid1)
    # Closed agent refuses new prewarm requests
    h_after = agent1.prewarm_sandbox_worker()
    assert bool(h_after) is False
    assert h_after.pid is None

    # B. In-flight worker cancelled by CancelledError while awaiting prewarm
    agent2 = _make_agent(tmp_path / "a2")
    try:
        before_pids = _child_pids_of_self()

        async def _await_warm() -> bool:
            return await agent2.prewarm_sandbox_worker()

        task = asyncio.create_task(_await_warm())
        await asyncio.sleep(0.03)
        standby = agent2._sandbox_prewarm_pool.standby
        inflight_pid = standby.pid if standby is not None else None
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert agent2._sandbox_prewarm_pool.standby is None
        if inflight_pid is not None:
            assert not _pid_alive(inflight_pid)
        after_pids = _child_pids_of_self() - before_pids
        assert not after_pids, f"leaked child PIDs after CancelledError: {after_pids}"
    finally:
        await agent2.aclose()
        await agent2.close_tools()

    # C. In-flight worker reaped when await agent.aclose() fires immediately after start
    agent3 = _make_agent(tmp_path / "a3")
    before_pids3 = _child_pids_of_self()
    h3 = agent3.prewarm_sandbox_worker()
    await asyncio.sleep(0.02)
    pid3 = h3.pid
    await agent3.aclose()
    await agent3.close_tools()
    if pid3 is not None:
        assert not _pid_alive(pid3)
    after_pids3 = _child_pids_of_self() - before_pids3
    assert not after_pids3, f"leaked child PIDs after immediate aclose(): {after_pids3}"


    # D. CancelledError during run_cell while awaiting an in-flight prewarmed worker
    agent4 = _make_agent(tmp_path / "a4")
    ca_cfg4 = _codeact_config(agent4._config)
    strat4 = _PermissionCodeActStrategy(config=ca_cfg4)
    call4 = CurrentCall.from_method(
        CodingAgent.handle,
        kwargs={"notification": {"user_messages": ["cancel-adopt"]}},
    )
    runtime4 = SimpleNamespace(agent=agent4, truncation_config=DEFAULT_TRUNCATION_CONFIG)
    before_pids4 = _child_pids_of_self()
    try:
        h4 = agent4.prewarm_sandbox_worker()
        ex4 = strat4._create_sandbox_executor(
            runtime4,
            call4,
            {"Done": Done, "NeedInput": NeedInput, "Waiting": Waiting},
        )
        run_task = asyncio.create_task(ex4.run_cell("1 + 1"))
        await asyncio.sleep(0.02)
        pid4 = h4.pid
        run_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await run_task
        await ex4.aclose()
        if pid4 is not None:
            assert not _pid_alive(pid4)
        after_pids4 = _child_pids_of_self() - before_pids4
        assert not after_pids4, f"leaked child PIDs after run_cell cancel: {after_pids4}"
    finally:
        await agent4.aclose()
        await agent4.close_tools()


# ---------------------------------------------------------------------------
# 5. AgentHost startup pre-warm, inter-turn standby, and single-shot cleanup
# ---------------------------------------------------------------------------


@pytest.mark.skipif(platform.system() != "Darwin", reason="requires native macOS sandbox")
@pytest.mark.asyncio
async def test_host_prewarms_on_start_replenishes_between_turns_and_cleans_up(
    tmp_path: Path,
) -> None:
    llm = FakeLLMClient(
        scripted_responses=[
            # Turn 1: execute cell setting turn-local var, then return Done
            LLMResponse(
                raw_response=None,
                content="",
                tool_calls=[
                    ToolCall(
                        id="tc-1",
                        name="execute_python",
                        arguments=json.dumps({"code": "turn_only_var = 123\nprint('t1-ran')"}),
                    )
                ],
                finish_reason="tool_calls",
                usage=None,
            ),
            LLMResponse(
                raw_response=None,
                content="",
                tool_calls=[
                    ToolCall(
                        id="tc-2",
                        name="execute_python",
                        arguments=json.dumps({"code": "return_result(Done(explanation='turn 1 ok'))"}),
                    )
                ],
                finish_reason="tool_calls",
                usage=None,
            ),
            # Turn 2: verify turn_only_var is NOT present in fresh worker #2
            LLMResponse(
                raw_response=None,
                content="",
                tool_calls=[
                    ToolCall(
                        id="tc-3",
                        name="execute_python",
                        arguments=json.dumps(
                            {
                                "code": (
                                    "try:\n"
                                    "    _ = turn_only_var\n"
                                    "    raise AssertionError('turn state leaked')\n"
                                    "except NameError:\n"
                                    "    pass\n"
                                    "return_result(Done(explanation='turn 2 clean'))"
                                )
                            }
                        ),
                    )
                ],
                finish_reason="tool_calls",
                usage=None,
            ),
        ]
    )
    ws = Workspace(root=tmp_path.resolve())
    cfg = NoahCodeConfig(session_dir=tmp_path / "sessions", auto_approve=True)
    cfg.efficiency.deterministic_titles = True
    host = AgentHost(ws, cfg, llm=llm, ui=_SilentUI())
    before_pids = _child_pids_of_self()
    try:
        await host.start()
        standby1 = host.agent._sandbox_prewarm_pool.standby
        assert standby1 is not None
        assert await asyncio.to_thread(standby1.wait_ready, 15.0) is True
        pid1 = standby1.pid
        assert pid1 is not None and _pid_alive(pid1)

        r1 = await host.submit_prompt("run turn 1")
        assert r1 is not None and r1.exit_code == 0, r1
        # Turn 1 consumed worker #1 and terminated it; interactive host replenished #2
        assert not _pid_alive(pid1)
        standby2 = host.agent._sandbox_prewarm_pool.standby
        assert standby2 is not None
        assert await asyncio.to_thread(standby2.wait_ready, 15.0) is True
        pid2 = standby2.pid
        assert pid2 is not None and pid2 != pid1 and _pid_alive(pid2)

        r2 = await host.submit_prompt("run turn 2")
        assert r2 is not None and r2.exit_code == 0, r2
        assert not _pid_alive(pid2)

        standby3 = host.agent._sandbox_prewarm_pool.standby
        pid3 = standby3.pid if standby3 is not None else None
    finally:
        await host.close()

    if pid3 is not None:
        assert not _pid_alive(pid3)
    leaked = _child_pids_of_self() - before_pids
    assert not leaked, f"leaked child PIDs after host.close(): {leaked}"


@pytest.mark.skipif(platform.system() != "Darwin", reason="requires native macOS sandbox")
@pytest.mark.asyncio
async def test_host_run_once_single_shot_leaves_zero_standby_or_orphan_pids(
    tmp_path: Path,
) -> None:
    llm = FakeLLMClient(
        scripted_responses=[
            LLMResponse(
                raw_response=None,
                content="",
                tool_calls=[
                    ToolCall(
                        id="tc-once",
                        name="execute_python",
                        arguments=json.dumps(
                            {"code": "return_result(Done(explanation='single shot ok'))"}
                        ),
                    )
                ],
                finish_reason="tool_calls",
                usage=None,
            )
        ]
    )
    ws = Workspace(root=tmp_path.resolve())
    cfg = NoahCodeConfig(session_dir=tmp_path / "sessions", auto_approve=True)
    cfg.efficiency.deterministic_titles = True
    host = AgentHost(ws, cfg, llm=llm, ui=_SilentUI())
    before_pids = _child_pids_of_self()

    result = await host.run_once("single shot task")
    assert result.exit_code == 0
    assert result.status == "completed"
    leaked = _child_pids_of_self() - before_pids
    assert not leaked, f"leaked child PIDs after host.run_once(): {leaked}"


# ---------------------------------------------------------------------------
# 6. Platform-independent Linux pre-warm protocol, pickling, and spawn parity
# ---------------------------------------------------------------------------


def test_linux_permission_executor_bind_payload_pickles_real_codeact_builtins(
    tmp_path: Path,
) -> None:
    agent = _make_agent(tmp_path)
    ca_cfg = _codeact_config(agent._config)
    strat = _PermissionCodeActStrategy(config=ca_cfg)
    conn = sqlite3.connect(":memory:")
    local_state = threading.local()
    try:
        call = CurrentCall.from_method(
            CodingAgent.handle,
            kwargs={"notification": {"user_messages": ["linux bind"]}},
        )
        call.execution_locals = {"db": conn, "tls": local_state}
        call.session_locals = {"db": conn}
        runtime = SimpleNamespace(agent=agent, truncation_config=DEFAULT_TRUNCATION_CONFIG)
        real_builtins = strat._build_builtins(runtime, call)
        assert callable(real_builtins.get("return_result"))

        linux_exec = object.__new__(_PermissionSandboxedExecutor)
        linux_exec._agent = agent
        linux_exec._framework_builtins = {**real_builtins, "_call": call}
        linux_exec._codec = wire.Codec(_sandbox_codec_types(agent))
        linux_exec._max_error = 4000
        linux_exec._error_tail = 800
        linux_exec._max_media = 5

        payload = linux_exec._build_bind_payload()
        raw = ForkingPickler.dumps(payload)
        restored = ForkingPickler.loads(raw)

        assert restored["op"] == "bind"
        assert restored["max_error"] == 4000
        assert restored["error_tail"] == 800
        assert restored["max_media"] == 5
        assert restored["allowed_type_keys"] == frozenset(linux_exec._codec.types.keys())
        fb = restored["framework_builtins"]
        assert fb["notification"] == {"user_messages": ["linux bind"]}
        assert fb["Done"] is Done
        assert "return_result" not in fb  # nested closure dropped; worker rebinds it
        assert isinstance(fb["_call"], CurrentCall)
        assert fb["_call"].return_type == call.return_type
        assert fb["_call"].execution_locals == {}
        assert fb["_call"].session_locals == {}
    finally:
        conn.close()


@pytest.mark.parametrize("spawn_mode", [False, True])
def test_linux_prewarm_worker_main_preimports_before_guards_and_rebinds_return_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spawn_mode: bool
) -> None:
    import nooa.runtime.sandbox.guards as guards_mod

    import noah_code.macos_sandbox as macos_sb

    agent = _make_agent(tmp_path)
    ca_cfg = _codeact_config(agent._config)
    strat = _PermissionCodeActStrategy(config=ca_cfg)
    call = CurrentCall.from_method(
        CodingAgent.handle,
        kwargs={"notification": {"user_messages": ["linux-worker-main"]}},
    )
    runtime = SimpleNamespace(agent=agent, truncation_config=DEFAULT_TRUNCATION_CONFIG)
    real_builtins = strat._build_builtins(runtime, call)

    linux_exec = object.__new__(_PermissionSandboxedExecutor)
    linux_exec._agent = agent
    linux_exec._framework_builtins = {**real_builtins, "_call": call}
    linux_exec._codec = wire.Codec(_sandbox_codec_types(agent))
    linux_exec._max_error = 4096
    linux_exec._error_tail = 512
    linux_exec._max_media = 7
    bind_payload = linux_exec._build_bind_payload()

    order: list[str] = []
    captured: dict[str, Any] = {}
    orig_preimport = macos_sb._preimport_worker_runtime

    def fake_worker_main(_conn: Any, init_arg: dict[str, Any]) -> None:
        order.append("worker_main")
        captured["init"] = init_arg

    def tracked_preimport() -> Any:
        order.append("preimport")
        orig_preimport()
        return fake_worker_main

    def fake_install_guards(spec_arg: Any) -> None:
        order.append("install_guards")
        captured["guard_spec"] = spec_arg

    monkeypatch.setattr(macos_sb, "_preimport_worker_runtime", tracked_preimport)
    monkeypatch.setattr(guards_mod, "install_guards", fake_install_guards)

    ctx = mp.get_context("spawn")
    parent_conn, child_conn = ctx.Pipe(duplex=True)
    real_spec = ResolvedSpec(
        filesystem=True,
        landlock_rules=(),
        block_network=True,
        env_allowlist=SANDBOX_ENV_ALLOWLIST,
        max_memory_mb=512,
        max_cpu_seconds=15,
    )
    init_dict = {
        "prewarm": True,
        "agent": object.__new__(CodingAgent),
        "framework_builtins": {"Done": Done, "NeedInput": NeedInput, "Waiting": Waiting},
        "restrictions": ca_cfg.restrictions,
        "spec": real_spec,
        "max_error": 10000,
        "error_tail": None,
        "max_media": 5,
        "allowed_type_keys": frozenset(linux_exec._codec.types.keys()),
    }
    try:
        worker_thread = threading.Thread(
            target=_linux_prewarm_worker_main,
            args=(child_conn, None if spawn_mode else init_dict),
            daemon=True,
        )
        worker_thread.start()
        if spawn_mode:
            parent_conn.send(init_dict)

        assert parent_conn.poll(5.0), "worker did not signal ready"
        ready_msg = wire.Codec().loads(parent_conn.recv_bytes())
        assert ready_msg == {"type": "ready"}
        # Guards MUST have been installed AFTER pre-importing worker runtime and BEFORE ready
        assert order == ["preimport", "install_guards"]
        assert captured["guard_spec"] == real_spec

        parent_conn.send(bind_payload)
        worker_thread.join(timeout=5.0)
        assert not worker_thread.is_alive()

        assert order == ["preimport", "install_guards", "worker_main"]
        final_init = captured["init"]
        # No-op spec passed to worker_main so Landlock/seccomp aren't re-applied
        assert final_init["spec"] == ResolvedSpec(
            filesystem=False,
            landlock_rules=(),
            block_network=False,
            env_allowlist=None,
            max_memory_mb=0,
            max_cpu_seconds=0,
        )
        assert final_init["max_error"] == 4096
        assert final_init["error_tail"] == 512
        assert final_init["max_media"] == 7
        fb = final_init["framework_builtins"]
        assert fb["notification"] == {"user_messages": ["linux-worker-main"]}
        ret_fn = fb.get("return_result")
        assert callable(ret_fn)
        with pytest.raises(_ReturnResultSignal) as exc_pos:
            ret_fn(Done(explanation="linux-pos"))
        assert exc_pos.value.result == {"result": Done(explanation="linux-pos")}
        with pytest.raises(_ReturnResultSignal) as exc_kw:
            ret_fn(value=Done(explanation="linux-kw"))
        assert exc_kw.value.result == {"result": Done(explanation="linux-kw")}
    finally:
        parent_conn.close()
        child_conn.close()


def test_linux_spawn_prewarm_uses_safe_agent_stub_and_pipe_init(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import nooa.runtime.sandbox.executor as exec_mod

    agent = _make_agent(tmp_path)
    # Attach an unpicklable live object to prove live agent never crosses spawn
    unpicklable_db = sqlite3.connect(":memory:")
    agent._live_unpicklable_handle = unpicklable_db  # type: ignore[attr-defined]
    sb_cfg = SandboxConfig(
        filesystem=True,
        workspace=None,
        allow=(),
        system_paths=False,
        network=False,
        env_allowlist=SANDBOX_ENV_ALLOWLIST,
        max_memory_mb=512,
        max_cpu_seconds=15,
        require=True,
    ).model_copy(update={"start_method": "spawn"})
    ca_cfg = _codeact_config(agent._config)
    allowed_keys = frozenset(_sandbox_codec_types(agent).keys())
    fp = _build_sandbox_fingerprint(
        agent,
        sb_cfg,
        restrictions=ca_cfg.restrictions,
        allowed_type_keys=allowed_keys,
        max_error=10000,
        error_tail=None,
        max_media=5,
    )

    recorded: dict[str, Any] = {}
    real_ctx = mp.get_context("spawn")
    parent_pipe, child_pipe = real_ctx.Pipe(duplex=True)

    class _FakeProc:
        pid = 999999

        def __init__(self, target: Any, args: tuple[Any, ...], **_kwargs: Any) -> None:
            recorded["target"] = target
            recorded["args"] = args
            self._alive = False

        def start(self) -> None:
            self._alive = True

            def _responder() -> None:
                recorded["pipe_init"] = child_pipe.recv()
                wire.send(child_pipe, {"type": "ready"})
                recorded["pipe_shutdown"] = child_pipe.recv()
                self._alive = False

            self._t = threading.Thread(target=_responder, daemon=True)
            self._t.start()

        def is_alive(self) -> bool:
            return self._alive

        def terminate(self) -> None:
            self._alive = False

        def kill(self) -> None:
            self._alive = False

        def join(self, timeout: float | None = None) -> None:
            t = getattr(self, "_t", None)
            if t is not None:
                t.join(timeout=timeout)

    class _FakeChildConn:
        def close(self) -> None:
            recorded["child_conn_closed"] = True

    class _FakeCtx:
        def Pipe(self, duplex: bool = True) -> tuple[Any, Any]:
            assert duplex is True
            return parent_pipe, _FakeChildConn()

        def Process(self, target: Any, args: tuple[Any, ...], **kwargs: Any) -> _FakeProc:
            return _FakeProc(target=target, args=args, **kwargs)

    monkeypatch.setattr(exec_mod, "check_enforceable", lambda _cfg: [])
    monkeypatch.setattr(mp, "get_context", lambda _method: _FakeCtx())

    entry = _PrewarmedWorker(fp)
    try:
        entry.start_linux(
            agent=agent,
            sandbox_config=sb_cfg,
            restrictions=ca_cfg.restrictions,
            allowed_type_keys=allowed_keys,
            max_error=10000,
            error_tail=None,
            max_media=5,
        )
        assert entry.wait_ready(timeout=5.0) is True
        assert recorded["target"] is _linux_prewarm_worker_main
        # args must NOT carry init_payload or live agent
        assert len(recorded["args"]) == 2
        assert recorded["args"][1] is None
        assert recorded["child_conn_closed"] is True
        # Pipe init payload carried spawn-safe CodingAgent stub (picklable, no live FDs)
        pipe_init = recorded["pipe_init"]
        assert type(pipe_init["agent"]) is CodingAgent
        assert not hasattr(pipe_init["agent"], "_live_unpicklable_handle")
        assert not hasattr(pipe_init["agent"], "_shell")
        assert pipe_init["prewarm"] is True
    finally:
        entry.close_sync()
        child_pipe.close()
        unpicklable_db.close()
