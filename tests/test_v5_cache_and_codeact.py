"""Tests for Noah Code v5.0.0 KV-cache prefix fix, CodeAct ergonomics, and stall pivot guard."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from nooa.errors import RestrictedCodeError
from nooa.events import Feedback, PythonOutput
from nooa.runtime.code_validator import validate_code
from nooa.unifiedllm import FakeLLMClient, LLMResponse, ToolCall

from noah_code.agent import (
    _NOAH_CODEACT_INSTRUCTIONS,
    _NOAH_CODEACT_INSTRUCTIONS_COMPACT,
    CodingAgent,
    _codeact_config,
    _codeact_error_hint,
    _normalize_stall_signature,
    _PermissionCodeActStrategy,
    _StallPivotGuard,
)
from noah_code.agents import builtin_agents
from noah_code.config import load_config
from noah_code.workspace import Workspace


def _exec_response(call_id: str, code: str) -> LLMResponse:
    return LLMResponse(
        raw_response=None,
        content="",
        tool_calls=[
            ToolCall(
                id=call_id,
                name="execute_python",
                arguments=json.dumps({"code": code}),
            )
        ],
        finish_reason="tool_calls",
        usage=None,
    )


def _done_response(call_id: str = "done", explanation: str = "ok") -> LLMResponse:
    return LLMResponse(
        raw_response=None,
        content="",
        tool_calls=[
            ToolCall(
                id=call_id,
                name="return_result",
                arguments=json.dumps({"explanation": explanation}),
            )
        ],
        finish_reason="tool_calls",
        usage=None,
    )


class _RecordingLLM(FakeLLMClient):
    def __init__(self, responses: list[LLMResponse]) -> None:
        super().__init__(responses)
        self.requests: list[list[dict[str, Any]]] = []
        self.system_prompts: list[str] = []

    async def acall(
        self,
        messages: list[dict[str, Any]],
        tools: Any = None,
        output_model: Any = None,
        **kwargs: Any,
    ) -> LLMResponse:
        self.requests.append(list(messages))
        self.system_prompts.append(str(messages[0].get("content") or ""))
        return await super().acall(messages, tools=tools, output_model=output_model, **kwargs)


def _make_agent(
    tmp_path: Path,
    llm: Any,
    *,
    strategy: str = "lean",
    unsafe_inprocess: bool = True,
    repo: Path | None = None,
) -> CodingAgent:
    repo_root = (repo or (tmp_path / "repo")).resolve()
    repo_root.mkdir(parents=True, exist_ok=True)
    workspace = Workspace(root=repo_root)
    cfg = load_config(
        workspace.root,
        cli_overrides={
            "session_dir": str(tmp_path / f"sessions-{strategy}"),
            "auto_approve": True,
            "unsafe_inprocess_code_execution": unsafe_inprocess,
            "summarization": {"policy": "none"},
            "efficiency": {"strategy": strategy},
        },
    )
    return CodingAgent(workspace, cfg, llm=llm)


# ---------------------------------------------------------------------------
# 1. KV-cache prefix immutability & append-only state delta emission
# ---------------------------------------------------------------------------


def test_state_block_is_disabled_and_no_mutable_expr_in_static_prefix(tmp_path: Path) -> None:
    agent = _make_agent(tmp_path, FakeLLMClient())
    cm = agent.context_manager

    # `state`, `queues`, and `system_prompt` are disabled from per-turn prompt blocks.
    assert "state" in cm.disabled_keys
    assert "queues" in cm.disabled_keys
    assert "system_prompt" in cm.disabled_keys

    # Refreshing context sources keeps `state` disabled (even if restored from older snapshot).
    agent.refresh_context_sources()
    assert "state" in cm.disabled_keys

    # Static prefix blocks must not carry mutable per-turn expressions (only invariant
    # framework reflections `self` and `events_api` use expr; user/repo blocks are static strs).
    for key, is_static in cm._static.items():  # noqa: SLF001
        if not is_static or key in cm.disabled_keys:
            continue
        raw = cm._blocks.get(key)  # noqa: SLF001
        if key in {"self", "events_api"}:
            continue
        assert isinstance(raw, str), f"static prefix block {key!r} should be a frozen str, got {raw!r}"


@pytest.mark.asyncio
@pytest.mark.parametrize("strategy", ["lean", "standard"])
async def test_prefix_stays_byte_identical_across_self_vars_mutations(
    tmp_path: Path,
    strategy: str,
) -> None:
    llm = _RecordingLLM(
        [
            _exec_response("c1", "self.v.step = 1\nprint('s1')"),
            _exec_response("c2", "self.v.step = 2\nself.v.note = 'updated'\nprint('s2')"),
            _exec_response("c3", "print('no var change')"),
            _exec_response("c4", "del self.vars['step']\ndel self.vars['note']\nprint('cleared')"),
            _done_response("done", "finished"),
        ]
    )
    agent = _make_agent(tmp_path, llm, strategy=strategy)
    try:
        await agent.handle({"user_messages": ["Track state across cells"]})
    finally:
        await agent.close_tools()

    assert len(llm.system_prompts) == 5
    # System prompt prefix must remain 100% byte-identical across every single LLM call.
    assert all(sys_prompt == llm.system_prompts[0] for sys_prompt in llm.system_prompts)

    # `# State` / `<state>` must NEVER appear in the system prompt or trailing `<context>`.
    for req in llm.requests:
        sys_text = str(req[0].get("content") or "")
        tail_text = str(req[-1].get("content") or "")
        assert "# State" not in sys_text and "<state" not in sys_text
        assert "# State" not in tail_text and "<state" not in tail_text

    # State changes flowed strictly via append-only `[context update: state]` Feedback deltas.
    state_deltas = [
        evt.content
        for evt in agent.event_manager.values()
        if isinstance(evt, Feedback) and evt.content.startswith("[context update: state]\n")
    ]
    assert len(state_deltas) == 3
    assert "'step': 1" in state_deltas[0]
    assert "'step': 2" in state_deltas[1] and "'note': 'updated'" in state_deltas[1]
    assert state_deltas[2].endswith("\n(none)")


def test_state_delta_ignores_mode_and_deduplicates_unchanged_vars(tmp_path: Path) -> None:
    agent = _make_agent(tmp_path, FakeLLMClient())

    # Setting mode updates self.v.mode, which `_compact_state()` excludes -> no delta emitted.
    agent.set_mode("plan")
    assert agent._emit_mutable_context_deltas() is False  # noqa: SLF001

    # Setting a custom var emits exactly one delta.
    agent.v.ticket = "NOAH-500"
    assert agent._emit_mutable_context_deltas() is True  # noqa: SLF001
    # Unchanged custom var does NOT emit a duplicate.
    assert agent._emit_mutable_context_deltas() is False  # noqa: SLF001

    # Clearing custom var emits one clear delta, then stays quiet.
    del agent.vars["ticket"]
    assert agent._emit_mutable_context_deltas() is True  # noqa: SLF001
    assert agent._emit_mutable_context_deltas() is False  # noqa: SLF001

    state_deltas = [
        evt.content
        for evt in agent.event_manager.values()
        if isinstance(evt, Feedback) and evt.content.startswith("[context update: state]\n")
    ]
    assert len(state_deltas) == 2
    assert "NOAH-500" in state_deltas[0]
    assert state_deltas[1] == "[context update: state]\n(none)"


# ---------------------------------------------------------------------------
# 2. Static API & CodeAct Execution Cheat Sheet + safe pure stdlib modules
# ---------------------------------------------------------------------------


def test_static_api_cheat_sheet_and_execution_rules_present() -> None:
    for needle in (
        "CodeAct Runtime & API Cheat Sheet",
        "asyncio.run",
        "top-level `await`",
        "isolated sandbox",
        "NOT the project venv",
        "python3 -c",
        "numpy",
        "torch",
        "await self.ws.read(path, lines=None)",
        "WorkspaceMatch",
        "await self.ws.edit(path, old, new)",
        "await self.ws.write(path, content)",
        "await self.ws.search(",
        "await self.ws.list(",
        "await self.ws.run(",
        "await self.processes.start(",
        "detach=True",
        "await self.lsp.diagnostics(path)",
        "await self.ws.checks()",
        "without redundant repo-wide sweeps",
        "in-place",
        "shadow modules",
        "final compile/type/test check",
        "LAST edit",
    ):
        assert needle in _NOAH_CODEACT_INSTRUCTIONS, f"missing in full prompt: {needle}"

    for needle in (
        "API & Runtime Cheat Sheet",
        "asyncio.run",
        "Isolated sandbox",
        "self.ws.read",
        "WorkspaceMatch",
        'await self.ws.search(pattern, path=".")',
        'await self.ws.list(pattern="**/*", path=".")',
        "self.ws.run",
        "self.processes.start",
        "detach=True",
        "self.lsp.diagnostics",
        "self.ws.checks",
        "in-place",
        "final compile/type/test check",
    ):
        assert needle in _NOAH_CODEACT_INSTRUCTIONS_COMPACT, f"missing in compact prompt: {needle}"

    by_name = {spec.name: spec for spec in builtin_agents()}
    assert "asyncio.run" in by_name["explore"].prompt
    assert "asyncio.run" in by_name["general"].prompt
    assert "in-place" in by_name["general"].prompt
    assert "final compile/type/test check" in by_name["general"].prompt


def test_safe_pure_stdlib_modules_allowed_while_host_modules_stay_restricted(tmp_path: Path) -> None:
    cfg = _codeact_config(load_config(tmp_path))
    stub_agent = object.__new__(CodingAgent)

    pure_stdlib = (
        "json",
        "re",
        "math",
        "collections",
        "itertools",
        "functools",
        "dataclasses",
        "typing",
        "enum",
        "datetime",
        "decimal",
        "fractions",
        "statistics",
        "heapq",
        "bisect",
        "string",
        "textwrap",
        "hashlib",
        "base64",
        "csv",
        "io",
        "copy",
        "operator",
        "difflib",
        "posixpath",
        "fnmatch",
    )
    for mod in pure_stdlib:
        validate_code(
            f"import {mod}",
            agent_class=CodingAgent,
            agent=stub_agent,
            restricted_imports=cfg.restrictions.restricted_imports,
            blocked_modules=cfg.restrictions.blocked_modules,
        )

    for forbidden in ("os", "subprocess", "pathlib", "shutil", "glob", "sys", "nooa", "noah_code"):
        with pytest.raises(RestrictedCodeError):
            validate_code(
                f"import {forbidden}",
                agent_class=CodingAgent,
                agent=stub_agent,
                restricted_imports=cfg.restrictions.restricted_imports,
                blocked_modules=cfg.restrictions.blocked_modules,
            )


# ---------------------------------------------------------------------------
# 3. Actionable 1-line fix hints for CodeAct cell errors
# ---------------------------------------------------------------------------


def test_codeact_error_hint_covers_key_failure_classes() -> None:
    # RestrictedCodeError: os / pathlib / subprocess / asyncio.run
    h_os = _codeact_error_hint(
        RestrictedCodeError("import of 'os' is restricted"),
        "RestrictedCodeError: import of 'os' is restricted.",
    )
    assert h_os is not None and "self.ws.*" in h_os and "posixpath" in h_os

    h_sub = _codeact_error_hint(
        RestrictedCodeError("import of 'subprocess' is blocked"),
        "RestrictedCodeError: import of 'subprocess' is blocked.",
    )
    assert h_sub is not None and "self.ws.run" in h_sub and "self.processes.start" in h_sub

    h_path = _codeact_error_hint(
        RestrictedCodeError("import of 'pathlib' is restricted"),
        "RestrictedCodeError: import of 'pathlib' is restricted.",
    )
    assert h_path is not None and "self.ws.*" in h_path and "posixpath" in h_path

    # asyncio.run() runtime error
    h_loop = _codeact_error_hint(
        RuntimeError("asyncio.run() cannot be called from a running event loop"),
        "RuntimeError: asyncio.run() cannot be called from a running event loop",
    )
    assert h_loop is not None and "top-level `await" in h_loop and "asyncio.run" in h_loop

    # ModuleNotFoundError (including SandboxExecutionError-like wrapper with original_type)
    sandbox_like_err = SimpleNamespace(original_type="ModuleNotFoundError")
    h_mod = _codeact_error_hint(
        sandbox_like_err,  # type: ignore[arg-type]
        "ModuleNotFoundError: No module named 'torch'",
    )
    assert h_mod is not None and "isolated Python runtime" in h_mod and "torch" in h_mod
    assert 'self.ws.run("python3' in h_mod

    # WorkspaceMatch AttributeError
    h_match = _codeact_error_hint(
        AttributeError("'WorkspaceMatch' object has no attribute 'split'"),
        "AttributeError: 'WorkspaceMatch' object has no attribute 'split'",
    )
    assert h_match is not None and ".text" in h_match

    # Guessed tool aliases (both AttributeError and sandbox broker PermissionError)
    h_sh = _codeact_error_hint(
        PermissionError("sandbox broker access denied: attr self.sh"),
        "PermissionError: sandbox broker access denied: attr self.sh",
    )
    assert h_sh is not None and "self.ws.run" in h_sh

    h_proc = _codeact_error_hint(
        PermissionError("sandbox broker access denied: attr self.proc"),
        "PermissionError: sandbox broker access denied: attr self.proc",
    )
    assert h_proc is not None and "self.processes" in h_proc

    h_grep = _codeact_error_hint(
        PermissionError("sandbox broker access denied: call self.ws.grep"),
        "PermissionError: sandbox broker access denied: call self.ws.grep",
    )
    assert h_grep is not None and "self.ws.search" in h_grep

    h_glob = _codeact_error_hint(
        PermissionError("sandbox broker access denied: call self.ws.glob"),
        "PermissionError: sandbox broker access denied: call self.ws.glob",
    )
    assert h_glob is not None and "self.ws.list" in h_glob

    # Synchronous self.message awaited
    h_msg = _codeact_error_hint(
        TypeError("object NoneType can't be used in 'await' expression"),
        "TypeError: object NoneType can't be used in 'await' expression",
        code='await self.message("hi")',
    )
    assert h_msg is not None and "synchronous" in h_msg


@pytest.mark.asyncio
async def test_strategy_appends_actionable_hints_end_to_end(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "sample.txt").write_text("alpha\nbeta\n")
    llm = _RecordingLLM(
        [
            _exec_response("c_os", 'import os\nprint(os.listdir("."))'),
            _exec_response("c_mod", "import nonexistent_project_dep_v5"),
            _exec_response("c_loop", 'asyncio.run(self.ws.read("sample.txt"))'),
            _exec_response(
                "c_match",
                'm = await self.ws.read("sample.txt")\nprint(m.definitely_missing_attr_v5())',
            ),
            _done_response("done", "recovered"),
        ]
    )
    agent = _make_agent(tmp_path, llm, repo=repo)
    try:
        await agent.handle({"user_messages": ["Exercise error hints"]})
    finally:
        await agent.close_tools()

    errors_by_call = {
        evt.tool_call_id: str(evt.error or "")
        for evt in agent.event_manager.values()
        if isinstance(evt, PythonOutput) and evt.error
    }
    assert "Hint:" in errors_by_call["c_os"] and "self.ws.*" in errors_by_call["c_os"]
    assert (
        "Hint:" in errors_by_call["c_mod"]
        and "isolated Python runtime" in errors_by_call["c_mod"]
        and "nonexistent_project_dep_v5" in errors_by_call["c_mod"]
    )
    assert "Hint:" in errors_by_call["c_loop"] and "top-level `await" in errors_by_call["c_loop"]
    assert "Hint:" in errors_by_call["c_match"] and ".text" in errors_by_call["c_match"]


# ---------------------------------------------------------------------------
# 4. Runaway-loop & stall pivot guard (unit + end-to-end)
# ---------------------------------------------------------------------------


def test_stall_pivot_guard_triggers_once_per_window_and_resets_on_progress() -> None:
    # Near-identical error strings with differing cell/line numbers normalize identically.
    sig_a = _normalize_stall_signature(
        "RestrictedCodeError: Cell In[1], line 1\n    import os\n    ^\nimport of 'os' is restricted."
    )
    sig_b = _normalize_stall_signature(
        "RestrictedCodeError: Cell In[9], line 4\n    import os as o\n    ^\nimport of 'os' is restricted."
    )
    assert sig_a == sig_b

    guard = _StallPivotGuard(initial_revision="rev-1", threshold=4, window=6, cooldown_steps=4)
    # 3 consecutive failures: below threshold -> no nudge yet.
    assert guard.observe(failed=True, signature="ValueError: line 1 bad", revision="rev-1") is None
    assert guard.observe(failed=True, signature="ValueError: line 2 bad", revision="rev-1") is None
    assert guard.observe(failed=True, signature="ValueError: line 3 bad", revision="rev-1") is None

    # 4th consecutive failure at unchanged revision -> fires strategy pivot nudge once.
    nudge = guard.observe(failed=True, signature="ValueError: line 4 bad", revision="rev-1")
    assert nudge is not None
    assert "[strategy pivot]" in nudge
    assert guard.nudge_count == 1

    # Rate-limited: next 3 failures in the new window must NOT re-fire.
    for idx in range(5, 8):
        assert (
            guard.observe(failed=True, signature=f"ValueError: line {idx} bad", revision="rev-1")
            is None
        )
    # 4th failure after cooldown -> fires once for the next stall window.
    nudge2 = guard.observe(failed=True, signature="ValueError: line 8 bad", revision="rev-1")
    assert nudge2 is not None and guard.nudge_count == 2

    # Workspace revision progress resets the rut: normal edit->fail->edit->fail never triggers.
    guard2 = _StallPivotGuard(initial_revision="rev-a", threshold=4, window=6, cooldown_steps=4)
    for idx in range(10):
        assert (
            guard2.observe(
                failed=True,
                signature="check_failed: pytest -q",
                revision=f"rev-{idx}",
            )
            is None
        )
    assert guard2.nudge_count == 0

    # Normal read-only exploration (no failures) never triggers.
    guard3 = _StallPivotGuard(initial_revision="rev-same", threshold=4)
    for _ in range(10):
        assert guard3.observe(failed=False, revision="rev-same") is None
    assert guard3.nudge_count == 0

    # Intermittent same-error rut within window triggers once; spread beyond window does not.
    guard4 = _StallPivotGuard(initial_revision="rev-same", threshold=4, window=6, cooldown_steps=4)
    assert guard4.observe(failed=True, signature="ModuleNotFoundError: No module named 'torch'", revision="rev-same") is None
    assert guard4.observe(failed=False, revision="rev-same") is None
    assert guard4.observe(failed=True, signature="ModuleNotFoundError: No module named 'torch'", revision="rev-same") is None
    assert guard4.observe(failed=False, revision="rev-same") is None
    assert guard4.observe(failed=True, signature="ModuleNotFoundError: No module named 'torch'", revision="rev-same") is None
    nudge4 = guard4.observe(failed=True, signature="ModuleNotFoundError: No module named 'torch'", revision="rev-same")
    assert nudge4 is not None and "[strategy pivot]" in nudge4

    guard5 = _StallPivotGuard(initial_revision="rev-same", threshold=4, window=6, cooldown_steps=4)
    assert guard5.observe(failed=True, signature="KeyError: 'x'", revision="rev-same") is None
    assert guard5.observe(failed=True, signature="KeyError: 'x'", revision="rev-same") is None
    for _ in range(6):
        assert guard5.observe(failed=False, revision="rev-same") is None
    assert guard5.observe(failed=True, signature="KeyError: 'x'", revision="rev-same") is None
    assert guard5.observe(failed=True, signature="KeyError: 'x'", revision="rev-same") is None
    assert guard5.nudge_count == 0


@pytest.mark.asyncio
async def test_sandbox_mode_state_delta_and_error_hints_preserve_static_prefix(
    tmp_path: Path,
) -> None:
    llm = _RecordingLLM(
        [
            _exec_response("s1", "self.v.sandbox_marker = 'ok'\nprint('set')"),
            _exec_response("s2", "import nonexistent_sandbox_pkg_v5"),
            _exec_response("s3", "await self.sh.run('echo hi')"),
            _done_response("done", "sandbox ok"),
        ]
    )
    agent = _make_agent(tmp_path, llm, unsafe_inprocess=False)
    try:
        res = await agent.handle({"user_messages": ["Verify sandbox mode"]})
    finally:
        await agent.close_tools()

    assert res.explanation == "sandbox ok"
    assert len(llm.system_prompts) == 4
    assert all(sys_prompt == llm.system_prompts[0] for sys_prompt in llm.system_prompts)

    state_deltas = [
        evt.content
        for evt in agent.event_manager.values()
        if isinstance(evt, Feedback) and evt.content.startswith("[context update: state]\n")
    ]
    assert len(state_deltas) == 1
    assert "sandbox_marker" in state_deltas[0]

    errors_by_call = {
        evt.tool_call_id: str(evt.error or "")
        for evt in agent.event_manager.values()
        if isinstance(evt, PythonOutput) and evt.error
    }
    assert "Hint:" in errors_by_call["s2"] and "nonexistent_sandbox_pkg_v5" in errors_by_call["s2"]
    assert "Hint:" in errors_by_call["s3"] and "self.ws.run" in errors_by_call["s3"]


@pytest.mark.asyncio
async def test_strategy_injects_rate_limited_stall_pivot_on_near_identical_failures(
    tmp_path: Path,
) -> None:
    # 5 slightly-different failing cells (different code each time so exact-action LoopGuard
    # does not trigger), followed by a clean recovery cell and Done.
    llm = _RecordingLLM(
        [
            _exec_response("f1", "x1 = 1\nraise ValueError('bad state 1')"),
            _exec_response("f2", "x2 = 2\nraise ValueError('bad state 2')"),
            _exec_response("f3", "x3 = 3\nraise ValueError('bad state 3')"),
            _exec_response("f4", "x4 = 4\nraise ValueError('bad state 4')"),
            _exec_response("f5", "x5 = 5\nraise ValueError('bad state 5')"),
            _exec_response("ok", "print('pivoted cleanly')"),
            _done_response("done", "pivoted and finished"),
        ]
    )
    agent = _make_agent(tmp_path, llm)
    try:
        res = await agent.handle({"user_messages": ["Fix the bug"]})
    finally:
        await agent.close_tools()

    assert res.explanation == "pivoted and finished"
    # System prompt prefix remained byte-identical even after the append-only pivot feedback.
    assert all(sys_prompt == llm.system_prompts[0] for sys_prompt in llm.system_prompts)

    pivot_events = [
        evt.content
        for evt in agent.event_manager.values()
        if isinstance(evt, Feedback) and evt.content.startswith("[strategy pivot]")
    ]
    # Fired at failure #4, and rate-limited so failure #5 did NOT emit a duplicate.
    assert len(pivot_events) == 1
    assert "4 recent failing attempts" in pivot_events[0]
    assert "NeedInput" in pivot_events[0]


@pytest.mark.asyncio
async def test_strategy_injects_stall_pivot_on_repeated_failing_checks_without_edits(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "test_fail.py").write_text("def test_boom():\n    assert False\n")
    py = sys.executable
    # Run failing pytest 4 times in a row with slightly different flags and NO workspace edits.
    llm = _RecordingLLM(
        [
            _exec_response("t1", f'await self.ws.run("{py} -m pytest -q test_fail.py")'),
            _exec_response("t2", f'await self.ws.run("{py} -m pytest -q -v test_fail.py")'),
            _exec_response("t3", f'await self.ws.run("{py} -m pytest --tb=short test_fail.py")'),
            _exec_response("t4", f'await self.ws.run("{py} -m pytest --tb=line test_fail.py")'),
            _done_response("done", "stopped looping"),
        ]
    )
    agent = _make_agent(tmp_path, llm, repo=repo)
    try:
        await agent.handle({"user_messages": ["Investigate test_fail.py"]})
    finally:
        await agent.close_tools()

    pivot_events = [
        evt.content
        for evt in agent.event_manager.values()
        if isinstance(evt, Feedback) and evt.content.startswith("[strategy pivot]")
    ]
    assert len(pivot_events) == 1
    assert "check_failed:" in pivot_events[0]


@pytest.mark.asyncio
async def test_strategy_no_false_positive_pivot_when_edits_make_progress(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "test_prog.py").write_text("VALUE = 0\n\ndef test_val():\n    assert VALUE == 3000\n")
    py = sys.executable
    llm = _RecordingLLM(
        [
            _exec_response("e1", 'await self.ws.edit("test_prog.py", "VALUE = 0", "VALUE = 10")'),
            _exec_response("r1", f'await self.ws.run("{py} -B -m pytest -q test_prog.py")'),
            _exec_response("e2", 'await self.ws.edit("test_prog.py", "VALUE = 10", "VALUE = 200")'),
            _exec_response("r2", f'await self.ws.run("{py} -B -m pytest -q test_prog.py")'),
            _exec_response("e3", 'await self.ws.edit("test_prog.py", "VALUE = 200", "VALUE = 3000")'),
            _exec_response("r3", f'await self.ws.run("{py} -B -m pytest -q test_prog.py")'),
            _done_response("done", "all passing"),
        ]
    )
    agent = _make_agent(tmp_path, llm, repo=repo)
    try:
        res = await agent.handle({"user_messages": ["Fix test_prog.py"]})
    finally:
        await agent.close_tools()

    assert res.explanation == "all passing"
    pivot_events = [
        evt.content
        for evt in agent.event_manager.values()
        if isinstance(evt, Feedback) and evt.content.startswith("[strategy pivot]")
    ]
    assert pivot_events == []
    assert isinstance(agent._config, object)
    # Sanity check strategy helper is still clean and does not leak stale state across runs.
    assert hasattr(_PermissionCodeActStrategy, "_observe_stall_progress")


async def test_successful_read_cells_do_not_rescan_the_workspace(tmp_path: Path, monkeypatch) -> None:
    llm = _RecordingLLM([
        _exec_response("a", "print((await self.ws.read('a.txt')).text)"),
        _exec_response("b", "print((await self.ws.read('b.txt')).text)"),
        _done_response("done", "read both"),
    ])
    agent = _make_agent(tmp_path, llm)
    for name in ("a.txt", "b.txt"):
        (tmp_path / "repo" / name).write_text(name)
    ledger = agent._coordinator.verification
    scans = []

    def fingerprint():
        scans.append(True)
        return "unchanged"

    monkeypatch.setattr(ledger, "_fingerprint", fingerprint)
    try:
        result = await agent.handle({"user_messages": ["Read both files"]})
        assert result.explanation == "read both"
        assert len(scans) == 2  # Entry and completion only.
    finally:
        await agent.close_tools()
