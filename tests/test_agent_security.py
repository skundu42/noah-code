"""Generated-code containment tests."""

from __future__ import annotations

import multiprocessing as mp
import platform
import subprocess
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from nooa.errors.hints import RUN_COMMAND, lookup_hint
from nooa.runtime.restrictions import RestrictionsConfig
from nooa.runtime.sandbox.config import SandboxConfig
from nooa.runtime.sandbox.errors import SandboxExecutionError
from nooa.runtime.sandbox.serialization import effective_error_limit
from nooa.storage.snapshot_vars import SnapshotVars
from nooa.tools import TodoManager

from noah_code.agent import (
    SANDBOX_ENV_ALLOWLIST,
    CodingAgent,
    _codeact_config,
    _interpreter_read_rules,
    _MacOSPermissionSandboxedExecutor,
    _PermissionCodeActStrategy,
    _PermissionSandboxedExecutor,
    _spawn_safe_framework_builtins,
    _spawn_safe_local_agent,
    _unique_spawn_passfds,
)
from noah_code.config import load_config
from noah_code.macos_sandbox import build_macos_profile

_MACOS_SANDBOX_TEST_TIMEOUT = 15


def test_code_execution_is_sandboxed_by_default(tmp_path: Path) -> None:
    config = load_config(tmp_path)
    strategy = _codeact_config(config)

    assert strategy.execution_backend == "sandbox"
    assert strategy.max_result_retries == 3
    assert strategy.sandbox.require is True
    assert strategy.sandbox.filesystem is True
    assert strategy.sandbox.workspace is None
    assert strategy.sandbox.network is False
    assert strategy.sandbox.system_paths is False
    assert strategy.sandbox.env_allowlist == SANDBOX_ENV_ALLOWLIST


def test_inprocess_execution_requires_explicit_unsafe_setting(tmp_path: Path) -> None:
    config = load_config(tmp_path, cli_overrides={"unsafe_inprocess_code_execution": True})
    assert _codeact_config(config).execution_backend == "inprocess"


def test_sandbox_broker_exposes_only_permission_gated_capabilities() -> None:
    assert _PermissionSandboxedExecutor._path_allowed(("ws", "read"))
    assert _PermissionSandboxedExecutor._path_allowed(("ws", "list"))
    assert _PermissionSandboxedExecutor._path_allowed(("ws", "edit"))
    assert _PermissionSandboxedExecutor._path_allowed(("ws", "write"))
    assert _PermissionSandboxedExecutor._path_allowed(("ws", "apply_patch"))
    assert _PermissionSandboxedExecutor._path_allowed(("ws", "apply_unified_diff"))
    assert _PermissionSandboxedExecutor._path_allowed(("lsp", "definition"))
    assert _PermissionSandboxedExecutor._path_allowed(("lsp", "call_hierarchy"))
    assert _PermissionSandboxedExecutor._path_allowed(("lsp", "rename_apply"))
    assert _PermissionSandboxedExecutor._path_allowed(("processes", "start"))
    assert _PermissionSandboxedExecutor._path_allowed(("processes", "open_terminal"))
    assert _PermissionSandboxedExecutor._path_allowed(("processes", "terminal_run"))
    assert _PermissionSandboxedExecutor._path_allowed(("processes", "terminal_status"))
    assert _PermissionSandboxedExecutor._path_allowed(("processes", "close_terminal"))
    assert _PermissionSandboxedExecutor._path_allowed(("web", "fetch"))
    assert _PermissionSandboxedExecutor._path_allowed(("web", "search"))
    assert _PermissionSandboxedExecutor._path_allowed(("ask", "question"))
    assert _PermissionSandboxedExecutor._path_allowed(("ask", "questions"))
    assert _PermissionSandboxedExecutor._path_allowed(("todos", "activate"))
    assert _PermissionSandboxedExecutor._path_allowed(("todos", "deactivate"))
    assert _PermissionSandboxedExecutor._path_allowed(("todos", "active"))
    assert _PermissionSandboxedExecutor._path_allowed(("todos", "complete"))
    assert _PermissionSandboxedExecutor._path_allowed(("todos", "clear_done"))
    assert _PermissionSandboxedExecutor._path_allowed(("task", "run"))
    assert _PermissionSandboxedExecutor._path_allowed(("task", "run_many"))
    assert _PermissionSandboxedExecutor._path_allowed(("task", "collaborate"))
    assert _PermissionSandboxedExecutor._path_allowed(("task", "team"))
    assert _PermissionSandboxedExecutor._path_allowed(("media", "consume"))
    assert _PermissionSandboxedExecutor._path_allowed(("git", "status"))
    assert not _PermissionSandboxedExecutor._path_allowed(("runtime", "execute_code"))
    assert not _PermissionSandboxedExecutor._path_allowed(("_shell", "run"))
    assert not _PermissionSandboxedExecutor._path_allowed(("ws", "raw_shell", "run"))
    assert not _PermissionSandboxedExecutor._path_allowed(("ws", "run_trusted_readonly"))


@pytest.mark.asyncio
async def test_readonly_subagent_broker_rejects_notes_and_mode_mutations() -> None:
    executor = object.__new__(_PermissionSandboxedExecutor)
    executor._max_error = effective_error_limit(None)
    executor._agent = SimpleNamespace(
        _readonly=True,
        _sandbox_approved_roots={"plan", "memory"},
    )
    for path in (
        ["lsp", "rename_apply"],
        ["plan", "write"], ["plan", "exit_to_build"],
        ["memory", "save"], ["memory", "forget"],
    ):
        for kind in ("attr", "call"):
            result = await executor._dispatch_tool_call({"kind": kind, "path": path})
            assert result["ok"] is False, (kind, path)
            assert result["error_type"] == "PermissionError"
        with pytest.raises(PermissionError):
            executor._walk_path(path)
    for path in (["plan"], ["plan", "read"], ["memory"], ["memory", "list"]):
        result = await executor._dispatch_tool_call({"kind": "attr", "path": path})
        assert result["ok"] is True


@pytest.mark.asyncio
async def test_readonly_subagent_tool_guards_prevent_notes_and_mode_escape(tmp_path: Path) -> None:
    from nooa.unifiedllm import FakeLLMClient

    from noah_code.agent import CodingAgent
    from noah_code.config import NoahCodeConfig
    from noah_code.workspace import Workspace

    notes = tmp_path / ".noah-code"
    notes.mkdir()
    (notes / "plan.md").write_text("Keep the existing plan.\n")
    (notes / "memory.md").write_text("- Keep the project convention.\n")
    child = CodingAgent(
        Workspace(root=tmp_path),
        NoahCodeConfig(mode="plan", auto_approve=True, unsafe_inprocess_code_execution=True),
        llm=FakeLLMClient(), nested=True,
    )
    try:
        assert "existing plan" in await child.plan.read()
        assert "project convention" in await child.memory.list()
        for method, args in (
            (child.plan.write, ("Replace the plan",)),
            (child.plan.exit_to_build, ()),
            (child.memory.save, ("Replace the convention",)),
            (child.memory.forget, ("project convention",)),
        ):
            with pytest.raises(PermissionError, match="read-only subagents"):
                await method(*args)
        with pytest.raises(PermissionError, match="read-only subagents"):
            child.set_mode("build")
        assert child.mode == child.engine.mode == "plan"
        with pytest.raises(PermissionError):
            await child.ws.write("escaped.txt", "not allowed")
    finally:
        await child.close_tools()

    assert (notes / "plan.md").read_text() == "Keep the existing plan.\n"
    assert (notes / "memory.md").read_text() == "- Keep the project convention.\n"
    assert not (tmp_path / "escaped.txt").exists()


@pytest.mark.asyncio
async def test_sandbox_cannot_call_the_host_only_readonly_runner() -> None:
    executor = object.__new__(_PermissionSandboxedExecutor)
    executor._max_error = effective_error_limit(None)
    executor._agent = SimpleNamespace(
        ws=SimpleNamespace(run_trusted_readonly=lambda _command: "private host data")
    )
    result = await executor._dispatch_tool_call(
        {"kind": "call", "path": ["ws", "run_trusted_readonly"], "args": ["ls /tmp"]}
    )
    assert result["ok"] is False
    assert result["error_type"] == "PermissionError"
    assert "sandbox broker access denied" in result["error"]


@pytest.mark.asyncio
async def test_sandbox_broker_authorizes_operations_and_full_targets() -> None:
    async def read(path: str) -> str:
        return f"contents of {path}"

    agent = SimpleNamespace(
        ws=SimpleNamespace(read=read),
        todos=TodoManager(),
        vars=SnapshotVars(),
        mode="plan",
        workspace_root="workspace",
        approved=SimpleNamespace(read=read),
        _sandbox_approved_roots={"approved"},
    )
    agent.v = agent.vars
    executor = object.__new__(_PermissionSandboxedExecutor)
    executor._agent = agent
    executor._max_error = effective_error_limit(None)

    for path in (
        ["ws"],
        ["ws", "read"],
        ["ws", "_engine"],
        ["ws", "new_method"],
        ["todos"],
        ["todos", "add"],
        ["todos", "_todos"],
        ["v"],
        ["v", "_agent"],
        ["v", "record", "field"],
        ["mode"],
        ["workspace_root"],
        ["approved"],
        ["approved", "read"],
    ):
        result = await executor._dispatch_tool_call(
            {"kind": "setattr", "path": path, "value": None}
        )
        assert result["ok"] is False, path
        assert result["error_type"] == "PermissionError", path
    assert agent.ws.read is read
    assert agent.mode == "plan"
    assert not hasattr(agent.ws, "new_method")

    for message in (
        {"kind": "unknown", "path": ["ws", "read"]},
        {"kind": "call", "path": ["ws"]},
        {"kind": "call", "path": ["v", "record"]},
        {"kind": "iter", "path": ["todos"]},
        {"kind": "attr", "path": ["approved", "_private"]},
        {"kind": "attr", "path": ["v", "_agent"]},
        {"kind": "attr", "path": "ws.read"},
        {"kind": "call", "path": [None]},
        {"kind": "setattr", "path": ["v", "record"], "value": read},
    ):
        result = await executor._dispatch_tool_call(message)
        assert result["error_type"] == "PermissionError", message

    for path in (["ws"], ["ws", "read"], ["todos"], ["v"], ["approved", "read"]):
        result = await executor._dispatch_tool_call({"kind": "attr", "path": path})
        assert result == {"ok": True, "result": None, "proxy": True}
    for path in (["ws", "read"], ["approved", "read"]):
        result = await executor._dispatch_tool_call(
            {"kind": "call", "path": path, "args": ["notes.txt"]}
        )
        assert result["result"] == "contents of notes.txt"
        assert result["was_async"] is True
    result = await executor._dispatch_tool_call(
        {"kind": "call", "path": ["todos", "add"], "args": ["Review"]}
    )
    assert result["ok"] is True
    assert agent.todos.get(result["result"].id).title == "Review"
    result = await executor._dispatch_tool_call({"kind": "attr", "path": ["mode"]})
    assert result["result"] == "plan"
    result = await executor._dispatch_tool_call(
        {"kind": "setattr", "path": ["v", "record"], "value": ["done"]}
    )
    assert result["ok"] is True
    assert agent.vars["record"] == ["done"]
    for kind in ("attr", "iter"):
        result = await executor._dispatch_tool_call({"kind": kind, "path": ["v", "record"]})
        assert result["result"] == ["done"]


def test_macos_profile_allows_both_symlink_and_resolved_runtime_paths(tmp_path: Path) -> None:
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    alias = tmp_path / "runtime-alias"
    alias.symlink_to(runtime, target_is_directory=True)

    profile = build_macos_profile([str(alias)])

    assert f'(subpath "{alias}")' in profile
    assert f'(subpath "{runtime}")' in profile


@pytest.mark.skipif(platform.system() != "Darwin", reason="requires native macOS sandbox")
@pytest.mark.asyncio
async def test_macos_sandbox_blocks_unbrokered_file_and_network_access() -> None:
    executor = _MacOSPermissionSandboxedExecutor(
        SimpleNamespace(),
        SandboxConfig(
            filesystem=True,
            allow=_interpreter_read_rules(),
            system_paths=False,
            network=False,
            max_cpu_seconds=10,
            require=True,
        ),
        cell_timeout=_MACOS_SANDBOX_TEST_TIMEOUT,
        restrictions=RestrictionsConfig(),
    )
    try:
        safe = await executor.run_cell("print(1 + 1)")
        blocked_file = await executor.run_cell("open('/etc/hosts').read()")
        blocked_network = await executor.run_cell(
            "import socket\ns = socket.socket()\ns.connect(('1.1.1.1', 80))"
        )
    finally:
        await executor.aclose()

    assert safe.stdout.strip() == "2"
    assert safe.error is None
    for blocked in (blocked_file, blocked_network):
        assert isinstance(blocked.error, SandboxExecutionError)
        assert blocked.error.original_type == "PermissionError"
        assert isinstance(blocked.error.original_error, PermissionError)


def test_spawn_safe_local_agent_drops_instance_file_descriptors() -> None:
    live = SimpleNamespace(pipe=object(), ws="live")
    stub = _spawn_safe_local_agent(live)
    assert type(stub) is type(live)
    assert not hasattr(stub, "pipe")
    assert not hasattr(stub, "ws")


def test_spawn_safe_framework_builtins_drop_modules_and_nested_functions() -> None:
    import json as json_mod
    import os as os_mod

    def return_result(*_args: object, **_kwargs: object) -> None:
        return None

    notification = {"user_messages": ["hi"]}
    safe = _spawn_safe_framework_builtins(
        {
            "os": os_mod,
            "json": json_mod,
            "notification": notification,
            "return_result": return_result,
            "_call": SimpleNamespace(return_type=str, kwargs=notification),
        }
    )
    assert "os" not in safe
    assert "json" not in safe
    assert "return_result" not in safe
    assert safe["notification"] == {"user_messages": ["hi"]}
    assert safe["_call"].kwargs == notification


def test_unique_spawn_passfds_drops_duplicate_and_invalid_fds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, tuple[int, ...]] = {}

    def fake_spawnv(_path: object, _args: object, passfds: object) -> int:
        seen["fds"] = tuple(passfds)
        return 0

    monkeypatch.setattr("multiprocessing.util.spawnv_passfds", fake_spawnv)
    with _unique_spawn_passfds():
        import multiprocessing.util as util

        util.spawnv_passfds("/bin/true", [], [2, 0, 2, -1, 1, 0, 1_000_000])
    assert seen["fds"] == (0, 1, 2)


def test_spawn_passfds_patch_is_serialized_between_threads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entered = threading.Event()
    release = threading.Event()
    second_entered = threading.Event()
    seen: list[tuple[int, ...]] = []

    def fake_spawnv(_path: object, _args: object, passfds: object) -> int:
        seen.append(tuple(passfds))
        return 0

    monkeypatch.setattr("multiprocessing.util.spawnv_passfds", fake_spawnv)

    def first() -> None:
        with _unique_spawn_passfds():
            entered.set()
            release.wait()

    def second() -> None:
        entered.wait()
        with _unique_spawn_passfds():
            second_entered.set()
            import multiprocessing.util as util

            util.spawnv_passfds("/bin/true", [], [2, 0, 2, -1, 1])

    threads = [threading.Thread(target=first), threading.Thread(target=second)]
    for thread in threads:
        thread.start()
    assert entered.wait(1)
    assert not second_entered.wait(0.05)
    release.set()
    for thread in threads:
        thread.join()

    assert second_entered.is_set()
    assert seen == [(0, 1, 2)]


@pytest.mark.skipif(platform.system() != "Darwin", reason="requires native macOS sandbox")
@pytest.mark.asyncio
async def test_macos_sandbox_spawn_ignores_live_agent_resources() -> None:
    """The worker is spawn()'d from a multithreaded TUI that already holds pipes.

    Pickling the live agent would register those FDs with CPython's
    ``fds_to_keep`` list and raise ValueError on duplicate/stale descriptors.
    """
    child = subprocess.Popen(
        ["cat"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    executor = _MacOSPermissionSandboxedExecutor(
        SimpleNamespace(shell=child, also=child),
        SandboxConfig(
            filesystem=True,
            allow=_interpreter_read_rules(),
            system_paths=False,
            network=False,
            max_cpu_seconds=10,
            require=True,
        ),
        cell_timeout=_MACOS_SANDBOX_TEST_TIMEOUT,
        restrictions=RestrictionsConfig(),
    )
    try:
        result = await executor.run_cell("print(3 + 4)")
    finally:
        await executor.aclose()
        child.kill()
        child.wait()

    assert result.error is None
    assert result.stdout.strip() == "7"


@pytest.mark.skipif(platform.system() != "Darwin", reason="requires native macOS sandbox")
@pytest.mark.asyncio
async def test_macos_sandbox_spawn_ignores_builtin_pipe_payload() -> None:
    """CodeAct pickles ``_call`` / kwargs into the worker; those must not join spawn FDs."""

    ctx = mp.get_context("spawn")
    parent_end, child_end = ctx.Pipe(duplex=True)
    executor = _MacOSPermissionSandboxedExecutor(
        SimpleNamespace(),
        SandboxConfig(
            filesystem=True,
            allow=_interpreter_read_rules(),
            system_paths=False,
            network=False,
            max_cpu_seconds=10,
            require=True,
        ),
        cell_timeout=_MACOS_SANDBOX_TEST_TIMEOUT,
        framework_builtins={"_call": SimpleNamespace(pipe=parent_end), "pipe": parent_end},
        restrictions=RestrictionsConfig(),
    )
    try:
        result = await executor.run_cell("print(5 + 2)")
    finally:
        await executor.aclose()
        parent_end.close()
        child_end.close()

    assert result.error is None
    assert result.stdout.strip() == "7"


@pytest.mark.skipif(platform.system() != "Darwin", reason="requires native macOS sandbox")
@pytest.mark.asyncio
async def test_macos_sandbox_worker_accepts_codeact_module_builtins() -> None:
    """CodeAct puts imported modules and a nested return_result in framework_builtins."""

    import os as os_mod

    def return_result(*_args: object, **_kwargs: object) -> None:
        return None

    notification = {"user_messages": ["hi what is 1+4"]}
    executor = _MacOSPermissionSandboxedExecutor(
        SimpleNamespace(),
        SandboxConfig(
            filesystem=True,
            allow=_interpreter_read_rules(),
            system_paths=False,
            network=False,
            max_cpu_seconds=10,
            require=True,
        ),
        cell_timeout=_MACOS_SANDBOX_TEST_TIMEOUT,
        framework_builtins={
            "os": os_mod,
            "notification": notification,
            "return_result": return_result,
            "_call": SimpleNamespace(return_type=None, kwargs=notification),
        },
        restrictions=RestrictionsConfig(),
    )
    try:
        listed = await executor.run_cell("print(notification['user_messages'][0])")
        signal = await executor.run_cell("assert callable(return_result)\nprint('ok')")
    finally:
        await executor.aclose()

    assert listed.error is None, listed.error
    assert listed.stdout.strip() == "hi what is 1+4"
    assert signal.error is None, signal.error
    assert signal.stdout.strip() == "ok"


@pytest.mark.asyncio
async def test_sandbox_broker_gates_skill_activation_and_readonly_task_mutations() -> None:
    assert _PermissionSandboxedExecutor._path_allowed(("task", "diff"))
    assert _PermissionSandboxedExecutor._path_allowed(("task", "apply"))
    assert _PermissionSandboxedExecutor._path_allowed(("task", "cleanup"))
    assert _PermissionSandboxedExecutor._path_allowed(("skills", "list_skills"))
    assert _PermissionSandboxedExecutor._path_allowed(("skills", "activate"))
    assert not _PermissionSandboxedExecutor._path_allowed(("skills", "register"))

    readonly_exec = object.__new__(_PermissionSandboxedExecutor)
    readonly_exec._max_error = effective_error_limit(None)
    readonly_exec._agent = SimpleNamespace(
        _readonly=True,
        _sandbox_approved_roots=set(),
        task=SimpleNamespace(diff=lambda tid: f"diff:{tid}"),
    )
    for blocked_path in (["task", "apply"], ["task", "cleanup"]):
        res = await readonly_exec._dispatch_tool_call({"kind": "attr", "path": blocked_path})
        assert res["ok"] is False
        assert res["error_type"] == "PermissionError"
    ok_diff = await readonly_exec._dispatch_tool_call(
        {"kind": "call", "path": ["task", "diff"], "args": ["wt-1"], "kwargs": {}}
    )
    assert ok_diff["ok"] is True
    assert ok_diff["result"] == "diff:wt-1"

    checked: list[tuple[str, str]] = []
    activated: list[list[str]] = []

    class FakeApprovals:
        async def require(self, decision: object) -> None:
            if getattr(decision, "target", "") == "blocked-skill":
                raise PermissionError("denied skill")

    gated_exec = object.__new__(_PermissionSandboxedExecutor)
    gated_exec._max_error = effective_error_limit(None)
    gated_exec._agent = SimpleNamespace(
        _readonly=False,
        _sandbox_approved_roots=set(),
        engine=SimpleNamespace(
            decide=lambda cat, target, tool="": (
                checked.append((cat, target)) or SimpleNamespace(target=target)
            )
        ),
        approvals=FakeApprovals(),
        skills=SimpleNamespace(activate=lambda names: activated.append(list(names)) or "ok"),
    )

    denied = await gated_exec._dispatch_tool_call(
        {"kind": "call", "path": ["skills", "activate"], "args": [["blocked-skill"]], "kwargs": {}}
    )
    assert denied["ok"] is False
    assert denied["error_type"] == "PermissionError"
    assert activated == []

    allowed = await gated_exec._dispatch_tool_call(
        {"kind": "call", "path": ["skills", "activate"], "args": [["safe-skill"]], "kwargs": {}}
    )
    assert allowed["ok"] is True
    assert ("skill", "safe-skill") in checked
    assert activated == [["safe-skill"]]


def test_codeact_config_sets_max_result_retries_and_env_allowlist(tmp_path: Path) -> None:
    frontier_cfg = _codeact_config(load_config(tmp_path))
    assert frontier_cfg.max_retries == 3
    assert frontier_cfg.max_result_retries == 3
    assert frontier_cfg.sandbox.env_allowlist == SANDBOX_ENV_ALLOWLIST

    local_cfg = _codeact_config(
        load_config(tmp_path, cli_overrides={"model": "ollama/qwen2.5-coder:7b"})
    )
    assert local_cfg.max_retries == 6
    assert local_cfg.max_result_retries == 3
    assert local_cfg.sandbox.env_allowlist == SANDBOX_ENV_ALLOWLIST


@pytest.mark.asyncio
async def test_coding_agent_sandbox_isolation_status(tmp_path: Path) -> None:
    from nooa.unifiedllm import FakeLLMClient

    from noah_code.config import NoahCodeConfig
    from noah_code.workspace import Workspace

    sandboxed = CodingAgent(
        Workspace(root=tmp_path),
        NoahCodeConfig(session_dir=tmp_path / "sessions"),
        llm=FakeLLMClient(),
    )
    unsafe = CodingAgent(
        Workspace(root=tmp_path),
        NoahCodeConfig(
            session_dir=tmp_path / "sessions2",
            unsafe_inprocess_code_execution=True,
        ),
        llm=FakeLLMClient(),
    )
    try:
        sb_status = sandboxed.sandbox_isolation_status()
        assert sb_status["enabled"] is True
        assert sb_status["execution_backend"] == "sandbox"
        assert sb_status["env_scrubbing"] is True
        assert tuple(sb_status["env_allowlist"]) == SANDBOX_ENV_ALLOWLIST
        assert sb_status["max_result_retries"] == 3
        expected_mode = "macos-seatbelt" if platform.system() == "Darwin" else "linux-landlock"
        assert sb_status["mode"] == expected_mode

        unsafe_status = unsafe.sandbox_isolation_status()
        assert unsafe_status["enabled"] is False
        assert unsafe_status["execution_backend"] == "inprocess"
        assert unsafe_status["env_scrubbing"] is False
        assert unsafe_status["mode"] == "inprocess (unsafe)"
    finally:
        await sandboxed.close_tools()
        await unsafe.close_tools()


def test_coding_agent_registers_run_command_validator_hint(tmp_path: Path) -> None:
    import os

    from nooa.errors import RestrictedCodeError
    from nooa.runtime.code_validator import UnifiedCodeValidator, ValidationContext, validate_code

    assert lookup_hint(RUN_COMMAND, CodingAgent) == "use `await self.ws.run(cmd)`"

    cfg = _codeact_config(load_config(tmp_path))
    stub_agent = object.__new__(CodingAgent)

    for snippet in ("import subprocess\nsubprocess.run(['ls'])", "import urllib.request"):
        with pytest.raises(RestrictedCodeError) as exc_info:
            validate_code(
                snippet,
                agent_class=CodingAgent,
                agent=stub_agent,
                restricted_imports=cfg.restrictions.restricted_imports,
                blocked_modules=cfg.restrictions.blocked_modules,
            )
        error_text = str(exc_info.value)
        assert "await self.ws.run(cmd)" in error_text
        assert "self.shell.run" not in error_text

    # Also verify BlockingCallValidator points os.system() at Noah's ws.run() API.
    with pytest.raises(RestrictedCodeError) as os_exc:
        UnifiedCodeValidator(restrictions=cfg.restrictions).validate(
            "os.system('ls')",
            ValidationContext(
                code="os.system('ls')",
                agent_class=CodingAgent,
                agent=stub_agent,
                exec_globals={"os": os},
                restricted_imports=cfg.restrictions.restricted_imports,
                blocked_modules=cfg.restrictions.blocked_modules,
            ),
        )
    assert "await self.ws.run(cmd)" in str(os_exc.value)
    assert "self.shell.run" not in str(os_exc.value)


def test_sandbox_executor_forwards_max_media_attachments_and_env_allowlist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _codeact_config(load_config(tmp_path))
    strat = _PermissionCodeActStrategy(config=cfg)
    runtime = SimpleNamespace(
        agent=SimpleNamespace(),
        truncation_config=SimpleNamespace(
            capture=SimpleNamespace(max_error=4000, tail=800),
            media_capture=SimpleNamespace(max_attachments_per_execution=7),
        ),
    )

    captured: list[dict[str, object]] = []

    class _FakeExec:
        def __init__(self, agent: object, sandbox_cfg: object, **kwargs: object) -> None:
            captured.append({"agent": agent, "sandbox_cfg": sandbox_cfg, **kwargs})

    monkeypatch.setattr("noah_code.agent._MacOSPermissionSandboxedExecutor", _FakeExec)
    monkeypatch.setattr("noah_code.agent._PermissionSandboxedExecutor", _FakeExec)

    for sys_name in ("Darwin", "Linux"):
        monkeypatch.setattr("noah_code.agent.platform.system", lambda s=sys_name: s)
        strat._create_sandbox_executor(runtime, SimpleNamespace(), {})

    assert len(captured) == 2
    for call in captured:
        assert call["max_media_attachments"] == 7
        sb = call["sandbox_cfg"]
        assert isinstance(sb, SandboxConfig)
        assert sb.env_allowlist == SANDBOX_ENV_ALLOWLIST

    macos_exec = _MacOSPermissionSandboxedExecutor(
        SimpleNamespace(),
        cfg.sandbox,
        cell_timeout=15.0,
        max_media_attachments=5,
    )
    assert macos_exec._max_media == 5
    assert macos_exec._config.env_allowlist == SANDBOX_ENV_ALLOWLIST
    assert macos_exec._spec.env_allowlist == SANDBOX_ENV_ALLOWLIST


@pytest.mark.skipif(platform.system() != "Darwin", reason="requires native macOS sandbox")
@pytest.mark.asyncio
async def test_macos_sandbox_scrubs_secrets_and_captures_media(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from nooa.media import Image
    from nooa.runtime.media_capture import show

    monkeypatch.setenv("OPENAI_API_KEY", "sk-dummy-openai-secret")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-dummy-secret")
    monkeypatch.setenv("NOAH_CODE_SERVER_TOKEN", "noah-dummy-token")
    monkeypatch.setenv("NO_COLOR", "1")

    png_url = (
        "data:image/png;base64,"
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+a8X8AAAAASUVORK5CYII="
    )

    def emit_brokered_image() -> str:
        show(Image(png_url, "image/png"))
        return "emitted"

    agent = SimpleNamespace(
        custom=SimpleNamespace(emit=emit_brokered_image),
        _sandbox_approved_roots={"custom"},
    )
    executor = _MacOSPermissionSandboxedExecutor(
        agent,
        SandboxConfig(
            filesystem=True,
            allow=_interpreter_read_rules(),
            system_paths=False,
            network=False,
            env_allowlist=SANDBOX_ENV_ALLOWLIST,
            max_cpu_seconds=10,
            require=True,
        ),
        cell_timeout=_MACOS_SANDBOX_TEST_TIMEOUT,
        restrictions=RestrictionsConfig(),
        max_media_attachments=1,
    )
    try:
        env_check = await executor.run_cell(
            "import os\n"
            "res = {\n"
            "  'openai': os.environ.get('OPENAI_API_KEY'),\n"
            "  'anthropic': os.environ.get('ANTHROPIC_API_KEY'),\n"
            "  'server': os.environ.get('NOAH_CODE_SERVER_TOKEN'),\n"
            "  'no_color': os.environ.get('NO_COLOR'),\n"
            "  'has_path': bool(os.environ.get('PATH')),\n"
            "}\n"
            "res"
        )
        direct_media = await executor.run_cell(
            f"img = Image({png_url!r}, 'image/png')\n"
            "show(img)\n"
            "show(img)\n"
            "'done'"
        )
        brokered_media = await executor.run_cell("self.custom.emit()")
    finally:
        await executor.aclose()

    assert env_check.error is None, env_check.error
    assert env_check.returned_value == {
        "openai": None,
        "anthropic": None,
        "server": None,
        "no_color": "1",
        "has_path": True,
    }
    assert direct_media.error is None, direct_media.error
    assert len(direct_media.images) == 1
    assert "limit reached (1)" in direct_media.stdout

    assert brokered_media.error is None, brokered_media.error
    assert brokered_media.returned_value == "emitted"
    assert len(brokered_media.images) == 1
