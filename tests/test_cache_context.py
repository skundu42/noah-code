"""Cache-aware context assembly: prefix stability, status injection, block order."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from nooa.unifiedllm import FakeLLMClient

from noah_code import secure_files
from noah_code.agent import (
    _NOAH_CODEACT_INSTRUCTIONS,
    _NOAH_CODEACT_INSTRUCTIONS_COMPACT,
    _NOAH_EXECUTION_CONTEXT,
    CodingAgent,
    _AdaptivePermissionCodeActStrategy,
    _codeact_config,
    _LeanPermissionCodeActStrategy,
    _PermissionCodeActStrategy,
    _summarization_token_limit,
)
from noah_code.budget import wrap_with_budget
from noah_code.config import BudgetConfig, NoahCodeConfig, load_config
from noah_code.usage import UsageTracker
from noah_code.workspace import Workspace


def _agent(tmp_path: Path) -> CodingAgent:
    workspace = Workspace(root=tmp_path.resolve())
    config = load_config(
        workspace.root,
        cli_overrides={"session_dir": str(tmp_path / "sessions")},
    )
    llm = FakeLLMClient()
    return CodingAgent(workspace, config, llm=llm)


def _git_init(path: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=path, check=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=path, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=path, check=True)


# ---------------------------------------------------------------------------
# Status snapshot injection (volatile state as append-only events)
# ---------------------------------------------------------------------------


def test_status_snapshot_injects_git_and_todos(tmp_path: Path) -> None:
    agent = _agent(tmp_path)
    agent._git_summary_value = "## main\n M src/app.py"  # noqa: SLF001
    agent.todos.add("Fix parser")

    assert agent.inject_status_snapshot(force=True) is True
    last = agent.events[agent.events.keys()[-1]]
    assert "[workspace status]" in last.content
    assert "[git]" in last.content and "src/app.py" in last.content
    assert "[todos]" in last.content and "Fix parser" in last.content


def test_status_snapshot_dedupes_until_state_changes(tmp_path: Path) -> None:
    agent = _agent(tmp_path)
    agent._git_summary_value = "## main"  # noqa: SLF001

    assert agent.inject_status_snapshot(force=True) is True
    tags_before = len(agent.events.keys())
    # identical snapshot: skipped
    assert agent.inject_status_snapshot(force=False) is False
    assert len(agent.events.keys()) == tags_before
    # changed todos: injected again
    agent.todos.add("New step")
    assert agent.inject_status_snapshot(force=False) is True
    assert len(agent.events.keys()) == tags_before + 1


def test_status_snapshot_skips_quiet_workspaces(tmp_path: Path) -> None:
    agent = _agent(tmp_path)  # not a git repo, no todos, no jobs
    assert agent.inject_status_snapshot(force=True) is False


def test_status_snapshot_caps_length(tmp_path: Path) -> None:
    agent = _agent(tmp_path)
    agent.todos.add("x" * 5000)
    assert agent.inject_status_snapshot(force=True) is True
    content = agent.events[agent.events.keys()[-1]].content
    assert len(content) <= 2200


def test_git_repo_summary_flows_into_snapshot(tmp_path: Path) -> None:
    _git_init(tmp_path)
    (tmp_path / "tracked.txt").write_text("hi\n")
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    subprocess.run(
        ["git", "-c", "commit.gpgsign=false", "commit", "-qm", "init"], cwd=tmp_path, check=True
    )
    (tmp_path / "tracked.txt").write_text("changed\n")

    agent = _agent(tmp_path)
    agent.refresh_context_sources()  # picks up real git summary via cache path
    assert agent.inject_status_snapshot(force=True) is True
    content = agent.events[agent.events.keys()[-1]].content
    assert "main" in content or "master" in content


# ---------------------------------------------------------------------------
# Cache-first block ordering
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "strategy_cls",
    [
        _PermissionCodeActStrategy,
        _LeanPermissionCodeActStrategy,
        _AdaptivePermissionCodeActStrategy,
    ],
)
def test_all_strategy_levels_order_blocks_cache_first(strategy_cls) -> None:
    strategy = strategy_cls.__new__(strategy_cls)
    order = strategy.get_block_order()

    base_tail = order.index("self") if "self" in order else -1
    assert base_tail >= 0
    for stable_key in (
        "repo_instructions",
        "agents",
        "skills",
        "subagent",
        "workspace",
    ):
        assert stable_key in order
        assert order.count(stable_key) == 1
        assert order.index(stable_key) > base_tail
    for mutable_key in ("active_plan", "project_memory"):
        assert mutable_key not in order


def test_plan_and_memory_emit_append_only_deltas_without_mutating_prefix(tmp_path: Path) -> None:
    agent = _agent(tmp_path)
    registered = set(agent.context_manager.keys())
    assert "active_plan" not in registered
    assert "project_memory" not in registered
    assert agent._active_plan_value == "(no active plan)"  # noqa: SLF001
    assert agent._project_memory_value == "(no project memory yet)"  # noqa: SLF001

    prefix_before = {
        key: str(val)
        for key, val in agent.context_manager._blocks.items()  # noqa: SLF001
        if agent.context_manager._static.get(key) and isinstance(val, str)  # noqa: SLF001
    }

    notes = tmp_path / ".noah-code"
    notes.mkdir()
    (notes / "plan.md").write_text("- implement handoff\n")
    (notes / "memory.md").write_text("- Use uv\n")
    agent.refresh_context_sources()

    deltas = [getattr(evt, "content", "") for evt in agent.event_manager.values()]
    assert any("[context update: active_plan]" in d and "implement handoff" in d for d in deltas)
    assert any("[context update: project_memory]" in d and "Use uv" in d for d in deltas)

    # Calling refresh_context_sources again with no changes does not emit duplicates.
    count_after_first = len(agent.event_manager.keys())
    agent.refresh_context_sources()
    assert len(agent.event_manager.keys()) == count_after_first

    # Automatic memory absorption emits a new append-only delta without touching static prefix.
    added = agent.absorb_memories("MEMORY: Prefer conventional PR titles")
    assert added == ["Prefer conventional PR titles"]
    agent.refresh_context_sources()
    deltas_after = [getattr(evt, "content", "") for evt in agent.event_manager.values()]
    assert any("conventional PR titles" in d for d in deltas_after)

    prefix_after = {
        key: str(val)
        for key, val in agent.context_manager._blocks.items()  # noqa: SLF001
        if agent.context_manager._static.get(key) and isinstance(val, str)  # noqa: SLF001
    }
    assert prefix_after == prefix_before


@pytest.mark.asyncio
async def test_prompt_prefix_stays_byte_stable_across_plan_memory_and_skill_updates(
    tmp_path: Path,
) -> None:
    import json

    from nooa.llm_types import LLMResponse, ToolCall

    skill_dir = tmp_path / ".agents" / "skills" / "demo-skill"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: demo-skill\ndescription: Demo workflow skill\n---\nInstructions\n"
    )

    class _CaptureLLM(FakeLLMClient):
        def __init__(self) -> None:
            super().__init__(
                [
                    LLMResponse(
                        content="",
                        tool_calls=[
                            ToolCall(
                                id=f"done-{i}",
                                name="return_result",
                                arguments=json.dumps({"explanation": f"turn {i}"}),
                            )
                        ],
                        finish_reason="tool_calls",
                    )
                    for i in range(1, 3)
                ]
            )
            self.system_prompts: list[str] = []
            self.requests: list[list[dict]] = []

        async def acall(self, messages, tools=None, output_model=None, **kwargs):
            self.requests.append(messages)
            self.system_prompts.append(str(messages[0].get("content") or ""))
            return await super().acall(messages, tools=tools, output_model=output_model, **kwargs)

    llm = _CaptureLLM()
    workspace = Workspace(root=tmp_path.resolve())
    config = load_config(
        workspace.root,
        cli_overrides={
            "session_dir": str(tmp_path / "sessions"),
            "auto_approve": True,
            "unsafe_inprocess_code_execution": True,
            "summarization": {"policy": "none"},
        },
    )
    agent = CodingAgent(workspace, config, llm=llm)
    try:
        agent.refresh_context_sources()
        await agent.handle({"user_messages": ["Turn 1"]})

        # Mutate plan, memory, AND dynamically activate a skill between turns.
        await agent.plan.write("- step 1: wire cache-stable deltas\n")
        await agent.memory.save("Always run uv run pytest -q")
        agent.skills.activate("demo-skill")
        agent.refresh_context_sources()

        await agent.handle({"user_messages": ["Turn 2"]})
    finally:
        await agent.close_tools()

    assert len(llm.system_prompts) == 2
    assert llm.system_prompts[0] == llm.system_prompts[1]
    # All three mutable updates were delivered via append-only events in turn 2.
    turn2_blob = "\n".join(
        str(msg.get("content") if isinstance(msg, dict) else getattr(msg, "content", msg))
        for msg in llm.requests[1]
    )
    assert "[context update: active_plan]" in turn2_blob
    assert "wire cache-stable deltas" in turn2_blob
    assert "[context update: project_memory]" in turn2_blob
    assert "Always run uv run pytest -q" in turn2_blob
    assert "[context update: active_skills]" in turn2_blob
    assert "self.demo_skill" in turn2_blob


def test_repo_instructions_only_update_static_prefix_when_hash_changes(tmp_path: Path) -> None:
    (tmp_path / "AGENTS.md").write_text("Rule A\n")
    agent = _agent(tmp_path)
    original_block = agent.context_manager._blocks["repo_instructions"]  # noqa: SLF001

    agent.refresh_context_sources()
    assert agent.context_manager._blocks["repo_instructions"] is original_block  # noqa: SLF001

    (tmp_path / "AGENTS.md").write_text("Rule B\n")
    agent.refresh_context_sources()
    assert "Rule B" in str(agent.context["repo_instructions"])


def test_doc_agent_hides_snapshot_vars_boilerplate_while_preserving_snapshots(tmp_path: Path) -> None:
    from nooa.agentdoc import doc
    from nooa.storage.snapshot import AgentSnapshot

    agent = _agent(tmp_path)
    agent.v.counter = 7
    rendered = doc(agent)
    assert "class SnapshotVars:" not in rendered
    assert "def popitem(" not in rendered
    assert "def setdefault(" not in rendered

    snap = AgentSnapshot.from_agent(agent)
    assert "vars" in snap.attributes
    assert snap.attributes["vars"]["data"]["_data"]["counter"] == 7


def test_repo_instruction_context_rejects_external_symlink(tmp_path: Path) -> None:
    outside = tmp_path.parent / f"{tmp_path.name}-external-agents.md"
    outside.write_text("EXTERNAL_INSTRUCTION_SECRET\n")
    (tmp_path / "AGENTS.md").symlink_to(outside)

    agent = _agent(tmp_path)

    instructions = str(agent.context["repo_instructions"])
    assert "EXTERNAL_INSTRUCTION_SECRET" not in instructions
    assert "no repository instruction files" in instructions


def test_repo_instruction_context_rejects_external_hardlink(tmp_path: Path) -> None:
    outside = tmp_path.parent / f"{tmp_path.name}-hardlinked-agents.md"
    outside.write_text("EXTERNAL_HARDLINK_SECRET\n")
    (tmp_path / "AGENTS.md").hardlink_to(outside)

    agent = _agent(tmp_path)

    instructions = str(agent.context["repo_instructions"])
    assert "EXTERNAL_HARDLINK_SECRET" not in instructions
    assert "no repository instruction files" in instructions


def test_repo_instruction_context_rejects_parent_swap_after_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    notes = tmp_path / ".noah-code"
    notes.mkdir()
    (notes / "instructions.md").write_text("TRUSTED_INSTRUCTIONS\n")
    displaced = tmp_path / ".noah-code-displaced"
    outside = tmp_path.parent / f"{tmp_path.name}-swapped-instructions"
    outside.mkdir()
    (outside / "instructions.md").write_text("EXTERNAL_SWAP_SECRET\n")

    original = secure_files._open_parent_fd
    swapped = False

    def swap_after_open(root: Path, parts: tuple[str, ...], *, create: bool) -> int:
        nonlocal swapped
        descriptor = original(root, parts, create=create)
        if parts == (".noah-code",) and not swapped:
            swapped = True
            notes.rename(displaced)
            notes.symlink_to(outside, target_is_directory=True)
        return descriptor

    monkeypatch.setattr(secure_files, "_open_parent_fd", swap_after_open)

    instructions = str(_agent(tmp_path).context["repo_instructions"])
    assert "EXTERNAL_SWAP_SECRET" not in instructions
    assert "TRUSTED_INSTRUCTIONS" not in instructions


def test_volatile_blocks_are_not_registered_in_system_prompt(tmp_path: Path) -> None:
    from noah_code.nooa_compat import summarizers  # noqa: F401

    agent = _agent(tmp_path)
    registered = set(agent.context_manager.keys())
    for volatile in ("todos", "git", "background_jobs", "active_plan", "project_memory"):
        assert volatile not in registered


# ---------------------------------------------------------------------------
# Prefix-stability instrumentation
# ---------------------------------------------------------------------------


def test_usage_tracker_detects_append_only_growth() -> None:
    tracker = UsageTracker()
    tracker.observe_prefix(
        [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]
    )
    tracker.observe_prefix(
        [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ]
    )
    tracker.observe_prefix(
        [
            {"role": "system", "content": "CHANGED"},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ]
    )
    snapshot = tracker.snapshot()
    assert snapshot.prefix_calls == 3
    assert snapshot.prefix_append_only == 1
    assert abs(snapshot.prefix_stability_ratio - 1 / 3) < 1e-9
    assert snapshot.prefix_reused_chars > 0
    assert 0 < snapshot.prefix_reuse_ratio < 1


def test_prefix_diagnostics_isolate_provider_cache_routes() -> None:
    tracker = UsageTracker()
    first = [{"role": "system", "content": "shared"}, {"role": "user", "content": "a"}]
    tracker.observe_prefix(first, route="main")
    tracker.observe_prefix(
        [{"role": "system", "content": "other"}, {"role": "user", "content": "b"}],
        route="predict",
    )
    tracker.observe_prefix([*first, {"role": "assistant", "content": "done"}], route="main")

    snapshot = tracker.snapshot()
    assert snapshot.prefix_calls == 3
    assert snapshot.prefix_append_only == 1


def test_cache_namespace_is_stable_and_explicit(tmp_path: Path) -> None:
    workspace = Workspace(root=tmp_path.resolve())
    config = load_config(workspace.root)
    agent = CodingAgent(workspace, config, llm=FakeLLMClient(), cache_namespace="noah:session-1")
    assert agent.agent_id == "noah:session-1"


def test_context_budget_caps_ratio_derived_limit() -> None:
    config = NoahCodeConfig(efficiency={"context_token_budget": 64_000})
    llm = type("LLM", (), {"context_window": 1_000_000})()
    assert _summarization_token_limit(config, llm) == 64_000

    config.summarization.max_tokens = 150_000
    assert _summarization_token_limit(config, llm) == 150_000


def test_adaptive_summarization_token_limit_scales_with_context_window() -> None:
    default_cfg = NoahCodeConfig()
    llm_1m = type("LLM", (), {"context_window": 1_000_000})()
    llm_200k = type("LLM", (), {"context_window": 200_000})()
    llm_128k = type("LLM", (), {"context_window": 128_000})()
    llm_32k = type("LLM", (), {"context_window": 32_768})()
    llm_8k = type("LLM", (), {"context_window": 8_192})()
    llm_ollama_unknown = type(
        "LLM", (), {"model": "ollama/qwen2.5-coder:7b", "context_window": None}
    )()
    llm_unknown = type("LLM", (), {"context_window": None})()

    # 1M model is NOT prematurely compacted at 64k (6%); capped sensibly at 400k.
    assert _summarization_token_limit(default_cfg, llm_1m) == 400_000
    assert _summarization_token_limit(default_cfg, llm_200k) == 144_000
    assert _summarization_token_limit(default_cfg, llm_128k) == 92_160
    # 8k-32k local models compact safely at ~70% of their actual window instead of overflowing.
    assert 20_000 <= _summarization_token_limit(default_cfg, llm_32k) <= 23_600
    assert 5_000 <= _summarization_token_limit(default_cfg, llm_8k) <= 6_000
    assert 20_000 <= _summarization_token_limit(default_cfg, llm_ollama_unknown) <= 23_600
    # Unknown-window cloud model falls back to default context_token_budget.
    assert _summarization_token_limit(default_cfg, llm_unknown) == 64_000


@pytest.mark.asyncio
async def test_small_and_local_models_get_higher_retries_loop_guard_and_lean_instructions(
    tmp_path: Path,
) -> None:
    from types import SimpleNamespace

    cfg = NoahCodeConfig()
    std_llm = SimpleNamespace(model="openai/gpt-5.4", context_window=400_000)
    small_llm = SimpleNamespace(model="openai/small-test", context_window=16_384)
    local_llm = SimpleNamespace(model="ollama/qwen2.5-coder:7b", context_window=None)
    cap_small_llm = SimpleNamespace(
        model="custom/tiny",
        context_window=64_000,
        capabilities=SimpleNamespace(model_tier="small"),
    )

    std_ca = _codeact_config(cfg, llm=std_llm)
    small_ca = _codeact_config(cfg, llm=small_llm)
    local_ca = _codeact_config(cfg, llm=local_llm)
    cap_ca = _codeact_config(cfg, llm=cap_small_llm)

    assert std_ca.loop_guard is not None
    assert std_ca.translate_tool_calls is True
    assert std_ca.max_retries == 3
    assert small_ca.max_retries == 6
    assert local_ca.max_retries == 6
    assert cap_ca.max_retries == 6
    assert small_ca.loop_guard is not None
    assert small_ca.loop_guard.repeat_threshold < std_ca.loop_guard.repeat_threshold

    strategy = _PermissionCodeActStrategy()
    std_inst = await strategy.strategy_instructions(
        SimpleNamespace(agent=SimpleNamespace(_config=cfg, _llm=std_llm))
    )
    small_inst = await strategy.strategy_instructions(
        SimpleNamespace(agent=SimpleNamespace(_config=cfg, _llm=small_llm))
    )
    assert std_inst == _NOAH_CODEACT_INSTRUCTIONS
    assert small_inst == _NOAH_CODEACT_INSTRUCTIONS_COMPACT
    assert len(_NOAH_CODEACT_INSTRUCTIONS_COMPACT) < len(_NOAH_CODEACT_INSTRUCTIONS) // 2


def test_prompt_guides_parallel_batching_with_inspect_and_gather() -> None:
    assert "asyncio.gather" in _NOAH_CODEACT_INSTRUCTIONS
    assert "self.ws.inspect" in _NOAH_CODEACT_INSTRUCTIONS
    assert "asyncio.gather" in _NOAH_CODEACT_INSTRUCTIONS_COMPACT
    assert "self.ws.inspect" in _NOAH_CODEACT_INSTRUCTIONS_COMPACT


def test_wrap_without_budget_still_observes_prefixes() -> None:
    class Inner:
        async def acall(self, messages, tools=None, output_model=None, **kwargs):
            return "ok"

        def call(self, messages, tools=None, output_model=None, **kwargs):
            return "ok"

        def count_tokens(self, text: str) -> int:
            return len(text)

    tracker = UsageTracker()
    client, guard = wrap_with_budget(Inner(), BudgetConfig(), prefix_observer=tracker)
    import asyncio

    asyncio.run(client.acall([{"role": "user", "content": "one"}]))
    client.call([{"role": "user", "content": "one"}])
    assert guard.active is False
    # first call has no predecessor; the identical second call is append-only
    assert tracker.snapshot().prefix_calls == 2
    assert tracker.snapshot().prefix_append_only == 1


# ---------------------------------------------------------------------------
# handle() system-prompt contract (cache-stable tool guidance)
# ---------------------------------------------------------------------------


def _handle_prompt() -> str:
    """Combined static contract plus the small per-call method description."""

    doc = CodingAgent.handle.__doc__ or ""
    return " ".join(f"{_NOAH_CODEACT_INSTRUCTIONS}\n{doc}".split())


def test_prompt_directs_verification_commands_through_read_only_run() -> None:
    prompt = _handle_prompt()

    assert "read_only=True" in prompt
    assert "recognizes as read-only" in prompt
    assert "rejected" in prompt.lower()
    assert "pytest" in prompt and "uv" in prompt


def test_prompt_documents_yolo_mode_scope() -> None:
    prompt = _handle_prompt()

    assert "--yolo" in prompt
    assert "throwaway" in prompt


def test_prompt_pins_edit_to_three_arguments() -> None:
    prompt = _handle_prompt()

    assert "exactly three arguments" in prompt
    assert "two-argument calls are invalid" in prompt


def test_prompt_marks_message_as_synchronous() -> None:
    prompt = _handle_prompt()

    assert "synchronous" in prompt
    assert "never await" in prompt


def test_prompt_documents_return_result_signature() -> None:
    prompt = _handle_prompt()

    assert "return_result(Done(explanation=" in prompt
    assert "explanation" in prompt
    assert "never pass a bare string" in prompt.lower()
    assert "wrong type" in prompt


def test_handle_prompt_stays_compact_without_losing_contracts() -> None:
    prompt = CodingAgent.handle.__doc__ or ""
    assert len(prompt) <= 500
    # Includes v5 static ~300-400 token CodeAct Runtime & API Cheat Sheet.
    assert len(_NOAH_CODEACT_INSTRUCTIONS) <= 5200


def test_execution_context_exposes_only_supported_agent_surface() -> None:
    assert "Done" in _NOAH_EXECUTION_CONTEXT
    assert "NeedInput" in _NOAH_EXECUTION_CONTEXT
    assert "Waiting" in _NOAH_EXECUTION_CONTEXT
    assert 'print(self.tools.help("ws.read"))' in _NOAH_EXECUTION_CONTEXT
    assert "nested proxies hide signatures" in _NOAH_EXECUTION_CONTEXT
    assert "import noah_code" not in _NOAH_EXECUTION_CONTEXT
    assert "import subprocess" not in _NOAH_EXECUTION_CONTEXT


def test_prompt_includes_lsp_polyglot_and_craft_guidance() -> None:
    for needle in (
        "self.lsp",
        "definition",
        "type_definition",
        "references",
        "incoming_calls",
        "outgoing_calls",
        "code_actions",
        "document_symbols",
        "workspace_symbols",
        "diagnostics",
        "npm",
        "cargo",
        "go",
        "root causes",
        "cheat failures",
        "concise, direct",
    ):
        assert needle in _NOAH_CODEACT_INSTRUCTIONS, needle

    for needle in (
        "self.lsp",
        "diagnostics",
        "document_symbols",
        "references",
        "npm",
        "cargo",
        "go",
        "root causes",
    ):
        assert needle in _NOAH_CODEACT_INSTRUCTIONS_COMPACT, needle


@pytest.mark.asyncio
async def test_build_and_plan_static_system_prompt_is_byte_identical_and_within_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    import litellm
    from nooa.unifiedllm import FakeLLMClient, LLMResponse, ToolCall

    from noah_code.config import load_config
    from noah_code.workspace import Workspace

    home = tmp_path / "home"
    repo = tmp_path / "repo"
    home.mkdir()
    repo.mkdir()
    monkeypatch.setenv("HOME", str(home))

    def _done() -> LLMResponse:
        return LLMResponse(
            raw_response=None,
            content="",
            tool_calls=[
                ToolCall(
                    id="call_1",
                    name="return_result",
                    arguments=json.dumps({"explanation": "ok"}),
                )
            ],
            finish_reason="tool_calls",
            usage=None,
        )

    class _CaptureLLM(FakeLLMClient):
        def __init__(self) -> None:
            super().__init__([_done()])
            self.model = "gpt-4o-mini"
            self.captured: list[dict[str, object]] = []

        async def acall(self, messages, tools=None, output_model=None, **kwargs):
            self.captured = list(messages)
            return await super().acall(messages, tools=tools, output_model=output_model, **kwargs)

    async def _capture(mode: str) -> tuple[str, int]:
        cfg = load_config(
            repo,
            cli_overrides={
                "session_dir": str(tmp_path / f"sessions-{mode}"),
                "summarization": {"policy": "none"},
            },
        )
        llm = _CaptureLLM()
        agent = CodingAgent(Workspace(root=repo.resolve()), cfg, llm=llm)
        if mode == "plan":
            agent.set_mode("plan")
        try:
            await agent.handle(notification={"user_messages": ["hello"]})
        finally:
            await agent.close_tools()
        sys_text = str(llm.captured[0]["content"])
        sys_tokens = int(litellm.token_counter(model="gpt-4o-mini", messages=[llm.captured[0]]))
        return sys_text, sys_tokens

    build_sys, build_tokens = await _capture("build")
    plan_sys, plan_tokens = await _capture("plan")
    assert build_sys == plan_sys
    assert build_tokens == plan_tokens
    # Includes v5 static ~300-400 token CodeAct Runtime & API Cheat Sheet.
    assert build_tokens <= 1800


def test_large_git_status_leaves_room_for_tasks_and_jobs(tmp_path: Path, monkeypatch) -> None:
    agent = _agent(tmp_path)
    agent._git_summary_value = "## main\n" + " M src/a.py\n" * 500
    agent.todos.add("Fix parser")
    monkeypatch.setattr(agent.processes, "summary", lambda: "running=1\njob-123")
    assert agent.inject_status_snapshot()
    content = agent.events[agent.events.keys()[-1]].content
    assert "## main" in content and "Fix parser" in content and "job-123" in content
    assert len(content.removeprefix("[workspace status]\n")) <= 2000
    assert not agent.inject_status_snapshot()
    agent.todos.add("Run tests")
    assert agent.inject_status_snapshot()
    assert "Run tests" in agent.events[agent.events.keys()[-1]].content


def test_last_todo_clears_previous_status_once(tmp_path: Path) -> None:
    agent = _agent(tmp_path)
    agent.todos.add("Review")
    assert agent.inject_status_snapshot()
    agent.todos.clear()
    assert agent.inject_status_snapshot()
    assert agent.events[agent.events.keys()[-1]].content == "[workspace status]\n(none)"
    assert not agent.inject_status_snapshot()


async def test_turn_refresh_reads_each_mutable_source_once(tmp_path: Path, monkeypatch) -> None:
    from unittest.mock import Mock

    agent = _agent(tmp_path)
    plan = Mock(return_value="Plan version 1")
    memory = Mock(return_value="Remember this")
    monkeypatch.setattr(agent, "_active_plan", plan)
    monkeypatch.setattr(agent, "_project_memory", memory)
    try:
        await agent.refresh_turn_context()
        plan.assert_called_once_with()
        memory.assert_called_once_with()
        events = [getattr(event, "content", "") for event in agent.event_manager.values()]
        assert any("Plan version 1" in event for event in events)
        assert any("Remember this" in event for event in events)
        count = len(events)
        await agent.refresh_turn_context()
        assert len(agent.event_manager.values()) == count
    finally:
        await agent.close_tools()
