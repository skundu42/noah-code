"""End-to-end checks of the context and model selection policies, without providers."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from nooa.context_blocks import ResultStatus, ToolCallEvent
from nooa.events import PythonOutput, Task
from nooa.unifiedllm import LLMResponse, ToolCall

from noah_code.agent import CodingAgent
from noah_code.agents import builtin_agents
from noah_code.composer import WorkspaceIndexSnapshot
from noah_code.config import NoahCodeConfig, RetryConfig
from noah_code.llm import ResilientLLM, simple_lookup
from noah_code.model_catalog import ModelCapabilities
from noah_code.tools.task_tools import _handoff, _public_task, run_subagent
from noah_code.workspace import Workspace
from test_v5_cache_and_codeact import _done_response, _exec_response, _make_agent, _RecordingLLM


def _call(tag: str, name: str = "ws_read", **args: Any) -> LLMResponse:
    return LLMResponse(
        parts=(ToolCall(id=tag, name=name, arguments=json.dumps({"path": "app.py", **args})),),
        finish_reason="tool_calls",
    )


@pytest.mark.parametrize("inprocess", [False, True])
async def test_read_deltas_and_python_edit_anchors(tmp_path: Path, inprocess: bool) -> None:
    llm = _RecordingLLM(
        [
            _call("original"),
            _call("repeat"),
            _call("range", lines=[1, 2]),
            _call("edit", "ws_edit", old="line_42 = 42", new="line_42 = 43"),
            _call("changes"),
            _call("reset", full=True),
            _done_response(),
        ]
    )
    agent = _make_agent(tmp_path, llm, unsafe_inprocess=inprocess)
    source = "".join(f"line_{i} = {i}\n" for i in range(100))
    path = Path(agent.workspace_root) / "app.py"
    path.write_text(source)
    try:
        await agent.handle({"user_messages": ["update the file"]})
        results = {
            e.tool_call_id: e.result.content
            for e in agent.event_manager.values()
            if isinstance(e, ToolCallEvent)
        }
        assert results["original"] == source
        assert "unchanged" in results["repeat"]
        assert results["range"] == "line_0 = 0\nline_1 = 1\n"
        changes = results["changes"]
        assert "-line_42 = 42" in changes and "+line_42 = 43" in changes
        assert "line_0 =" not in changes and len(changes) < len(source) // 4
        assert results["reset"] == path.read_text() == (await agent.ws.read("app.py")).text
    finally:
        await agent.close_tools()


async def test_outlines_select_symbols_and_imports_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    llm = _RecordingLLM([_done_response()])
    agent = _make_agent(tmp_path, llm)
    root = Path(agent.workspace_root)
    (root / "data_parser.py").write_text(
        "from helpers import normalize\n"
        + "def placeholder(): pass\n" * 7
        + "def parse_data(): return 'private body'\n"
    )
    try:
        await agent.handle({"user_messages": ["Locate parse_data in data_parser.py"]})
        request = str(llm.requests[0])
        assert "parse_data:9" in request and "imports helpers" in request
        assert "private body" not in request
        monkeypatch.setattr(
            "noah_code.composer.get_cached_workspace_index",
            lambda path: WorkspaceIndexSnapshot(path, ("data_parser.py",)),
        )
        assert "data_parser.py" in await agent.lsp.context_for_prompt("Locate DataParser")
        monkeypatch.setattr(agent.engine, "decide", lambda *a, **kw: SimpleNamespace(allowed=False))
        assert not await agent.lsp.context_for_prompt("Inspect data_parser.py")
    finally:
        await agent.close_tools()


class _EffortRecorder(_RecordingLLM):
    def __init__(self, responses: list[LLMResponse]) -> None:
        super().__init__(responses)
        self.efforts: list[str | None] = []
        self._model_capabilities = ModelCapabilities(
            supports_reasoning=True,
            supported_reasoning_efforts=("low", "high"),
        )

    async def acall(self, messages: Any, **kwargs: Any) -> LLMResponse:
        self.efforts.append(kwargs.get("reasoning_effort"))
        return await super().acall(messages, **kwargs)


async def test_lookup_budget_escalates_and_resets(tmp_path: Path) -> None:
    client = _EffortRecorder(
        [
            _call("read"),
            _exec_response("python", "print(12)"),
            _done_response(),
            _done_response("impl"),
            _done_response("explicit"),
        ]
    )
    agent = _make_agent(tmp_path, ResilientLLM(client, RetryConfig(max_attempts=1)))
    (Path(agent.workspace_root) / "app.py").write_text("x = 0")
    try:
        await agent.handle({"user_messages": ["Show app.py"]})
        assert not simple_lookup.get()
        await agent.handle({"user_messages": ["Find and fix the issue"]})
        agent._reasoning_effort = "high"
        await agent.handle({"user_messages": ["Show app.py"]})
        assert client.efforts == ["low", "low", None, None, None]
    finally:
        await agent.close_tools()


@pytest.mark.parametrize(("profile", "routing"), [("fast", True), ("deep", True), ("fast", False)])
async def test_only_explore_uses_configured_light_model(
    tmp_path: Path, profile: str, routing: bool
) -> None:
    primary = _RecordingLLM(
        [_done_response("main"), _done_response("second"), _done_response("third")]
    )
    light = _RecordingLLM([_done_response("cheap")])
    cfg = NoahCodeConfig.model_validate(
        {
            "auto_approve": True,
            "unsafe_inprocess_code_execution": True,
            "lightweight_model": "test-light",
            "efficiency": {"profile": profile, "adaptive_routing": routing},
        }
    )
    parent = CodingAgent(
        Workspace(root=tmp_path.resolve()), cfg, llm=primary, lightweight_llm=light
    )
    parent.event_manager.add(Task(prompt="parent-only conversation"))
    agents = {a.name: a for a in builtin_agents()}
    try:
        await run_subagent(parent, agents["explore"], "locate parser")
        await run_subagent(parent, agents["reviewer"], "review parser")
        await run_subagent(parent, agents["general"], "implement parser")
        assert len(light.requests) == (1 if profile == "fast" and routing else 0)
        assert "review parser" in str(primary.requests[-2])
        assert "implement parser" in str(primary.requests[-1])
        assert "parent-only conversation" not in str(light.requests + primary.requests)
        assert "locate parser" not in str(primary.requests[-1])
    finally:
        await parent.close_tools()


def test_handoff_prioritizes_evidence_and_omits_private_task_data() -> None:
    result = _handoff(
        ["reading", "looking", "foo.py:10 failed", "done"], "fixed", "fixed", needs_input=False
    )
    assert result == "foo.py:10 failed\n\nfixed"
    record = {"result": result * 50, "prompt": "private", "dirty_base": "private", "id": "child"}
    assert "private" not in str(_public_task(record))
    assert len(_public_task(record, brief=True)["result"]) <= 240
    assert _handoff(["noise"], "", "Which file?", needs_input=True) == "Which file?"


@pytest.mark.parametrize("enabled", [True, False])
async def test_predictive_pruning_before_budget(tmp_path: Path, enabled: bool) -> None:
    cfg = NoahCodeConfig.model_validate(
        {
            "session_dir": str(tmp_path / "sessions"),
            "summarization": {"max_tokens": 2000, "preserve_recent": 2},
            "efficiency": {"predictive_pruning": enabled},
        }
    )
    llm = _RecordingLLM([])
    agent = CodingAgent(Workspace(root=tmp_path.resolve()), cfg, llm=llm)
    summarizer = agent._summarizers[0]
    events = agent.event_manager
    decision = events.add(Task(prompt="Decision: keep existing paths"))
    match = SimpleNamespace(text="a" * 1200, path="file.py", start=1)
    agent._read_history.render(match, None, full=False, tag=decision, manager=events)
    tag = events.add(
        PythonOutput(
            tool_call_id="old",
            execution_status=ResultStatus.COMPLETE,
            execution_count=1,
            stdout="old verbose text " * 2000,
        )
    )
    events.add(Task(prompt="recent"))
    events.add(Task(prompt="latest"))

    async def passthrough(ctx: Any) -> Any:
        return ctx

    try:
        for usage in (1200, 1550):
            await summarizer._fork_after_call(
                SimpleNamespace(
                    response=SimpleNamespace(usage={"input_tokens": usage}),
                    filtered_history=False,
                    client=None,
                    messages=[],
                ),
                passthrough,
            )
            assert events.get(tag).stdout.startswith("[evicted") == (enabled and usage == 1550)
        assert events.get(decision).prompt == "Decision: keep existing paths"
        read = agent._read_history.render(match, None, full=False, tag=decision, manager=events)
        assert (read == match.text) == enabled
        assert summarizer._pending_task is None and not llm.requests
    finally:
        await agent.close_tools()


async def test_read_history_cannot_bypass_new_denial(tmp_path: Path) -> None:
    from noah_code.config import PermissionRule

    llm = _RecordingLLM(
        [
            _call("first"),
            _done_response("one"),
            _call("second"),
            _done_response("two"),
        ]
    )
    agent = _make_agent(tmp_path, llm)
    (Path(agent.workspace_root) / "app.py").write_text("def original(): pass\n")
    try:
        await agent.handle({"user_messages": ["Read app.py"]})
        agent.engine.add_session_rule(
            PermissionRule(category="read", pattern="app.py", action="deny")
        )
        await agent.handle({"user_messages": ["Read app.py again"]})
        result = next(
            e.result
            for e in agent.event_manager.values()
            if isinstance(e, ToolCallEvent) and e.tool_call_id == "second"
        )
        assert result.result_status == ResultStatus.ERROR
        assert "denied" in result.content and "original" not in result.content
    finally:
        await agent.close_tools()


async def test_named_symbols_from_warm_map_and_disabled_features(tmp_path: Path) -> None:
    llm = _RecordingLLM([_call("first"), _call("second"), _done_response()])
    agent = _make_agent(tmp_path, llm)
    root = Path(agent.workspace_root)
    source = "def parse_record(): pass\n"
    path = root / "app.py"
    path.write_text(source)
    (root / "core.ts").write_text('import { parse } from "./parser"\nexport function run() {}')
    try:
        agent.lsp._map.symbols_for(path)
        assert "app.py" in await agent.lsp.context_for_prompt("Where is parse_record?")
        ts = await agent.lsp.context_for_prompt("Inspect core.ts")
        assert "imports ./parser" in ts and "run:2" in ts
        agent._config.efficiency.semantic_context = False
        agent._config.efficiency.incremental_reads = False
        await agent.handle({"user_messages": ["Read app.py"]})
        assert "[source outline" not in str(llm.requests[0])
        reads = [
            e.result.content
            for e in agent.event_manager.values()
            if isinstance(e, ToolCallEvent) and e.name == "ws_read"
        ]
        assert reads == [source, source]
    finally:
        await agent.close_tools()


async def test_pinned_light_client_survives_main_switch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from noah_code.host import AgentHost

    cfg = NoahCodeConfig(
        model="first",
        lightweight_model="first",
        session_dir=tmp_path / "sessions",
    )
    host = AgentHost(Workspace(root=tmp_path.resolve()), cfg, llm=_RecordingLLM([]))
    await host.start()
    previous = host.agent._llm
    closed = []

    async def record_close(client: Any) -> None:
        closed.append(client)

    monkeypatch.setattr("noah_code.host._aclose_llm_chain", record_close)
    monkeypatch.setattr("noah_code.llm.get_llm_client", lambda *args, **kwargs: _RecordingLLM([]))
    try:
        await host._switch_model("second", reasoning_effort="high")
        assert host.agent._reasoning_effort == "high"
        assert previous is host.agent._lightweight_llm
        assert previous not in closed
        assert host.agent._llm is not previous
    finally:
        await host.close()
    assert previous in closed


async def test_automatic_outlines_skip_unsafe_and_unparseable_files(tmp_path: Path) -> None:
    agent = _make_agent(tmp_path, _RecordingLLM([]))
    root = Path(agent.workspace_root)
    outside = tmp_path / "outside.py"
    outside.write_text("class Private: pass\n")
    (root / "link.py").symlink_to(outside)
    (root / "hard.py").hardlink_to(outside)
    (root / "broken.py").write_text("def bad(")
    (root / "large.py").write_text("class Large: pass\n" + " " * 128000)
    try:
        assert not await agent.lsp.context_for_prompt("Inspect link.py hard.py broken.py large.py")
    finally:
        await agent.close_tools()
