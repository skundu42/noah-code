from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from nooa.context_blocks import ResultStatus, ToolCallEvent
from nooa.events import PythonOutput
from nooa.unifiedllm import LLMResponse, ToolCall

from noah_code.agent import _PermissionCodeActStrategy
from noah_code.direct_tools import DIRECT_TOOLS
from test_tool_contracts import workspace_contracts
from test_v5_cache_and_codeact import _done_response, _exec_response, _make_agent, _RecordingLLM


def _reply(name: str, **args: Any) -> LLMResponse:
    return LLMResponse(
        parts=(ToolCall(id=name, name=name, arguments=json.dumps(args)),),
        finish_reason="tool_calls",
    )


@pytest.mark.parametrize("inprocess", [False, True])
async def test_direct_provider_calls_read_search_edit_and_replay(
    tmp_path: Path,
    inprocess: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm = _RecordingLLM(
        [
            _reply("ws_list", pat="*"),
            _reply("ws_read", path="app.py", lines=[1, 1]),
            _reply("ws_search", pattern="old", regex=False),
            _reply("ws_edit", path="app.py", old="old", new="new"),
            _reply("ws_checks"),
            _reply("tool_search", query="ws.apply_patch"),
            _done_response(),
        ]
    )
    agent = _make_agent(tmp_path, llm, unsafe_inprocess=inprocess)
    path = Path(agent.workspace_root) / "app.py"
    path.write_text("key = 'old'\n")

    async def reject_python(*args: Any, **kwargs: Any) -> None:
        pytest.fail("Direct calls should not execute Python cells")

    monkeypatch.setattr(_PermissionCodeActStrategy, "_execute_code", reject_python)
    agent.journal.begin_turn()
    try:
        await agent.handle({"user_messages": ["change old to new"]})
        assert "change old to new" in str(llm.requests[0])
        events = [e for e in agent.event_manager.values() if isinstance(e, ToolCallEvent)]
        results = {e.name: e.result for e in events if e.name != "return_result"}
        assert results.keys() == DIRECT_TOOLS.keys()
        for result in results.values():
            assert result.result_status == ResultStatus.COMPLETE, result
        assert "app.py" in results["ws_list"].content
        assert "key = 'old'" in results["ws_read"].content
        assert "key = 'old'" in results["ws_search"].content
        assert "await self.ws.apply_patch" in results["tool_search"].content
        assert "key = 'old'" in str(llm.requests[2])
        assert path.read_text() == "key = 'new'\n"
        agent.journal.end_turn()
        assert agent.journal.latest_turn().mutations[0].path == str(path)
    finally:
        await agent.close_tools()


async def test_direct_errors_and_preflight_prevent_partial_mutation(tmp_path: Path) -> None:
    llm = _RecordingLLM(
        [
            _reply("ws_edit", path="x", old="a", new=False),
            _reply("ws_read", path="../outside"),
            _exec_response(
                "bad", 'await self.ws.edit("x", "a", "b")\nawait self.ws.list(typo="*")'
            ),
            _exec_response("good", 'print(await self.ws.list(pattern="*"))'),
            _done_response(),
        ]
    )
    agent = _make_agent(tmp_path, llm)
    path = Path(agent.workspace_root) / "x"
    path.write_text("a")
    try:
        await agent.handle({"user_messages": ["try invalid arguments"]})
        results = {
            e.name: e.result for e in agent.event_manager.values() if isinstance(e, ToolCallEvent)
        }
        assert results["ws_edit"].result_status == ResultStatus.ERROR
        assert "new" in results["ws_edit"].content
        assert results["ws_read"].result_status == ResultStatus.ERROR
        outputs = {
            e.tool_call_id: e for e in agent.event_manager.values() if isinstance(e, PythonOutput)
        }
        assert "typo" in outputs["bad"].error
        assert "x" in outputs["good"].stdout
        assert path.read_text() == "a"
    finally:
        await agent.close_tools()


@pytest.mark.parametrize(
    "code, message",
    [
        ('await self.ws.edit("x", "a")', "missing"),
        ('await self.ws.replace("x", "a")', "requires replace"),
        ('await self.ws.list(pat="a", pattern="b")', "only one"),
        ("await self.ws.list(foo=True)", "unexpected"),
        ("await self.ws.read(33)", "expects str"),
        ("await self.ws.read([])", "expects str"),
        ("await self.ws.unknown()", "unavailable"),
        ("await self.ws.list(pattern='*', pat='*')", "only one"),
        ("task = self.ws.list(); await task", ""),
        ("await self.tools.list()", "synchronous"),
        ('self.ws.read("x")', "requires await"),
        ('print(self.ws.read("x"))', "requires await"),
        ("files = self.ws.list()", "requires await"),
        ('await self.ws.list(pat="*")', ""),
        ('await asyncio.gather(self.ws.read("a"), self.ws.read("b"))', ""),
        ('job = self.ws.read("a")\nprint(await job)', ""),
        ("await self.ws.list(**opts)", ""),
    ],
)
def test_cell_preflight(code: str, message: str) -> None:
    issue = workspace_contracts().preflight(code)
    if message:
        assert issue and message in issue
    else:
        assert not issue


def test_progressive_discovery_only_exposes_known_tools() -> None:
    catalog = workspace_contracts()
    matches = catalog.search("search")
    assert "ws.search" in matches and "Example:" not in matches
    assert "Example:" in catalog.search("ws.search")
    assert "Unknown" not in matches
    assert "No matching" in catalog.search("zzzzz")
    assert "_contracts" not in catalog.search("_contracts")


async def test_readonly_and_failed_batch_stop_before_edit(tmp_path: Path) -> None:
    from nooa.unifiedllm import FakeLLMClient

    from noah_code.agent import CodingAgent
    from noah_code.config import NoahCodeConfig
    from noah_code.workspace import Workspace

    path = tmp_path / "file.txt"
    path.write_text("old")
    edit = _reply("ws_edit", path="file.txt", old="old", new="new")
    responses = [edit, _done_response()]
    agent = CodingAgent(
        Workspace(root=tmp_path.resolve()),
        NoahCodeConfig(mode="plan", session_dir=tmp_path / "sessions"),
        llm=FakeLLMClient(responses),
        nested=True,
    )
    try:
        await agent.handle({"user_messages": ["Review file.txt"]})
        assert path.read_text() == "old"
        event = next(
            e
            for e in agent.event_manager.values()
            if isinstance(e, ToolCallEvent) and e.name == "ws_edit"
        )
        assert event.result.result_status == ResultStatus.ERROR
    finally:
        await agent.close_tools()

    batch = LLMResponse(
        parts=(*_reply("ws_read", path="missing.txt").parts, *edit.parts),
        finish_reason="tool_calls",
    )
    agent = _make_agent(tmp_path, _RecordingLLM([batch, _done_response()]), repo=tmp_path)
    try:
        await agent.handle({"user_messages": ["Try a batch"]})
        assert path.read_text() == "old"
        event = next(
            e
            for e in agent.event_manager.values()
            if isinstance(e, ToolCallEvent) and e.name == "ws_edit"
        )
        assert "Not executed" in event.result.content
    finally:
        await agent.close_tools()


async def test_direct_edits_invalidate_previous_python_verification(tmp_path: Path) -> None:
    import sys

    from nooa.events import Feedback

    check = f'await self.ws.run("{sys.executable} -m unittest")'
    llm = _RecordingLLM(
        [
            _exec_response("verify", check),
            _reply("ws_edit", file_path="x.txt", old_string="before", new_string="after"),
            _done_response("premature"),
            _exec_response("verify_again", check),
            _done_response("finished"),
        ]
    )
    agent = _make_agent(tmp_path, llm)
    path = Path(agent.workspace_root) / "x.txt"
    path.write_text("before")
    (path.parent / "test_value.py").write_text(
        "import unittest\nfrom pathlib import Path\n"
        "class ValueTest(unittest.TestCase):\n"
        "    def test_file(self):\n"
        "        self.assertTrue(Path('x.txt').is_file())\n"
    )
    try:
        await agent.handle({"user_messages": ["verify and edit"]})
        assert path.read_text() == "after"
        assert any(
            isinstance(e, Feedback) and "Completion deferred" in e.content and "stale" in e.content
            for e in agent.event_manager.values()
        )
        checks = await agent._coordinator.verification.snapshot()
        assert [row["state"] for row in checks] == ["stale", "passed"]
    finally:
        await agent.close_tools()


async def test_cancel_direct_read_finishes_activity_and_preserves_cancellation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    from noah_code.event_bridge import install_event_bridge
    from noah_code.events import HostEventKind

    async def cancel_read(**kwargs: Any) -> None:
        raise asyncio.CancelledError

    agent = _make_agent(tmp_path, _RecordingLLM([_reply("ws_read", path="app.py")]))
    emitted = []
    install_event_bridge(agent, emitted.append)
    monkeypatch.setattr(agent.ws, "read", cancel_read)
    try:
        with pytest.raises(asyncio.CancelledError):
            await agent.handle({"user_messages": ["read app.py"]})
        calls = [e for e in agent.event_manager.values() if isinstance(e, ToolCallEvent)]
        assert len(calls) == 1 and calls[0].result.result_status == ResultStatus.CANCELLED
        starts = [e for e in emitted if e.kind == HostEventKind.TOOL_START]
        finishes = [e for e in emitted if e.kind == HostEventKind.TOOL_FINISH]
        assert len(starts) == len(finishes) == 1
        assert starts[0].text == "Read app.py"
        assert finishes[0].meta["result_status"] == "cancelled"
    finally:
        await agent.close_tools()


def test_direct_schemas_match_broker_and_reject_conflicting_aliases() -> None:
    import inspect

    from pydantic import ValidationError

    from noah_code.direct_tools import provider_tools
    from noah_code.tool_contracts import ToolContracts
    from noah_code.tools.workspace_tools import WorkspaceTools

    exposed = provider_tools(readonly=True)
    assert {t.name for t in exposed} == DIRECT_TOOLS.keys() - {"ws_edit"}
    for entry in DIRECT_TOOLS.values():
        root, name = entry.path
        owner = WorkspaceTools if root == "ws" else ToolContracts
        parameters = inspect.signature(getattr(owner, name)).parameters
        extra = {"full"} if name == "read" else set()
        assert entry.model.model_fields.keys() == (parameters.keys() - {"self"}) | extra
        for key, field in entry.model.model_fields.items():
            if key in extra:
                assert field.default is False
                continue
            param = parameters[key]
            if field.is_required():
                assert param.default == inspect.Parameter.empty
            else:
                assert field.default == param.default
    with pytest.raises(ValidationError):
        DIRECT_TOOLS["ws_list"].model.model_validate({"pattern": "*.py", "pat": "*"})
    with pytest.raises(ValidationError):
        DIRECT_TOOLS["ws_edit"].model.model_validate({"path": "x", "old": "a"})


async def test_repeated_direct_reads_trigger_loop_guard_across_distinct_ids(tmp_path: Path) -> None:
    from nooa.events import LoopGuardTriggered

    calls = [
        LLMResponse(
            parts=(ToolCall(id=f"call-{i}", name="ws_list", arguments="{}"),),
            finish_reason="tool_calls",
        )
        for i in range(6)
    ]
    agent = _make_agent(tmp_path, _RecordingLLM([*calls, _done_response()]))
    try:
        await agent.handle({"user_messages": ["list files"]})
        assert any(isinstance(e, LoopGuardTriggered) for e in agent.event_manager.values())
    finally:
        await agent.close_tools()
