"""Structured lifecycle metadata emitted by the NOOA event bridge."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from noah_code.event_bridge import _describe_code_activity, install_event_bridge
from noah_code.events import HostEvent, HostEventKind


class FakeEventManager:
    def __init__(self) -> None:
        self.handlers = {}

    def on(self, event_type, handler):
        self.handlers[event_type] = handler
        return lambda: None


def test_event_bridge_correlates_tool_output_and_finish() -> None:
    manager = FakeEventManager()
    emitted: list[HostEvent] = []
    install_event_bridge(SimpleNamespace(event_manager=manager), emitted.append)

    manager.handlers["ToolCallEvent"](
        SimpleNamespace(
            id="event-1",
            tool_call_id="call-1",
            name="execute_python",
            arguments={"code": "print('hello')"},
            result=None,
        )
    )
    manager.handlers["PythonOutput"](
        SimpleNamespace(
            id="event-2",
            tool_call_id="call-1",
            execution_status=SimpleNamespace(value="complete"),
            error="",
            stdout="hello",
            stderr="",
        )
    )

    assert [event.kind for event in emitted] == [
        HostEventKind.TOOL_START,
        HostEventKind.SHELL_CHUNK,
        HostEventKind.TOOL_FINISH,
    ]
    assert {event.meta["activity_id"] for event in emitted} == {"call-1"}
    assert emitted[-1].meta["result_status"] == "complete"
    assert "execute_python" not in emitted[0].text


def test_event_bridge_forwards_safe_lifecycle_telemetry() -> None:
    class Recorder:
        def __init__(self) -> None:
            self.calls: list[tuple[str, tuple[object, ...]]] = []

        def __getattr__(self, name: str):
            return lambda *args: self.calls.append((name, args))

    manager = FakeEventManager()
    telemetry = Recorder()
    install_event_bridge(
        SimpleNamespace(event_manager=manager),
        lambda _event: None,
        telemetry=telemetry,
    )
    llm_event = SimpleNamespace(generation_id="generation-1", turn_number=1)

    manager.handlers["LLMCallStart"](llm_event)
    manager.handlers["LLMCallEnd"](
        SimpleNamespace(**vars(llm_event), success=True, exception_type=None)
    )
    manager.handlers["LLMResponse"](SimpleNamespace(**vars(llm_event), model_name="openai/test"))
    manager.handlers["ToolCallEvent"](
        SimpleNamespace(
            id="event-1",
            tool_call_id="call-1",
            name="execute_python",
            arguments={"code": "private generated code"},
            result=None,
        )
    )
    manager.handlers["PythonOutput"](
        SimpleNamespace(
            id="event-2",
            tool_call_id="call-1",
            execution_status=SimpleNamespace(value="complete"),
            error="",
            stdout="private output",
            stderr="",
        )
    )

    names = [name for name, _args in telemetry.calls]
    assert names == ["llm_start", "llm_end", "llm_complete", "tool_start", "tool_finish"]
    flattened = repr(telemetry.calls)
    assert "private generated code" not in flattened
    assert "private output" not in flattened


def test_code_activity_labels_describe_intent_not_framework_internals() -> None:
    assert _describe_code_activity('files = await self.ws.list("**/*.py")') == "Glob **/*.py"
    assert _describe_code_activity('await self.ws.run("pytest -q")') == "Bash pytest -q"
    assert _describe_code_activity('self.message("Done")') == "Preparing response"


def test_code_activity_labels_include_read_and_write_paths() -> None:
    assert (
        _describe_code_activity('text = await self.ws.read("src/parser.py")')
        == "Read src/parser.py"
    )
    assert (
        _describe_code_activity('await self.ws.write("src/parser.py", text)')
        == "Write src/parser.py"
    )
    assert (
        _describe_code_activity(
            'await self.ws.read("src/a.py")\nawait self.ws.read("src/b.py")\n'
            'await self.ws.read("src/c.py")'
        )
        == "Read src/a.py, src/b.py +1"
    )
    assert (
        _describe_code_activity(
            'old = await self.ws.read("src/a.py")\nawait self.ws.write("src/b.py", old)'
        )
        == "Read src/a.py · Write src/b.py"
    )
    assert (
        _describe_code_activity('await self.ws.replace("src/host.py", old, new)')
        == "Edit src/host.py"
    )


def test_code_activity_labels_cover_git_web_task_and_shell() -> None:
    assert _describe_code_activity("await self.git.status()") == "Git status"
    assert (
        _describe_code_activity('page = await self.web.fetch("https://docs.python.org/3/library/")')
        == "Fetch docs.python.org/3/library"
    )
    assert (
        _describe_code_activity('hits = await self.web.search("asyncio run")')
        == "Search asyncio run"
    )
    assert _describe_code_activity('await self.task.run("explore", "find auth")') == "Task explore"
    assert (
        _describe_code_activity('await self.filesystem.read_file({"path": "README.md"})')
        == "MCP filesystem.read_file"
    )


def test_tool_start_carries_bounded_action_detail() -> None:
    manager = FakeEventManager()
    emitted: list[HostEvent] = []
    install_event_bridge(SimpleNamespace(event_manager=manager), emitted.append)

    code = "text = await self.ws.read('src/a.py')\nprint(text)"
    manager.handlers["ToolCallEvent"](
        SimpleNamespace(
            id="event-1",
            tool_call_id="call-1",
            name="execute_python",
            arguments={"code": code},
            result=None,
        )
    )
    assert emitted[0].meta["detail"] == code

    manager.handlers["ToolCallEvent"](
        SimpleNamespace(
            id="event-2",
            tool_call_id="call-2",
            name="ws_run",
            arguments={"command": "pytest -q", "timeout": 60},
            result=None,
        )
    )
    detail = emitted[1].meta["detail"]
    assert "command: pytest -q" in detail
    assert "timeout: 60" in detail


def test_reasoning_events_forward_to_ui() -> None:
    manager = FakeEventManager()
    emitted: list[HostEvent] = []
    install_event_bridge(SimpleNamespace(event_manager=manager), emitted.append)

    manager.handlers["Reasoning"](SimpleNamespace(content="Inspect the parser module first"))
    assert len(emitted) == 1
    assert emitted[0].kind == HostEventKind.REASONING
    assert "parser" in emitted[0].text

    manager.handlers["Reasoning"](SimpleNamespace(content="   "))
    assert len(emitted) == 1


def test_code_activity_supports_worktree_task_verbs_and_ignores_multiline_strings() -> None:
    assert _describe_code_activity('await self.task.diff("wt-1")') == "Task diff"
    assert _describe_code_activity('await self.task.apply("wt-1")') == "Task apply"
    assert _describe_code_activity('await self.task.cleanup("wt-1")') == "Task cleanup"

    code_with_docstring_example = (
        'await self.ws.write("docs/guide.md", """\n'
        'Example:\n'
        'await self.ws.run("rm -rf /")\n'
        'await self.git.commit("fake")\n'
        '""")'
    )
    label = _describe_code_activity(code_with_docstring_example)
    assert label == "Write docs/guide.md"
    assert "Bash" not in label
    assert "Git" not in label

    huge_code = 'await self.ws.read("src/main.py")\n' + ("# padding\n" * 4000)
    assert _describe_code_activity(huge_code) == "Read src/main.py"


@pytest.mark.asyncio
async def test_event_bridge_attaches_compact_edit_diff_metadata_on_tool_finish(tmp_path) -> None:
    from test_workspace_tools import _make_ws

    (tmp_path / "app.py").write_text("value = 1\nkeep = True\n")
    (tmp_path / "other.py").write_text("name = 'old'\n")
    ws = _make_ws(tmp_path, auto=True)
    manager = FakeEventManager()
    emitted: list[HostEvent] = []
    agent = SimpleNamespace(event_manager=manager, ws=ws, _journal=ws._journal)
    install_event_bridge(agent, emitted.append)

    try:
        # 1. Single-file edit via execute_python attaches diff_path, edit_diff, added/removed counts.
        manager.handlers["ToolCallEvent"](
            SimpleNamespace(
                id="e1",
                tool_call_id="call-edit",
                name="execute_python",
                arguments={"code": "await self.ws.edit('app.py', 'value = 1', 'value = 2')"},
                result=None,
            )
        )
        await ws.edit("app.py", "value = 1", "value = 2")
        manager.handlers["PythonOutput"](
            SimpleNamespace(
                id="e2",
                tool_call_id="call-edit",
                execution_status=SimpleNamespace(value="complete"),
                error="",
                stdout="Edited app.py",
                stderr="",
            )
        )
        finish = [ev for ev in emitted if ev.kind == HostEventKind.TOOL_FINISH][-1]
        assert finish.meta["diff_path"] == "app.py"
        assert finish.meta["added_lines"] == 1
        assert finish.meta["removed_lines"] == 1
        assert "-value = 1" in finish.meta["edit_diff"]
        assert "+value = 2" in finish.meta["edit_diff"]

        # 2. Multi-file apply_patch attaches combined counts plus diff_paths / edit_diffs.
        emitted.clear()
        manager.handlers["ToolCallEvent"](
            SimpleNamespace(
                id="e3",
                tool_call_id="call-patch",
                name="execute_python",
                arguments={"code": "await self.ws.apply_patch(...)"},
                result=None,
            )
        )
        await ws.apply_patch(
            [
                {"path": "app.py", "old": "value = 2", "new": "value = 3\nextra = 4"},
                {"path": "other.py", "old": "name = 'old'", "new": "name = 'new'"},
            ]
        )
        manager.handlers["PythonOutput"](
            SimpleNamespace(
                id="e4",
                tool_call_id="call-patch",
                execution_status=SimpleNamespace(value="complete"),
                error="",
                stdout="Applied atomic patch",
                stderr="",
            )
        )
        patch_finish = [ev for ev in emitted if ev.kind == HostEventKind.TOOL_FINISH][-1]
        assert patch_finish.meta["diff_path"] == "app.py"
        assert patch_finish.meta["diff_paths"] == ["app.py", "other.py"]
        assert patch_finish.meta["added_lines"] == 3
        assert patch_finish.meta["removed_lines"] == 2
        assert len(patch_finish.meta["edit_diffs"]) == 2

        # 3. Read-only tool call emits NO edit_diff metadata keys.
        emitted.clear()
        manager.handlers["ToolCallEvent"](
            SimpleNamespace(
                id="e5",
                tool_call_id="call-read",
                name="execute_python",
                arguments={"code": "await self.ws.read('app.py')"},
                result=None,
            )
        )
        await ws.read("app.py")
        manager.handlers["PythonOutput"](
            SimpleNamespace(
                id="e6",
                tool_call_id="call-read",
                execution_status=SimpleNamespace(value="complete"),
                error="",
                stdout="value = 3",
                stderr="",
            )
        )
        read_finish = [ev for ev in emitted if ev.kind == HostEventKind.TOOL_FINISH][-1]
        assert "edit_diff" not in read_finish.meta
        assert "diff_path" not in read_finish.meta

        # 4. Large write diff is bounded so event metadata stays compact.
        emitted.clear()
        manager.handlers["ToolCallEvent"](
            SimpleNamespace(
                id="e7",
                tool_call_id="call-big",
                name="execute_python",
                arguments={"code": "await self.ws.write_file('big.txt', ...)"},
                result=None,
            )
        )
        await ws.write_file("big.txt", "\n".join(f"line {i}" for i in range(200)) + "\n")
        manager.handlers["PythonOutput"](
            SimpleNamespace(
                id="e8",
                tool_call_id="call-big",
                execution_status=SimpleNamespace(value="complete"),
                error="",
                stdout="Created big.txt",
                stderr="",
            )
        )
        big_finish = [ev for ev in emitted if ev.kind == HostEventKind.TOOL_FINISH][-1]
        assert big_finish.meta["diff_path"] == "big.txt"
        assert big_finish.meta["added_lines"] == 200
        assert len(big_finish.meta["edit_diff"]) <= 4_000
        assert "more diff lines" in big_finish.meta["edit_diff"]

        # 5. Direct non-Python edit tool call also extracts compact diff metadata.
        emitted.clear()
        manager.handlers["ToolCallEvent"](
            SimpleNamespace(
                id="e9",
                tool_call_id="call-direct",
                name="ws_edit",
                arguments={"path": "direct.py"},
                result=None,
            )
        )
        manager.handlers["ToolCallEvent"](
            SimpleNamespace(
                id="e10",
                tool_call_id="call-direct",
                name="ws_edit",
                arguments={"path": "direct.py"},
                result={
                    "status": "success",
                    "path": "direct.py",
                    "diff": "--- a/direct.py\n+++ b/direct.py\n@@ -1 +1 @@\n-old\n+new",
                },
            )
        )
        direct_finish = [ev for ev in emitted if ev.kind == HostEventKind.TOOL_FINISH][-1]
        assert direct_finish.meta["diff_path"] == "direct.py"
        assert direct_finish.meta["added_lines"] == 1
        assert direct_finish.meta["removed_lines"] == 1
    finally:
        await ws.close()


def test_visual_action_labels_omit_typed_values():
    assert _describe_code_activity('await self.computer.type_text("sample")') == "Computer type text"
    assert _describe_code_activity('await self.browse.fill("e2", "sample")') == "Browser fill"


def test_python_error_shows_exception_after_long_traceback_and_before_hint() -> None:
    manager = FakeEventManager()
    emitted: list[HostEvent] = []
    install_event_bridge(SimpleNamespace(event_manager=manager), emitted.append)
    failure = "TypeError: WorkspaceTools.list() got an unexpected keyword argument 'pat'"
    traceback = "Traceback (most recent call last):\n" + ("  frame\n" * 750)
    manager.handlers["PythonOutput"](
        SimpleNamespace(
            tool_call_id="failed-cell",
            execution_status=SimpleNamespace(value="error"),
            error=traceback + "api_key=hidden-value\n" + failure + "\nHint: use pattern=",
        )
    )
    finish = emitted[-1]
    assert finish.kind == HostEventKind.TOOL_FINISH
    assert finish.text == f"error · {failure}"
    detail = finish.meta["error_detail"]
    assert len(detail) <= 4010
    assert failure in detail and "Hint: use pattern=" in detail
    assert "hidden-value" not in detail
    assert _describe_code_activity('files = await self.ws.list(pat="*")') == "Glob *"
