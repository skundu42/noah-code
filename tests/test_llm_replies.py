"""Plain-text CodeAct replies should become visible answers."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from nooa.llm_types import AssistantReasoning, AssistantText
from nooa.unifiedllm import FakeLLMClient, LLMResponse, ToolCall

from noah_code.config import load_config
from noah_code.event_bridge import install_event_bridge
from noah_code.events import HostEvent
from noah_code.host import AgentHost
from noah_code.llm_replies import (
    ConversationalReplyLLM,
    coerce_text_only_response,
    translate_tool_call_to_python,
)
from noah_code.sessions import SessionStore
from noah_code.workspace import Workspace


def _text_only(text: str) -> LLMResponse:
    return LLMResponse(
        raw_response=None,
        content=text,
        tool_calls=[],
        finish_reason="stop",
        usage=None,
    )


def test_coerce_text_only_becomes_message_and_done() -> None:
    coerced = coerce_text_only_response(_text_only("I can edit files, run tests, and answer questions."))
    assert coerced.finish_reason == "tool_calls"
    assert coerced.tool_calls
    assert coerced.tool_calls[0].name == "execute_python"
    code = json.loads(coerced.tool_calls[0].arguments)["code"]
    assert "self.message(" in code
    assert "I can edit files" in code
    assert "return_result(Done(" in code


def test_coerce_leaves_real_tool_calls_alone() -> None:
    original = LLMResponse(
        raw_response=None,
        content="",
        tool_calls=[ToolCall(id="1", name="return_result", arguments='{"explanation":"ok"}')],
        finish_reason="tool_calls",
        usage=None,
    )
    assert coerce_text_only_response(original) is original


def test_wrapper_skips_coercion_inside_summary_fork() -> None:
    from nooa.agents.summarization import _in_summary_fork

    class Inner(FakeLLMClient):
        pass

    original = _text_only("Summary text")
    wrapper = ConversationalReplyLLM(Inner([original]))
    tools = [SimpleNamespace(name="execute_python")]
    token = _in_summary_fork.set(True)
    try:
        response = wrapper.call([], tools=tools)
    finally:
        _in_summary_fork.reset(token)
    assert response is original


def test_coerce_preserves_reasoning_parts() -> None:
    with_text = LLMResponse(
        parts=(
            AssistantReasoning(text="brief thought", native={"id": "r1"}),
            AssistantText(text="Final answer."),
        ),
        finish_reason="stop",
    )
    coerced = coerce_text_only_response(with_text)
    assert coerced.reasoning == "brief thought"
    assert isinstance(coerced.parts[0], AssistantReasoning)
    assert dict(coerced.parts[0].native) == {"id": "r1"}


@pytest.mark.parametrize("finish_reason", ["length", "content_filter", None])
def test_coerce_does_not_finish_incomplete_responses(finish_reason: str | None) -> None:
    original = _text_only("The first part of the answer is")
    original.finish_reason = finish_reason
    assert coerce_text_only_response(original) is original


def test_protocol_text_only_errors_stay_off_the_transcript() -> None:
    manager = SimpleNamespace(handlers={})

    def on(event_type, handler):
        manager.handlers[event_type] = handler
        return lambda: None

    manager.on = on
    emitted: list[HostEvent] = []
    install_event_bridge(SimpleNamespace(event_manager=manager), emitted.append)
    manager.handlers["Error"](
        SimpleNamespace(
            content=(
                "Your last reply was plain text with no tool call, so it was "
                "dropped — a bare message cannot end the turn or run code."
            )
        )
    )
    manager.handlers["Error"](SimpleNamespace(content="sandbox denied network"))
    assert [event.text for event in emitted] == ["sandbox denied network"]


@pytest.mark.asyncio
@pytest.mark.parametrize("truncated_replies", [0, 1, 3])
async def test_plain_text_reply_answers_conversational_query(
    tmp_path: Path, truncated_replies: int
) -> None:
    workspace = Workspace(root=tmp_path.resolve())
    config = load_config(
        workspace.root,
        cli_overrides={
            "session_dir": str(tmp_path / "sessions"),
            "auto_approve": True,
            "unsafe_inprocess_code_execution": True,
        },
    )
    responses = [_text_only("I can inspect repos, edit code, and answer questions.")]
    for _ in range(truncated_replies):
        partial = _text_only("The first part of the answer is")
        partial.finish_reason = "length"
        responses.insert(0, partial)
    llm = FakeLLMClient(scripted_responses=responses)
    events: list[HostEvent] = []

    class Capture:
        def render(self, event: HostEvent) -> None:
            events.append(event)

        async def ask_approval(self, _request):
            from noah_code.approvals import ApprovalChoice

            return ApprovalChoice.ONCE

        async def ask_questions(self, prompts):
            from noah_code.tools.question_tools import QuestionAnswer

            return QuestionAnswer(selections=[prompts[0].options[0]], custom="")

        async def prompt(self, _status: str) -> str | None:
            return None

        def set_status(self, _text: str) -> None:
            return None

        def set_busy(self, _busy: bool) -> None:
            return None

    host = AgentHost(
        workspace,
        config,
        llm=llm,
        store=SessionStore(config.session_dir),
        ui=Capture(),
    )
    result = await host.run_once("what can you do?")
    texts = "\n".join(event.text for event in events)
    if truncated_replies == 3:
        assert result.exit_code != 0
        assert "I can inspect repos" not in texts
        assert llm.call_count == 3
        return
    assert result.exit_code == 0
    assert "I can inspect repos" in texts
    assert "plain text with no tool call" not in texts
    assert llm.call_count == truncated_replies + 1


# ---------------------------------------------------------------------------
# Weak / local / non-FC model recovery: fenced Python & pseudo-tool JSON/XML
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "snippet",
    [
        'print((await self.ws.read("src/app.py")).text)',
        "print(await self.git.status())",
        "print(await self.proc.status())",
        "print(await self.processes.status())",
        'print(await self.lsp.diagnostics("src/app.py"))',
        'print(await self.web.fetch("https://example.com"))',
        'print(await self.task.run("explore", "inspect repo"))',
        'print(self.tools.help("ws"))',
        'return_result(Done(explanation="finished"))',
    ],
)
def test_coerce_extracts_fenced_agent_python_blocks(snippet: str) -> None:
    text = f"Let me inspect that next:\n```python\n{snippet}\n```"
    coerced = coerce_text_only_response(_text_only(text))
    assert coerced.finish_reason == "tool_calls"
    assert len(coerced.tool_calls) == 1
    assert coerced.tool_calls[0].name == "execute_python"
    code = json.loads(coerced.tool_calls[0].arguments)["code"]
    assert code == snippet
    # Must NOT auto-wrap tool invocations into conversational Done.
    if "return_result(" not in snippet:
        assert "return_result(Done(" not in code


def test_coerce_preserves_conversational_done_for_illustrative_code_and_plain_json() -> None:
    samples = [
        "Here is how to read a file in Python:\n```python\nwith open('a.txt') as f:\n    print(f.read())\n```",
        "Use a helper class like this:\n```python\nclass Socket:\n    def send(self):\n        return self.ws.send('hi')\n```",
        'Comments alone are not calls:\n```python\n# await self.ws.read("a.py")\nx = "self.ws.read(\'a.py\')"\n```',
        'Package metadata:\n```json\n{"name": "noah-code", "version": "2.2.0"}\n```',
        'Unknown JSON envelope:\n```json\n{"name": "nonexistent_tool", "arguments": {"x": 1}}\n```',
        "You can inspect files with `await self.ws.read('a.py')`.",
    ]
    for sample in samples:
        coerced = coerce_text_only_response(_text_only(sample))
        assert coerced.finish_reason == "tool_calls"
        assert len(coerced.tool_calls) == 1
        code = json.loads(coerced.tool_calls[0].arguments)["code"]
        assert "self.message(" in code
        assert "return_result(Done(" in code


@pytest.mark.parametrize(
    ("text", "expected_fragment"),
    [
        (
            '<tool_call>{"name": "read_file", "arguments": {"path": "app.py"}}</tool_call>',
            "await self.ws.read(path='app.py')",
        ),
        (
            '<tool_call>\n<function=edit_file>\n<parameter=path>app.py</parameter>\n'
            "<parameter=old_string>return 1</parameter>\n<parameter=new_string>return 2</parameter>\n"
            "</function>\n</tool_call>",
            "await self.ws.edit(path='app.py', old='return 1', new='return 2')",
        ),
        (
            '<function_calls><invoke name="bash"><parameter name="command">pytest -q</parameter>'
            "</invoke></function_calls>",
            "await self.ws.run(command='pytest -q')",
        ),
        (
            "<write_file><path>notes.txt</path><content>hello\n</content></write_file>",
            "await self.ws.write(path='notes.txt', content='hello')",
        ),
        (
            '```json\n{"name": "grep", "arguments": {"pattern": "TODO", "path": "src"}}\n```',
            "await self.ws.search(pattern='TODO', path='src')",
        ),
        (
            'Let me list files.\n{"tool": "glob", "args": {"pattern": "**/*.py"}}',
            "await self.ws.list(pattern='**/*.py')",
        ),
        (
            '```json\n{"name": "ws.read", "arguments": {"file_path": "README.md", "offset": 10, "limit": 20}}\n```',
            "await self.ws.read(path='README.md', lines=(10, 29))",
        ),
        (
            "<execute_python>print(await self.git.status())</execute_python>",
            "print(await self.git.status())",
        ),
    ],
)
def test_coerce_translates_pseudo_tool_json_and_xml(text: str, expected_fragment: str) -> None:
    coerced = coerce_text_only_response(_text_only(text))
    assert coerced.finish_reason == "tool_calls"
    assert coerced.tool_calls
    assert coerced.tool_calls[0].name == "execute_python"
    code = json.loads(coerced.tool_calls[0].arguments)["code"]
    assert expected_fragment in code
    assert "return_result(Done(" not in code


def test_coerce_does_not_misparsed_json_inside_python_fence() -> None:
    text = (
        "```python\n"
        'sample = {"name": "read_file", "arguments": {"path": "x.py"}}\n'
        'print(await self.ws.write("sample.json", str(sample)))\n'
        "```"
    )
    coerced = coerce_text_only_response(_text_only(text))
    code = json.loads(coerced.tool_calls[0].arguments)["code"]
    assert "await self.ws.write(" in code
    assert "await self.ws.read(" not in code


def test_translate_tool_call_to_python_handles_nested_skills_and_rejects_private() -> None:
    assert "await self.ws.read(path='a.py')" in (
        translate_tool_call_to_python("ws_read", {"file_path": "a.py"}) or ""
    )
    assert "await self.ws.edit(path='a.py', old='x', new='y')" in (
        translate_tool_call_to_python("edit_file", {"path": "a.py", "old_string": "x", "new_string": "y"})
        or ""
    )
    assert "await self.ws.apply_patch(changes=" in (
        translate_tool_call_to_python(
            "apply_patch", {"changes": [{"path": "a.py", "old": "1", "new": "2"}]}
        )
        or ""
    )
    assert "await self.ws.apply_unified_diff(diff_text=" in (
        translate_tool_call_to_python(
            "apply_patch", {"diff": "--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-1\n+2\n"}
        )
        or ""
    )
    assert "await self.processes.status()" in (
        translate_tool_call_to_python("proc.status", {}) or ""
    )
    assert "self.tools.help(name='ws')" in (
        translate_tool_call_to_python("tools.help", {"name": "ws"}) or ""
    )
    # Private / internal / host methods must never be translated.
    for blocked in ("set_mode", "close_tools", "_active_plan", "ws._private", "os.system", "eval"):
        assert translate_tool_call_to_python(blocked, {"x": 1}) is None


@pytest.mark.asyncio
async def test_non_fc_model_executes_fenced_python_and_pseudo_xml_end_to_end(
    tmp_path: Path,
) -> None:
    from nooa.interactive import Done

    from noah_code.agent import CodingAgent

    (tmp_path / "app.py").write_text("def value() -> int:\n    return 1\n")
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
    # Simulate a local/non-FC model emitting fenced Python, then XML tool call, then plain prose.
    model = FakeLLMClient(
        scripted_responses=[
            _text_only('Let me inspect app.py:\n```python\nprint((await self.ws.read("app.py")).text)\n```'),
            _text_only(
                '<tool_call>{"name": "edit_file", "arguments": '
                '{"path": "app.py", "old_string": "return 1", "new_string": "return 2"}}</tool_call>'
            ),
            _text_only("Updated app.py so value() returns 2."),
        ]
    )
    agent = CodingAgent(workspace, config, llm=model)
    try:
        result = await agent.handle({"user_messages": ["Change return 1 to return 2 in app.py"]})
    finally:
        await agent.close_tools()
    assert isinstance(result, Done)
    assert (tmp_path / "app.py").read_text() == "def value() -> int:\n    return 2\n"
    assert model.call_count == 3


@pytest.mark.asyncio
async def test_native_claude_and_nested_skill_tool_calls_translate_in_codeact(
    tmp_path: Path,
) -> None:
    from nooa.interactive import Done

    from noah_code.agent import CodingAgent

    (tmp_path / "hello.py").write_text("GREETING = 'old'\n")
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
    model = FakeLLMClient(
        scripted_responses=[
            LLMResponse(
                content="",
                tool_calls=[
                    ToolCall(
                        id="tc-read",
                        name="ws_read",
                        arguments=json.dumps({"file_path": "hello.py"}),
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                content="",
                tool_calls=[
                    ToolCall(
                        id="tc-edit",
                        name="edit_file",
                        arguments=json.dumps(
                            {
                                "file_path": "hello.py",
                                "old_string": "GREETING = 'old'",
                                "new_string": "GREETING = 'new'",
                            }
                        ),
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(
                content="",
                tool_calls=[
                    ToolCall(
                        id="tc-done",
                        name="return_result",
                        arguments=json.dumps({"explanation": "updated greeting"}),
                    )
                ],
                finish_reason="tool_calls",
            ),
        ]
    )
    agent = CodingAgent(workspace, config, llm=model)
    try:
        result = await agent.handle({"user_messages": ["Update GREETING in hello.py"]})
    finally:
        await agent.close_tools()
    assert isinstance(result, Done)
    assert (tmp_path / "hello.py").read_text() == "GREETING = 'new'\n"


@pytest.mark.asyncio
async def test_conversational_wrapper_preserves_length_for_native_codeact_continuation(
    tmp_path: Path,
) -> None:
    from nooa.events import Feedback
    from nooa.interactive import Done
    from nooa.strategies.codeact import LENGTH_CONTINUATION_NUDGE

    from noah_code.agent import CodingAgent

    partial = LLMResponse(
        raw_response=None,
        content="Partial analysis cut off at output limit.",
        tool_calls=[],
        finish_reason="length",
        usage=None,
    )
    wrapper = ConversationalReplyLLM(FakeLLMClient([partial]))
    tools = [SimpleNamespace(name="execute_python")]
    coerced = await wrapper.acall([], tools=tools)
    # Non-empty truncated prose preserves finish_reason="length" for NOOA 0.0.13 auto-continuation.
    assert coerced.finish_reason == "length"
    assert "Partial analysis cut off at output limit." in coerced.content

    cut_off_tool = LLMResponse(
        raw_response=None,
        content="",
        tool_calls=[ToolCall(id="tc-cut", name="execute_python", arguments='{"code": "x = 1')],
        finish_reason="length",
        usage=None,
    )
    tool_wrapper = ConversationalReplyLLM(FakeLLMClient([cut_off_tool]))
    coerced_tool = await tool_wrapper.acall([], tools=tools)
    assert coerced_tool.finish_reason == "length"

    # End-to-end: NOOA 0.0.13's CodeActStrategy emits LENGTH_CONTINUATION_NUDGE and continues.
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
    model = FakeLLMClient(
        scripted_responses=[
            partial,
            LLMResponse(
                raw_response=None,
                content="",
                tool_calls=[
                    ToolCall(
                        id="tc-done",
                        name="return_result",
                        arguments=json.dumps({"explanation": "continued natively"}),
                    )
                ],
                finish_reason="tool_calls",
                usage=None,
            ),
        ]
    )
    agent = CodingAgent(workspace, config, llm=model)
    try:
        result = await agent.handle({"user_messages": ["Analyze and finish"]})
        events = agent.event_manager.values()
    finally:
        await agent.close_tools()
    assert isinstance(result, Done)
    assert model.call_count == 2
    feedbacks = [ev for ev in events if isinstance(ev, Feedback)]
    assert any(LENGTH_CONTINUATION_NUDGE in str(ev.content) for ev in feedbacks)


def test_web_and_visual_tool_arguments_survive_translation():
    from noah_code.llm_replies import translate_tool_call_to_python

    code = translate_tool_call_to_python("web_search", {"q": "asyncio", "source": "issues", "limit": 2})
    assert code and "source=" in code and "issues" in code and "limit=2" in code
    for group in ("browse", "computer"):
        code = translate_tool_call_to_python(f"{group}.screenshot", {})
        assert code == f"show(await self.{group}.screenshot())"


@pytest.mark.parametrize(
    "tool, arguments, expected",
    [
        ("ws.list", {"pat": "*.py"}, "await self.ws.list(pattern='*.py')"),
        ("glob", {"pat": "*.py"}, "await self.ws.list(pattern='*.py')"),
        ("ws_search", {"pat": "foo"}, "await self.ws.search(pattern='foo')"),
        ("proc.start", {"cmd": "pwd"}, "await self.processes.start(command='pwd')"),
        ("skills.activate", {"names": ["review"]}, "self.skills.activate(patterns=['review'])"),
        ("ws.apply_unified_diff", {"diff": "abc"}, "self.ws.apply_unified_diff(diff_text='abc')"),
        ("ws.replace", {"path": "a", "old": "x", "new": ""}, "self.ws.edit(path='a', old='x', new='')"),
        ("return_result", {"result": {"message": "answer", "explanation": "done"}}, "self.message('answer')"),
    ],
)
def test_translate_tool_aliases(tool, arguments, expected) -> None:
    assert expected in (translate_tool_call_to_python(tool, arguments) or "")


def test_grep_translation_preserves_filters_and_surfaces_errors() -> None:
    options = dict(glob="*.py", regex=False, context_lines=2, case_sensitive=True, files_only=True)
    code = translate_tool_call_to_python("grep", {"pattern": "x", **options})
    assert code and "result.stderr" in code
    for key, value in options.items():
        assert f"{key}={value!r}" in code
