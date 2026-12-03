from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from nooa.llm_types import LLMUsage
from pydantic import BaseModel

from noah_code import codex_client, codex_rpc
from noah_code.codex_client import CodexClient, _prepare_messages
from noah_code.codex_rpc import CodexAppServer, CodexError
from noah_code.model_streaming import model_stream


def event(method, **params):
    return {"method": method, "params": {"threadId": "thread", "turnId": "turn", **params}}


class Server:
    def __init__(self, events):
        self.events = list(events)
        self.requests = []
        self.closed = False
        self.cwd = "/isolated-empty-directory"
        self.instructions = []
        self.account_type = "chatgpt"

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        self.closed = True

    async def request(self, method, params, **kwargs):
        self.requests.append((method, params))
        if method == "account/read":
            return {"account": {"type": self.account_type}}
        if method == "thread/start":
            return {
                "thread": {"id": "thread"},
                "model": params["model"],
                "instructionSources": self.instructions,
            }
        if method == "turn/start":
            return {"turn": {"id": "turn"}}
        return {}

    async def next_notification(self, **kwargs):
        if not self.events:
            await asyncio.Event().wait()
        return self.events.pop(0)


def tool():
    return SimpleNamespace(
        name="execute_python",
        description="Run Noah Python tools",
        get_parameter_schema=lambda: {"type": "object", "properties": {"code": {"type": "string"}}},
    )


@pytest.mark.asyncio
async def test_text_stream_usage_and_isolation(monkeypatch):
    server = Server(
        [
            event("item/agentMessage/delta", delta="Hello"),
            event(
                "thread/tokenUsage/updated",
                tokenUsage={
                    "total": {
                        "inputTokens": 20,
                        "outputTokens": 5,
                        "totalTokens": 25,
                        "cachedInputTokens": 10,
                        "reasoningOutputTokens": 2,
                    },
                    "modelContextWindow": 100_000,
                },
            ),
            event(
                "item/completed", item={"type": "agentMessage", "id": "message", "text": "Hello"}
            ),
            event("turn/completed", turn={"id": "turn", "status": "completed", "items": []}),
        ]
    )
    monkeypatch.setattr(codex_client, "CodexAppServer", lambda: server)
    events = []
    client = CodexClient("codex/test", reasoning_effort="high")
    with model_stream(events.append):
        result = await client.acall(
            [{"role": "system", "content": "Noah system"}, {"role": "user", "content": "Hi"}]
        )
    assert result.content == "Hello"
    assert result.usage == LLMUsage(
        input_tokens=20,
        output_tokens=5,
        total_tokens=25,
        cached_input_tokens=10,
        reasoning_tokens=2,
    )
    assert client.context_window == 100_000
    assert not server.closed
    await client.aclose()
    assert server.closed
    assert [value.kind for value in events] == ["start", "text", "finish"]
    requests = dict(server.requests)
    assert requests["thread/start"]["baseInstructions"] == "Noah system"
    assert requests["thread/start"]["environments"] == []
    assert requests["thread/start"]["runtimeWorkspaceRoots"] == []
    assert requests["thread/start"]["ephemeral"] is True
    assert requests["thread/start"]["sandbox"] == "read-only"
    assert requests["thread/start"]["approvalPolicy"] == "never"
    assert requests["turn/start"]["environments"] == []
    assert requests["turn/start"]["effort"] == "high"
    assert requests["turn/start"]["input"] == [{"type": "text", "text": "Hi"}]


@pytest.mark.asyncio
async def test_tool_call_returns_to_noah_without_executing_and_history_round_trips(monkeypatch):
    call = event(
        "item/tool/call", tool="execute_python", callId="call-1", arguments={"code": "print(1)"}
    )
    call["id"] = 42
    server = Server([call])
    monkeypatch.setattr(codex_client, "CodexAppServer", lambda: server)
    client = CodexClient("codex/test")
    result = await client.acall(
        [{"role": "user", "content": "Do it"}], tools=[tool()]
    )
    assert result.finish_reason == "tool_calls"
    assert result.tool_calls[0].name == "execute_python"
    assert json.loads(result.tool_calls[0].arguments) == {"code": "print(1)"}
    assert result.usage is None
    assert not server.closed
    await client.aclose()
    assert server.closed
    _, history, continuation = _prepare_messages(
        [
            {"role": "user", "content": "Do it"},
            dict(result),
            {"role": "tool", "tool_call_id": "call-1", "content": "1"},
        ]
    )
    assert history[-2:] == [
        {
            "type": "function_call",
            "call_id": "call-1",
            "name": "execute_python",
            "arguments": '{"code": "print(1)"}',
        },
        {"type": "function_call_output", "call_id": "call-1", "output": "1"},
    ]
    assert continuation[0]["type"] == "text"
    assert dict(server.requests)["thread/start"]["dynamicTools"][0]["name"] == "execute_python"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "notification",
    [
        event("item/started", item={"type": "commandExecution"}),
        event("item/tool/call", tool="unregistered", callId="call-1", arguments={}),
        event(
            "item/tool/call",
            tool="execute_python",
            namespace="external",
            callId="call-1",
            arguments={},
        ),
    ],
)
async def test_unexpected_execution_is_rejected(monkeypatch, notification):
    server = Server([notification])
    monkeypatch.setattr(codex_client, "CodexAppServer", lambda: server)
    with pytest.raises(CodexError):
        await CodexClient("codex/test").acall([], tools=[tool()])
    assert server.closed


@pytest.mark.asyncio
@pytest.mark.parametrize("wrong_account", [True, False])
async def test_api_key_account_or_loaded_instructions_cannot_reach_inference(
    monkeypatch, wrong_account
):
    server = Server([])
    if wrong_account:
        server.account_type = "apiKey"
    else:
        server.instructions = ["/unexpected/AGENTS.md"]
    monkeypatch.setattr(codex_client, "CodexAppServer", lambda: server)
    with pytest.raises(CodexError):
        await CodexClient("codex/test").acall([])
    assert "turn/start" not in dict(server.requests)
    assert server.closed


@pytest.mark.asyncio
async def test_structured_output_and_cancellation(monkeypatch):
    class Answer(BaseModel):
        answer: int

    server = Server(
        [
            event(
                "turn/completed",
                turn={
                    "id": "turn",
                    "status": "completed",
                    "items": [{"type": "agentMessage", "id": "message", "text": '{"answer": 42}'}],
                },
            )
        ]
    )
    monkeypatch.setattr(codex_client, "CodexAppServer", lambda: server)
    result = await CodexClient("codex/test").acall([], output_model=Answer)
    assert result.parsed == Answer(answer=42)
    assert json.loads(result.content) == {"answer": 42}
    assert dict(server.requests)["turn/start"]["outputSchema"] == Answer.model_json_schema()
    server = Server([])
    events = []
    with model_stream(events.append):
        running = asyncio.create_task(CodexClient("codex/test").acall([]))
        await asyncio.sleep(0)
        running.cancel()
        with pytest.raises(asyncio.CancelledError):
            await running
    assert server.closed
    assert events[-1].kind == "cancel"


def test_sampling_options_are_stripped_with_warning_while_other_unsupported_options_raise(caplog):
    with caplog.at_level("WARNING", logger="noah_code.codex_client"):
        client = CodexClient(
            "codex/gpt-5.3-codex",
            temperature=0.2,
            top_p=0.9,
            seed=42,
            max_tokens=100,
        )
    assert client.config == {}
    assert "max_tokens" in caplog.text
    assert "temperature" in caplog.text
    assert "top_p" in caplog.text
    assert "seed" in caplog.text
    # Initial context_window is seeded from ModelCapabilities before turn 1.
    assert client.context_window == 272_000

    # Genuinely unsupported non-sampling options still fail closed.
    with pytest.raises(ValueError, match="tool_choice"):
        CodexClient("codex/test", tool_choice="required")


@pytest.mark.asyncio
async def test_per_call_sampling_options_strip_and_warn_and_cache_account_read(monkeypatch, caplog):
    class MultiTurnEventServer(Server):
        def __init__(self) -> None:
            super().__init__([])
            self.turn_count = 0

        async def request(self, method, params, **kwargs):
            result = await super().request(method, params, **kwargs)
            if method == "turn/start":
                self.turn_count += 1
                self.events.append(
                    event(
                        "turn/completed",
                        turn={
                            "id": "turn",
                            "status": "completed",
                            "items": [
                                {
                                    "type": "agentMessage",
                                    "id": f"m{self.turn_count}",
                                    "text": f"reply-{self.turn_count}",
                                }
                            ],
                        },
                    )
                )
            return result

    server = MultiTurnEventServer()
    monkeypatch.setattr(codex_client, "CodexAppServer", lambda: server)
    client = CodexClient("codex/gpt-5.3-codex")
    assert client.context_window == 272_000

    with caplog.at_level("WARNING", logger="noah_code.codex_client"):
        first = await client.acall([], max_tokens=100, temperature=0.4)
        second = await client.acall([], top_p=0.8)
    assert first.content == "reply-1"
    assert second.content == "reply-2"
    assert "max_tokens" in caplog.text
    assert "top_p" in caplog.text

    # account/read is cached for the lifetime of the server process.
    account_reads = [m for m, _ in server.requests if m == "account/read"]
    assert len(account_reads) == 1

    # Non-sampling unsupported per-call option still raises.
    with pytest.raises(ValueError, match="stop"):
        await client.acall([], stop=["END"])
    await client.aclose()


@pytest.mark.asyncio
async def test_cached_account_read_recovers_when_reused_server_dies_on_thread_start(monkeypatch):
    class FlakyThreadStartServer(Server):
        def __init__(self) -> None:
            super().__init__([])
            self.thread_starts = 0

        async def request(self, method, params, **kwargs):
            if method == "thread/start":
                self.thread_starts += 1
                if self.thread_starts == 2:
                    raise CodexError("Codex server is not running")
            result = await super().request(method, params, **kwargs)
            if method == "turn/start":
                self.events.append(
                    event(
                        "turn/completed",
                        turn={
                            "id": "turn",
                            "status": "completed",
                            "items": [{"type": "agentMessage", "id": "m1", "text": "ok-1"}],
                        },
                    )
                )
            return result

    recovery = Server(
        [
            event(
                "turn/completed",
                turn={
                    "id": "turn",
                    "status": "completed",
                    "items": [{"type": "agentMessage", "id": "m2", "text": "recovered-2"}],
                },
            )
        ]
    )
    first_server = FlakyThreadStartServer()
    servers = iter([first_server, recovery])
    monkeypatch.setattr(codex_client, "CodexAppServer", lambda: next(servers))

    client = CodexClient("codex/test")
    assert (await client.acall([])).content == "ok-1"
    assert (await client.acall([])).content == "recovered-2"
    assert [m for m, _ in first_server.requests if m == "account/read"] == ["account/read"]
    assert [m for m, _ in recovery.requests if m == "account/read"] == ["account/read"]
    await client.aclose()


@pytest.mark.asyncio
async def test_nooa_codeact_executes_returned_dynamic_tool_through_noah(tmp_path, monkeypatch):
    from noah_code.config import load_config
    from noah_code.host import AgentHost
    from noah_code.sessions import SessionStore
    from noah_code.workspace import Workspace

    code = 'self.message("Codex bridge answer")\nreturn_result(Done(explanation="complete"))'

    class MultiTurnServer(Server):
        def __init__(self, turn_batches):
            super().__init__([])
            self._batches = list(turn_batches)
            self._turn_num = 0
            self.injected_histories = []

        async def request(self, method, params, **kwargs):
            self.requests.append((method, params))
            if method == "account/read":
                return {"account": {"type": self.account_type}}
            if method == "thread/start":
                return {
                    "thread": {"id": f"thread-{self._turn_num + 1}"},
                    "model": params["model"],
                    "instructionSources": self.instructions,
                }
            if method == "thread/inject_items":
                self.injected_histories.append(params["items"])
                return {}
            if method == "turn/start":
                self._turn_num += 1
                turn_id = f"turn-{self._turn_num}"
                thread_id = params["threadId"]
                batch = self._batches.pop(0)
                for item in batch:
                    enriched = dict(item)
                    enriched["params"] = {
                        **item["params"],
                        "threadId": thread_id,
                        "turnId": turn_id,
                    }
                    self.events.append(enriched)
                return {"turn": {"id": turn_id}}
            return {}

    shared_server = MultiTurnServer(
        [
            [
                event(
                    "item/tool/call",
                    tool="execute_python",
                    callId="call-1",
                    arguments={"code": 'print("tool output")'},
                )
            ],
            [
                event(
                    "item/tool/call",
                    tool="execute_python",
                    callId="call-2",
                    arguments={"code": code},
                )
            ],
        ]
    )
    spawns = 0

    def build_server():
        nonlocal spawns
        spawns += 1
        return shared_server

    monkeypatch.setattr(codex_client, "CodexAppServer", build_server)
    workspace = Workspace(root=tmp_path.resolve())
    config = load_config(
        workspace.root,
        cli_overrides={
            "session_dir": str(tmp_path / "sessions"),
            "model": "codex/test",
            "auto_approve": True,
            "yolo": False,
            "unsafe_inprocess_code_execution": True,
        },
    )
    events = []

    class Capture:
        def render(self, value):
            events.append(value)

        def set_status(self, _):
            pass

        def set_busy(self, _):
            pass

        async def ask_approval(self, _):
            raise AssertionError("This answer-only test must not request approvals")

        async def ask_questions(self, _):
            raise AssertionError("This answer-only test must not request user input")

    host = AgentHost(
        workspace,
        config,
        llm=CodexClient("codex/test"),
        store=SessionStore(config.session_dir),
        ui=Capture(),
    )
    result = await host.run_once("Say hello")
    assert result.exit_code == 0
    assert any("Codex bridge answer" in value.text for value in events)
    assert spawns == 1
    assert shared_server.closed
    assert shared_server.injected_histories
    history = shared_server.injected_histories[-1]
    turn_inputs = [params["input"] for method, params in shared_server.requests if method == "turn/start"]
    assert any(
        item.get("type") == "function_call_output"
        and item.get("call_id") == "call-1"
        and item.get("output")
        for item in history
    )
    assert "tool output" in json.dumps([*history, *turn_inputs[-1]])


@pytest.mark.asyncio
async def test_codex_client_batches_multiple_tool_calls_and_restarts_dead_server(monkeypatch):
    batched_server = Server(
        [
            event(
                "item/tool/call",
                tool="execute_python",
                callId="call-a",
                arguments={"code": "a = 1"},
            ),
            event(
                "item/tool/call",
                tool="execute_python",
                callId="call-b",
                arguments={"code": "b = 2"},
            ),
        ]
    )
    recovery_server = Server(
        [
            event(
                "turn/completed",
                turn={
                    "id": "turn",
                    "status": "completed",
                    "items": [{"type": "agentMessage", "id": "m1", "text": "Recovered"}],
                },
            )
        ]
    )
    created = iter([batched_server, recovery_server])
    monkeypatch.setattr(codex_client, "CodexAppServer", lambda: next(created))

    client = CodexClient("codex/test")
    first = await client.acall([{"role": "user", "content": "Batch"}], tools=[tool()])
    assert [c.id for c in first.tool_calls] == ["call-a", "call-b"]
    assert not batched_server.closed

    # Simulate subprocess exit between turns; next acall transparently starts recovery_server.
    batched_server.closed = True
    second = await client.acall([{"role": "user", "content": "Continue"}])
    assert second.content == "Recovered"
    assert not recovery_server.closed
    await client.aclose()
    assert recovery_server.closed


@pytest.mark.asyncio
async def test_verify_codex_cli_caches_version_by_path_and_mtime(tmp_path):
    import os

    marker = tmp_path / "version_calls.txt"
    script = tmp_path / "codex-cached"
    script.write_text(
        f"""#!/usr/bin/env python3
import pathlib
p = pathlib.Path({str(marker)!r})
p.write_text(p.read_text() + '1' if p.exists() else '1')
print('codex-cli 0.153.4')
"""
    )
    script.chmod(0o700)
    codex_rpc._VERIFIED_CODEX_BINARIES.clear()

    await codex_rpc.verify_codex_cli(str(script))
    await codex_rpc.verify_codex_cli(str(script))
    assert marker.read_text() == "1"

    # Updating mtime invalidates cache and re-verifies once.
    stat = script.stat()
    os.utime(script, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
    await codex_rpc.verify_codex_cli(str(script))
    assert marker.read_text() == "11"


def test_model_constructor_routes_without_litellm_account_auth(monkeypatch):
    from noah_code.llm import get_llm_client

    assert isinstance(get_llm_client("codex/test"), CodexClient)


def test_codex_environment_is_private_and_excludes_paid_keys(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-leak")
    monkeypatch.setenv("CODEX_API_KEY", "must-not-leak")
    monkeypatch.setenv("CODEX_HOME", "/desktop-home")
    environment = codex_rpc.codex_environment()
    assert not {"OPENAI_API_KEY", "CODEX_API_KEY"} & environment.keys()
    assert environment["CODEX_HOME"] == str(tmp_path / "noah-code" / "codex")
    assert Path(environment["CODEX_HOME"]).stat().st_mode & 0o777 == 0o700


@pytest.fixture
def fake_codex(tmp_path, monkeypatch):
    script = tmp_path / "codex"
    script.write_text("""#!/usr/bin/env python3
import json, sys
if '--version' in sys.argv:
    print('codex-cli 0.153.4')
    raise SystemExit
for line in sys.stdin:
    message = json.loads(line)
    if 'id' not in message:
        continue
    method = message.get('method')
    if method == 'error':
        print(json.dumps({'id': message['id'], 'error': {'code': -1, 'message': 'secret-token'}}), flush=True)
        continue
    if method == 'request-tool':
        print(json.dumps({'id': 99, 'method': 'item/commandExecution/requestApproval', 'params': {}}), flush=True)
        continue
    if method == 'hang':
        continue
    print(json.dumps({'method': 'notification', 'params': {'method': method}}), flush=True)
    print(json.dumps({'id': message['id'], 'result': {'ok': True}}), flush=True)
""")
    script.chmod(0o700)
    monkeypatch.setattr(codex_rpc, "codex_executable", lambda: str(script))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    return script


@pytest.mark.asyncio
async def test_rpc_interleaving_redaction_and_process_cleanup(fake_codex):
    server = CodexAppServer()
    async with server:
        process = server._process
        assert await server.request("check", {}) == {"ok": True}
        assert (await server.next_notification())["params"]["method"] == "initialize"
        assert (await server.next_notification())["params"]["method"] == "check"
        with pytest.raises(CodexError) as error:
            await server.request("error", {})
        assert "secret-token" not in str(error.value)
        cwd = server.cwd
    assert process.returncode is not None
    assert not Path(cwd).exists()


@pytest.mark.asyncio
async def test_rpc_refuses_external_approvals_and_times_out(fake_codex):
    async with CodexAppServer() as server:
        with pytest.raises(CodexError, match="timed out"):
            await server.request("hang", {}, timeout=0.01)
        with pytest.raises(CodexError, match="outside Noah"):
            await server.request("request-tool", {})


@pytest.mark.asyncio
async def test_rpc_repeated_cancellation_still_reaps_process(fake_codex):
    ready = asyncio.Event()
    servers = []

    async def run():
        async with CodexAppServer() as server:
            servers.append(server)
            ready.set()
            await server.request("hang", {})

    task = asyncio.create_task(run())
    await ready.wait()
    process = servers[0]._process
    task.cancel()
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert process.returncode is not None
