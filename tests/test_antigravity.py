"""Offline ACP integration with a real subprocess and the official client SDK."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

import pytest

from noah_code.antigravity import ROUTE, AntigravitySession
from noah_code.approvals import ApprovalBroker, ApprovalChoice
from noah_code.config import load_config
from noah_code.host import AgentHost
from noah_code.permissions import PermissionEngine
from noah_code.sessions import SessionStore
from noah_code.workspace import Workspace


@pytest.fixture
def agy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    script = tmp_path / "agy"
    script.write_text(
        f"#!{sys.executable}\n"
        + r"""
import json, os, sys
if sys.argv[1:] == ["acp", "--help"]:
    print("agy acp --login")
    sys.exit()
if sys.argv[1:] == ["acp", "--login"]:
    sys.exit(int(os.getenv("FAKE_LOGIN_EXIT", 0)))
assert sys.argv[1:] == ["acp", "--sandbox"]
assert "GOOGLE_API_KEY" not in os.environ
def send(**data):
    print(json.dumps({"jsonrpc":"2.0", **data}), flush=True)
for line in sys.stdin:
    with open("wire.jsonl", "a") as f:
        f.write(line)
    req = json.loads(line)
    method = req.get("method")
    if method == "initialize":
        send(id=req["id"], result={"protocolVersion":1,"agentCapabilities":{}})
    elif method == "session/new":
        assert req["params"]["cwd"] == os.getcwd()
        if os.path.exists("signed-out"):
            send(id=req["id"], error={"code":-32000,"message":"Auth required"})
        else:
            send(id=req["id"], result={"sessionId":"s"})
    elif method == "session/prompt":
        prompt = req["params"]["prompt"][0]["text"]
        if prompt == "wait":
            continue
        pending = req["id"]
        send(id=77, method="session/request_permission", params={
            "sessionId":"s","toolCall":{"toolCallId":"t","title":"Edit README"},
            "options":[{"optionId":"always","name":"Always","kind":"allow_always"},
                       {"optionId":"once","name":"Once","kind":"allow_once"}]})
    elif method is None:
        for text in ["Hello", " world"]:
            send(method="session/update", params={"sessionId":"s","update":{
                 "sessionUpdate":"agent_message_chunk","content":{"type":"text","text":text}}})
        send(id=pending, result={"stopReason":"end_turn"})
"""
    )
    script.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("GOOGLE_API_KEY", "test-only")
    return tmp_path / "wire.jsonl"


@pytest.mark.asyncio
async def test_account_host(agy: Path) -> None:
    config = load_config(
        agy.parent,
        cli_overrides={
            "session_dir": str(agy.parent / "sessions"),
            "model": ROUTE,
            "auto_approve": True,
        },
    )
    host = AgentHost(Workspace(root=agy.parent), config, store=SessionStore(config.session_dir))
    result = await host.run_once("Explain this repository")
    assert result.exit_code == 0, result.explanation
    assert host._last_agent_message == "Hello world"
    wire = [json.loads(line) for line in agy.read_text().splitlines()]
    assert wire[2]["params"]["prompt"][0]["text"] == "Explain this repository"
    assert wire[3]["result"]["outcome"] == {"outcome": "cancelled"}


@pytest.mark.asyncio
async def test_stream_followup_permissions_and_cancel(agy: Path) -> None:
    engine = PermissionEngine(yolo=True)
    requests = []

    async def allow_once(request):
        requests.append(request)
        return ApprovalChoice.ONCE

    broker = ApprovalBroker(engine, handler=allow_once)
    session = AntigravitySession()
    events = []

    async def prompt(text: str) -> str:
        return await session.run_antigravity_turn(text, agy.parent, engine, broker, events.append)

    try:
        async with asyncio.timeout(10):
            assert await prompt("test") == "Hello world"
            assert [e.kind for e in events] == ["start", "text", "text", "finish"]
            assert await prompt("follow up") == "Hello world"
            assert len(requests) == 2
            assert agy.read_text().count("session/new") == 1
            assert agy.read_text().count('"optionId":"once"') == 2
            task = asyncio.create_task(prompt("wait"))
            while '"wait"' not in agy.read_text():
                await asyncio.sleep(0.02)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert "session/cancel" in agy.read_text()
    finally:
        await session.aclose()


@pytest.mark.asyncio
async def test_sign_in_required(agy: Path) -> None:
    (agy.parent / "signed-out").touch()
    engine = PermissionEngine()
    with pytest.raises(RuntimeError, match="providers login antigravity"):
        await AntigravitySession().run_antigravity_turn(
            "test", agy.parent, engine, ApprovalBroker(engine), lambda _: None
        )
    assert "session/prompt" not in agy.read_text()


def test_login_saves_route_only_on_success(agy: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from click.testing import CliRunner

    from noah_code.cli import cli_group

    config = agy.parent / "user.toml"
    monkeypatch.setenv("NOAH_CODE_CONFIG", str(config))
    monkeypatch.setenv("FAKE_LOGIN_EXIT", "1")
    args = ["providers", "login", "antigravity"]
    assert CliRunner().invoke(cli_group, args).exit_code != 0
    assert not config.exists()
    monkeypatch.setenv("FAKE_LOGIN_EXIT", "0")
    result = CliRunner().invoke(cli_group, args)
    assert result.exit_code == 0, result.output
    assert ROUTE in config.read_text()


@pytest.mark.asyncio
async def test_plan_does_not_launch_external_agent(agy: Path) -> None:
    config = load_config(
        agy.parent,
        cli_overrides={"session_dir": str(agy.parent / "sessions"), "model": ROUTE, "mode": "plan"},
    )
    host = AgentHost(Workspace(root=agy.parent), config, store=SessionStore(config.session_dir))
    result = await host.run_once("Explain this repository")
    assert result.exit_code == 3
    assert "build mode" in result.explanation
    assert not agy.exists()
