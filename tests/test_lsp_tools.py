"""Lazy LSP and repository-map tests."""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
import sys
import time
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from noah_code.approvals import ApprovalBroker
from noah_code.config import DEFAULT_PERMISSION_RULES
from noah_code.permissions import PermissionEngine
from noah_code.tools.lsp_tools import LSPTools, RepositoryMap, _LSPClient
from noah_code.workspace import Workspace


def test_repository_map_is_compact_and_invalidates_by_mtime(tmp_path: Path) -> None:
    source = tmp_path / "module.py"
    source.write_text("class First:\n    pass\n\ndef helper():\n    return 1\n")
    repository = RepositoryMap(tmp_path)

    initial = repository.build()
    assert [(item.kind, item.name) for item in initial] == [
        ("class", "First"),
        ("function", "helper"),
    ]

    source.write_text("class Second:\n    pass\n")
    refreshed = repository.build()
    assert [item.name for item in refreshed] == ["Second"]


@pytest.mark.asyncio
async def test_lsp_navigation_and_rename_preview_use_one_lazy_client(tmp_path: Path) -> None:
    source = tmp_path / "module.py"
    source.write_text("def target(value: int) -> int:\n    return value\n")
    workspace = Workspace(tmp_path.resolve())
    engine = PermissionEngine(DEFAULT_PERMISSION_RULES, auto_approve=True)
    tools = LSPTools(workspace, engine, ApprovalBroker(engine))

    class FakeClient:
        command = ("fake-lsp",)

        async def open_document(self, path, language):
            assert path == source
            assert language == "python"
            return source.as_uri()

        async def request(self, method, params, *, timeout=None):
            del timeout
            if method in {"textDocument/definition", "textDocument/implementation"}:
                return [{"uri": source.as_uri(), "range": {"start": {"line": 0, "character": 4}}}]
            if method == "textDocument/hover":
                return {"contents": {"kind": "markdown", "value": "`target(value: int) -> int`"}}
            if method == "textDocument/prepareRename":
                return {"range": params["position"], "placeholder": "target"}
            if method == "textDocument/rename":
                return {
                    "changes": {
                        source.as_uri(): [
                            {
                                "range": {"start": {"line": 0, "character": 4}},
                                "newText": params["newName"],
                            }
                        ]
                    }
                }
            raise AssertionError(method)

    fake = FakeClient()
    tools._client = AsyncMock(return_value=fake)  # type: ignore[method-assign]

    assert await tools.definition("module.py", 1, 5) == "module.py:1:5"
    assert "target(value: int)" in await tools.hover("module.py", 1, 5)
    preview = await tools.rename_preview("module.py", 1, 5, "renamed")
    assert "Rename preview (not applied)" in preview
    assert "module.py:1:5 -> renamed" in preview
    assert source.read_text().startswith("def target")
    assert tools._client.await_count == 3


@pytest.mark.asyncio
async def test_lsp_respects_disabled_configuration(tmp_path: Path) -> None:
    (tmp_path / "module.py").write_text("value = 1\n")
    workspace = Workspace(tmp_path.resolve())
    engine = PermissionEngine(DEFAULT_PERMISSION_RULES, auto_approve=True)
    tools = LSPTools(workspace, engine, ApprovalBroker(engine), enabled=False)

    with pytest.raises(RuntimeError, match="disabled"):
        await tools.document_symbols("module.py")


_FAKE_SERVER = """
import json
import os
import sys
from pathlib import Path

count_file = Path(sys.argv[1])
spawns = int(count_file.read_text() or "0") + 1
count_file.write_text(str(spawns))


def recv():
    headers = {}
    while True:
        line = sys.stdin.buffer.readline()
        if not line:
            raise EOFError
        if line in (b"\\r\\n", b"\\n"):
            break
        key, _, value = line.decode().partition(":")
        headers[key.strip().lower()] = value.strip()
    return json.loads(sys.stdin.buffer.read(int(headers["content-length"])))


def send(payload):
    body = json.dumps(payload).encode()
    frame = b"Content-Length: " + str(len(body)).encode() + b"\\r\\n\\r\\n" + body
    sys.stdout.buffer.write(frame)
    sys.stdout.buffer.flush()


while True:
    try:
        message = recv()
    except (EOFError, Exception):
        break
    if "id" not in message:
        continue
    method = message.get("method", "")
    if method == "initialize":
        send({"jsonrpc": "2.0", "id": message["id"], "result": {"capabilities": {}}})
    elif method == "die":
        os._exit(0)
    else:
        send({"jsonrpc": "2.0", "id": message["id"], "result": {"spawn": spawns}})
"""


def _write_fake_server(tmp_path: Path) -> tuple[Path, Path]:
    server = tmp_path / "fake_lsp_server.py"
    server.write_text(_FAKE_SERVER)
    counter = tmp_path / "spawn-count"
    counter.write_text("0")
    return server, counter


def _make_client(tmp_path: Path, server: Path, counter: Path) -> _LSPClient:
    return _LSPClient(
        tmp_path,
        (sys.executable, str(server), str(counter)),
        timeout=5.0,
    )


async def test_late_response_for_timed_out_request_does_not_kill_reader() -> None:
    """A response racing a wait_for cancellation must not crash the loop."""

    client = _LSPClient(Path("."), ("unused",), timeout=1.0)
    loop = asyncio.get_running_loop()

    cancelled = loop.create_future()
    cancelled.cancel()
    client._pending[7] = cancelled
    client._handle_message({"jsonrpc": "2.0", "id": 7, "result": {"late": True}})

    pending = loop.create_future()
    client._pending[8] = pending
    client._handle_message({"jsonrpc": "2.0", "id": 8, "error": {"code": -1, "message": "boom"}})

    with pytest.raises(RuntimeError, match="boom"):
        await pending


async def test_handle_message_ignores_unparseable_ids_and_keeps_notifications() -> None:
    client = _LSPClient(Path("."), ("unused",), timeout=1.0)

    client._handle_message({"jsonrpc": "2.0", "id": "not-a-number", "result": {}})

    client._handle_message(
        {
            "jsonrpc": "2.0",
            "method": "textDocument/publishDiagnostics",
            "params": {"uri": "file:///x.py", "diagnostics": [{"message": "m"}]},
        }
    )
    assert client._diagnostics["file:///x.py"] == [{"message": "m"}]


async def test_client_restarts_after_server_dies_mid_session(tmp_path: Path) -> None:
    server, counter = _write_fake_server(tmp_path)
    client = _make_client(tmp_path, server, counter)
    try:
        await client.start()
        dead_pid = client.process.pid

        os.killpg(dead_pid, signal.SIGKILL)
        await client.process.wait()
        await asyncio.sleep(0.05)  # let the reader observe EOF
        assert not client._healthy()

        result = await client.request("ping", {})
        assert result == {"spawn": 2}
        assert int(counter.read_text()) == 2
        assert client.process.pid != dead_pid
        assert client.process.returncode is None
    finally:
        await client.close()


async def test_start_kills_stale_server_before_respawn(tmp_path: Path) -> None:
    server, counter = _write_fake_server(tmp_path)
    client = _make_client(tmp_path, server, counter)
    try:
        await client.start()
        stale_pid = client.process.pid

        # Simulate a silently-dead reader while the process still lives.
        reader = client._reader_task
        assert reader is not None
        reader.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await reader
        assert not client._healthy()

        await client.start()

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            try:
                os.kill(stale_pid, 0)
            except ProcessLookupError:
                break
            await asyncio.sleep(0.02)
        else:
            pytest.fail("stale LSP server process was not reaped")

        assert int(counter.read_text()) == 2
        assert client.process is not None and client.process.pid != stale_pid
        result = await client.request("ping", {})
        assert result == {"spawn": 2}
    finally:
        await client.close()


async def test_close_reaps_server_that_ignores_shutdown(tmp_path: Path) -> None:
    server, counter = _write_fake_server(tmp_path)
    client = _make_client(tmp_path, server, counter)
    await client.start()
    assert client.process is not None

    await client.close()

    assert client.process.returncode is not None
    assert int(counter.read_text()) == 1


async def test_lsp_client_scrubs_provider_and_server_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from noah_code import credentials

    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    monkeypatch.setattr(credentials, "_HYDRATED_ENV_VARS", set())
    credentials.store_provider_api_key("openai", "lsp-openai-secret")
    monkeypatch.setenv("NOAH_CODE_SERVER_TOKEN", "lsp-server-secret")
    monkeypatch.setenv("NORMAL_LSP_FLAG", "ok")

    env_dump = tmp_path / "lsp-env.json"
    probe_server = tmp_path / "probe_lsp.py"
    probe_server.write_text(
        "import json, os, sys\n"
        "from pathlib import Path\n"
        f"Path({str(env_dump)!r}).write_text(json.dumps({{\n"
        "    'openai': os.environ.get('OPENAI_API_KEY'),\n"
        "    'server': os.environ.get('NOAH_CODE_SERVER_TOKEN'),\n"
        "    'normal': os.environ.get('NORMAL_LSP_FLAG'),\n"
        "}))\n" + _FAKE_SERVER
    )
    counter = tmp_path / "count"
    counter.write_text("0")
    client = _LSPClient(
        tmp_path,
        (sys.executable, str(probe_server), str(counter)),
        timeout=5.0,
    )
    try:
        import json

        await client.start()
        captured = json.loads(env_dump.read_text())
        assert captured == {"openai": None, "server": None, "normal": "ok"}
    finally:
        await client.close()


def test_repository_map_extracts_multilanguage_declarations(tmp_path: Path) -> None:
    (tmp_path / "service.py").write_text(
        "class Engine(Base):\n"
        "    def run(self, count: int, fast: bool = False) -> str:\n"
        "        return 'ok'\n\n"
        "def top_helper(x: int) -> int:\n"
        "    return x\n"
    )
    (tmp_path / "lib.rs").write_text(
        "pub mod wire;\n"
        "pub(crate) struct Packet {}\n"
        "pub(super) enum Mode { Fast }\n"
        "pub(in crate::wire) unsafe trait Transport {}\n"
        "pub type Alias = u32;\n"
        "pub async unsafe fn send_packet() {}\n"
        "default const fn size_hint() -> usize { 0 }\n"
    )
    (tmp_path / "server.go").write_text(
        "package main\n"
        "type Server struct {}\n"
        "type Handler interface { Serve() }\n"
        "func NewServer() *Server { return nil }\n"
        "func (s *Server) Start() error { return nil }\n"
        "func (Server) Health() bool { return true }\n"
    )
    (tmp_path / "app.ts").write_text(
        "export interface Config { url: string }\n"
        "export type ID = string;\n"
        "export enum Role { Admin }\n"
        "export const createApp = (cfg: Config): void => {};\n"
        "export default function boot() {}\n"
        "export class Store {\n"
        "  async load(id: ID) {\n"
        "    return id;\n"
        "  }\n"
        "}\n"
    )
    (tmp_path / "Worker.java").write_text(
        "public class Worker {\n"
        "    public List<String> processBatch(int limit) {\n"
        "        return null;\n"
        "    }\n"
        "}\n"
    )
    (tmp_path / "engine.cpp").write_text(
        "struct Context {};\n"
        "static inline int compute_hash(const char *buf) {\n"
        "    if (buf) {\n"
        "        return 1;\n"
        "    }\n"
        "    return 0;\n"
        "}\n"
        "bool Context::reset() const {\n"
        "    return true;\n"
        "}\n"
    )
    (tmp_path / "billing.rb").write_text(
        "module Billing\n"
        "  class Invoice\n"
        "    def paid?\n"
        "      true\n"
        "    end\n"
        "  end\n"
        "end\n"
    )

    repo = RepositoryMap(tmp_path)
    py_syms = {(s.kind, s.name): s.detail for s in repo.symbols_for(tmp_path / "service.py")}
    assert ("class", "Engine") in py_syms
    assert ("method", "Engine.run") in py_syms
    assert "count: int" in py_syms[("method", "Engine.run")]
    assert ("function", "top_helper") in py_syms

    rs_syms = {(s.kind, s.name) for s in repo.symbols_for(tmp_path / "lib.rs")}
    assert {
        ("module", "wire"),
        ("struct", "Packet"),
        ("enum", "Mode"),
        ("trait", "Transport"),
        ("type", "Alias"),
        ("function", "send_packet"),
        ("function", "size_hint"),
    } <= rs_syms

    go_syms = {(s.kind, s.name) for s in repo.symbols_for(tmp_path / "server.go")}
    assert {
        ("struct", "Server"),
        ("interface", "Handler"),
        ("function", "NewServer"),
        ("method", "Server.Start"),
        ("method", "Server.Health"),
    } <= go_syms

    ts_syms = {(s.kind, s.name) for s in repo.symbols_for(tmp_path / "app.ts")}
    assert {
        ("interface", "Config"),
        ("type", "ID"),
        ("enum", "Role"),
        ("function", "createApp"),
        ("function", "boot"),
        ("class", "Store"),
        ("method", "Store.load"),
    } <= ts_syms

    java_syms = {(s.kind, s.name) for s in repo.symbols_for(tmp_path / "Worker.java")}
    assert {("class", "Worker"), ("method", "Worker.processBatch")} <= java_syms

    cpp_syms = {(s.kind, s.name) for s in repo.symbols_for(tmp_path / "engine.cpp")}
    assert {
        ("struct", "Context"),
        ("function", "compute_hash"),
        ("method", "Context.reset"),
    } <= cpp_syms

    rb_syms = {(s.kind, s.name) for s in repo.symbols_for(tmp_path / "billing.rb")}
    assert {
        ("module", "Billing"),
        ("class", "Billing.Invoice"),
        ("method", "Billing.Invoice.paid?"),
    } <= rb_syms


def test_repository_map_ranks_central_late_alphabet_symbols_above_unreferenced_noise(
    tmp_path: Path,
) -> None:
    src = tmp_path / "src"
    src.mkdir()
    # Alphabetically first file has many unreferenced helper functions.
    (src / "a_noise.py").write_text(
        "\n".join(f"def unused_helper_{i}():\n    return {i}\n" for i in range(40))
    )
    # Alphabetically last file defines core symbols referenced across multiple modules.
    (src / "z_core.py").write_text(
        "class ZCoreCoordinator:\n"
        "    def dispatch(self, item: str) -> bool:\n"
        "        return True\n\n"
        "def build_coordinator() -> ZCoreCoordinator:\n"
        "    return ZCoreCoordinator()\n"
    )
    for idx in range(4):
        (src / f"m_consumer_{idx}.py").write_text(
            "from z_core import ZCoreCoordinator, build_coordinator\n"
            f"def use_{idx}():\n"
            "    coord = build_coordinator()\n"
            "    return coord.dispatch('x')\n"
        )

    repo = RepositoryMap(tmp_path)
    ranked = repo.build(limit=8)
    names = [sym.name for sym in ranked]
    assert "ZCoreCoordinator" in names
    assert "build_coordinator" in names

    z_syms = [sym for sym in ranked if sym.path.endswith("z_core.py")]
    assert [s.line for s in z_syms] == sorted(s.line for s in z_syms)

    queried = repo.build("build_coordinator", limit=5)
    assert queried[0].name == "build_coordinator"


@pytest.mark.asyncio
async def test_lsp_request_cache_is_bounded_lru_and_invalidates_on_sync_paths(tmp_path: Path) -> None:
    a_py = tmp_path / "a.py"
    b_py = tmp_path / "b.py"
    a_py.write_text("def target():\n    return 1\n")
    b_py.write_text("from a import target\n")
    workspace = Workspace(tmp_path.resolve())
    engine = PermissionEngine(DEFAULT_PERMISSION_RULES, auto_approve=True)
    tools = LSPTools(workspace, engine, ApprovalBroker(engine), max_cache_entries=2)

    calls: list[tuple[str, int]] = []
    ref_version = 0

    class FakeClient:
        command = ("fake-lsp",)

        async def open_document(self, path, language):
            del language
            return path.as_uri()

        async def request(self, method, params, *, timeout=None):
            del params, timeout
            calls.append((method, ref_version))
            if method == "textDocument/references":
                return [
                    {"uri": a_py.as_uri(), "range": {"start": {"line": 0, "character": 4}}},
                    *(
                        [{"uri": b_py.as_uri(), "range": {"start": {"line": ref_version, "character": 0}}}]
                        if ref_version > 0
                        else []
                    ),
                ]
            if method == "textDocument/hover":
                return {"contents": f"hover-{len(calls)}"}
            if method == "textDocument/definition":
                return [{"uri": a_py.as_uri(), "range": {"start": {"line": 0, "character": 4}}}]
            raise AssertionError(method)

    fake = FakeClient()
    tools._client = AsyncMock(return_value=fake)  # type: ignore[method-assign]

    # 1. Cross-file cache invalidation: editing b.py + sync_paths busts cached references on a.py.
    first_refs = await tools.references("a.py", 1, 5)
    assert "b.py" not in first_refs
    # Same revision hits cache (no second request).
    assert await tools.references("a.py", 1, 5) == first_refs
    assert len(calls) == 1

    ref_version = 1
    await tools.sync_paths([b_py])
    second_refs = await tools.references("a.py", 1, 5)
    assert "b.py:2:1" in second_refs
    assert len(calls) == 2

    # 2. Bounded LRU cache: max_cache_entries=2 evicts least-recently-used entry.
    await tools.hover("a.py", 1, 5)  # cache: [refs, hover]
    await tools.references("a.py", 1, 5)  # touch refs -> cache: [hover, refs]
    await tools.definition("a.py", 1, 5)  # evicts hover -> cache: [refs, def]
    assert len(tools._request_cache) == 2
    before_hover = len(calls)
    await tools.hover("a.py", 1, 5)  # cache miss (was evicted)
    assert len(calls) == before_hover + 1


@pytest.mark.asyncio
async def test_wait_diagnostics_retries_adaptively_for_cold_server(tmp_path: Path) -> None:
    client = _LSPClient(tmp_path, ("unused",), timeout=1.0)
    uri = (tmp_path / "mod.py").as_uri()
    client._diagnostic_events[uri] = asyncio.Event()

    async def publish_delayed() -> None:
        await asyncio.sleep(0.04)
        client._handle_message(
            {
                "jsonrpc": "2.0",
                "method": "textDocument/publishDiagnostics",
                "params": {"uri": uri, "diagnostics": [{"severity": 1, "message": "cold error"}]},
            }
        )

    publisher = asyncio.create_task(publish_delayed())
    diags = await client.wait_diagnostics(uri, timeout=0.3, retries=3)
    await publisher
    assert len(diags) == 1
    assert diags[0]["message"] == "cold error"
    assert client._seen_diagnostics is True


@pytest.mark.asyncio
async def test_workspace_symbols_probes_language_servers_in_parallel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "a.py").write_text("def py_fn():\n    pass\n")
    (tmp_path / "b.ts").write_text("export function tsFn() {}\n")
    workspace = Workspace(tmp_path.resolve())
    engine = PermissionEngine(DEFAULT_PERMISSION_RULES, auto_approve=True)
    tools = LSPTools(workspace, engine, ApprovalBroker(engine))

    monkeypatch.setattr(tools, "_command", lambda lang: (f"fake-{lang}",))
    entered = 0
    both_running = asyncio.Event()

    class _BarrierClient:
        def __init__(self, lang: str) -> None:
            self.lang = lang

        async def request(self, method: str, params: dict):
            nonlocal entered
            assert method == "workspace/symbol"
            del params
            entered += 1
            if entered >= 2:
                both_running.set()
            await asyncio.wait_for(both_running.wait(), timeout=2.0)
            target = (tmp_path / ("a.py" if self.lang == "python" else "b.ts")).as_uri()
            return [
                {
                    "name": f"{self.lang}_sym",
                    "kind": 12,
                    "location": {"uri": target, "range": {"start": {"line": 0, "character": 0}}},
                }
            ]

    async def fake_client(lang: str):
        return _BarrierClient(lang)

    tools._client = fake_client  # type: ignore[method-assign]
    output = await tools.workspace_symbols("sym")
    assert "python_sym" in output
    assert "typescript_sym" in output


@pytest.mark.asyncio
async def test_lsp_call_hierarchy_and_rename_apply_via_apply_patch(tmp_path: Path) -> None:
    from test_workspace_tools import _make_ws

    a_py = tmp_path / "a.py"
    b_py = tmp_path / "b.py"
    a_py.write_text("def old_fn(x):\n    return helper(x)\n\ndef helper(x):\n    return x\n")
    b_py.write_text("from a import old_fn\n\ndef caller():\n    return old_fn(1)\n")
    ws = _make_ws(tmp_path, auto=True)
    tools = LSPTools(
        ws._workspace,
        ws._engine,
        ws._approvals,
        workspace_tools=ws,
    )

    root_item = {
        "name": "old_fn",
        "kind": 12,
        "uri": a_py.as_uri(),
        "range": {"start": {"line": 0, "character": 0}, "end": {"line": 1, "character": 20}},
        "selectionRange": {"start": {"line": 0, "character": 4}, "end": {"line": 0, "character": 10}},
    }

    class FakeClient:
        command = ("fake-lsp",)

        async def open_document(self, path, language):
            del language
            return path.as_uri()

        async def request(self, method, params, *, timeout=None):
            del timeout
            if method == "textDocument/prepareCallHierarchy":
                return [root_item]
            if method == "callHierarchy/incomingCalls":
                return [
                    {
                        "from": {
                            "name": "caller",
                            "kind": 12,
                            "uri": b_py.as_uri(),
                            "selectionRange": {"start": {"line": 2, "character": 4}},
                        }
                    },
                    {
                        "from": {
                            "name": "secret_caller",
                            "kind": 12,
                            "uri": (tmp_path / ".env").as_uri(),
                            "selectionRange": {"start": {"line": 0, "character": 0}},
                        }
                    },
                ]
            if method == "callHierarchy/outgoingCalls":
                return [
                    {
                        "to": {
                            "name": "helper",
                            "kind": 12,
                            "uri": a_py.as_uri(),
                            "selectionRange": {"start": {"line": 3, "character": 4}},
                        }
                    }
                ]
            if method == "textDocument/prepareRename":
                return {"range": params["position"], "placeholder": "old_fn"}
            if method == "textDocument/rename":
                new_name = params["newName"]
                return {
                    "changes": {
                        a_py.as_uri(): [
                            {
                                "range": {
                                    "start": {"line": 0, "character": 4},
                                    "end": {"line": 0, "character": 10},
                                },
                                "newText": new_name,
                            }
                        ],
                        b_py.as_uri(): [
                            {
                                "range": {
                                    "start": {"line": 0, "character": 14},
                                    "end": {"line": 0, "character": 20},
                                },
                                "newText": new_name,
                            },
                            {
                                "range": {
                                    "start": {"line": 3, "character": 11},
                                    "end": {"line": 3, "character": 17},
                                },
                                "newText": new_name,
                            },
                        ],
                    }
                }
            raise AssertionError(method)

    tools._client = AsyncMock(return_value=FakeClient())  # type: ignore[method-assign]
    try:
        hier = await tools.call_hierarchy("a.py", 1, 5, direction="both")
        assert "Call hierarchy for function old_fn (a.py:1:5)" in hier
        assert "<- function caller (b.py:3:5)" in hier
        assert "-> function helper (a.py:4:5)" in hier
        assert "secret_caller" not in hier

        with pytest.raises(ValueError, match="direction"):
            await tools.call_hierarchy("a.py", 1, 5, direction="sideways")

        applied = await tools.rename_apply("a.py", 1, 5, "new_fn")
        assert "Applied LSP rename to 'new_fn' (2 file(s))" in applied
        assert a_py.read_text().startswith("def new_fn(x):")
        assert "from a import new_fn" in b_py.read_text()
        assert "return new_fn(1)" in b_py.read_text()

        # Undo restores both files atomically.
        ws._journal.end_turn()
        ws._journal.undo()
        assert a_py.read_text().startswith("def old_fn(x):")
        assert "from a import old_fn" in b_py.read_text()
    finally:
        await ws.close()


def _make_executable(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\nexit 0\n")
    path.chmod(0o755)
    return path


def test_lsp_catalog_is_strictly_stdlib_only() -> None:
    import json
    import subprocess

    forbidden = (
        "nooa",
        "litellm",
        "textual",
        "httpx",
        "pydantic",
        "yaml",
        "tomlkit",
        "rich",
        "click",
        "asyncio",
    )
    script = (
        "import json, sys, noah_code.lsp_catalog as cat; "
        f"forbidden = {forbidden!r}; "
        "loaded = [m for m in forbidden if m in sys.modules]; "
        "print(json.dumps({'loaded': loaded, 'ext_count': len(cat.LANGUAGE_EXTENSIONS)}))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["loaded"] == [], f"lsp_catalog imported non-stdlib modules: {payload['loaded']}"
    assert payload["ext_count"] >= 50


def test_lsp_catalog_language_for_path_covers_30_plus_languages_and_filenames() -> None:
    from noah_code.lsp_catalog import LANGUAGE_EXTENSIONS, language_for_path

    expected = {
        "index.ts": "typescript",
        "App.tsx": "typescriptreact",
        "mod.mts": "typescript",
        "mod.cts": "typescript",
        "index.js": "javascript",
        "App.jsx": "javascriptreact",
        "mod.mjs": "javascript",
        "mod.cjs": "javascript",
        "App.vue": "vue",
        "App.svelte": "svelte",
        "Page.astro": "astro",
        "main.py": "python",
        "types.pyi": "python",
        "main.go": "go",
        "lib.rs": "rust",
        "main.c": "c",
        "defs.h": "c",
        "core.cc": "cpp",
        "core.cpp": "cpp",
        "core.cxx": "cpp",
        "core.hh": "cpp",
        "core.hpp": "cpp",
        "core.hxx": "cpp",
        "App.m": "objective-c",
        "App.mm": "objective-cpp",
        "Main.java": "java",
        "Main.kt": "kotlin",
        "build.gradle.kts": "kotlin",
        "App.swift": "swift",
        "Program.cs": "csharp",
        "main.zig": "zig",
        "build.zig.zon": "zig",
        "app.rb": "ruby",
        "tasks.rake": "ruby",
        "pkg.gemspec": "ruby",
        "index.php": "php",
        "server.ex": "elixir",
        "test.exs": "elixir",
        "index.heex": "elixir",
        "init.lua": "lua",
        "run.sh": "shellscript",
        "run.bash": "shellscript",
        "run.zsh": "shellscript",
        "ci.yaml": "yaml",
        "ci.yml": "yaml",
        "pkg.json": "json",
        "tsconfig.jsonc": "jsonc",
        "Dockerfile": "dockerfile",
        "Dockerfile.prod": "dockerfile",
        "service.dockerfile": "dockerfile",
        "Containerfile": "dockerfile",
        "main.tf": "terraform",
        "prod.tfvars": "terraform",
        "terragrunt.hcl": "terraform",
        "schema.prisma": "prisma",
        "site.css": "css",
        "site.scss": "scss",
        "site.less": "less",
        "index.html": "html",
        "index.htm": "html",
        "lib.ml": "ocaml",
        "lib.mli": "ocaml",
        "app.gleam": "gleam",
        "flake.nix": "nix",
        "Main.hs": "haskell",
        "Main.lhs": "haskell",
        "main.dart": "dart",
        "Main.scala": "scala",
        "script.sc": "scala",
        "pyproject.toml": "toml",
    }
    for filename, lang in expected.items():
        assert language_for_path(Path(filename)) == lang, filename

    assert len(set(LANGUAGE_EXTENSIONS.values())) >= 35
    assert language_for_path(Path("README.md")) is None
    assert language_for_path(Path("notes.txt")) is None


def test_detect_project_root_monorepo_cargo_go_deno_and_workspace_boundary(tmp_path: Path) -> None:
    from noah_code.lsp_catalog import detect_project_root

    # Outer marker outside workspace_root must NEVER be escaped into.
    (tmp_path / "Cargo.toml").write_text("[workspace]\nmembers = ['repo']\n")
    ws = tmp_path / "repo"
    ws.mkdir()

    # TS monorepo sub-package
    (ws / "package.json").write_text("{}\n")
    web = ws / "apps" / "web"
    (web / "src").mkdir(parents=True)
    (web / "tsconfig.json").write_text("{}\n")
    web_file = web / "src" / "index.ts"
    web_file.write_text("export const x = 1;\n")
    assert detect_project_root(web_file, ws, "typescript") == web.resolve()

    # Deno sub-project
    edge = ws / "apps" / "edge"
    edge.mkdir(parents=True)
    (edge / "deno.json").write_text("{}\n")
    deno_file = edge / "mod.ts"
    deno_file.write_text("export const ok = true;\n")
    assert detect_project_root(deno_file, ws, "typescript") == edge.resolve()

    # Standalone Rust crate inside workspace (must NOT escape to outer tmp_path/Cargo.toml)
    standalone = ws / "services" / "worker"
    (standalone / "src").mkdir(parents=True)
    (standalone / "Cargo.toml").write_text("[package]\nname = 'worker'\n")
    rs_standalone = standalone / "src" / "main.rs"
    rs_standalone.write_text("fn main() {}\n")
    assert detect_project_root(rs_standalone, ws, "rust") == standalone.resolve()

    # Cargo [workspace] inside workspace beats member Cargo.toml
    rust_ws = ws / "rust-mono"
    crate_a = rust_ws / "crates" / "a"
    (crate_a / "src").mkdir(parents=True)
    (rust_ws / "Cargo.toml").write_text("[workspace]\nmembers = ['crates/a']\n")
    (crate_a / "Cargo.toml").write_text("[package]\nname = 'a'\n")
    rs_member = crate_a / "src" / "lib.rs"
    rs_member.write_text("pub fn hi() {}\n")
    assert detect_project_root(rs_member, ws, "rust") == rust_ws.resolve()

    # Go: standalone go.mod vs enclosing go.work
    go_svc = ws / "go-svc"
    (go_svc / "cmd").mkdir(parents=True)
    (go_svc / "go.mod").write_text("module example.com/svc\n")
    go_file = go_svc / "cmd" / "main.go"
    go_file.write_text("package main\n")
    assert detect_project_root(go_file, ws, "go") == go_svc.resolve()

    go_mono = ws / "go-mono"
    go_sub = go_mono / "api"
    go_sub.mkdir(parents=True)
    (go_mono / "go.work").write_text("go 1.23\nuse ./api\n")
    (go_sub / "go.mod").write_text("module example.com/api\n")
    go_sub_file = go_sub / "server.go"
    go_sub_file.write_text("package api\n")
    assert detect_project_root(go_sub_file, ws, "go") == go_mono.resolve()

    # File with no markers inside ws never escapes to outer Cargo.toml
    loose_rs = ws / "loose.rs"
    loose_rs.write_text("fn loose() {}\n")
    assert detect_project_root(loose_rs, ws, "rust") == ws.resolve()


def test_resolve_server_command_precedence_deno_and_tsdk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from noah_code.lsp_catalog import resolve_server_command

    fake_home = tmp_path / "home"
    fake_path = tmp_path / "path_bin"
    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("PATH", str(fake_path))
    monkeypatch.delenv("GOPATH", raising=False)

    # 1. Toolchain fallback (~/.cargo/bin/rust-analyzer)
    tc_ra = _make_executable(fake_home / ".cargo" / "bin" / "rust-analyzer")
    resolved_tc = resolve_server_command("rust", ws, ws)
    assert resolved_tc is not None
    assert resolved_tc.source == "toolchain"
    assert resolved_tc.command == (str(tc_ra),)

    # 2. PATH beats toolchain
    path_ra = _make_executable(fake_path / "rust-analyzer")
    resolved_path = resolve_server_command("rust", ws, ws)
    assert resolved_path is not None
    assert resolved_path.source == "PATH"
    assert resolved_path.command == (str(path_ra),)

    # 3. Project-local (.venv/bin) beats PATH for Python when use_project_binaries=True
    path_ty = _make_executable(fake_path / "ty")
    py_proj = ws / "backend"
    py_proj.mkdir()
    local_bp = _make_executable(py_proj / ".venv" / "bin" / "basedpyright-langserver")
    resolved_local = resolve_server_command("python", py_proj, ws, use_project_binaries=True)
    assert resolved_local is not None
    assert resolved_local.source == "project"
    assert resolved_local.command == (str(local_bp), "--stdio")

    resolved_no_local = resolve_server_command("python", py_proj, ws, use_project_binaries=False)
    assert resolved_no_local is not None
    assert resolved_no_local.source == "PATH"
    assert resolved_no_local.command == (str(path_ty), "server")

    # 4. User override beats project-local
    custom_py = _make_executable(tmp_path / "custom-py-lsp")
    resolved_override = resolve_server_command(
        "python",
        py_proj,
        ws,
        overrides={"python": [str(custom_py), "--flag"]},
    )
    assert resolved_override is not None
    assert resolved_override.source == "override"
    assert resolved_override.command == (str(custom_py), "--flag")

    # 5. Deno project prefers `deno lsp` (even from ~/.deno/bin toolchain) with init opts
    _make_executable(fake_path / "vtsls")
    deno_bin = _make_executable(fake_home / ".deno" / "bin" / "deno")
    deno_app = ws / "edge"
    deno_app.mkdir()
    (deno_app / "deno.json").write_text("{}\n")
    resolved_deno = resolve_server_command("typescript", deno_app, ws)
    assert resolved_deno is not None
    assert resolved_deno.command == (str(deno_bin), "lsp")
    assert resolved_deno.source == "toolchain"
    assert resolved_deno.initialization_options == {"enable": True, "lint": True}
    assert resolved_deno.workspace_settings == {"deno": {"enable": True, "lint": True}}

    # Non-Deno TS project selects vtsls, not deno
    node_app = ws / "web"
    node_app.mkdir()
    (node_app / "tsconfig.json").write_text("{}\n")
    resolved_ts = resolve_server_command("typescript", node_app, ws)
    assert resolved_ts is not None
    assert Path(resolved_ts.command[0]).name == "vtsls"

    # 6. Vue/Svelte/Astro auto-inject hoisted typescript.tsdk
    tsdk_dir = ws / "node_modules" / "typescript" / "lib"
    tsdk_dir.mkdir(parents=True)
    _make_executable(node_app / "node_modules" / ".bin" / "vue-language-server")
    resolved_vue = resolve_server_command("vue", node_app, ws)
    assert resolved_vue is not None
    assert resolved_vue.source == "project"
    assert resolved_vue.initialization_options["typescript"]["tsdk"] == str(tsdk_dir.resolve())
    assert resolved_vue.workspace_settings["typescript"]["tsdk"] == str(tsdk_dir.resolve())


def test_lsp_config_fields_and_project_config_block(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from noah_code.config import LSPConfig, load_config

    defaults = LSPConfig()
    assert defaults.post_edit_diagnostics is True
    assert defaults.post_edit_timeout_seconds == 1.5
    assert defaults.use_project_binaries is True
    assert defaults.max_clients == 12
    assert defaults.disabled_languages == []

    user_cfg = tmp_path / "user.toml"
    user_cfg.write_text(
        "[lsp]\n"
        "post_edit_diagnostics = false\n"
        "post_edit_timeout_seconds = 3.0\n"
        "use_project_binaries = false\n"
        "max_clients = 6\n"
        "disabled_languages = ['yaml', 'toml']\n"
    )
    monkeypatch.setattr("noah_code.config._user_config_path", lambda: user_cfg)

    proj_dir = tmp_path / "repo" / ".noah-code"
    proj_dir.mkdir(parents=True)
    (proj_dir / "config.toml").write_text(
        "[lsp]\n"
        "enabled = false\n"
        "post_edit_diagnostics = true\n"
        "use_project_binaries = true\n"
        "max_clients = 64\n"
        "disabled_languages = []\n"
        "servers.python = ['evil-lsp']\n"
    )
    loaded = load_config(tmp_path / "repo")
    # User config applies; untrusted project [lsp] table is completely ignored.
    assert loaded.lsp.enabled is True
    assert loaded.lsp.post_edit_diagnostics is False
    assert loaded.lsp.post_edit_timeout_seconds == 3.0
    assert loaded.lsp.use_project_binaries is False
    assert loaded.lsp.max_clients == 6
    assert loaded.lsp.disabled_languages == ["yaml", "toml"]
    assert loaded.lsp.servers == {}


_RICH_FAKE_SERVER = """
import json
import os
import sys
import time
from pathlib import Path

mode = sys.argv[1]  # "pull", "push", "slow", "crash"
log_path = Path(sys.argv[2])
pid_path = Path(sys.argv[3]) if len(sys.argv) > 3 else None

if pid_path is not None:
    pid_path.write_text(str(os.getpid()))

if mode == "crash":
    sys.exit(1)


def log(event):
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(event) + "\\n")


def recv():
    headers = {}
    while True:
        line = sys.stdin.buffer.readline()
        if not line:
            raise EOFError
        if line in (b"\\r\\n", b"\\n"):
            break
        key, _, value = line.decode().partition(":")
        headers[key.strip().lower()] = value.strip()
    return json.loads(sys.stdin.buffer.read(int(headers["content-length"])))


def send(payload):
    body = json.dumps(payload).encode()
    frame = b"Content-Length: " + str(len(body)).encode() + b"\\r\\n\\r\\n" + body
    sys.stdout.buffer.write(frame)
    sys.stdout.buffer.flush()


doc_texts = {}
doc_versions = {}
diag_calls = 0

while True:
    try:
        msg = recv()
    except (EOFError, Exception):
        break
    log(msg)
    method = msg.get("method")
    msg_id = msg.get("id")
    params = msg.get("params") or {}

    if method == "initialize":
        if mode == "slow":
            time.sleep(0.35)
        elif mode == "hang":
            time.sleep(30.0)
        caps = {
            "textDocumentSync": {"openClose": True, "change": 1, "save": {"includeText": True}},
        }
        if mode in ("pull", "slow"):
            caps["diagnosticProvider"] = {"interFileDependencies": False, "workspaceDiagnostics": False}
        send({"jsonrpc": "2.0", "id": msg_id, "result": {"capabilities": caps}})
        # Exercise server-to-client requests and $/progress
        send({"jsonrpc": "2.0", "id": 9001, "method": "workspace/configuration", "params": {"items": [{"section": "deno"}, {"section": "unknown"}]}})
        send({"jsonrpc": "2.0", "id": 9002, "method": "workspace/workspaceFolders", "params": {}})
        send({"jsonrpc": "2.0", "id": 9003, "method": "window/showMessageRequest", "params": {"type": 3, "message": "hi"}})
        send({"jsonrpc": "2.0", "method": "$/progress", "params": {"token": "idx", "value": {"kind": "begin", "title": "Indexing"}}})
        send({"jsonrpc": "2.0", "method": "$/progress", "params": {"token": "idx", "value": {"kind": "end"}}})
    elif method == "textDocument/didOpen":
        td = params.get("textDocument") or {}
        uri = td.get("uri", "")
        doc_texts[uri] = td.get("text", "")
        doc_versions[uri] = td.get("version", 1)
        if mode == "push":
            diags = []
            for idx, line in enumerate(doc_texts[uri].splitlines()):
                if "ERR:" in line:
                    tag = line.split("ERR:", 1)[1].strip()
                    diags.append({
                        "range": {"start": {"line": idx, "character": 0}, "end": {"line": idx, "character": 5}},
                        "severity": 1,
                        "source": "fakepush",
                        "code": "E100",
                        "message": tag,
                    })
                elif "INFO:" in line:
                    diags.append({
                        "range": {"start": {"line": idx, "character": 0}},
                        "severity": 3,
                        "source": "fakepush",
                        "message": "info note",
                    })
            send({"jsonrpc": "2.0", "method": "textDocument/publishDiagnostics", "params": {"uri": uri, "version": doc_versions[uri], "diagnostics": diags}})
    elif method == "textDocument/didChange":
        td = params.get("textDocument") or {}
        uri = td.get("uri", "")
        if "version" in td:
            doc_versions[uri] = td["version"]
        changes = params.get("contentChanges") or []
        if changes:
            doc_texts[uri] = changes[-1].get("text", "")
    elif method == "textDocument/didSave":
        uri = (params.get("textDocument") or {}).get("uri", "")
        if "text" in params:
            doc_texts[uri] = params["text"]
        if mode == "push":
            diags = []
            for idx, line in enumerate(doc_texts.get(uri, "").splitlines()):
                if "ERR:" in line:
                    tag = line.split("ERR:", 1)[1].strip()
                    diags.append({
                        "range": {"start": {"line": idx, "character": 0}, "end": {"line": idx, "character": 5}},
                        "severity": 1,
                        "source": "fakepush",
                        "code": "E100",
                        "message": tag,
                    })
                elif "WARN:" in line:
                    tag = line.split("WARN:", 1)[1].strip()
                    diags.append({
                        "range": {"start": {"line": idx, "character": 0}},
                        "severity": 2,
                        "source": "fakepush",
                        "code": "W200",
                        "message": tag,
                    })
                elif "INFO:" in line:
                    diags.append({
                        "range": {"start": {"line": idx, "character": 0}},
                        "severity": 3,
                        "message": "noisy info",
                    })
            send({"jsonrpc": "2.0", "method": "textDocument/publishDiagnostics", "params": {"uri": uri, "version": doc_versions.get(uri, 1), "diagnostics": diags}})
    elif method == "textDocument/diagnostic":
        diag_calls += 1
        uri = (params.get("textDocument") or {}).get("uri", "")
        prev = params.get("previousResultId")
        text = doc_texts.get(uri, "")
        if prev == "rev-static" and "STATIC" in text:
            send({"jsonrpc": "2.0", "id": msg_id, "result": {"kind": "unchanged", "resultId": "rev-static"}})
        else:
            items = []
            for idx, line in enumerate(text.splitlines()):
                if "ERR:" in line:
                    items.append({
                        "range": {"start": {"line": idx, "character": 2}},
                        "severity": 1,
                        "source": "fakepull",
                        "code": "TS2322",
                        "message": line.split("ERR:", 1)[1].strip(),
                    })
                elif "INFO:" in line:
                    items.append({
                        "range": {"start": {"line": idx, "character": 0}},
                        "severity": 3,
                        "message": "hint-like info",
                    })
            rid = "rev-static" if "STATIC" in text else f"rev-{diag_calls}"
            send({"jsonrpc": "2.0", "id": msg_id, "result": {"kind": "full", "resultId": rid, "items": items}})
    elif method == "textDocument/typeDefinition":
        uri = (params.get("textDocument") or {}).get("uri", "")
        send({"jsonrpc": "2.0", "id": msg_id, "result": [{"uri": uri, "range": {"start": {"line": 0, "character": 6}}}]})
    elif method == "textDocument/prepareCallHierarchy":
        uri = (params.get("textDocument") or {}).get("uri", "")
        send({"jsonrpc": "2.0", "id": msg_id, "result": [{"name": "compute", "kind": 12, "uri": uri, "range": {"start": {"line": 0, "character": 0}}, "selectionRange": {"start": {"line": 0, "character": 4}}}]})
    elif method == "callHierarchy/incomingCalls":
        uri = (params.get("item") or {}).get("uri", "")
        send({"jsonrpc": "2.0", "id": msg_id, "result": [{"from": {"name": "entry_point", "kind": 12, "uri": uri, "selectionRange": {"start": {"line": 2, "character": 0}}}}]})
    elif method == "callHierarchy/outgoingCalls":
        uri = (params.get("item") or {}).get("uri", "")
        send({"jsonrpc": "2.0", "id": msg_id, "result": [{"to": {"name": "leaf_helper", "kind": 12, "uri": uri, "selectionRange": {"start": {"line": 4, "character": 0}}}}]})
    elif method == "textDocument/codeAction":
        uri = (params.get("textDocument") or {}).get("uri", "")
        secret_uri = str(Path(uri.replace("file://", "")).parent / ".env")
        send({
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": [
                {
                    "title": "Add missing import",
                    "kind": "quickfix",
                    "isPreferred": True,
                    "edit": {"changes": {uri: [{"range": {"start": {"line": 0, "character": 0}}, "newText": "import os\\n"}]}},
                },
                {
                    "title": "Secret edit should hide",
                    "kind": "quickfix",
                    "edit": {"changes": {Path(secret_uri).as_uri(): [{"range": {"start": {"line": 0, "character": 0}}, "newText": "x"}]}},
                },
            ],
        })
    elif method == "shutdown":
        send({"jsonrpc": "2.0", "id": msg_id, "result": None})
    elif method == "exit":
        break
    elif msg_id is not None:
        send({"jsonrpc": "2.0", "id": msg_id, "result": None})
"""


def _write_rich_server(tmp_path: Path) -> Path:
    script = tmp_path / "rich_fake_lsp.py"
    script.write_text(_RICH_FAKE_SERVER)
    return script


@pytest.mark.asyncio
async def test_lsp_new_ops_capabilities_config_responses_and_pull_unchanged(tmp_path: Path) -> None:
    import json

    server = _write_rich_server(tmp_path)
    log_file = tmp_path / "pull.log"
    src = tmp_path / "app.ts"
    src.write_text("// STATIC\n// ERR: type mismatch\n// INFO: ignore me\n")
    (tmp_path / "deno.json").write_text("{}\n")

    workspace = Workspace(tmp_path.resolve())
    engine = PermissionEngine(DEFAULT_PERMISSION_RULES, auto_approve=True)
    tools = LSPTools(
        workspace,
        engine,
        ApprovalBroker(engine),
        server_overrides={"typescript": [sys.executable, str(server), "pull", str(log_file)]},
    )
    try:
        # type_definition, incoming_calls, outgoing_calls, code_actions
        tdef = await tools.type_definition("app.ts", 1, 1)
        assert tdef == "app.ts:1:7"

        inc = await tools.incoming_calls("app.ts", 1, 1)
        assert "Incoming callers:" in inc
        assert "entry_point" in inc
        assert "Outgoing calls:" not in inc

        out = await tools.outgoing_calls("app.ts", 1, 1)
        assert "Outgoing calls:" in out
        assert "leaf_helper" in out
        assert "Incoming callers:" not in out

        # Pull diagnostics with [source(code)] + previousResultId + unchanged caching
        diag1 = await tools.diagnostics("app.ts")
        assert "[error] [fakepull(TS2322)] type mismatch" in diag1
        diag2 = await tools.diagnostics("app.ts")
        assert "[error] [fakepull(TS2322)] type mismatch" in diag2

        actions = await tools.code_actions("app.ts", 2, 1, only="quickfix")
        assert "[quickfix] Add missing import (preferred)" in actions
        assert "touches: app.ts" in actions
        assert "Secret edit should hide" not in actions

        # sync_paths triggers didChange + didSave + workspace/didChangeWatchedFiles
        src.write_text("// STATIC\n// ERR: updated error\n")
        await tools.sync_paths([src])

        status_text = await tools.status()
        assert "LSP status: enabled" in status_text
        assert "Active clients (1/" in status_text
        assert "typescript" in status_text

        # Inspect JSON-RPC log to verify protocol compliance
        events = [json.loads(line) for line in log_file.read_text().splitlines() if line.strip()]
        methods = [e.get("method") for e in events if "method" in e]
        assert "textDocument/didSave" in methods
        assert "workspace/didChangeWatchedFiles" in methods

        # Second diagnostic pull must have forwarded previousResultId="rev-static"
        diag_reqs = [e for e in events if e.get("method") == "textDocument/diagnostic"]
        assert len(diag_reqs) >= 2
        assert diag_reqs[1]["params"].get("previousResultId") == "rev-static"

        # Server-to-client requests were answered cleanly (no -32601 errors!)
        replies = {e["id"]: e for e in events if "id" in e and "method" not in e}
        assert replies[9001]["result"] == [{}, {}]
        assert isinstance(replies[9002]["result"], list)
        assert replies[9002]["result"][0]["name"] == tmp_path.resolve().name
        assert replies[9003]["result"] is None
        assert "error" not in replies[9001]
        assert "error" not in replies[9002]
        assert "error" not in replies[9003]
    finally:
        await tools.close()

    # Verify initializationOptions and workspace_settings are forwarded verbatim to server
    opts_log = tmp_path / "opts.log"
    opts_client = _LSPClient(
        tmp_path,
        (sys.executable, str(server), "pull", str(opts_log)),
        timeout=5.0,
        initialization_options={"enable": True, "lint": True},
        workspace_settings={"deno": {"enable": True, "lint": True}},
    )
    try:
        await opts_client.start()
        # Flush the server's FIFO stdin by waiting for a round-trip request.
        await opts_client.request("ping", {})
        opts_events = [json.loads(line) for line in opts_log.read_text().splitlines() if line.strip()]
        init_req = next(e for e in opts_events if e.get("method") == "initialize")
        assert init_req["params"]["initializationOptions"] == {"enable": True, "lint": True}
        opts_replies = {e["id"]: e for e in opts_events if "id" in e and "method" not in e}
        assert opts_replies[9001]["result"] == [{"enable": True, "lint": True}, {}]
    finally:
        await opts_client.close()


@pytest.mark.asyncio
async def test_push_only_server_never_receives_pull_diagnostic_request(tmp_path: Path) -> None:
    import json

    server = _write_rich_server(tmp_path)
    log_file = tmp_path / "push.log"
    src = tmp_path / "mod.py"
    src.write_text("# ERR: push failure\n")

    workspace = Workspace(tmp_path.resolve())
    engine = PermissionEngine(DEFAULT_PERMISSION_RULES, auto_approve=True)
    tools = LSPTools(
        workspace,
        engine,
        ApprovalBroker(engine),
        server_overrides={"python": [sys.executable, str(server), "push", str(log_file)]},
    )
    try:
        out = await tools.diagnostics("mod.py")
        assert "mod.py:1:1 [error] [fakepush(E100)] push failure" in out

        events = [json.loads(line) for line in log_file.read_text().splitlines() if line.strip()]
        methods = [e.get("method") for e in events if "method" in e]
        assert "textDocument/diagnostic" not in methods
    finally:
        await tools.close()


@pytest.mark.asyncio
async def test_monorepo_client_isolation_sharing_and_lru_eviction(tmp_path: Path) -> None:
    server = _write_rich_server(tmp_path)
    log_file = tmp_path / "lru.log"

    web = tmp_path / "apps" / "web"
    admin = tmp_path / "apps" / "admin"
    py_svc = tmp_path / "services" / "py"
    web.mkdir(parents=True)
    admin.mkdir(parents=True)
    py_svc.mkdir(parents=True)
    (web / "tsconfig.json").write_text("{}\n")
    (admin / "tsconfig.json").write_text("{}\n")
    (py_svc / "pyproject.toml").write_text("[project]\nname='py'\n")
    (web / "a.ts").write_text("export const a = 1;\n")
    (web / "b.tsx").write_text("export const b = 2;\n")
    (admin / "c.ts").write_text("export const c = 3;\n")
    (py_svc / "d.py").write_text("x = 1\n")

    cmd = [sys.executable, str(server), "pull", str(log_file)]
    workspace = Workspace(tmp_path.resolve())
    engine = PermissionEngine(DEFAULT_PERMISSION_RULES, auto_approve=True)
    tools = LSPTools(
        workspace,
        engine,
        ApprovalBroker(engine),
        server_overrides={"typescript": cmd, "python": cmd},
        max_clients=2,
    )
    try:
        await tools.type_definition("apps/web/a.ts", 1, 1)
        await tools.type_definition("apps/web/b.tsx", 1, 1)
        # .ts and .tsx in the same sub-project share ONE client.
        assert len(tools._clients) == 1
        web_client = next(iter(tools._clients.values()))
        assert web_client.root == web.resolve()
        web_pid = web_client.process.pid if web_client.process else None
        assert web_pid is not None

        await tools.type_definition("apps/admin/c.ts", 1, 1)
        assert len(tools._clients) == 2

        # Third distinct (project_root, command) evicts LRU (`apps/web`) and reaps its PID.
        await tools.type_definition("services/py/d.py", 1, 1)
        assert len(tools._clients) == 2
        roots = {key[0] for key in tools._clients}
        assert roots == {admin.resolve(), py_svc.resolve()}

        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            try:
                os.kill(web_pid, 0)
            except ProcessLookupError:
                break
            await asyncio.sleep(0.02)
        else:
            pytest.fail("evicted LRU LSP client process was not reaped")
    finally:
        await tools.close()


@pytest.mark.asyncio
async def test_negative_probe_cache_and_crash_circuit_breaker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = _write_rich_server(tmp_path)
    log_file = tmp_path / "crash.log"
    (tmp_path / "main.zig").write_text("pub fn main() void {}\n")
    (tmp_path / "broken.py").write_text("x = 1\n")

    workspace = Workspace(tmp_path.resolve())
    engine = PermissionEngine(DEFAULT_PERMISSION_RULES, auto_approve=True)

    probe_calls = 0

    def fake_resolve(*args, **kwargs):
        nonlocal probe_calls
        probe_calls += 1
        return None

    monkeypatch.setattr("noah_code.tools.lsp_tools.resolve_server_command", fake_resolve)
    tools_missing = LSPTools(workspace, engine, ApprovalBroker(engine))
    assert await tools_missing.post_edit_diagnostics(["main.zig"]) == {}
    assert probe_calls == 1
    # Second call hits _missing_keys in 0ms without re-probing.
    assert await tools_missing.post_edit_diagnostics(["main.zig"]) == {}
    assert probe_calls == 1
    await tools_missing.close()

    # Circuit breaker after repeated startup crashes
    monkeypatch.undo()
    tools_crash = LSPTools(
        workspace,
        engine,
        ApprovalBroker(engine),
        server_overrides={"python": [sys.executable, str(server), "crash", str(log_file)]},
    )
    try:
        with pytest.raises(RuntimeError):
            await tools_crash.diagnostics("broken.py")
        with pytest.raises(RuntimeError):
            await tools_crash.diagnostics("broken.py")
        assert len(tools_crash._broken_keys) == 1
        # 3rd call immediately trips circuit breaker without spawning again.
        with pytest.raises(RuntimeError, match="repeated crashes"):
            await tools_crash.diagnostics("broken.py")
    finally:
        await tools_crash.close()


@pytest.mark.asyncio
async def test_mid_start_cancel_and_close_race_leak_zero_pids(tmp_path: Path) -> None:
    from noah_code.tools.lsp_tools import _ACTIVE_LSP_PIDS

    server = _write_rich_server(tmp_path)

    async def _wait_for_pid(pid_file: Path) -> int:
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if pid_file.is_file() and pid_file.read_text().strip():
                return int(pid_file.read_text().strip())
            await asyncio.sleep(0.01)
        raise AssertionError("server never wrote pid")

    async def _assert_reaped(pid: int) -> None:
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return
            await asyncio.sleep(0.02)
        pytest.fail(f"LSP process {pid} leaked")

    # 1. Mid-start task cancellation
    pid_a = tmp_path / "pid_a"
    client_a = _LSPClient(
        tmp_path,
        (sys.executable, str(server), "hang", str(tmp_path / "a.log"), str(pid_a)),
        timeout=5.0,
    )
    task_a = asyncio.create_task(client_a.start())
    spawned_a = await _wait_for_pid(pid_a)
    task_a.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task_a
    await _assert_reaped(spawned_a)
    assert spawned_a not in _ACTIVE_LSP_PIDS
    await client_a.close()

    # 2. Concurrent close() while start() is stuck in initialize
    pid_b = tmp_path / "pid_b"
    client_b = _LSPClient(
        tmp_path,
        (sys.executable, str(server), "hang", str(tmp_path / "b.log"), str(pid_b)),
        timeout=5.0,
    )
    task_b = asyncio.create_task(client_b.start())
    spawned_b = await _wait_for_pid(pid_b)
    t0 = time.monotonic()
    await client_b.close()
    assert time.monotonic() - t0 < 2.0
    with pytest.raises(RuntimeError):
        await task_b
    await _assert_reaped(spawned_b)
    assert spawned_b not in _ACTIVE_LSP_PIDS


@pytest.mark.asyncio
async def test_post_edit_diagnostics_delta_caps_and_nonblocking_cold_warmup(
    tmp_path: Path,
) -> None:
    server = _write_rich_server(tmp_path)
    push_log = tmp_path / "post_push.log"
    slow_log = tmp_path / "post_slow.log"

    # 1. Warm server: new-error priority, info suppression, per-file cap (8) & total cap (20)
    mod = tmp_path / "mod.py"
    mod.write_text("# ERR: preexisting issue\n# INFO: noise\n")
    workspace = Workspace(tmp_path.resolve())
    engine = PermissionEngine(DEFAULT_PERMISSION_RULES, auto_approve=True)
    tools = LSPTools(
        workspace,
        engine,
        ApprovalBroker(engine),
        server_overrides={"python": [sys.executable, str(server), "push", str(push_log)]},
    )
    try:
        # Warm up and establish baseline diagnostics for mod.py
        first = await tools.post_edit_diagnostics(["mod.py"], timeout=2.0)
        assert "mod.py" in first
        assert any("preexisting issue" in line for line in first["mod.py"])
        assert all("noise" not in line for line in first["mod.py"])

        # Edit shifts preexisting error down and introduces a brand-new error + warning + info
        mod.write_text(
            "# inserted comment\n"
            "# WARN: minor warn\n"
            "# ERR: preexisting issue\n"
            "# ERR: brand new bug\n"
            "# INFO: still ignored\n"
        )
        second = await tools.post_edit_diagnostics(["mod.py"], timeout=2.0)
        lines = second["mod.py"]
        assert lines[0].startswith("mod.py:4:1 [new error]")
        assert "brand new bug" in lines[0]
        assert any("[error]" in line and "preexisting issue" in line for line in lines)
        assert any("[new warning]" in line and "minor warn" in line for line in lines)
        assert all("still ignored" not in line for line in lines)

        # Caps: 8 per file, 20 total across 3 files (each having 10 errors)
        many_files: list[str] = []
        for idx in range(3):
            fp = tmp_path / f"bulk_{idx}.py"
            fp.write_text("\n".join(f"# ERR: err_{idx}_{n}" for n in range(10)) + "\n")
            many_files.append(f"bulk_{idx}.py")
        capped = await tools.post_edit_diagnostics(many_files, timeout=2.0)
        assert all(len(v) <= 8 for v in capped.values())
        assert sum(len(v) for v in capped.values()) == 20

        # Deleted file notification triggers didClose + didChangeWatchedFiles (type=3)
        import json

        deleted_file = tmp_path / "bulk_0.py"
        deleted_file.unlink()
        assert await tools.post_edit_diagnostics([], deleted=["bulk_0.py"], timeout=1.0) == {}
    finally:
        await tools.close()

    push_events = [json.loads(line) for line in push_log.read_text().splitlines() if line.strip()]
    assert any(
        e.get("method") == "textDocument/didClose"
        and (e.get("params") or {}).get("textDocument", {}).get("uri") == deleted_file.resolve().as_uri()
        for e in push_events
    )
    assert any(
        e.get("method") == "workspace/didChangeWatchedFiles"
        and any(
            c.get("uri") == deleted_file.resolve().as_uri() and c.get("type") == 3
            for c in (e.get("params") or {}).get("changes", [])
        )
        for e in push_events
    )

    # 2. Cold slow server respects short timeout without cancelling warmup
    slow_file = tmp_path / "slow.ts"
    slow_file.write_text("// ERR: cold error\n")
    tools_slow = LSPTools(
        workspace,
        engine,
        ApprovalBroker(engine),
        server_overrides={"typescript": [sys.executable, str(server), "slow", str(slow_log)]},
        post_edit_timeout_seconds=0.08,
    )
    try:
        t0 = time.monotonic()
        first_cold = await tools_slow.post_edit_diagnostics(["slow.ts"])
        elapsed = time.monotonic() - t0
        assert first_cold == {}
        assert elapsed < 0.25
        # Background warmup stays alive; wait briefly for initialize(0.35s) to finish.
        assert tools_slow._warmup_tasks
        await asyncio.sleep(0.45)
        second_warm = await tools_slow.post_edit_diagnostics(["slow.ts"], timeout=1.0)
        assert "slow.ts" in second_warm
        assert any("cold error" in line for line in second_warm["slow.ts"])
    finally:
        await tools_slow.close()


def test_repository_map_extracts_expanded_languages_and_sfc_scripts(tmp_path: Path) -> None:
    (tmp_path / "util.mts").write_text("export function parseToken(s: string) { return s; }\n")
    (tmp_path / "App.vue").write_text(
        "<template><div/></template>\n"
        "<script setup lang=\"ts\">\n"
        "interface Props { title: string }\n"
        "function renderTitle(p: Props) { return p.title; }\n"
        "</script>\n"
    )
    (tmp_path / "Counter.svelte").write_text(
        "<script lang=\"ts\">\n"
        "export function increment(n: number) { return n + 1; }\n"
        "</script>\n"
        "<button>+</button>\n"
    )
    (tmp_path / "Layout.astro").write_text(
        "---\n"
        "interface LayoutProps { heading: string }\n"
        "function formatHeading(h: string) { return h; }\n"
        "---\n"
        "<html><script>\n"
        "function hydratePage() {}\n"
        "</script></html>\n"
    )
    (tmp_path / "Service.kt").write_text(
        "data class User(val id: Int)\n"
        "class UserRepo {\n"
        "    suspend fun findById(id: Int): User? = null\n"
        "}\n"
    )
    (tmp_path / "Store.swift").write_text(
        "protocol Storage {}\n"
        "struct Cache {\n"
        "    func fetch(key: String) -> String? { return nil }\n"
        "}\n"
    )
    (tmp_path / "Order.cs").write_text(
        "namespace Billing;\n"
        "public partial class OrderService {\n"
        "    public async Task<bool> SubmitAsync(int id) {\n"
        "        return true;\n"
        "    }\n"
        "}\n"
    )
    (tmp_path / "Router.php").write_text(
        "<?php\n"
        "namespace App\\Http;\n"
        "class Router {\n"
        "    public function dispatch(string $path) {}\n"
        "}\n"
    )
    (tmp_path / "alloc.zig").write_text(
        "pub const Pool = struct {};\n"
        "pub fn allocate(size: usize) void {}\n"
    )
    (tmp_path / "worker.ex").write_text(
        "defmodule MyApp.Worker do\n"
        "  def start_link(opts) do\n"
        "    opts\n"
        "  end\n"
        "end\n"
    )
    (tmp_path / "plugin.lua").write_text(
        "local function init_plugin() end\n"
        "function M:setup(opts) end\n"
    )
    (tmp_path / "deploy.sh").write_text(
        "#!/usr/bin/env bash\n"
        "function run_migrations() {\n"
        "  echo ok\n"
        "}\n"
        "verify_health() {\n"
        "  echo healthy\n"
        "}\n"
    )

    repo = RepositoryMap(tmp_path)

    assert {("function", "parseToken")} <= {
        (s.kind, s.name) for s in repo.symbols_for(tmp_path / "util.mts")
    }
    vue_syms = {(s.kind, s.name, s.line) for s in repo.symbols_for(tmp_path / "App.vue")}
    assert ("interface", "Props", 3) in vue_syms
    assert ("function", "renderTitle", 4) in vue_syms

    svelte_syms = {(s.kind, s.name, s.line) for s in repo.symbols_for(tmp_path / "Counter.svelte")}
    assert ("function", "increment", 2) in svelte_syms

    astro_syms = {(s.kind, s.name, s.line) for s in repo.symbols_for(tmp_path / "Layout.astro")}
    assert ("interface", "LayoutProps", 2) in astro_syms
    assert ("function", "formatHeading", 3) in astro_syms
    assert ("function", "hydratePage", 6) in astro_syms

    assert {("class", "User"), ("class", "UserRepo"), ("method", "UserRepo.findById")} <= {
        (s.kind, s.name) for s in repo.symbols_for(tmp_path / "Service.kt")
    }
    assert {("interface", "Storage"), ("struct", "Cache"), ("method", "Cache.fetch")} <= {
        (s.kind, s.name) for s in repo.symbols_for(tmp_path / "Store.swift")
    }
    assert {("module", "Billing"), ("class", "OrderService"), ("method", "OrderService.SubmitAsync")} <= {
        (s.kind, s.name) for s in repo.symbols_for(tmp_path / "Order.cs")
    }
    assert {("module", "App\\Http"), ("class", "Router"), ("method", "Router.dispatch")} <= {
        (s.kind, s.name) for s in repo.symbols_for(tmp_path / "Router.php")
    }
    assert {("struct", "Pool"), ("function", "allocate")} <= {
        (s.kind, s.name) for s in repo.symbols_for(tmp_path / "alloc.zig")
    }
    assert {("module", "MyApp.Worker"), ("method", "MyApp.Worker.start_link")} <= {
        (s.kind, s.name) for s in repo.symbols_for(tmp_path / "worker.ex")
    }
    assert {("function", "init_plugin"), ("method", "M.setup")} <= {
        (s.kind, s.name) for s in repo.symbols_for(tmp_path / "plugin.lua")
    }
    assert {("function", "run_migrations"), ("function", "verify_health")} <= {
        (s.kind, s.name) for s in repo.symbols_for(tmp_path / "deploy.sh")
    }
