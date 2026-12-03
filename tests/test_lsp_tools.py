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
