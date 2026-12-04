"""Hermetic AF_UNIX daemon API, workspace isolation, multi-client SSE, and TUI RPC tests.

Every test runs under pytest's default `--disable-socket --allow-unix-socket` guard
with deterministic local hosts and real AF_UNIX sockets (zero network or LLM calls).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import socket
import sqlite3
import stat
import tempfile
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from noah_code import __version__
from noah_code.approvals import ApprovalRequest
from noah_code.commands import parse_slash
from noah_code.config import NoahCodeConfig
from noah_code.events import HostEvent, HostEventKind
from noah_code.host import HostResult
from noah_code.permissions import PermissionDecision
from noah_code.service import (
    DAEMON_PROTOCOL_VERSION,
    AgentService,
    HTTPService,
    ServiceError,
    ServiceUI,
    _peer_uid_from_socket,
    _resolve_workspace_config,
    serve_unix,
)
from noah_code.sessions import SessionMeta
from noah_code.steer import SteerQueue
from noah_code.tools.git_tools import DiffFile, DiffReview
from noah_code.usage import UsageSnapshot
from noah_code.workspace import Workspace
from noah_code.worktree import WorktreeInfo

TOKEN = "u" * 40


@contextlib.contextmanager
def short_unix_socket_path(name: str = "d.sock") -> Iterator[Path]:
    """Create a short AF_UNIX path under /tmp to stay well within macOS 104-byte sun_path."""
    with tempfile.TemporaryDirectory(prefix="noah-u-", dir="/tmp") as tmp_dir:
        os.chmod(tmp_dir, 0o700)
        yield Path(tmp_dir) / name


async def _unix_http(
    socket_path: Path,
    method: str,
    path: str,
    data: Any = None,
    *,
    token: str = TOKEN,
    headers: str = "",
) -> tuple[int, dict[str, Any]]:
    reader, writer = await asyncio.open_unix_connection(str(socket_path))
    body = json.dumps(data).encode() if data is not None else b""
    req = (
        f"{method} {path} HTTP/1.1\r\n"
        f"Host: localhost\r\n"
        f"Authorization: Bearer {token}\r\n"
        f"Content-Length: {len(body)}\r\n"
        f"{headers}\r\n"
    ).encode() + body
    writer.write(req)
    await writer.drain()
    raw = await asyncio.wait_for(reader.read(), 5)
    writer.close()
    await writer.wait_closed()
    head, payload = raw.split(b"\r\n\r\n", 1)
    return int(head.split()[1]), json.loads(payload)


async def _open_unix_sse(
    socket_path: Path,
    path: str,
    *,
    token: str = TOKEN,
    headers: str = "",
) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
    reader, writer = await asyncio.open_unix_connection(str(socket_path))
    writer.write(
        (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: localhost\r\n"
            f"Authorization: Bearer {token}\r\n"
            f"{headers}\r\n"
        ).encode()
    )
    await writer.drain()
    head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 5)
    assert b"200 OK" in head
    assert b"text/event-stream" in head
    return reader, writer


async def _read_sse_event(reader: asyncio.StreamReader, *, timeout: float = 5.0) -> dict[str, Any]:
    raw = await asyncio.wait_for(reader.readuntil(b"\n\n"), timeout)
    for line in raw.decode("utf-8").splitlines():
        if line.startswith("data: "):
            return json.loads(line[6:])
    raise AssertionError(f"missing data line in SSE frame: {raw!r}")


@dataclass
class _FakeSkill:
    registry_name: str
    name: str
    description: str
    source: str
    active: bool = False
    document_skill: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "registry_name": self.registry_name,
            "name": self.name,
            "description": self.description,
            "source": self.source,
            "active": self.active,
            "document_skill": self.document_skill,
        }


class RichFakeHost:
    """Deterministic host exercising the full AgentHost + TUI RPC surface."""

    def __init__(
        self,
        workspace: Workspace,
        config: NoahCodeConfig,
        *,
        ui: ServiceUI,
        session_meta: SessionMeta | None,
        store: Any,
        client_mcp_servers: dict[str, Any] | None = None,
    ) -> None:
        self.workspace = workspace
        self.config = config
        self.ui = ui
        self.store = store
        self.meta = session_meta
        self.closed = False
        self.started = asyncio.Event()
        self.waiting = asyncio.Event()
        self.task: asyncio.Task[Any] | None = None
        self._active_turn: asyncio.Task[Any] | None = None
        self.steer_queue = SteerQueue()
        self.queue_paused = False
        self._pending_attach_paths: list[Path] = []
        self._active_context_paths: set[Path] = set()
        self._mcp_attached: set[str] = set(config.mcp) | set(client_mcp_servers or {})
        self._mcp_errors: dict[str, str] = {"broken": "timeout API_KEY=secret-err"}
        self._custom_commands: dict[str, Any] = {
            "deploy": SimpleNamespace(
                name="deploy",
                description="Run deploy flow",
                mode="build",
                model=None,
                source="user:deploy.md",
            )
        }
        self.last_result: HostResult | None = None
        self.calls: list[tuple[str, Any]] = []
        self._mode = config.mode
        self._skills: list[_FakeSkill] = [
            _FakeSkill("cmd.review", "review", "Code review skill", "repo/.agents/skills/review")
        ]
        self._worktrees: list[WorktreeInfo] = [
            WorktreeInfo(name="main", branch="main", directory=workspace.root)
        ]

        # Build a lightweight fake agent matching the 5 UI touchpoints
        self._todos = [
            SimpleNamespace(id="t1", title="Ship daemon API", status="in_progress", notes="", priority="high")
        ]
        self._latest_turn = SimpleNamespace(
            turn_id="turn12345678",
            shell_may_bypass=False,
            mutations=[SimpleNamespace(path=str(workspace.root / "app.py"))],
        )
        self._journal = SimpleNamespace(
            can_undo=lambda: True,
            _redo=[self._latest_turn],
            last_turn_reversible=lambda: True,
            latest_turn=lambda: self._latest_turn,
            validate_undo=lambda: self._latest_turn,
        )
        self._git = SimpleNamespace(
            _review_signature=self._fake_review_signature,
            _review_path_error=lambda path: (
                "diff unavailable: secret path denied: .env" if path == ".env" else None
            ),
            change_fingerprints=self._fake_change_fingerprints,
        )
        self._lsp = SimpleNamespace(document_symbols=self._fake_document_symbols)
        self._verification = SimpleNamespace(snapshot=self._fake_verification_snapshot)
        self._agent = SimpleNamespace(
            mode=self._mode,
            set_mode=self._set_agent_mode,
            todos=SimpleNamespace(list_todos=lambda: list(self._todos)),
            journal=self._journal,
            git=self._git,
            lsp=self._lsp,
            ws=SimpleNamespace(_verification=self._verification),
        )
        self._checkpoints = SimpleNamespace(
            list=lambda: [{"ref": "refs/noah-code/checkpoints/1", "commit": "abc123def456", "seq": 1, "label": "init"}]
        )

    @property
    def agent(self) -> Any:
        return self._agent

    def _set_agent_mode(self, mode: str) -> None:
        self._mode = mode
        self._agent.mode = mode

    def _turn_running(self) -> bool:
        return self._active_turn is not None and not self._active_turn.done()

    async def _fake_review_signature(self, path: str) -> str:
        return f"sig-{path}"

    async def _fake_change_fingerprints(self) -> dict[str, tuple[object, ...]]:
        return {"unstaged:app.py": ("modified", "100644 deadbeef 0", 1, 2, 100, 0o100644)}

    async def _fake_document_symbols(self, path: str) -> str:
        return f"{path}:1  function main"

    async def _fake_verification_snapshot(self, since: float = 0.0) -> list[dict[str, Any]]:
        _ = since
        return [{"name": "pytest", "passed": True}]

    async def start(self) -> SessionMeta:
        self.meta = self.meta or self.store.create(
            self.workspace,
            model=self.config.model,
            mode=self.config.mode,
            reasoning_effort=self.config.reasoning_effort,
        )
        self.db = self.store.session_dir / self.meta.session_id / "session.db"
        with sqlite3.connect(self.db) as connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS events "
                "(insertion_order INTEGER PRIMARY KEY, event_id TEXT, event_type TEXT, data TEXT)"
            )
        return self.meta

    def record(self, kind: str, payload: dict[str, Any]) -> None:
        with sqlite3.connect(self.db) as connection:
            connection.execute(
                "INSERT INTO events(event_id,event_type,data) VALUES(?,?,?)",
                (str(time.time_ns()), kind, json.dumps(payload)),
            )

    def status_prompt(self) -> str:
        assert self.meta is not None
        return f"noah [{self._mode}|{self.meta.model}|{self.meta.session_id[:8]}]"

    def usage_snapshot(self) -> UsageSnapshot:
        return UsageSnapshot(
            calls=2,
            failed_calls=0,
            prompt_tokens=100,
            cached_tokens=40,
            completion_tokens=25,
            reasoning_tokens=5,
            cost_usd=0.0012,
            llm_seconds=0.5,
            tool_output_chars=120,
        )

    def work_snapshot(self) -> dict[str, list[dict[str, Any]]]:
        return {
            "agents": [{"id": "child-1", "agent": "reviewer", "state": "running"}],
            "jobs": [{"id": "job-1", "kind": "process", "name": "tests", "state": "running"}],
        }

    def work_job_logs(self, job_id: str, max_chars: int = 8000) -> str:
        return f"logs for {job_id}: ok API_KEY=should-be-redacted"[:max_chars]

    async def stop_work_item(self, unit: str, item_id: str) -> str:
        self.calls.append(("stop_work", (unit, item_id)))
        return f"stopped {unit}:{item_id}"

    async def work_agent_diff(self, task_id: str) -> str:
        return f"diff for {task_id}\n+token=secret-diff-token"

    async def apply_work_agent(self, task_id: str) -> str:
        return f"applied {task_id}"

    async def cleanup_work_agent(self, task_id: str) -> str:
        return f"cleaned {task_id}"

    async def follow_up_work_agent(self, task_id: str, prompt: str) -> str:
        return f"followed up {task_id}: {prompt}"

    def context_snapshot(self) -> list[dict[str, str]]:
        return [{"kind": "instruction", "label": "AGENTS.md", "detail": "repo"}]

    def list_skill_infos(self) -> list[_FakeSkill]:
        return list(self._skills)

    def skill_diagnostics(self) -> SimpleNamespace:
        return SimpleNamespace(
            to_dict=lambda: {
                "conflicts": [],
                "notices": ["ok"],
                "conflict_count": 0,
                "notice_count": 1,
                "has_issues": True,
            }
        )

    def add_skill_from_path(self, path: str) -> _FakeSkill:
        added = _FakeSkill("cmd.added", "added", "Added skill", path)
        self._skills.append(added)
        return added

    def mcp_server_health(self) -> dict[str, dict[str, Any]]:
        return {"docs": {"name": "docs", "calls": 3, "tool_errors": 0, "transport_errors": 0}}

    def list_mcp_infos(self) -> list[SimpleNamespace]:
        return [SimpleNamespace(name="docs", transport="http", target="https://mcp.example", source="user")]

    def list_mcp_presets(self) -> list[SimpleNamespace]:
        return [
            SimpleNamespace(
                key="context7",
                label="Context7",
                transport="http",
                target="https://context7.example",
                description="Docs lookup",
                env_var="CONTEXT7_KEY",
            )
        ]

    def list_importable_mcp_servers(self) -> list[tuple[str, dict[str, Any], str]]:
        return [
            ("ext-srv", {"command": "/bin/x", "env": {"API_KEY": "super-secret-env"}}, "claude")
        ]

    async def connect_mcp_server(self, name: str) -> str:
        if name == "missing":
            raise KeyError(f"unknown MCP server: {name}")
        self._mcp_attached.add(name)
        return f"Connected MCP server {name}"

    async def add_mcp_server(self, kind: str, name: str, target: str) -> str:
        self._mcp_attached.add(name)
        return f"Added {kind} {name} -> {target}"

    async def connect_mcp_preset(self, preset_key: str, *, env_value: str | None = None) -> str:
        _ = env_value
        self._mcp_attached.add(preset_key)
        return f"Connected preset {preset_key}"

    async def import_external_mcp_servers(self, names: list[str] | None = None) -> str:
        return f"Imported {names or ['ext-srv']}"

    async def remove_mcp_server(self, name: str) -> str:
        if name not in self._mcp_attached:
            raise KeyError(f"MCP server {name} is not in user mcp.json")
        self._mcp_attached.discard(name)
        return f"Removed MCP server {name}"

    def sandbox_isolation_status(self) -> dict[str, Any]:
        return {"mode": "seatbelt", "enabled": True, "env_scrubbing": True}

    def harness_metrics_snapshot(self) -> dict[str, Any]:
        return {"length_recoveries": 0, "loop_guard_events": 1, "mcp_calls": 3}

    def has_git_checkpoint(self) -> bool:
        return True

    def checkpoint_undo_preview(self) -> str:
        return "Git checkpoint available"

    def pending_attach_paths(self) -> tuple[Path, ...]:
        return tuple(self._pending_attach_paths)

    def active_context_paths(self) -> tuple[Path, ...]:
        return tuple(sorted(self._active_context_paths))

    def attach_context_path(self, raw_path: str | Path) -> Path:
        p = (self.workspace.root / Path(raw_path)).resolve()
        self._pending_attach_paths.append(p)
        return p

    def remove_pending_attach(self, index: int) -> Path | None:
        if 0 <= index < len(self._pending_attach_paths):
            return self._pending_attach_paths.pop(index)
        return None

    def enqueue_steer(self, text: str, attach_paths: list[Path] | None = None) -> bool:
        return self.steer_queue.push(text, attach_paths=attach_paths)

    def remove_queued_steer(self, index: int) -> bool:
        return self.steer_queue.remove(index) is not None

    def move_queued_steer(self, index: int, delta: int) -> bool:
        return self.steer_queue.move(index, delta)

    def recall_queued_steer(self, index: int | None = None) -> Any:
        return self.steer_queue.pop_last() if index is None else self.steer_queue.remove(index)

    def discard_queued_input(self) -> None:
        self.steer_queue.clear()
        self._pending_attach_paths.clear()

    async def diff_review(self) -> DiffReview:
        return DiffReview(
            files=[DiffFile(path="app.py", scope="unstaged", status="modified", additions=2, deletions=1)],
            captured_at=100.0,
        )

    async def diff_review_file(self, item: DiffFile) -> None:
        item.patch = "@@ -1 +1 @@\n-old\n+new\n"
        item.additions = 1
        item.deletions = 1
        item.loaded = True
        item.revision = f"sig-{item.path}"

    async def diff_diagnostics(self, item: DiffFile) -> None:
        item.diagnostics = "clean"

    async def revert_diff_file(
        self, path: str, scope: str, *, expected_revision: str | None = None
    ) -> str:
        return f"reverted {scope}:{path}@{expected_revision}"

    async def stage_diff_hunk(
        self, path: str, scope: str, hunk_patch: str, *, expected_revision: str | None = None
    ) -> str:
        _ = hunk_patch
        return f"staged hunk {scope}:{path}@{expected_revision}"

    async def revert_diff_hunk(
        self, path: str, scope: str, hunk_patch: str, *, expected_revision: str | None = None
    ) -> str:
        _ = hunk_patch
        return f"reverted hunk {scope}:{path}@{expected_revision}"

    async def undo_last_turn_async(
        self, *, use_checkpoint: bool = False, rewind_conversation: bool = False
    ) -> str:
        if rewind_conversation:
            await self.start_new_session()
            return "undid and rewound"
        return f"undid (checkpoint={use_checkpoint})"

    async def redo_last_turn_async(self) -> str:
        return "redid turn"

    async def restore_checkpoint_async(self, ref_or_seq: str | int) -> SimpleNamespace:
        return SimpleNamespace(
            to_dict=lambda: {"ok": True, "ref": str(ref_or_seq), "message": f"restored {ref_or_seq}"}
        )

    async def configure_provider(
        self,
        provider: str,
        model: str,
        *,
        alias: str | None = None,
        base_url: str | None = None,
        api_key_env: str | None = None,
        client_type: str = "completion",
        reasoning_effort: str | None = None,
    ) -> str:
        _ = (alias, base_url, api_key_env, client_type)
        assert self.meta is not None
        self.meta.model = f"{provider}/{model}"
        if reasoning_effort:
            self.meta.reasoning_effort = reasoning_effort
        self.store.save_meta(self.meta)
        return f"Using {provider}: {self.meta.model}"

    async def configure_permission_mode(self, mode: str) -> str:
        self.calls.append(("configure_permission_mode", mode))
        return f"Permission mode set to {mode}"

    async def set_provider_api_key(self, provider: str, api_key: str) -> SimpleNamespace:
        self.calls.append(("set_provider_api_key", (provider, len(api_key))))
        return SimpleNamespace(
            provider=provider,
            env_var=f"{provider.upper()}_API_KEY",
            persisted=True,
            message=f"{provider.upper()}_API_KEY saved",
        )

    async def cycle_reasoning_effort_async(self, *, reverse: bool = False) -> SimpleNamespace:
        assert self.meta is not None
        self.meta.reasoning_effort = "low" if reverse else "high"
        self.store.save_meta(self.meta)
        return SimpleNamespace(effort=self.meta.reasoning_effort, toast=f"reasoning={self.meta.reasoning_effort}")

    async def _switch_model(self, model: str, *, reasoning_effort: str | None = None) -> None:
        assert self.meta is not None
        self.meta.model = model
        if reasoning_effort is not None:
            self.meta.reasoning_effort = reasoning_effort
        self.store.save_meta(self.meta)

    async def start_new_session(
        self, workspace: Workspace | None = None, *, worktree_name: str = ""
    ) -> SessionMeta:
        if workspace is not None:
            self.workspace = workspace
        self.meta = self.store.create(
            self.workspace,
            model=self.config.model,
            mode=self._mode,
            worktree_name=worktree_name,
        )
        self.db = self.store.session_dir / self.meta.session_id / "session.db"
        with sqlite3.connect(self.db) as connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS events "
                "(insertion_order INTEGER PRIMARY KEY, event_id TEXT, event_type TEXT, data TEXT)"
            )
        return self.meta

    async def switch_session(self, session_id: str) -> SessionMeta:
        self.meta = self.store.load_meta(session_id)
        self.db = self.store.session_dir / self.meta.session_id / "session.db"
        return self.meta

    async def rename_session(self, session_id: str, title: str) -> SessionMeta:
        renamed = self.store.rename(session_id, title)
        if self.meta is not None and self.meta.session_id == session_id:
            self.meta.title = renamed.title
            self.meta.updated_at = renamed.updated_at
        return renamed

    async def fork_session_at(
        self,
        session_id: str | None = None,
        *,
        turn: int | None = None,
        before_event_order: int | None = None,
        up_to_event_order: int | None = None,
        title: str | None = None,
    ) -> SessionMeta:
        _ = (turn, before_event_order, up_to_event_order)
        assert self.meta is not None
        sid = session_id or self.meta.session_id
        forked = self.store.fork_at(sid, workspace=self.workspace, title=title)
        self.meta = forked
        self.db = self.store.session_dir / forked.session_id / "session.db"
        return forked

    async def export_session(
        self, fmt: str = "md", output_path: str | None = None, *, session_id: str | None = None
    ) -> tuple[str, Path | None]:
        sid = session_id or (self.meta.session_id if self.meta else "")
        body = f"# Session {sid}" if fmt != "json" else json.dumps({"session_id": sid})
        if output_path:
            dest = (self.workspace.root / output_path).resolve()
            dest.write_text(body, encoding="utf-8")
            return body, dest
        return body, None

    def worktree_manager(self) -> Any:
        return SimpleNamespace(list=lambda: list(self._worktrees))

    async def create_worktree_session(
        self, name: str | None = None, *, include_dirty: bool = False
    ) -> SessionMeta:
        _ = include_dirty
        wt_name = name or "wt-feature"
        wt_dir = self.workspace.root / f".wt-{wt_name}"
        wt_dir.mkdir(exist_ok=True)
        self._worktrees.append(WorktreeInfo(name=wt_name, branch=wt_name, directory=wt_dir))
        return await self.start_new_session(Workspace(wt_dir), worktree_name=wt_name)

    def remove_worktree(self, name: str) -> WorktreeInfo:
        for idx, item in enumerate(self._worktrees):
            if item.name == name:
                return self._worktrees.pop(idx)
        raise RuntimeError(f"worktree not found: {name}")

    async def handle_line(self, line: str) -> str:
        self.calls.append(("handle_line", line))
        slash = parse_slash(line)
        if slash is None:
            await self.submit_prompt(line)
            return "continue"
        name, args = slash
        if name == "status":
            self.ui.render(HostEvent(HostEventKind.STATUS, f"mode={self._mode} busy={self._turn_running()}"))
            return "handled"
        if name == "help":
            self.ui.render(
                HostEvent(HostEventKind.MESSAGE, "Commands:\n  /help", meta={"format": "plain", "source": "command"})
            )
            return "handled"
        if name == "new":
            await self.start_new_session()
            return "handled"
        if name == "team" and args.strip():
            await self.submit_prompt(f"team:{args.strip()}")
            return "continue"
        if name == "tasks":
            self.ui.render(HostEvent(HostEventKind.MESSAGE, f"tasks:{args}", meta={"format": "plain"}))
            return "handled"
        return "handled"

    async def submit_prompt(self, text: str) -> HostResult:
        assert self.meta is not None
        self.task = asyncio.current_task()
        self._active_turn = self.task
        self.started.set()
        self.ui.set_busy(True)
        self.record("Task", {"prompt": text})
        try:
            if text == "wait":
                await self.waiting.wait()
            elif text == "permission":
                decision = PermissionDecision(
                    "bash", "rm -rf /tmp/x", "ask", None, "test approval", "rm -rf /tmp/x"
                )
                request = ApprovalRequest(
                    "appr-1", decision, time.time(), asyncio.get_running_loop().create_future()
                )
                choice = await self.ui.ask_approval(request)
                self.ui.render(HostEvent(HostEventKind.MESSAGE, f"approved:{choice}"))
            self.record("Message", {"content": f"reply:{text}"})
            self.ui.render(HostEvent(HostEventKind.MESSAGE, f"reply:{text}"))
            res = HostResult(0, "done", self.meta.session_id, "completed")
            self.last_result = res
            return res
        finally:
            self._active_turn = None
            self.ui.set_busy(False)

    async def resume_interrupted_run(self) -> HostResult:
        return await self.submit_prompt("recovered")

    def cancel_active_turn(self) -> None:
        if self.task is not None:
            self.task.cancel()

    async def load_history_page(self, *, before: int | None = None, limit: int = 50) -> list[Any]:
        assert self.meta is not None
        return self.store.load_event_page(self.meta.session_id, before=before, limit=limit)

    async def close(self) -> None:
        self.closed = True


def _make_service(root: Path, **kwargs: Any) -> AgentService:
    config = kwargs.pop(
        "config",
        NoahCodeConfig(session_dir=root / "sessions", tracing={"enabled": False}),
    )
    return AgentService(Workspace(root), config, host_factory=RichFakeHost, **kwargs)


# ---------------------------------------------------------------------------
# 1. AF_UNIX transport, permissions, stale socket handling & peer-UID security
# ---------------------------------------------------------------------------


def test_peer_uid_from_socket_real_af_unix_socketpair() -> None:
    a, b = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        assert _peer_uid_from_socket(a) == os.getuid()
        assert _peer_uid_from_socket(b) == os.getuid()
    finally:
        a.close()
        b.close()


async def test_unix_transport_perms_auth_origin_and_peer_uid_security(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = _make_service(tmp_path)
    with short_unix_socket_path() as sock_path:
        endpoint = await serve_unix(
            service,
            sock_path,
            auth_token=TOKEN,
            verify_peer_uid=True,
            idle_timeout_seconds=900.0,
        )
        try:
            # 0600 socket permissions enforced
            st = os.lstat(sock_path)
            assert stat.S_ISSOCK(st.st_mode)
            assert stat.S_IMODE(st.st_mode) == 0o600

            # Bearer token enforcement (401)
            status, body = await _unix_http(sock_path, "GET", "/v1/daemon/health", token="wrong" * 8)
            assert status == 401
            assert "error" in body

            # Origin header rejection (403)
            status, _ = await _unix_http(
                sock_path,
                "GET",
                "/v1/daemon/health",
                headers="Origin: https://evil.example\r\n",
            )
            assert status == 403

            # Valid authenticated health request succeeds
            status, health = await _unix_http(sock_path, "GET", "/v1/daemon/health")
            assert status == 200
            assert health["status"] == "ok"
            assert health["pid"] == os.getpid()
            assert health["version"] == __version__
            assert health["protocol_version"] == DAEMON_PROTOCOL_VERSION
            assert health["idle_timeout_seconds"] == 900.0
            assert health["active_turns"] == 0
            assert health["attached_clients"] == 0
            assert health["pending_interactions"] == 0
            assert health["session_count"] == 0
            assert isinstance(health["last_activity_at"], float)

            # Peer-UID mismatch drops connection BEFORE reading HTTP
            monkeypatch.setattr("noah_code.service._peer_uid_from_socket", lambda _s: os.getuid() + 1)
            reader, writer = await asyncio.open_unix_connection(str(sock_path))
            try:
                try:
                    writer.write(
                        f"GET /v1/daemon/health HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {TOKEN}\r\n\r\n".encode()
                    )
                    await writer.drain()
                    raw = await asyncio.wait_for(reader.read(), 2)
                except ConnectionError:
                    # On Linux, closing an AF_UNIX peer socket with unread bytes
                    # in the receive buffer delivers ECONNRESET instead of EOF.
                    raw = b""
                assert raw == b""
            finally:
                writer.close()
                with contextlib.suppress(ConnectionError, OSError):
                    await writer.wait_closed()
        finally:
            await endpoint.close()
        # Closing unlinks socket cleanly
        assert not sock_path.exists()


async def test_unix_stale_socket_cleanup_and_unsafe_path_refusal(tmp_path: Path) -> None:
    with short_unix_socket_path() as sock_path:
        # 1. Refuses to unlink a regular file
        sock_path.write_text("not a socket")
        svc = _make_service(tmp_path)
        http = HTTPService(svc, TOKEN)
        with pytest.raises(OSError, match="non-socket"):
            await http.start_unix(sock_path)
        await svc.close()
        sock_path.unlink()

        # 2. Refuses to unlink a symlink
        target = tmp_path / "real.txt"
        target.write_text("keep")
        sock_path.symlink_to(target)
        svc2 = _make_service(tmp_path)
        http2 = HTTPService(svc2, TOKEN)
        with pytest.raises(OSError, match="non-socket"):
            await http2.start_unix(sock_path)
        await svc2.close()
        assert target.read_text() == "keep"
        sock_path.unlink()

        # 3. Refuses a symlink parent directory
        real_dir = tmp_path / "real_sock_dir"
        real_dir.mkdir(mode=0o700)
        link_dir = sock_path.parent / "link_dir"
        link_dir.symlink_to(real_dir)
        svc_link = _make_service(tmp_path)
        http_link = HTTPService(svc_link, TOKEN)
        with pytest.raises(PermissionError, match="symlink"):
            await http_link.start_unix(link_dir / "d.sock")
        await svc_link.close()
        link_dir.unlink()

        # 4. Safely unlinks a stale (dead) AF_UNIX socket and binds cleanly
        stale = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        stale.bind(str(sock_path))
        stale.close()
        assert sock_path.exists()

        svc3 = _make_service(tmp_path)
        endpoint = await serve_unix(svc3, sock_path, auth_token=TOKEN)
        try:
            # 4. Refuses to clobber an active listening socket
            svc4 = _make_service(tmp_path)
            http4 = HTTPService(svc4, TOKEN)
            with pytest.raises(OSError, match="already active"):
                await http4.start_unix(sock_path)
            await svc4.close()

            status, health = await _unix_http(sock_path, "GET", "/v1/daemon/health")
            assert status == 200
            assert health["status"] == "ok"
        finally:
            await endpoint.close()


async def test_daemon_shutdown_refuses_active_turns_unless_forced(tmp_path: Path) -> None:
    service = _make_service(tmp_path)
    shutdown_called = asyncio.Event()

    async def on_shutdown() -> None:
        shutdown_called.set()

    with short_unix_socket_path() as sock_path:
        endpoint = await serve_unix(
            service,
            sock_path,
            auth_token=TOKEN,
            on_shutdown=on_shutdown,
        )
        try:
            status, opened = await _unix_http(sock_path, "POST", "/v1/sessions", {})
            assert status == 201
            sid = opened["session_id"]

            # Start a long-running turn
            status, _ = await _unix_http(sock_path, "POST", f"/v1/sessions/{sid}/prompt", {"prompt": "wait"})
            assert status == 202
            await service.get(sid).host.started.wait()

            # Health reports active_turns=1
            _, health = await _unix_http(sock_path, "GET", "/v1/daemon/health")
            assert health["active_turns"] == 1
            assert health["session_count"] == 1

            # Non-forced shutdown refused with 409
            status, err = await _unix_http(sock_path, "POST", "/v1/daemon/shutdown", {})
            assert status == 409
            assert "active" in err["error"].lower()
            assert not shutdown_called.is_set()

            # Forced shutdown succeeds and invokes callback AFTER flushing response
            status, resp = await _unix_http(sock_path, "POST", "/v1/daemon/shutdown", {"force": True})
            assert status == 200
            assert resp == {"status": "shutting_down", "force": True}
            await asyncio.wait_for(shutdown_called.wait(), 2)
        finally:
            service.get(sid).host.waiting.set()
            await endpoint.close()


# ---------------------------------------------------------------------------
# 2. Cross-workspace privilege isolation & reattach escalation rejection
# ---------------------------------------------------------------------------


def test_resolve_workspace_config_never_copies_auto_or_yolo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws_a = tmp_path / "repo_a"
    ws_b = tmp_path / "repo_b"
    ws_a.mkdir()
    ws_b.mkdir()
    (ws_b / ".noah-code").mkdir()
    (ws_b / ".noah-code" / "config.toml").write_text('model = "repo-b/custom"\n', encoding="utf-8")

    user_cfg = tmp_path / "user-config.toml"
    monkeypatch.setenv("NOAH_CODE_CONFIG", str(user_cfg))
    monkeypatch.delenv("NOAH_CODE_AUTO", raising=False)

    elevated_base = NoahCodeConfig(
        session_dir=tmp_path / "sessions",
        auto_approve=True,
        yolo=True,
        model="base/override-model",
        tracing={"enabled": False},
    )

    # Default user config -> auto_approve defaults to True, yolo MUST NOT be copied from base
    resolved_default = _resolve_workspace_config(ws_b, ws_a, elevated_base)
    assert resolved_default.auto_approve is True
    assert resolved_default.yolo is False
    assert resolved_default.session_dir == elevated_base.session_dir
    assert resolved_default.model == "repo-b/custom"

    # When user explicitly opted into normal mode (auto_approve = false), elevated base
    # MUST NEVER leak auto_approve=True or yolo=True into target workspace!
    user_cfg.write_text("auto_approve = false\n", encoding="utf-8")
    resolved_normal = _resolve_workspace_config(ws_b, ws_a, elevated_base)
    assert resolved_normal.auto_approve is False
    assert resolved_normal.yolo is False
    assert resolved_normal.session_dir == elevated_base.session_dir
    assert resolved_normal.model == "repo-b/custom"

    # Explicit per-session overrides apply ONLY to the resolved copy
    overridden = _resolve_workspace_config(
        ws_b,
        ws_a,
        elevated_base,
        overrides={"permission_mode": "auto", "mode": "plan", "reasoning_effort": "high"},
    )
    assert overridden.auto_approve is True
    assert overridden.yolo is False
    assert overridden.mode == "plan"
    assert overridden.reasoning_effort == "high"


async def test_per_workspace_isolation_and_reattach_escalation_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws_a = tmp_path / "ws_a"
    ws_b = tmp_path / "ws_b"
    ws_c = tmp_path / "ws_c"
    ws_a.mkdir()
    ws_b.mkdir()
    ws_c.mkdir()
    monkeypatch.setenv("NOAH_CODE_CONFIG", str(tmp_path / "missing-user.toml"))
    monkeypatch.delenv("NOAH_CODE_AUTO", raising=False)
    base_cfg = NoahCodeConfig(session_dir=tmp_path / "sessions", tracing={"enabled": False})
    service = _make_service(ws_a, config=base_cfg)

    with short_unix_socket_path() as sock_path:
        endpoint = await serve_unix(service, sock_path, auth_token=TOKEN)
        try:
            # Open ws_a with explicit yolo override
            status, sess_a = await _unix_http(
                sock_path,
                "POST",
                "/v1/sessions",
                {
                    "cwd": str(ws_a),
                    "overrides": {
                        "yolo": True,
                        "mode": "plan",
                        "model": "openai/test-a",
                        "reasoning_effort": "high",
                    },
                    "client_id": "client-a",
                },
            )
            assert status == 201
            assert sess_a["reattached"] is False
            host_a = service.get(sess_a["session_id"]).host
            assert host_a.config.yolo is True
            assert host_a.config.mode == "plan"
            assert host_a.config.model == "openai/test-a"
            # Service base config must remain non-yolo default!
            assert service.config.yolo is False
            assert service.config.auto_approve is True

            # Open ws_b WITHOUT overrides -> default auto, MUST NOT inherit yolo from ws_a
            status, sess_b = await _unix_http(
                sock_path,
                "POST",
                "/v1/sessions",
                {"cwd": str(ws_b), "client_id": "client-b"},
            )
            assert status == 201
            sid_b = sess_b["session_id"]
            host_b = service.get(sid_b).host
            assert host_b.config.yolo is False
            assert host_b.config.auto_approve is True

            # Attempting silent permission change / escalation on reattach -> 409
            for bad_override in (
                {"yolo": True},
                {"permission_mode": "yolo"},
                {"auto_approve": False},
                {"permission_mode": "normal"},
                {"unsafe_inprocess_code_execution": True},
            ):
                status, err = await _unix_http(
                    sock_path,
                    "POST",
                    "/v1/sessions",
                    {"cwd": str(ws_b), "session_id": sid_b, "overrides": bad_override},
                )
                assert status == 409, (bad_override, err)

            # Open ws_c explicitly in normal mode -> escalating to auto or yolo on reattach -> 409
            status, sess_c = await _unix_http(
                sock_path,
                "POST",
                "/v1/sessions",
                {
                    "cwd": str(ws_c),
                    "overrides": {"permission_mode": "normal"},
                    "client_id": "client-c",
                },
            )
            assert status == 201
            sid_c = sess_c["session_id"]
            host_c = service.get(sid_c).host
            assert host_c.config.auto_approve is False
            assert host_c.config.yolo is False
            for bad_override in (
                {"auto_approve": True},
                {"permission_mode": "auto"},
                {"yolo": True},
                {"permission_mode": "yolo"},
            ):
                status, err = await _unix_http(
                    sock_path,
                    "POST",
                    "/v1/sessions",
                    {"cwd": str(ws_c), "session_id": sid_c, "overrides": bad_override},
                )
                assert status == 409, (bad_override, err)

            # Attempting reattach to ws_a (yolo) with explicit normal OR auto -> 409
            for downgraded_mode in ("normal", "auto"):
                status, _ = await _unix_http(
                    sock_path,
                    "POST",
                    "/v1/sessions",
                    {
                        "cwd": str(ws_a),
                        "reattach_workspace": True,
                        "overrides": {"permission_mode": downgraded_mode},
                    },
                )
                assert status == 409

            # Attempting reattach with mismatched workspace -> 409
            status, _ = await _unix_http(
                sock_path,
                "POST",
                "/v1/sessions",
                {"cwd": str(ws_a), "session_id": sid_b},
            )
            assert status == 409

            # Conflicting permission_mode + yolo rejected with 400
            status, _ = await _unix_http(
                sock_path,
                "POST",
                "/v1/sessions",
                {
                    "cwd": str(ws_b),
                    "session_id": sid_b,
                    "overrides": {"permission_mode": "normal", "yolo": True},
                },
            )
            assert status == 400

            # Legitimate reattach returns 200 + reattached=True
            status, reattached = await _unix_http(
                sock_path,
                "POST",
                "/v1/sessions",
                {"cwd": str(ws_b), "reattach_workspace": True, "client_id": "client-b2"},
            )
            assert status == 200
            assert reattached["reattached"] is True
            assert reattached["session_id"] == sid_b
            assert reattached["attached_clients"] == 2
        finally:
            await endpoint.close()


# ---------------------------------------------------------------------------
# 3. Expanded ServiceUI.render() allowlist, redaction & DIFF_REVIEW serialization
# ---------------------------------------------------------------------------


async def test_service_ui_render_expanded_allowlist_and_redaction() -> None:
    ui = ServiceUI()

    # Command block + status/stop/theme/checkpoint metadata
    ui.render(
        HostEvent(
            HostEventKind.MESSAGE,
            "help body",
            meta={
                "format": "plain",
                "source": "command",
                "detail": "ok API_KEY=top-secret-123",
                "reason": "DONE",
                "theme": "atom-one-dark",
                "enabled": True,
                "label": "Checkpoint saved",
                "checkpoint": {
                    "ref": "refs/noah-code/checkpoints/1",
                    "commit": "abc123",
                    "seq": 1,
                    "label": "before shell",
                    "private_token": "leak-me",
                },
                "private_config": {"api_key": "must-drop"},
                "env": {"SECRET": "must-drop"},
            },
        )
    )
    ev1 = ui.events[-1]["meta"]
    assert ev1["format"] == "plain"
    assert ev1["source"] == "command"
    assert ev1["reason"] == "DONE"
    assert ev1["theme"] == "atom-one-dark"
    assert ev1["enabled"] is True
    assert ev1["label"] == "Checkpoint saved"
    assert "top-secret-123" not in ev1["detail"]
    assert ev1["checkpoint"] == {
        "ref": "refs/noah-code/checkpoints/1",
        "commit": "abc123",
        "seq": 1,
        "label": "before shell",
    }
    assert "private_config" not in ev1
    assert "env" not in ev1

    # Inline edit diffs + cancelled partial output + media + MCP metadata
    ui.render(
        HostEvent(
            HostEventKind.TOOL_FINISH,
            "finished",
            meta={
                "activity_id": "a1",
                "tool": "execute_python",
                "state": "finished",
                "result_status": "cancelled",
                "edit_diff": "@@ -1 +1 @@\n+Bearer sk-ant-secret1234567890\n",
                "diff_path": "src/a.py",
                "added_lines": 1,
                "removed_lines": 0,
                "edit_diffs": [
                    {
                        "path": "src/a.py",
                        "edit_diff": "+password=my-secret-pw",
                        "added_lines": 1,
                        "removed_lines": 0,
                        "extra_private": "drop",
                    }
                ],
                "cancelled": True,
                "partial_output": True,
                "partial_stdout": "out API_KEY=secret-out",
                "partial_stderr": "err",
                "media_count": 2,
                "media_summary": "2 images (png)",
                "mcp_error_kind": "tool_error",
                "result_preview": "{'ok': true}",
                "structured_content": True,
            },
        )
    )
    ev2 = ui.events[-1]["meta"]
    assert ev2["diff_path"] == "src/a.py"
    assert ev2["added_lines"] == 1
    assert ev2["removed_lines"] == 0
    assert "sk-ant-secret1234567890" not in ev2["edit_diff"]
    assert "my-secret-pw" not in ev2["edit_diffs"][0]["edit_diff"]
    assert "extra_private" not in ev2["edit_diffs"][0]
    assert ev2["cancelled"] is True
    assert ev2["partial_output"] is True
    assert "secret-out" not in ev2["partial_stdout"]
    assert ev2["partial_stderr"] == "err"
    assert ev2["media_count"] == 2
    assert ev2["media_summary"] == "2 images (png)"
    assert ev2["mcp_error_kind"] == "tool_error"
    assert ev2["result_preview"] == "{'ok': true}"
    assert ev2["structured_content"] is True

    # Subagent roster + background job keys
    ui.render(
        HostEvent(
            HostEventKind.STATUS,
            "agent reviewer · running",
            meta={
                "kind": "subagent",
                "id": "sub-1",
                "team_id": "team-1",
                "agent": "reviewer",
                "current_action": "Read app.py",
                "step_count": 3,
                "isolated": True,
                "workflow": "review",
                "duration": 1.5,
                "prompt": "check API_KEY=hidden-prompt-secret",
                "job_id": "job-1",
                "job_kind": "terminal",
                "name": "pytest",
                "terminal": False,
                "command": "pytest -q",
                "timeout": 30.0,
                "action": "nudged",
            },
        )
    )
    ev3 = ui.events[-1]["meta"]
    for key in (
        "id",
        "team_id",
        "agent",
        "current_action",
        "step_count",
        "isolated",
        "workflow",
        "duration",
        "job_id",
        "job_kind",
        "name",
        "terminal",
        "command",
        "timeout",
        "action",
    ):
        assert key in ev3
    assert "hidden-prompt-secret" not in ev3["prompt"]

    # DIFF_REVIEW serialization + secret redaction in patches
    review = DiffReview(
        files=[
            DiffFile(
                path="app.py",
                scope="unstaged",
                status="modified",
                additions=1,
                deletions=0,
                patch="+API_KEY=leak-in-diff\n",
                loaded=True,
                revision="rev-1",
            )
        ],
        captured_at=42.0,
    )
    ui.render(HostEvent(HostEventKind.DIFF_REVIEW, "Changes", meta={"review": review}))
    ev4 = ui.events[-1]["meta"]
    assert ev4["review"]["captured_at"] == 42.0
    assert ev4["review"]["files"][0]["path"] == "app.py"
    assert ev4["review"]["files"][0]["revision"] == "rev-1"
    assert "leak-in-diff" not in ev4["review"]["files"][0]["patch"]


# ---------------------------------------------------------------------------
# 4. Multi-client SSE fan-out, attached_clients tracking & interaction_closed
# ---------------------------------------------------------------------------


async def test_multi_client_sse_attached_tracking_and_interaction_closed(tmp_path: Path) -> None:
    service = _make_service(tmp_path)
    with short_unix_socket_path() as sock_path:
        endpoint = await serve_unix(service, sock_path, auth_token=TOKEN)
        try:
            status, opened = await _unix_http(
                sock_path, "POST", "/v1/sessions", {"client_id": "c1"}
            )
            assert status == 201
            sid = opened["session_id"]

            r1, w1 = await _open_unix_sse(sock_path, f"/v1/sessions/{sid}/events?after=0&client_id=c1")
            r2, w2 = await _open_unix_sse(sock_path, f"/v1/sessions/{sid}/events?after=0&client_id=c2")
            try:
                assert service.daemon_stats()["attached_clients"] == 2
                _, health = await _unix_http(sock_path, "GET", "/v1/daemon/health")
                assert health["attached_clients"] == 2

                # Start a turn requiring approval
                status, _ = await _unix_http(
                    sock_path, "POST", f"/v1/sessions/{sid}/prompt", {"prompt": "permission"}
                )
                assert status == 202

                async def wait_for_kind(reader: asyncio.StreamReader, kind: str) -> dict[str, Any]:
                    while True:
                        ev = await _read_sse_event(reader)
                        if ev["kind"] == kind:
                            return ev

                ev_a, ev_b = await asyncio.gather(
                    wait_for_kind(r1, "interaction"),
                    wait_for_kind(r2, "interaction"),
                )
                assert ev_a["interaction_id"] == "appr-1"
                assert ev_b["interaction_id"] == "appr-1"
                assert service.daemon_stats()["pending_interactions"] == 1

                # Client A answers the interaction -> BOTH clients receive interaction_closed + state_sync + turn_complete
                status, ans = await _unix_http(
                    sock_path,
                    "POST",
                    f"/v1/sessions/{sid}/interactions/appr-1",
                    {"choice": "once"},
                )
                assert status == 200
                assert ans == {"status": "answered"}

                closed_a, closed_b = await asyncio.gather(
                    wait_for_kind(r1, "interaction_closed"),
                    wait_for_kind(r2, "interaction_closed"),
                )
                assert closed_a["interaction_id"] == "appr-1"
                assert closed_b["interaction_id"] == "appr-1"

                done_a, done_b = await asyncio.gather(
                    wait_for_kind(r1, "turn_complete"),
                    wait_for_kind(r2, "turn_complete"),
                )
                assert done_a["result"]["status"] == "completed"
                assert done_b["result"]["status"] == "completed"
                assert service.daemon_stats()["pending_interactions"] == 0
            finally:
                w1.close()
                await w1.wait_closed()
                # Allow server to observe c1 disconnect
                for _ in range(50):
                    if service.daemon_stats()["attached_clients"] == 1:
                        break
                    await asyncio.sleep(0.01)
                assert service.daemon_stats()["attached_clients"] == 1
                w2.close()
                await w2.wait_closed()

            for _ in range(50):
                if service.daemon_stats()["attached_clients"] == 0:
                    break
                await asyncio.sleep(0.01)
            assert service.daemon_stats()["attached_clients"] == 0

            # Detach endpoint works without cancelling active turn
            status, _ = await _unix_http(
                sock_path,
                "POST",
                "/v1/sessions",
                {"session_id": sid, "client_id": "c3"},
            )
            assert status == 200
            status, _ = await _unix_http(
                sock_path, "POST", f"/v1/sessions/{sid}/prompt", {"prompt": "wait"}
            )
            assert status == 202
            await service.get(sid).host.started.wait()
            status, det = await _unix_http(
                sock_path, "POST", f"/v1/sessions/{sid}/detach", {"client_id": "c3"}
            )
            assert status == 200
            assert det["status"] == "detached"
            assert det["attached_clients"] == 0
            assert service.get(sid).active is True
            service.get(sid).host.waiting.set()
            await asyncio.wait_for(service.get(sid).task, 3)
        finally:
            await endpoint.close()


# ---------------------------------------------------------------------------
# 5. Session lifecycle routes: list, continue, reuse_idle, force_new, switch, rename, fork, export, worktree
# ---------------------------------------------------------------------------


async def test_session_lifecycle_routes_and_session_changed_sse(tmp_path: Path) -> None:
    ws_a = tmp_path / "repo_a"
    ws_b = tmp_path / "repo_b"
    ws_a.mkdir()
    ws_b.mkdir()
    service = _make_service(ws_a)
    with short_unix_socket_path() as sock_path:
        endpoint = await serve_unix(service, sock_path, auth_token=TOKEN)
        try:
            # Create sessions in ws_a and ws_b
            status, s1 = await _unix_http(sock_path, "POST", "/v1/sessions", {"cwd": str(ws_a)})
            assert status == 201
            sid1 = s1["session_id"]
            status, _ = await _unix_http(
                sock_path, "POST", f"/v1/sessions/{sid1}/prompt", {"prompt": "first prompt"}
            )
            assert status == 202
            await asyncio.wait_for(service.get(sid1).task, 3)

            status, s2 = await _unix_http(sock_path, "POST", "/v1/sessions", {"cwd": str(ws_b)})
            assert status == 201
            sid2 = s2["session_id"]

            # GET /v1/sessions?cwd=...&recent=true&limit=5
            status, listing = await _unix_http(
                sock_path, "GET", f"/v1/sessions?cwd={ws_a}&recent=true&limit=5"
            )
            assert status == 200
            assert len(listing["sessions"]) == 1
            assert listing["sessions"][0]["session_id"] == sid1
            assert listing["sessions"][0]["open"] is True
            assert listing["sessions"][0]["preview"]

            # reuse_idle reattaches to idle session in ws_a
            status, reused = await _unix_http(
                sock_path, "POST", "/v1/sessions", {"cwd": str(ws_a), "reuse_idle": True}
            )
            assert status == 200
            assert reused["reattached"] is True
            assert reused["session_id"] == sid1

            # force_new evicts idle unattached session in ws_a and creates a fresh one
            status, fresh = await _unix_http(
                sock_path, "POST", "/v1/sessions", {"cwd": str(ws_a), "force_new": True}
            )
            assert status == 201
            assert fresh["reattached"] is False
            sid_fresh = fresh["session_id"]
            assert sid_fresh != sid1

            # Close sid_fresh and test continue_session loads latest persisted session
            assert (await _unix_http(sock_path, "DELETE", f"/v1/sessions/{sid_fresh}"))[0] == 200
            status, cont = await _unix_http(
                sock_path, "POST", "/v1/sessions", {"cwd": str(ws_a), "continue_session": True}
            )
            assert status == 201
            assert cont["session_id"] in {sid1, sid_fresh}
            active_sid = cont["session_id"]

            # Attach SSE before rename, switch, fork, worktree
            reader, writer = await _open_unix_sse(
                sock_path,
                f"/v1/sessions/{active_sid}/events?after={cont['sequence']}&client_id=watcher",
            )
            try:
                # Rename
                status, renamed = await _unix_http(
                    sock_path, "POST", f"/v1/sessions/{active_sid}/rename", {"title": "Daemon Sprint"}
                )
                assert status == 200
                assert renamed["title"] == "Daemon Sprint"

                # Export (md & json)
                status, exp_md = await _unix_http(
                    sock_path, "POST", f"/v1/sessions/{active_sid}/export", {"format": "md"}
                )
                assert status == 200
                assert active_sid in exp_md["content"]
                assert exp_md["output_path"] is None

                status, exp_file = await _unix_http(
                    sock_path,
                    "POST",
                    f"/v1/sessions/{active_sid}/export",
                    {"format": "json", "output_path": "out.json"},
                )
                assert status == 200
                assert exp_file["output_path"] is not None
                assert Path(exp_file["output_path"]).is_file()

                # Switch to sid1 -> emits session_changed & re-keys service.sessions
                if active_sid != sid1:
                    status, switched = await _unix_http(
                        sock_path, "POST", f"/v1/sessions/{active_sid}/switch", {"session_id": sid1}
                    )
                    assert status == 200
                    assert switched["session_id"] == sid1
                    assert switched["previous_session_id"] == active_sid
                    active_sid = sid1
                    while True:
                        ev = await _read_sse_event(reader)
                        if ev["kind"] == "session_changed":
                            assert ev["session_id"] == sid1
                            break

                # Fork -> emits session_changed & re-keys
                status, forked = await _unix_http(
                    sock_path, "POST", f"/v1/sessions/{active_sid}/fork", {"title": "Forked Branch"}
                )
                assert status == 200
                assert forked["session_id"] != active_sid
                assert forked["title"] == "Forked Branch"
                active_sid = forked["session_id"]
                while True:
                    ev = await _read_sse_event(reader)
                    if ev["kind"] == "session_changed":
                        assert ev["session_id"] == active_sid
                        break

                # Worktree list / create / remove
                status, wt_list = await _unix_http(
                    sock_path, "POST", f"/v1/sessions/{active_sid}/worktree", {"action": "list"}
                )
                assert status == 200
                assert wt_list["worktrees"][0]["name"] == "main"

                status, wt_created = await _unix_http(
                    sock_path,
                    "POST",
                    f"/v1/sessions/{active_sid}/worktree",
                    {"action": "create", "name": "feat-x"},
                )
                assert status == 200
                assert wt_created["worktree_name"] == "feat-x"
                active_sid = wt_created["session_id"]
                while True:
                    ev = await _read_sse_event(reader)
                    if ev["kind"] == "session_changed":
                        assert ev["session_id"] == active_sid
                        break

                status, wt_rm = await _unix_http(
                    sock_path,
                    "POST",
                    f"/v1/sessions/{active_sid}/worktree",
                    {"action": "remove", "name": "feat-x"},
                )
                assert status == 200
                assert wt_rm["status"] == "removed"
            finally:
                writer.close()
                await writer.wait_closed()
            # Ensure sid2 stayed completely untouched
            assert sid2 in service.sessions
        finally:
            await endpoint.close()


# ---------------------------------------------------------------------------
# 6. POST /v1/sessions/{sid}/command (busy-safe slash, turn-starting 202, session_changed)
# ---------------------------------------------------------------------------


async def test_command_route_busy_safe_turn_starting_and_session_switch(tmp_path: Path) -> None:
    service = _make_service(tmp_path)
    with short_unix_socket_path() as sock_path:
        endpoint = await serve_unix(service, sock_path, auth_token=TOKEN)
        try:
            _, opened = await _unix_http(sock_path, "POST", "/v1/sessions", {})
            sid = opened["session_id"]

            # Safe slash while idle
            status, res = await _unix_http(
                sock_path, "POST", f"/v1/sessions/{sid}/command", {"line": "/help"}
            )
            assert status == 200
            assert res["action"] == "handled"
            assert any(
                ev.get("meta", {}).get("format") == "plain" for ev in service.get(sid).ui.events
            )

            # Start a blocking turn, then run SAFE_SLASH_WHILE_BUSY concurrently
            status, _ = await _unix_http(
                sock_path, "POST", f"/v1/sessions/{sid}/prompt", {"prompt": "wait"}
            )
            assert status == 202
            await service.get(sid).host.started.wait()

            status, busy_status = await _unix_http(
                sock_path, "POST", f"/v1/sessions/{sid}/command", {"line": "/status"}
            )
            assert status == 200
            assert busy_status["action"] == "handled"
            assert any("busy=True" in str(ev.get("text", "")) for ev in service.get(sid).ui.events)

            status, busy_tasks = await _unix_http(
                sock_path, "POST", f"/v1/sessions/{sid}/command", {"line": "/tasks child-1"}
            )
            assert status == 200
            assert busy_tasks["action"] == "handled"

            # Non-safe slash command (/new) is blocked while busy and does not switch session
            status, blocked_new = await _unix_http(
                sock_path, "POST", f"/v1/sessions/{sid}/command", {"line": "/new"}
            )
            assert status == 200
            assert blocked_new["session_id"] == sid
            assert blocked_new["session_changed"] is False
            assert service.get(sid).active is True

            # Finish blocking turn
            service.get(sid).host.waiting.set()
            await asyncio.wait_for(service.get(sid).task, 3)

            # Turn-starting slash command (/team review ...) returns 202 + request_id
            status, team_res = await _unix_http(
                sock_path,
                "POST",
                f"/v1/sessions/{sid}/command",
                {"line": "/team review check regressions"},
            )
            assert status == 202
            assert team_res["status"] == "running"
            assert team_res["request_id"]
            await asyncio.wait_for(service.get(sid).task, 3)
            assert any(
                ev.get("text") == "reply:team:review check regressions"
                for ev in service.get(sid).ui.events
            )

            # Session-switching slash command (/new) re-keys session & emits session_changed
            status, new_res = await _unix_http(
                sock_path, "POST", f"/v1/sessions/{sid}/command", {"line": "/new"}
            )
            assert status == 200
            assert new_res["session_changed"] is True
            new_sid = new_res["session_id"]
            assert new_sid != sid
            assert new_sid in service.sessions
            assert sid not in service.sessions
            assert any(ev["kind"] == "session_changed" for ev in service.get(new_sid).ui.events)
        finally:
            await endpoint.close()


# ---------------------------------------------------------------------------
# 7. Grouped TUI parity RPCs: state, raw history, queue/action, diff, undo, work, config, mcp, skills
# ---------------------------------------------------------------------------


async def test_grouped_tui_parity_rpcs(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("hello", encoding="utf-8")
    service = _make_service(tmp_path)
    with short_unix_socket_path() as sock_path:
        endpoint = await serve_unix(service, sock_path, auth_token=TOKEN)
        try:
            _, opened = await _unix_http(sock_path, "POST", "/v1/sessions", {})
            sid = opened["session_id"]
            session = service.get(sid)

            # 1. GET /state
            status, state = await _unix_http(sock_path, "GET", f"/v1/sessions/{sid}/state")
            assert status == 200
            for key in (
                "meta",
                "mode",
                "usage",
                "todos",
                "work",
                "context",
                "skills",
                "skill_diagnostics",
                "mcp_attached",
                "mcp_errors",
                "mcp_health",
                "custom_commands",
                "queue",
                "pending_attaches",
                "undo",
                "checkpoints",
                "sandbox_status",
                "harness_metrics",
                "verification_checks",
            ):
                assert key in state
            assert "secret-err" not in json.dumps(state["mcp_errors"])
            assert state["undo"]["can_undo"] is True
            assert state["undo"]["validate_undo_ok"] is True

            # 2. GET /history?format=raw vs projected
            session.host.record("Task", {"prompt": "build it", "api_key": "never-expose"})
            session.host.record("CustomInternal", {"info": "Bearer sk-secret99999999", "step": 2})
            status, proj = await _unix_http(sock_path, "GET", f"/v1/sessions/{sid}/history")
            assert status == 200
            assert len(proj["events"]) == 1
            assert proj["events"][0]["event_type"] == "Task"

            status, raw_hist = await _unix_http(
                sock_path, "GET", f"/v1/sessions/{sid}/history?format=raw"
            )
            assert status == 200
            assert len(raw_hist["events"]) == 2
            encoded_raw = json.dumps(raw_hist)
            assert "never-expose" not in encoded_raw
            assert "sk-secret99999999" not in encoded_raw
            assert raw_hist["events"][1]["payload"]["step"] == 2

            # 3. POST /queue/action
            assert (
                await _unix_http(
                    sock_path,
                    "POST",
                    f"/v1/sessions/{sid}/queue/action",
                    {"action": "enqueue", "text": "first"},
                )
            )[0] == 200
            assert (
                await _unix_http(
                    sock_path,
                    "POST",
                    f"/v1/sessions/{sid}/queue/action",
                    {"action": "enqueue", "text": "second"},
                )
            )[0] == 200
            status, moved = await _unix_http(
                sock_path,
                "POST",
                f"/v1/sessions/{sid}/queue/action",
                {"action": "move", "index": 1, "delta": -1},
            )
            assert status == 200 and moved["moved"] is True
            status, recalled = await _unix_http(
                sock_path, "POST", f"/v1/sessions/{sid}/queue/action", {"action": "recall"}
            )
            assert status == 200 and recalled["item"]["text"] == "first"
            status, removed = await _unix_http(
                sock_path,
                "POST",
                f"/v1/sessions/{sid}/queue/action",
                {"action": "remove", "index": 0},
            )
            assert status == 200 and removed["removed"] is True
            status, att = await _unix_http(
                sock_path,
                "POST",
                f"/v1/sessions/{sid}/queue/action",
                {"action": "attach", "path": "notes.txt"},
            )
            assert status == 200 and att["path"].endswith("notes.txt")
            status, rm_att = await _unix_http(
                sock_path,
                "POST",
                f"/v1/sessions/{sid}/queue/action",
                {"action": "remove_attach", "index": 0},
            )
            assert status == 200 and rm_att["removed"].endswith("notes.txt")
            status, disc = await _unix_http(
                sock_path, "POST", f"/v1/sessions/{sid}/queue/action", {"action": "discard"}
            )
            assert status == 200 and disc["status"] == "discarded"

            # 4. POST /diff
            status, rev = await _unix_http(
                sock_path, "POST", f"/v1/sessions/{sid}/diff", {"action": "review"}
            )
            assert status == 200 and rev["review"]["files"][0]["path"] == "app.py"
            status, rf = await _unix_http(
                sock_path,
                "POST",
                f"/v1/sessions/{sid}/diff",
                {"action": "review_file", "path": "app.py", "scope": "unstaged"},
            )
            assert status == 200 and rf["file"]["loaded"] is True
            status, diag = await _unix_http(
                sock_path,
                "POST",
                f"/v1/sessions/{sid}/diff",
                {"action": "diagnostics", "path": "app.py"},
            )
            assert status == 200 and diag["diagnostics"] == "clean"
            status, syms = await _unix_http(
                sock_path,
                "POST",
                f"/v1/sessions/{sid}/diff",
                {"action": "document_symbols", "path": "app.py"},
            )
            assert status == 200 and "function main" in syms["symbols"]
            status, sig = await _unix_http(
                sock_path,
                "POST",
                f"/v1/sessions/{sid}/diff",
                {"action": "signature", "path": "app.py"},
            )
            assert status == 200 and sig["signature"] == "sig-app.py"
            status, perr = await _unix_http(
                sock_path,
                "POST",
                f"/v1/sessions/{sid}/diff",
                {"action": "path_error", "path": ".env"},
            )
            assert status == 200 and "secret" in perr["error"]
            status, fps = await _unix_http(
                sock_path, "POST", f"/v1/sessions/{sid}/diff", {"action": "change_fingerprints"}
            )
            assert status == 200 and "unstaged:app.py" in fps["fingerprints"]
            status, stg = await _unix_http(
                sock_path,
                "POST",
                f"/v1/sessions/{sid}/diff",
                {
                    "action": "stage_hunk",
                    "path": "app.py",
                    "scope": "unstaged",
                    "hunk_patch": "@@ -1 +1 @@\n-a\n+b\n",
                    "expected_revision": "sig-app.py",
                },
            )
            assert status == 200 and "staged hunk" in stg["message"]
            status, rvh = await _unix_http(
                sock_path,
                "POST",
                f"/v1/sessions/{sid}/diff",
                {
                    "action": "revert_hunk",
                    "path": "app.py",
                    "scope": "unstaged",
                    "hunk_patch": "@@ -1 +1 @@\n-a\n+b\n",
                },
            )
            assert status == 200 and "reverted hunk" in rvh["message"]
            status, rvf = await _unix_http(
                sock_path,
                "POST",
                f"/v1/sessions/{sid}/diff",
                {"action": "revert_file", "path": "app.py", "scope": "unstaged"},
            )
            assert status == 200 and "reverted" in rvf["message"]

            # 5. POST /undo
            status, u = await _unix_http(
                sock_path, "POST", f"/v1/sessions/{sid}/undo", {"action": "undo"}
            )
            assert status == 200 and "undid" in u["message"]
            status, r = await _unix_http(
                sock_path, "POST", f"/v1/sessions/{sid}/undo", {"action": "redo"}
            )
            assert status == 200 and r["message"] == "redid turn"
            status, cp = await _unix_http(
                sock_path,
                "POST",
                f"/v1/sessions/{sid}/undo",
                {"action": "restore_checkpoint", "ref": 1},
            )
            assert status == 200 and cp["result"]["ok"] is True

            # 6. POST /work
            status, ws = await _unix_http(
                sock_path, "POST", f"/v1/sessions/{sid}/work", {"action": "snapshot"}
            )
            assert status == 200 and ws["agents"][0]["id"] == "child-1"
            status, wl = await _unix_http(
                sock_path, "POST", f"/v1/sessions/{sid}/work", {"action": "logs", "job_id": "job-1"}
            )
            assert status == 200 and "should-be-redacted" not in wl["logs"]
            status, wst = await _unix_http(
                sock_path,
                "POST",
                f"/v1/sessions/{sid}/work",
                {"action": "stop", "unit": "job", "item_id": "job-1"},
            )
            assert status == 200 and "stopped" in wst["message"]
            status, wd = await _unix_http(
                sock_path, "POST", f"/v1/sessions/{sid}/work", {"action": "diff", "task_id": "child-1"}
            )
            assert status == 200 and "secret-diff-token" not in wd["diff"]
            status, wa = await _unix_http(
                sock_path, "POST", f"/v1/sessions/{sid}/work", {"action": "apply", "task_id": "child-1"}
            )
            assert status == 200 and wa["message"] == "applied child-1"
            status, wc = await _unix_http(
                sock_path, "POST", f"/v1/sessions/{sid}/work", {"action": "cleanup", "task_id": "child-1"}
            )
            assert status == 200 and wc["message"] == "cleaned child-1"
            status, wf = await _unix_http(
                sock_path,
                "POST",
                f"/v1/sessions/{sid}/work",
                {"action": "follow_up", "task_id": "child-1", "prompt": "check edge case"},
            )
            assert status == 200 and "check edge case" in wf["message"]

            # 7. POST /config
            status, cm = await _unix_http(
                sock_path, "POST", f"/v1/sessions/{sid}/config", {"action": "set_mode", "mode": "plan"}
            )
            assert status == 200 and cm["mode"] == "plan"
            status, sm = await _unix_http(
                sock_path,
                "POST",
                f"/v1/sessions/{sid}/config",
                {"action": "switch_model", "model": "anthropic/claude-test", "reasoning_effort": "medium"},
            )
            assert status == 200 and sm["model"] == "anthropic/claude-test"
            status, cyc = await _unix_http(
                sock_path, "POST", f"/v1/sessions/{sid}/config", {"action": "cycle_reasoning"}
            )
            assert status == 200 and cyc["effort"] == "high"
            status, cpv = await _unix_http(
                sock_path,
                "POST",
                f"/v1/sessions/{sid}/config",
                {"action": "configure_provider", "provider": "openai", "model": "gpt-5"},
            )
            assert status == 200 and "openai/gpt-5" in cpv["message"]
            status, cpm = await _unix_http(
                sock_path,
                "POST",
                f"/v1/sessions/{sid}/config",
                {"action": "configure_permission_mode", "mode": "auto"},
            )
            assert status == 200 and "auto" in cpm["message"]
            status, key_resp = await _unix_http(
                sock_path,
                "POST",
                f"/v1/sessions/{sid}/config",
                {"action": "set_provider_api_key", "provider": "openai", "api_key": "sk-never-echo-me"},
            )
            assert status == 200
            assert "sk-never-echo-me" not in json.dumps(key_resp)

            # 8. POST /mcp
            status, ml = await _unix_http(
                sock_path, "POST", f"/v1/sessions/{sid}/mcp", {"action": "list"}
            )
            assert status == 200
            assert ml["servers"][0]["name"] == "docs"
            assert ml["presets"][0]["key"] == "context7"
            assert ml["importable"] == [{"name": "ext-srv", "source": "claude"}]
            assert "super-secret-env" not in json.dumps(ml)
            status, mh = await _unix_http(
                sock_path, "POST", f"/v1/sessions/{sid}/mcp", {"action": "health"}
            )
            assert status == 200 and mh["health"]["docs"]["calls"] == 3
            status, mc = await _unix_http(
                sock_path, "POST", f"/v1/sessions/{sid}/mcp", {"action": "connect", "name": "docs"}
            )
            assert status == 200 and "Connected" in mc["message"]
            status, m404 = await _unix_http(
                sock_path, "POST", f"/v1/sessions/{sid}/mcp", {"action": "connect", "name": "missing"}
            )
            assert status == 404 and "error" in m404
            status, ma = await _unix_http(
                sock_path,
                "POST",
                f"/v1/sessions/{sid}/mcp",
                {"action": "add", "kind": "http", "name": "custom", "target": "https://x.test"},
            )
            assert status == 200 and "Added" in ma["message"]
            status, mp = await _unix_http(
                sock_path, "POST", f"/v1/sessions/{sid}/mcp", {"action": "preset", "preset_key": "context7"}
            )
            assert status == 200 and "context7" in mp["message"]
            status, mi = await _unix_http(
                sock_path, "POST", f"/v1/sessions/{sid}/mcp", {"action": "import", "names": ["ext-srv"]}
            )
            assert status == 200 and "Imported" in mi["message"]
            status, mr = await _unix_http(
                sock_path, "POST", f"/v1/sessions/{sid}/mcp", {"action": "remove", "name": "docs"}
            )
            assert status == 200 and "Removed" in mr["message"]

            # 9. POST /skills
            status, sl = await _unix_http(
                sock_path, "POST", f"/v1/sessions/{sid}/skills", {"action": "list"}
            )
            assert status == 200 and sl["skills"][0]["name"] == "review"
            status, sd = await _unix_http(
                sock_path, "POST", f"/v1/sessions/{sid}/skills", {"action": "diagnostics"}
            )
            assert status == 200 and sd["diagnostics"]["notice_count"] == 1
            status, sa = await _unix_http(
                sock_path,
                "POST",
                f"/v1/sessions/{sid}/skills",
                {"action": "add", "path": "/tmp/fake-skill"},
            )
            assert status == 200 and sa["skill"]["name"] == "added"
        finally:
            await endpoint.close()


async def test_service_ui_replay_gap_and_invalid_override_rejected(tmp_path: Path) -> None:
    ui = ServiceUI(history_limit=2)
    for i in range(5):
        ui.publish("message", text=f"m{i}")
    stream = ui.stream(after=0)
    first = await anext(stream)
    assert first["kind"] == "replay_gap"
    second = await anext(stream)
    assert second["text"] == "m3"
    await stream.aclose()

    service = _make_service(tmp_path)
    try:
        with pytest.raises(ServiceError, match="unsupported override"):
            await service.open_session(overrides={"nonexistent_flag": True})
    finally:
        await service.close()


async def test_daemon_shutdown_idle_succeeds_and_invokes_callback(tmp_path: Path) -> None:
    service = _make_service(tmp_path)
    shutdown_called = asyncio.Event()

    async def on_shutdown() -> None:
        shutdown_called.set()

    with short_unix_socket_path() as sock_path:
        endpoint = await serve_unix(
            service, sock_path, auth_token=TOKEN, on_shutdown=on_shutdown
        )
        try:
            status, resp = await _unix_http(sock_path, "POST", "/v1/daemon/shutdown", {})
            assert status == 200
            assert resp == {"status": "shutting_down", "force": False}
            await asyncio.wait_for(shutdown_called.wait(), 2)
        finally:
            await endpoint.close()


async def test_restrict_workspace_blocks_cross_workspace_export_rename_fork_switch(
    tmp_path: Path,
) -> None:
    allowed = tmp_path / "allowed"
    outside = tmp_path / "outside"
    allowed.mkdir()
    outside.mkdir()
    sessions_dir = tmp_path / "sessions"
    cfg = NoahCodeConfig(session_dir=sessions_dir, tracing={"enabled": False})

    # Create a persisted session belonging to `outside` in the shared session store
    unrestricted = _make_service(outside, config=cfg.model_copy(deep=True))
    outside_sess = await unrestricted.open_session(cwd=str(outside))
    outside_sid = outside_sess.meta.session_id
    await unrestricted.close()

    restricted = _make_service(allowed, config=cfg.model_copy(deep=True), restrict_workspace=True)
    with short_unix_socket_path() as sock_path:
        endpoint = await serve_unix(restricted, sock_path, auth_token=TOKEN)
        try:
            status, opened = await _unix_http(
                sock_path, "POST", "/v1/sessions", {"cwd": str(allowed)}
            )
            assert status == 201
            sid = opened["session_id"]

            # Export to absolute path outside restricted root -> 403
            escape_abs = outside / "stolen.md"
            status, _ = await _unix_http(
                sock_path,
                "POST",
                f"/v1/sessions/{sid}/export",
                {"format": "md", "output_path": str(escape_abs)},
            )
            assert status == 403
            assert not escape_abs.exists()

            # Export via relative ../ traversal -> 403
            status, _ = await _unix_http(
                sock_path,
                "POST",
                f"/v1/sessions/{sid}/export",
                {"format": "md", "output_path": "../outside/rel_escape.md"},
            )
            assert status == 403
            assert not (outside / "rel_escape.md").exists()

            # Export targeting outside session_id -> 403
            status, _ = await _unix_http(
                sock_path,
                "POST",
                f"/v1/sessions/{sid}/export",
                {"format": "md", "session_id": outside_sid},
            )
            assert status == 403

            # Rename targeting outside session_id -> 403
            status, _ = await _unix_http(
                sock_path,
                "POST",
                f"/v1/sessions/{sid}/rename",
                {"title": "Hijacked", "session_id": outside_sid},
            )
            assert status == 403
            assert restricted.store.load_meta(outside_sid).title != "Hijacked"

            # Fork & switch targeting outside session_id -> 403
            status, _ = await _unix_http(
                sock_path,
                "POST",
                f"/v1/sessions/{sid}/fork",
                {"session_id": outside_sid},
            )
            assert status == 403
            status, _ = await _unix_http(
                sock_path,
                "POST",
                f"/v1/sessions/{sid}/switch",
                {"session_id": outside_sid},
            )
            assert status == 403

            # In-root export still succeeds -> 200
            status, ok_exp = await _unix_http(
                sock_path,
                "POST",
                f"/v1/sessions/{sid}/export",
                {"format": "md", "output_path": "safe.md"},
            )
            assert status == 200
            assert Path(ok_exp["output_path"]).is_file()
        finally:
            await endpoint.close()


def test_peer_uid_linux_unsigned_ucred(monkeypatch: pytest.MonkeyPatch) -> None:
    import struct

    large_uid = 3_000_000_000  # >= 2**31; would overflow signed int32 ("3i")

    class _FakeUnixSock:
        family = socket.AF_UNIX

        def getsockopt(self, level: int, optname: int, buflen: int) -> bytes:
            _ = (level, optname, buflen)
            return struct.pack("=iII", 4321, large_uid, 1000)

    monkeypatch.setattr("noah_code.service.sys.platform", "linux")
    assert _peer_uid_from_socket(_FakeUnixSock()) == large_uid  # type: ignore[arg-type]


async def test_close_session_removes_rekeyed_entry_without_zombie(tmp_path: Path) -> None:
    service = _make_service(tmp_path)
    try:
        session = await service.open_session()
        old_sid = session.meta.session_id
        # Hold session.lock while close_session starts, then rekey before releasing
        await session.lock.acquire()
        close_task = asyncio.create_task(service.close_session(old_sid))
        await asyncio.sleep(0)
        new_meta = await session.host.start_new_session()
        new_sid = new_meta.session_id
        assert new_sid != old_sid
        await service._rekey_session(old_sid, session, new_meta)
        assert new_sid in service.sessions
        session.lock.release()
        await close_task
        # Neither old_sid nor new_sid may linger as a zombie closed entry
        assert old_sid not in service.sessions
        assert new_sid not in service.sessions
        assert service.sessions == {}
    finally:
        await service.close()


async def test_unix_start_rejects_dangling_symlink_parent_and_tightens_perms(
    tmp_path: Path,
) -> None:
    with short_unix_socket_path() as base_sock:
        base_dir = base_sock.parent
        # 1. Dangling symlink parent -> PermissionError (not FileExistsError)
        dangling_parent = base_dir / "dangling"
        dangling_parent.symlink_to(tmp_path / "does-not-exist-target")
        svc1 = _make_service(tmp_path)
        http1 = HTTPService(svc1, TOKEN)
        with pytest.raises(PermissionError, match="symlink"):
            await http1.start_unix(dangling_parent / "d.sock")
        await svc1.close()
        dangling_parent.unlink()

        # 2. Pre-existing user-owned parent with 0755 is tightened to 0700
        loose_parent = base_dir / "loose"
        loose_parent.mkdir(mode=0o755)
        os.chmod(loose_parent, 0o755)
        assert stat.S_IMODE(os.lstat(loose_parent).st_mode) == 0o755
        svc2 = _make_service(tmp_path)
        endpoint = await serve_unix(svc2, loose_parent / "d.sock", auth_token=TOKEN)
        try:
            assert stat.S_IMODE(os.lstat(loose_parent).st_mode) == 0o700
            assert stat.S_IMODE(os.lstat(loose_parent / "d.sock").st_mode) == 0o600
        finally:
            await endpoint.close()
