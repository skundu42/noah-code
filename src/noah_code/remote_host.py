"""Remote ``AgentHost`` adapter backed by the AF_UNIX Noah daemon.

Implements the duck-typed ``AgentHost`` + ``_RemoteAgentProxy`` surface consumed by
``NoahCodeApp``, ``modals.py``, ``diff_screen.py``, ``timeline_screen.py``, and
``ConsoleUI`` without blocking the Textual UI thread.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import os
import queue
import threading
import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

from noah_code.approvals import ApprovalChoice, ApprovalRequest
from noah_code.checkpoints import CheckpointRestoreResult
from noah_code.commands import parse_slash
from noah_code.config import NoahCodeConfig
from noah_code.custom_commands import CustomCommand
from noah_code.daemon_client import (
    DaemonClient,
    DaemonConnection,
    DaemonError,
    SSEStream,
)
from noah_code.events import HostEvent, HostEventKind
from noah_code.host import HostResult
from noah_code.mcp_setup import MCPServerInfo
from noah_code.permission_modes import permission_mode_flags
from noah_code.permissions import PermissionDecision
from noah_code.sessions import SessionEventRecord, SessionMeta, SessionStore
from noah_code.skills_setup import SkillConflict, SkillDiagnostics, SkillInfo
from noah_code.steer import SteerItem, SteerQueue
from noah_code.tools.git_tools import DiffFile, DiffReview
from noah_code.tools.question_tools import QuestionAnswer, QuestionPrompt
from noah_code.usage import UsageSnapshot
from noah_code.verification import CheckLedger
from noah_code.workspace import Workspace

_VALID_EVENT_KINDS: frozenset[str] = frozenset(item.value for item in HostEventKind)


@dataclass(frozen=True)
class _RemoteTodo:
    id: str
    title: str
    status: str = "pending"
    notes: str = ""
    priority: str = ""


@dataclass(frozen=True)
class _RemoteMutation:
    path: str


@dataclass(frozen=True)
class _RemoteTurn:
    turn_id: str
    shell_may_bypass: bool = False
    mutations: tuple[_RemoteMutation, ...] = ()


@dataclass(frozen=True)
class _RemoteCredentialSaveResult:
    provider: str
    env_var: str
    persisted: bool
    message: str


@dataclass(frozen=True)
class _RemoteReasoningCycleResult:
    effort: str
    toast: str
    previous: str = ""
    label: str = ""
    index: int = 0
    total: int = 1


class _RemoteTodosProxy:
    def __init__(self, host: RemoteAgentHost) -> None:
        self._host = host

    def list_todos(self) -> list[_RemoteTodo]:
        return list(self._host._cached_todos)


class _RemoteJournalProxy:
    def __init__(self, host: RemoteAgentHost) -> None:
        self._host = host

    def latest_turn(self) -> _RemoteTurn | None:
        return self._host._cached_latest_turn

    def can_undo(self) -> bool:
        return bool(self._host._cached_undo.get("can_undo", False))

    def last_turn_reversible(self) -> bool:
        return bool(self._host._cached_undo.get("last_turn_reversible", False))

    def validate_undo(self) -> None:
        undo = self._host._cached_undo
        if not bool(undo.get("validate_undo_ok", False)):
            err = undo.get("validate_undo_error")
            raise RuntimeError(str(err) if err else "undo is not available for the latest turn")


class _RemoteGitProxy:
    def __init__(self, host: RemoteAgentHost) -> None:
        self._host = host

    async def change_fingerprints(self) -> dict[str, tuple[object, ...]]:
        sid = self._host._require_session_id()
        resp = await asyncio.to_thread(
            self._host._client.diff_action,
            sid,
            {"action": "change_fingerprints"},
        )
        raw = resp.get("fingerprints")
        if not isinstance(raw, dict):
            return {}
        return {
            str(k): tuple(v) if isinstance(v, list) else (v,)
            for k, v in raw.items()
        }

    async def _review_signature(self, path: str) -> str | None:
        sid = self._host._require_session_id()
        resp = await asyncio.to_thread(
            self._host._client.diff_action,
            sid,
            {"action": "signature", "path": path},
        )
        sig = resp.get("signature")
        return str(sig) if sig is not None else None

    def _review_path_error(self, path: str) -> str | None:
        from noah_code.permissions import is_secret_path
        from noah_code.workspace import WorkspaceError

        if is_secret_path(path):
            return f"diff unavailable: secret path denied: {path}"
        try:
            self._host.workspace.resolve(path)
        except WorkspaceError as exc:
            return f"diff unavailable: {exc}"
        return None


class _RemoteLspProxy:
    def __init__(self, host: RemoteAgentHost) -> None:
        self._host = host

    async def document_symbols(self, path: str) -> str:
        sid = self._host._require_session_id()
        resp = await asyncio.to_thread(
            self._host._client.diff_action,
            sid,
            {"action": "document_symbols", "path": path},
        )
        return str(resp.get("symbols", ""))


class _RemoteCheckLedger(CheckLedger):
    """``CheckLedger`` subclass returning cached daemon verification records."""

    def __init__(self, host: RemoteAgentHost) -> None:
        super().__init__(host.workspace.root, runtime=None)
        self._host = host

    async def snapshot(self, *, since: float = 0) -> list[dict[str, Any]]:
        rows = list(self._host._cached_verification_checks)
        if since <= 0:
            return rows
        return [
            row
            for row in rows
            if isinstance(row, dict) and float(row.get("started_at", 0.0) or 0.0) >= since
        ]


class _RemoteWorkspaceProxy:
    def __init__(self, host: RemoteAgentHost) -> None:
        self._verification = _RemoteCheckLedger(host)


class _RemoteAgentProxy:
    """Exposes the exact 5 AST-verified ``host.agent.*`` touchpoints for the UI."""

    def __init__(self, host: RemoteAgentHost) -> None:
        self._host = host
        self.todos = _RemoteTodosProxy(host)
        self.journal = _RemoteJournalProxy(host)
        self.git = _RemoteGitProxy(host)
        self.lsp = _RemoteLspProxy(host)
        self.ws = _RemoteWorkspaceProxy(host)

    @property
    def mode(self) -> str:
        return self._host._cached_mode


class _RemoteCheckpointsProxy:
    def __init__(self, host: RemoteAgentHost) -> None:
        self._host = host

    def list(self) -> list[dict[str, Any]]:
        return list(self._host._cached_checkpoints)


class _RemoteStoreProxy:
    """Lightweight proxy avoiding direct client SQLite access for timeline/modals."""

    def __init__(self, host: RemoteAgentHost) -> None:
        self._host = host
        self.session_dir = host.config.session_dir.expanduser().resolve()

    def session_lock_owner_label(
        self, session_id: str, *, check_active: bool = True
    ) -> str:
        return self._host.session_lock_owner_label(session_id, check_active=check_active)


def _deserialize_diff_file(raw: Mapping[str, Any]) -> DiffFile:
    scope_raw = str(raw.get("scope", "unstaged"))
    scope = "staged" if scope_raw == "staged" else "unstaged"
    revision = raw.get("revision")
    return DiffFile(
        path=str(raw.get("path", "")),
        scope=scope,
        status=str(raw.get("status", "modified")),
        additions=int(raw.get("additions", 0) or 0),
        deletions=int(raw.get("deletions", 0) or 0),
        diagnostics=str(raw.get("diagnostics", "pending")),
        patch=str(raw.get("patch", "")),
        loaded=bool(raw.get("loaded", False)),
        captured_at=float(raw.get("captured_at", 0.0) or 0.0),
        truncated=bool(raw.get("truncated", False)),
        revision=str(revision) if revision is not None else None,
    )


def _deserialize_diff_review(raw: Any) -> DiffReview:
    if isinstance(raw, DiffReview):
        return raw
    if not isinstance(raw, Mapping):
        return DiffReview(files=[])
    raw_files = raw.get("files")
    files = (
        [_deserialize_diff_file(item) for item in raw_files if isinstance(item, Mapping)]
        if isinstance(raw_files, list)
        else []
    )
    return DiffReview(
        files=files,
        captured_at=float(raw.get("captured_at", 0.0) or 0.0),
    )


def _session_meta_from_dict(
    data: Mapping[str, Any],
    *,
    default_workspace: Path,
    default_model: str,
) -> SessionMeta:
    ws_path = str(data.get("workspace_path") or default_workspace)
    now = time.time()
    created = data.get("created_at", now)
    updated = data.get("updated_at", now)
    return SessionMeta(
        session_id=str(data.get("session_id", "")),
        workspace_path=ws_path,
        workspace_identity=str(data.get("workspace_identity") or ws_path),
        title=str(data.get("title") or "untitled"),
        mode=str(data.get("mode") or "build"),
        model=str(data.get("model") or default_model),
        reasoning_effort=str(data.get("reasoning_effort") or "default"),
        created_at=float(created) if isinstance(created, int | float) else now,
        updated_at=float(updated) if isinstance(updated, int | float) else now,
        repo_id=str(data.get("repo_id") or ""),
        worktree_name=str(data.get("worktree_name") or ""),
    )


def _usage_from_dict(data: Mapping[str, Any] | None) -> UsageSnapshot:
    src = data if isinstance(data, Mapping) else {}
    return UsageSnapshot(
        calls=int(src.get("calls", 0) or 0),
        failed_calls=int(src.get("failed_calls", 0) or 0),
        prompt_tokens=int(src.get("prompt_tokens", 0) or 0),
        cached_tokens=int(src.get("cached_tokens", 0) or 0),
        completion_tokens=int(src.get("completion_tokens", 0) or 0),
        reasoning_tokens=int(src.get("reasoning_tokens", 0) or 0),
        cost_usd=float(src.get("cost_usd", 0.0) or 0.0),
        llm_seconds=float(src.get("llm_seconds", 0.0) or 0.0),
        tool_output_chars=int(src.get("tool_output_chars", 0) or 0),
        prefix_calls=int(src.get("prefix_calls", 0) or 0),
        prefix_append_only=int(src.get("prefix_append_only", 0) or 0),
        prefix_reused_chars=int(src.get("prefix_reused_chars", 0) or 0),
        prefix_total_chars=int(src.get("prefix_total_chars", 0) or 0),
        last_input_tokens=int(src.get("last_input_tokens", 0) or 0),
        context_window=int(src.get("context_window", 0) or 0),
    )


def _host_result_from_dict(
    data: Mapping[str, Any] | None, *, fallback_sid: str | None
) -> HostResult:
    src = data if isinstance(data, Mapping) else {}
    raw_status = str(src.get("status", "completed"))
    status: Literal["completed", "needs_input", "failed", "cancelled"] = (
        cast(Literal["completed", "needs_input", "failed", "cancelled"], raw_status)
        if raw_status in {"completed", "needs_input", "failed", "cancelled"}
        else "completed"
    )
    return HostResult(
        exit_code=int(src.get("exit_code", 0) or 0),
        explanation=str(src.get("explanation", "")),
        session_id=str(src["session_id"]) if src.get("session_id") else fallback_sid,
        status=status,
        run_id=str(src["run_id"]) if src.get("run_id") else None,
        usage=dict(src["usage"]) if isinstance(src.get("usage"), dict) else {},
        checks=list(src["checks"]) if isinstance(src.get("checks"), list) else [],
    )


class _NullUI:
    def render(self, _event: HostEvent) -> None:
        return None

    def set_status(self, _text: str) -> None:
        return None

    def set_busy(self, _busy: bool) -> None:
        return None

    async def prompt(self, _status: str) -> str | None:
        return None

    async def ask_approval(self, _request: ApprovalRequest) -> ApprovalChoice:
        return ApprovalChoice.REJECT

    async def ask_questions(self, _prompts: list[QuestionPrompt]) -> QuestionAnswer:
        return QuestionAnswer(selections=[], custom="")


class RemoteAgentHost:
    """Client-side ``AgentHost`` proxy connected to a live AF_UNIX Noah daemon."""

    is_remote: bool = True

    def __init__(
        self,
        workspace: Workspace,
        config: NoahCodeConfig,
        *,
        connection: DaemonConnection | None = None,
        client: DaemonClient | None = None,
        ui: Any | None = None,
        session_id: str | None = None,
        session_meta: SessionMeta | None = None,
        continue_session: bool = False,
        reattach_workspace: bool = True,
        force_new: bool = False,
        overrides: dict[str, Any] | None = None,
        client_id: str | None = None,
        store: SessionStore | None = None,
    ) -> None:
        if client is not None:
            self._client = client
        elif connection is not None:
            self._client = connection.client(timeout=30.0)
        else:
            raise ValueError("RemoteAgentHost requires either connection or client")

        self.connection = connection
        self.workspace = workspace
        self.config = config
        self.ui: Any = ui if ui is not None else _NullUI()
        self._local_store = store or SessionStore(config.session_dir)
        self.store: Any = _RemoteStoreProxy(self)

        self._requested_session_id = session_id or (
            session_meta.session_id if session_meta is not None else None
        )
        self._continue_session = continue_session
        self._reattach_workspace = reattach_workspace
        self._force_new = force_new
        self._overrides: dict[str, Any] = dict(overrides) if overrides else {}
        self._client_id = client_id or f"tui-{os.getpid()}-{uuid.uuid4().hex[:8]}"

        self.meta: SessionMeta | None = session_meta
        self._session_id: str | None = None
        self._agent_proxy: _RemoteAgentProxy | None = None
        self._checkpoints = _RemoteCheckpointsProxy(self)

        self._active_turn: asyncio.Task[Any] | None = None
        self._open_resume_on_start: bool = False
        self.last_result: HostResult | None = None
        self.on_session_changed: Callable[[SessionMeta], None] | None = None

        # Cached state updated non-blockingly by SSE `state_sync` events.
        self._cache_lock = threading.Lock()
        self._cached_mode: str = str(config.mode)
        self._remote_busy: bool = False
        self._cached_status_prompt: str = f"[{config.mode}] {config.model}"
        self._cached_usage: UsageSnapshot = _usage_from_dict(None)
        self._cached_todos: list[_RemoteTodo] = []
        self._cached_work: dict[str, Any] = {"agents": [], "jobs": []}
        self._cached_context: list[dict[str, str]] = []
        self._cached_skills: list[SkillInfo] = []
        self._cached_skill_diag: SkillDiagnostics = SkillDiagnostics()
        self._cached_mcp_health: dict[str, dict[str, Any]] = {}
        self._cached_mcp_infos: list[MCPServerInfo] | None = None
        self._cached_undo: dict[str, Any] = {}
        self._cached_latest_turn: _RemoteTurn | None = None
        self._cached_checkpoints: list[dict[str, Any]] = []
        self._cached_sandbox_status: dict[str, Any] = {}
        self._cached_harness_metrics: dict[str, Any] = {}
        self._cached_verification_checks: list[dict[str, Any]] = []
        self._cached_active_context_paths: tuple[Path, ...] = ()
        self._cached_lock_owners: dict[str, str] = {}

        self._mcp_attached: set[str] = set()
        self._mcp_errors: dict[str, str] = {}
        self._custom_commands: dict[str, CustomCommand] = {}
        self._pending_attach_paths: list[Path] = []
        self.steer_queue = SteerQueue()
        self.queue_paused: bool = False

        # Background SSE pump + turn/interaction synchronization.
        self._loop: asyncio.AbstractEventLoop | None = None
        self._start_context: contextvars.Context | None = None
        self._stop_event = threading.Event()
        self._sse_thread: threading.Thread | None = None
        self._sse_stream_lock = threading.Lock()
        self._active_stream: SSEStream | None = None
        self._last_seq: int = 0
        self._replay_cutoff_seq: int = 0
        self._reattach_flag: bool = False
        self._detached: bool = False
        self._exit_requested: bool = False

        # Serialized FIFO worker thread for non-blocking fire-and-forget UI mutations.
        self._rpc_queue: queue.Queue[Callable[[], Any] | None] = queue.Queue()
        self._rpc_thread: threading.Thread | None = None

        self._turn_waiters: dict[str, asyncio.Future[HostResult]] = {}
        self._completed_turns: dict[str, HostResult] = {}
        self._interaction_tasks: dict[str, asyncio.Task[None]] = {}
        self._seen_interactions: set[str] = set()
        self._closed_interactions: set[str] = set()

    @property
    def is_busy(self) -> bool:
        return bool(self._remote_busy or self._active_turn is not None)

    @property
    def _agent(self) -> _RemoteAgentProxy | None:
        return self._agent_proxy

    @property
    def agent(self) -> _RemoteAgentProxy:
        if self._agent_proxy is None:
            raise RuntimeError("remote host is not started")
        return self._agent_proxy

    def _turn_running(self) -> bool:
        return self.is_busy

    def _require_session_id(self) -> str:
        if not self._session_id:
            raise RuntimeError("remote session is not open; call start() first")
        return self._session_id

    # ------------------------------------------------------------------
    # Lifecycle: start / detach / close / run_tui / run_interactive
    # ------------------------------------------------------------------

    async def start(self) -> SessionMeta:
        self._loop = asyncio.get_running_loop()
        self._start_context = contextvars.copy_context()
        self._detached = False
        self._stop_event.clear()

        open_kwargs: dict[str, Any] = {
            "cwd": str(self.workspace.root),
            "session_id": self._requested_session_id,
            "continue_session": self._continue_session,
            "reattach_workspace": self._reattach_workspace,
            "force_new": self._force_new,
            "overrides": self._overrides or None,
            "client_id": self._client_id,
        }
        try:
            opened = await asyncio.to_thread(self._client.open_session, **open_kwargs)
        except DaemonError as exc:
            if (
                exc.status == 409
                and self._reattach_workspace
                and self._requested_session_id is None
                and not self._force_new
            ):
                # An idle unattached workspace session has incompatible overrides (e.g.
                # previous --yolo vs current normal): retry with force_new=True, which
                # evicts only idle unattached sessions while still rejecting busy/attached.
                open_kwargs["reattach_workspace"] = False
                open_kwargs["force_new"] = True
                opened = await asyncio.to_thread(self._client.open_session, **open_kwargs)
            else:
                raise

        self._session_id = str(opened["session_id"])
        self._reattach_flag = bool(opened.get("reattached", False))
        self.meta = _session_meta_from_dict(
            opened,
            default_workspace=self.workspace.root,
            default_model=self.config.model,
        )
        self._agent_proxy = _RemoteAgentProxy(self)

        # Hydrate initial cached state before starting the SSE pump.
        state = await asyncio.to_thread(self._client.get_state, self._session_id)
        self._apply_state_sync(state)
        await self._refresh_mcp_infos_async()

        # When reattaching to an active turn, replay buffered SSE events from 0 so
        # the UI catches up on in-flight tool activity and streaming output.
        is_active = bool(opened.get("active") or state.get("active") or state.get("busy"))
        snapshot_seq = int(state.get("sequence", opened.get("sequence", 0)) or 0)
        if self._reattach_flag and is_active:
            self._last_seq = 0
            self._replay_cutoff_seq = snapshot_seq
        else:
            self._last_seq = snapshot_seq
            self._replay_cutoff_seq = snapshot_seq

        self._remote_busy = is_active
        self.ui.set_busy(is_active)
        self.ui.set_status(self.status_prompt())

        # Surface any already-pending interactions immediately on reattach.
        pending_interactions = state.get("interactions") or opened.get("interactions") or []
        if isinstance(pending_interactions, list):
            for item in pending_interactions:
                if isinstance(item, dict) and item.get("interaction_id"):
                    self._schedule_interaction(dict(item))

        self._start_rpc_worker()
        self._start_sse_pump()
        return self.meta

    def _start_rpc_worker(self) -> None:
        if self._rpc_thread is not None and self._rpc_thread.is_alive():
            return
        self._rpc_thread = threading.Thread(
            target=self._rpc_worker_loop,
            name=f"noah-remote-rpc-{self._client_id[:12]}",
            daemon=True,
        )
        self._rpc_thread.start()

    def _rpc_worker_loop(self) -> None:
        while True:
            fn = self._rpc_queue.get()
            try:
                if fn is None:
                    return
                with contextlib.suppress(Exception):
                    fn()
            finally:
                self._rpc_queue.task_done()

    def _submit_background_rpc(self, fn: Callable[[], Any]) -> None:
        self._start_rpc_worker()
        self._rpc_queue.put(fn)

    async def flush_pending_rpcs(self, *, timeout: float = 5.0) -> None:
        """Wait for any optimistic UI mutations queued on the FIFO RPC worker."""
        if self._rpc_thread is None or not self._rpc_thread.is_alive():
            return
        done = threading.Event()
        self._rpc_queue.put(done.set)
        await asyncio.to_thread(done.wait, timeout)

    def _start_sse_pump(self) -> None:
        if self._sse_thread is not None and self._sse_thread.is_alive():
            return
        self._stop_event.clear()
        self._sse_thread = threading.Thread(
            target=self._sse_pump_loop,
            name=f"noah-remote-sse-{self._client_id[:12]}",
            daemon=True,
        )
        self._sse_thread.start()

    def _close_active_stream(self) -> None:
        with self._sse_stream_lock:
            stream = self._active_stream
            self._active_stream = None
        if stream is not None:
            stream.close()

    async def detach(self) -> None:
        """Detach cleanly from the daemon WITHOUT cancelling active daemon turns."""
        if self._detached:
            return
        await self.flush_pending_rpcs(timeout=2.0)
        self._detached = True
        self._stop_event.set()
        self._close_active_stream()
        rpc_thread = self._rpc_thread
        self._rpc_thread = None
        if rpc_thread is not None and rpc_thread.is_alive():
            self._rpc_queue.put(None)
            await asyncio.to_thread(rpc_thread.join, 1.0)

        # Dismiss any local interaction modals without cancelling the daemon interaction.
        for iid, task in list(self._interaction_tasks.items()):
            self._interaction_tasks.pop(iid, None)
            if not task.done():
                task.cancel()

        # Unblock any local turn waiters cleanly.
        for req_id, fut in list(self._turn_waiters.items()):
            self._turn_waiters.pop(req_id, None)
            if not fut.done():
                fut.cancel()

        thread = self._sse_thread
        self._sse_thread = None
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            await asyncio.to_thread(thread.join, 2.0)

        sid = self._session_id
        if sid is not None:
            with contextlib.suppress(Exception):
                await asyncio.to_thread(self._client.detach_session, sid, self._client_id)

    async def close(self) -> None:
        """Close the client connection by detaching (preserves daemon session & turns)."""
        await self.detach()

    async def close_remote_session(self) -> None:
        """Explicitly close/evict the remote session on the daemon."""
        sid = self._session_id
        await self.detach()
        if sid is not None:
            with contextlib.suppress(Exception):
                await asyncio.to_thread(self._client.close_session, sid)

    async def run_tui(
        self,
        *,
        onboarding_required: bool = False,
        permission_setup_required: bool = False,
    ) -> int:
        try:
            from noah_code.ui.textual_app import NoahCodeApp, TextualUI
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "Textual is required for the TUI but could not be imported."
            ) from exc

        ui = TextualUI()
        self.ui = ui
        app = NoahCodeApp(
            cast(Any, self),
            ui,
            onboarding_required=onboarding_required,
            permission_setup_required=permission_setup_required,
        )
        try:
            await app.run_async(mouse=True)
            return 0
        finally:
            await self.detach()

    async def run_interactive(self) -> int:
        """Line-oriented console loop over the remote daemon session."""
        await self.start()
        interrupt_count = 0
        try:
            while not self._exit_requested and not self._detached:
                try:
                    line = await self.ui.prompt(self.status_prompt())
                except KeyboardInterrupt:
                    interrupt_count += 1
                    if interrupt_count >= 2:
                        self.ui.render(HostEvent(HostEventKind.STATUS, "detaching"))
                        return 130
                    self.ui.render(HostEvent(HostEventKind.STATUS, "Ctrl-C again to exit"))
                    continue
                if line is None:
                    break
                interrupt_count = 0
                line = line.strip()
                if not line:
                    continue
                try:
                    action = await self.handle_line(line)
                except KeyboardInterrupt:
                    interrupt_count += 1
                    self.cancel_active_turn()
                    self.ui.render(HostEvent(HostEventKind.STATUS, "turn cancelled"))
                    if interrupt_count >= 2:
                        return 130
                    continue
                except asyncio.CancelledError:
                    self.ui.render(HostEvent(HostEventKind.STATUS, "turn cancelled"))
                    continue
                if action == "exit":
                    break
            return 0
        finally:
            await self.detach()

    # ------------------------------------------------------------------
    # Background SSE pump & state cache synchronization
    # ------------------------------------------------------------------

    def _sse_pump_loop(self) -> None:
        backoff = 0.1
        while not self._stop_event.is_set():
            sid = self._session_id
            if not sid:
                if self._stop_event.wait(0.05):
                    return
                continue
            try:
                stream = self._client.open_events(
                    sid,
                    after=self._last_seq,
                    client_id=self._client_id,
                    connect_timeout=10.0,
                    read_timeout=25.0,
                )
            except DaemonError as exc:
                if self._stop_event.is_set():
                    return
                if exc.status == 400 and "cursor" in str(exc).lower():
                    # Sequence cursor out of range after session switch/reset -> reset from 0.
                    self._last_seq = 0
                    continue
                if exc.status == 404:
                    # Session was closed on daemon; wait briefly in case session_changed is pending.
                    if self._stop_event.wait(0.25):
                        return
                    continue
                if self._stop_event.wait(backoff):
                    return
                backoff = min(backoff * 2.0, 2.0)
                continue
            except Exception:  # noqa: BLE001
                if self._stop_event.is_set():
                    return
                if self._stop_event.wait(backoff):
                    return
                backoff = min(backoff * 2.0, 2.0)
                continue

            backoff = 0.1
            with self._sse_stream_lock:
                self._active_stream = stream
            try:
                for event in stream:
                    if self._stop_event.is_set():
                        return
                    seq = event.get("sequence")
                    if isinstance(seq, int) and seq > self._last_seq:
                        self._last_seq = seq
                    self._handle_sse_event(event)
                    if event.get("kind") == "session_changed":
                        # Reconnect stream against the new session id.
                        break
                    if event.get("kind") == "session_closed":
                        return
            except TimeoutError:
                continue
            except Exception:  # noqa: BLE001
                if self._stop_event.is_set():
                    return
                if self._stop_event.wait(backoff):
                    return
                backoff = min(backoff * 2.0, 2.0)
            finally:
                with self._sse_stream_lock:
                    if self._active_stream is stream:
                        self._active_stream = None
                stream.close()

    def _run_on_loop(self, fn: Callable[..., Any], *args: Any) -> None:
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(fn, *args)

    def _handle_sse_event(self, event: dict[str, Any]) -> None:
        kind = str(event.get("kind", ""))
        if kind == "heartbeat":
            return
        if kind == "replay_gap":
            self._run_on_loop(self._schedule_state_refresh)
            return
        if kind == "state_sync":
            raw_state = event.get("state")
            if isinstance(raw_state, dict):
                self._apply_state_sync(raw_state)
            return
        if kind == "busy":
            busy = bool(event.get("busy", False))
            self._remote_busy = busy
            self._run_on_loop(self.ui.set_busy, busy)
            return
        if kind == "status" and "meta" not in event:
            text = str(event.get("text", ""))
            self._cached_status_prompt = text
            self._run_on_loop(self.ui.set_status, text)
            return
        if kind == "session_changed":
            new_sid = str(event.get("session_id") or "")
            raw_meta = event.get("meta")
            if new_sid:
                self._session_id = new_sid
                snap = event.get("snapshot")
                if isinstance(snap, Mapping):
                    snap_seq = snap.get("sequence")
                    if isinstance(snap_seq, int) and snap_seq > self._last_seq:
                        self._last_seq = snap_seq
                self._replay_cutoff_seq = max(self._replay_cutoff_seq, self._last_seq)
                if isinstance(raw_meta, dict):
                    self.meta = _session_meta_from_dict(
                        raw_meta,
                        default_workspace=self.workspace.root,
                        default_model=self.config.model,
                    )
                self._run_on_loop(self._on_remote_session_changed)
            return
        if kind == "interaction":
            ev_seq = event.get("sequence")
            if isinstance(ev_seq, int) and ev_seq <= self._replay_cutoff_seq:
                return
            self._run_on_loop(self._schedule_interaction, event)
            return
        if kind == "interaction_closed":
            iid = str(event.get("interaction_id") or "")
            if iid:
                self._run_on_loop(self._cancel_interaction_task, iid)
            return
        if kind == "turn_complete":
            req_id = event.get("request_id")
            raw_res = event.get("result")
            res = _host_result_from_dict(
                raw_res if isinstance(raw_res, dict) else None,
                fallback_sid=self._session_id,
            )
            self.last_result = res
            self._remote_busy = False
            self._run_on_loop(self._resolve_turn_waiter, req_id, res)
            self._run_on_loop(self.ui.set_busy, False)
            return
        if kind in _VALID_EVENT_KINDS:
            raw_meta = event.get("meta")
            meta_dict: dict[str, Any] = dict(raw_meta) if isinstance(raw_meta, dict) else {}
            if kind == HostEventKind.DIFF_REVIEW.value and "review" in meta_dict:
                meta_dict["review"] = _deserialize_diff_review(meta_dict["review"])
            if kind == HostEventKind.STATUS.value and meta_dict.get("kind") == "todos":
                raw_todos = meta_dict.get("todos")
                if isinstance(raw_todos, list):
                    with self._cache_lock:
                        self._cached_todos = [
                            _RemoteTodo(
                                id=str(item.get("id", "")),
                                title=str(item.get("title", "")),
                                status=str(item.get("status", "pending")),
                                notes=str(item.get("notes", "")),
                                priority=str(item.get("priority", "")),
                            )
                            for item in raw_todos
                            if isinstance(item, Mapping)
                        ]
            host_event = HostEvent(
                HostEventKind(kind),
                str(event.get("text", "")),
                meta=meta_dict,
            )
            self.ui.render(host_event)

    def _schedule_state_refresh(self) -> None:
        if self._detached or self._loop is None:
            return
        self._loop.create_task(self.refresh_state())

    async def refresh_state(self) -> dict[str, Any]:
        sid = self._session_id
        if not sid:
            return {}
        try:
            state = await asyncio.to_thread(self._client.get_state, sid)
        except Exception:  # noqa: BLE001
            return {}
        self._apply_state_sync(state)
        return state

    def _on_remote_session_changed(self) -> None:
        self._schedule_state_refresh()
        cb = self.on_session_changed
        if callable(cb) and self.meta is not None:
            with contextlib.suppress(Exception):
                cb(self.meta)

    def _resolve_turn_waiter(self, req_id: Any, result: HostResult) -> None:
        key = str(req_id) if req_id is not None else ""
        if key:
            self._completed_turns[key] = result
            if len(self._completed_turns) > 64:
                oldest = next(iter(self._completed_turns))
                self._completed_turns.pop(oldest, None)
        fut = self._turn_waiters.pop(key, None) if key else None
        if fut is not None and not fut.done():
            self._completed_turns.pop(key, None)
            fut.set_result(result)
            return
        # If no keyed match, resolve the oldest waiter when request_id was omitted.
        if not key and self._turn_waiters:
            first_key = next(iter(self._turn_waiters))
            first_fut = self._turn_waiters.pop(first_key, None)
            if first_fut is not None and not first_fut.done():
                first_fut.set_result(result)

    def _schedule_interaction(self, event: dict[str, Any]) -> None:
        iid = str(event.get("interaction_id") or "")
        if (
            not iid
            or iid in self._seen_interactions
            or iid in self._closed_interactions
            or self._detached
        ):
            return
        self._seen_interactions.add(iid)
        if len(self._seen_interactions) > 512:
            self._seen_interactions = {iid}
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        ctx = self._start_context.copy() if self._start_context is not None else None
        task = loop.create_task(self._run_interaction(iid, event), context=ctx)
        self._interaction_tasks[iid] = task

    def _cancel_interaction_task(self, interaction_id: str) -> None:
        self._closed_interactions.add(interaction_id)
        if len(self._closed_interactions) > 512:
            self._closed_interactions = {interaction_id}
        task = self._interaction_tasks.pop(interaction_id, None)
        if task is not None and not task.done():
            task.cancel()

    async def _run_interaction(self, interaction_id: str, event: dict[str, Any]) -> None:
        sid = self._session_id
        if not sid:
            return
        try:
            itype = str(event.get("type", ""))
            if itype == "approval":
                loop = asyncio.get_running_loop()
                target = str(event.get("target", ""))
                req = ApprovalRequest(
                    id=interaction_id,
                    decision=PermissionDecision(
                        category=str(event.get("category", "bash")),
                        target=target,
                        action="ask",
                        matching_rule=None,
                        reason=str(event.get("reason", "")),
                        remember_pattern=target,
                    ),
                    created_at=time.monotonic(),
                    future=loop.create_future(),
                )
                choice = await self.ui.ask_approval(req)
                with contextlib.suppress(DaemonError):
                    await asyncio.to_thread(
                        self._client.answer_interaction,
                        sid,
                        interaction_id,
                        {"choice": choice.value},
                    )
            elif itype == "question":
                raw_prompts = event.get("prompts") or []
                prompts = [
                    QuestionPrompt(
                        header=str(p.get("header", "Question")),
                        prompt=str(p.get("prompt", p.get("question", ""))),
                        options=tuple(str(o) for o in (p.get("options") or [])),
                    )
                    for p in raw_prompts
                    if isinstance(p, dict)
                ]
                answer = await self.ui.ask_questions(prompts)
                with contextlib.suppress(DaemonError):
                    await asyncio.to_thread(
                        self._client.answer_interaction,
                        sid,
                        interaction_id,
                        {
                            "selections": list(answer.selections),
                            "custom": str(answer.custom),
                        },
                    )
        except asyncio.CancelledError:
            # Dismissed cleanly via interaction_closed from another client or detach().
            return
        except Exception:  # noqa: BLE001
            return
        finally:
            self._interaction_tasks.pop(interaction_id, None)

    def _apply_state_sync(self, state: Mapping[str, Any]) -> None:
        with self._cache_lock:
            raw_meta = state.get("meta")
            if isinstance(raw_meta, Mapping) and raw_meta.get("session_id"):
                self.meta = _session_meta_from_dict(
                    raw_meta,
                    default_workspace=self.workspace.root,
                    default_model=self.config.model,
                )
                self._session_id = self.meta.session_id
                self.config.model = self.meta.model
                if self.meta.reasoning_effort in {
                    "default",
                    "none",
                    "minimal",
                    "low",
                    "medium",
                    "high",
                    "xhigh",
                }:
                    self.config.reasoning_effort = self.meta.reasoning_effort  # type: ignore[assignment]

            mode = state.get("mode")
            if isinstance(mode, str) and mode in {"build", "plan"}:
                self._cached_mode = mode
                self.config.mode = mode  # type: ignore[assignment]

            perm = state.get("permission_mode")
            if isinstance(perm, str) and perm in {"normal", "auto", "yolo"}:
                flags = permission_mode_flags(perm)
                self.config.auto_approve = flags["auto_approve"]
                self.config.yolo = flags["yolo"]

            if "busy" in state or "active" in state:
                self._remote_busy = bool(state.get("busy") or state.get("active"))

            if isinstance(state.get("status_prompt"), str) and state["status_prompt"]:
                self._cached_status_prompt = str(state["status_prompt"])

            if isinstance(state.get("usage"), Mapping):
                self._cached_usage = _usage_from_dict(state["usage"])

            raw_todos = state.get("todos")
            if isinstance(raw_todos, list):
                self._cached_todos = [
                    _RemoteTodo(
                        id=str(item.get("id", "")),
                        title=str(item.get("title", "")),
                        status=str(item.get("status", "pending")),
                        notes=str(item.get("notes", "")),
                        priority=str(item.get("priority", "")),
                    )
                    for item in raw_todos
                    if isinstance(item, Mapping)
                ]

            raw_work = state.get("work")
            if isinstance(raw_work, Mapping):
                self._cached_work = dict(raw_work)

            raw_ctx = state.get("context")
            if isinstance(raw_ctx, list):
                self._cached_context = [
                    {str(k): str(v) for k, v in row.items()}
                    for row in raw_ctx
                    if isinstance(row, Mapping)
                ]

            raw_skills = state.get("skills")
            if isinstance(raw_skills, list):
                self._cached_skills = [
                    SkillInfo(
                        registry_name=str(item.get("registry_name", "")),
                        name=str(item.get("name", "")),
                        description=str(item.get("description", "")),
                        source=str(item.get("source", "")),
                        active=bool(item.get("active", False)),
                        document_skill=bool(item.get("document_skill", False)),
                    )
                    for item in raw_skills
                    if isinstance(item, Mapping)
                ]

            raw_diag = state.get("skill_diagnostics")
            if isinstance(raw_diag, Mapping):
                raw_conflicts = raw_diag.get("conflicts")
                conflicts = tuple(
                    SkillConflict(
                        registry_name=str(c.get("registry_name", "")),
                        name=str(c.get("name", "")),
                        message=str(c.get("message", c.get("reason", ""))),
                        source=str(c.get("source", "")),
                    )
                    for c in (raw_conflicts if isinstance(raw_conflicts, list) else [])
                    if isinstance(c, Mapping)
                )
                raw_notices = raw_diag.get("notices")
                notices = tuple(
                    str(n) for n in (raw_notices if isinstance(raw_notices, list) else [])
                )
                self._cached_skill_diag = SkillDiagnostics(conflicts=conflicts, notices=notices)

            raw_mcp_attached = state.get("mcp_attached")
            if isinstance(raw_mcp_attached, list):
                self._mcp_attached = {str(x) for x in raw_mcp_attached}

            raw_mcp_errors = state.get("mcp_errors")
            if isinstance(raw_mcp_errors, Mapping):
                self._mcp_errors = {str(k): str(v) for k, v in raw_mcp_errors.items()}

            raw_mcp_health = state.get("mcp_health")
            if isinstance(raw_mcp_health, Mapping):
                self._cached_mcp_health = {
                    str(k): dict(v)
                    for k, v in raw_mcp_health.items()
                    if isinstance(v, Mapping)
                }

            raw_cmds = state.get("custom_commands")
            if isinstance(raw_cmds, list):
                parsed_cmds: dict[str, CustomCommand] = {}
                for row in raw_cmds:
                    if not isinstance(row, Mapping):
                        continue
                    cname = str(row.get("name", "")).strip()
                    if not cname:
                        continue
                    parsed_cmds[cname] = CustomCommand(
                        name=cname,
                        description=str(row.get("description", "")),
                        body="",
                        source=str(row.get("source") or self.workspace.root),
                        mode=str(row["mode"]) if row.get("mode") is not None else None,
                        model=str(row["model"]) if row.get("model") is not None else None,
                    )
                self._custom_commands = parsed_cmds

            raw_queue = state.get("queue")
            if isinstance(raw_queue, Mapping):
                self.queue_paused = bool(raw_queue.get("paused", False))
                raw_items = raw_queue.get("items")
                if isinstance(raw_items, list):
                    self.steer_queue.clear()
                    for item in raw_items:
                        if not isinstance(item, Mapping):
                            continue
                        attach_raw = item.get("attach_paths")
                        attach_list = (
                            [Path(str(p)) for p in attach_raw]
                            if isinstance(attach_raw, list)
                            else None
                        )
                        seq_raw = item.get("sequence")
                        self.steer_queue.push(
                            str(item.get("text", "")),
                            attach_paths=attach_list,
                            sequence=int(seq_raw) if isinstance(seq_raw, int) else None,
                        )

            raw_attaches = state.get("pending_attaches")
            if isinstance(raw_attaches, list):
                self._pending_attach_paths = [Path(str(p)) for p in raw_attaches]

            raw_active_ctx = state.get("active_context_paths")
            if isinstance(raw_active_ctx, list):
                self._cached_active_context_paths = tuple(Path(str(p)) for p in raw_active_ctx)

            raw_undo = state.get("undo")
            if isinstance(raw_undo, Mapping):
                self._cached_undo = dict(raw_undo)
                raw_lt = raw_undo.get("latest_turn")
                if isinstance(raw_lt, Mapping) and raw_lt.get("turn_id"):
                    raw_muts = raw_lt.get("mutations")
                    muts = (
                        tuple(_RemoteMutation(path=str(p)) for p in raw_muts)
                        if isinstance(raw_muts, list)
                        else ()
                    )
                    self._cached_latest_turn = _RemoteTurn(
                        turn_id=str(raw_lt.get("turn_id", "")),
                        shell_may_bypass=bool(raw_lt.get("shell_may_bypass", False)),
                        mutations=muts,
                    )
                else:
                    self._cached_latest_turn = None

            raw_cps = state.get("checkpoints")
            if isinstance(raw_cps, list):
                self._cached_checkpoints = [
                    dict(item) for item in raw_cps if isinstance(item, Mapping)
                ]

            raw_sandbox = state.get("sandbox_status")
            if isinstance(raw_sandbox, Mapping):
                self._cached_sandbox_status = dict(raw_sandbox)

            raw_harness = state.get("harness_metrics")
            if isinstance(raw_harness, Mapping):
                self._cached_harness_metrics = dict(raw_harness)

            raw_checks = state.get("verification_checks")
            if isinstance(raw_checks, list):
                self._cached_verification_checks = [
                    dict(item) for item in raw_checks if isinstance(item, Mapping)
                ]

            raw_last = state.get("last_result")
            if isinstance(raw_last, Mapping):
                self.last_result = _host_result_from_dict(
                    raw_last, fallback_sid=self._session_id
                )

    # ------------------------------------------------------------------
    # Turns & slash commands
    # ------------------------------------------------------------------

    async def handle_line(self, line: str) -> str:
        stripped = line.strip()
        if not stripped:
            return "handled"
        slash = parse_slash(stripped)
        if slash is not None and slash[0] == "detach":
            self._exit_requested = True
            await self.detach()
            return "exit"

        await self.flush_pending_rpcs(timeout=2.0)
        sid = self._require_session_id()
        loop = asyncio.get_running_loop()
        status, resp = await asyncio.to_thread(
            self._client.execute_command,
            sid,
            stripped,
            queue=False,
        )
        if status == 202:
            req_id = str(resp.get("request_id") or "")
            if resp.get("status") == "queued":
                return "continue"
            if req_id and req_id in self._completed_turns:
                self.last_result = self._completed_turns.pop(req_id)
                return "continue"
            fut: asyncio.Future[HostResult] = loop.create_future()
            self._turn_waiters[req_id] = fut
            self._remote_busy = True
            try:
                result = await fut
                self.last_result = result
                return "continue"
            except asyncio.CancelledError:
                self._turn_waiters.pop(req_id, None)
                if not self._detached:
                    self.cancel_active_turn(request_id=req_id or None)
                raise
            finally:
                self._turn_waiters.pop(req_id, None)

        if resp.get("session_changed"):
            new_sid = str(resp.get("session_id") or sid)
            changed_locally = new_sid != self._session_id
            self._session_id = new_sid
            snap = resp.get("snapshot")
            if isinstance(snap, Mapping):
                self.meta = _session_meta_from_dict(
                    snap,
                    default_workspace=self.workspace.root,
                    default_model=self.config.model,
                )
                snap_seq = snap.get("sequence")
                if isinstance(snap_seq, int) and snap_seq > self._last_seq:
                    self._last_seq = snap_seq
            self._replay_cutoff_seq = max(self._replay_cutoff_seq, self._last_seq)
            if changed_locally:
                self._close_active_stream()
            await self.refresh_state()
        else:
            await self.refresh_state()
        return str(resp.get("action", "handled"))

    async def submit_prompt(self, prompt: str) -> HostResult | None:
        await self.flush_pending_rpcs(timeout=2.0)
        sid = self._require_session_id()
        loop = asyncio.get_running_loop()
        resp = await asyncio.to_thread(
            self._client.submit_prompt,
            sid,
            prompt,
            queue=False,
        )
        req_id = str(resp.get("request_id") or "")
        if req_id and req_id in self._completed_turns:
            result = self._completed_turns.pop(req_id)
            self.last_result = result
            return result
        fut: asyncio.Future[HostResult] = loop.create_future()
        self._turn_waiters[req_id] = fut
        self._remote_busy = True
        try:
            result = await fut
            self.last_result = result
            return result
        except asyncio.CancelledError:
            self._turn_waiters.pop(req_id, None)
            if not self._detached:
                self.cancel_active_turn(request_id=req_id or None)
            raise
        finally:
            self._turn_waiters.pop(req_id, None)

    async def resume_interrupted_run(self) -> HostResult | None:
        # Daemon owns interrupted runs; never block TUI mount on reattach.
        return None

    def cancel_active_turn(self, *, request_id: str | None = None) -> None:
        sid = self._session_id
        if not sid:
            return

        def _send_cancel() -> None:
            with contextlib.suppress(Exception):
                self._client.cancel(sid, request_id=request_id)

        threading.Thread(
            target=_send_cancel,
            name="noah-remote-cancel",
            daemon=True,
        ).start()

    # ------------------------------------------------------------------
    # Cached read-only snapshots (0 blocking on Textual UI thread)
    # ------------------------------------------------------------------

    def status_prompt(self) -> str:
        return self._cached_status_prompt

    def usage_snapshot(self) -> UsageSnapshot:
        return self._cached_usage

    def work_snapshot(self) -> dict[str, Any]:
        return dict(self._cached_work)

    def context_snapshot(self) -> list[dict[str, str]]:
        return list(self._cached_context)

    def list_skill_infos(self) -> list[SkillInfo]:
        return list(self._cached_skills)

    def skill_diagnostics(self) -> SkillDiagnostics:
        return self._cached_skill_diag

    def sandbox_isolation_status(self) -> dict[str, Any]:
        return dict(self._cached_sandbox_status)

    def harness_metrics_snapshot(self) -> dict[str, Any]:
        return dict(self._cached_harness_metrics)

    def mcp_server_health(self) -> dict[str, dict[str, Any]]:
        return dict(self._cached_mcp_health)

    def has_git_checkpoint(self) -> bool:
        return bool(self._cached_undo.get("has_git_checkpoint", False))

    def checkpoint_undo_preview(self) -> str | None:
        val = self._cached_undo.get("checkpoint_undo_preview")
        return str(val) if val is not None else None

    def pending_attach_paths(self) -> tuple[Path, ...]:
        return tuple(self._pending_attach_paths)

    def active_context_paths(self) -> tuple[Path, ...]:
        return self._cached_active_context_paths

    # ------------------------------------------------------------------
    # Queue & attachments RPCs (optimistic cache + non-blocking FIFO worker)
    # ------------------------------------------------------------------

    def enqueue_steer(
        self, text: str, attach_paths: list[Path] | None = None
    ) -> bool:
        sid = self._require_session_id()
        payload: dict[str, Any] = {"action": "enqueue", "text": text}
        if attach_paths is not None:
            payload["attach_paths"] = [str(p) for p in attach_paths]
        dropped = self.steer_queue.push(
            text, attach_paths=list(attach_paths) if attach_paths else None
        )
        self._submit_background_rpc(lambda: self._client.queue_action(sid, payload))
        return dropped

    def remove_queued_steer(self, index: int) -> bool:
        sid = self._require_session_id()
        removed = self.steer_queue.remove(index) is not None
        if removed:
            self._submit_background_rpc(
                lambda: self._client.queue_action(sid, {"action": "remove", "index": index})
            )
        return removed

    def move_queued_steer(self, index: int, delta: int) -> bool:
        sid = self._require_session_id()
        moved = self.steer_queue.move(index, delta)
        if moved:
            self._submit_background_rpc(
                lambda: self._client.queue_action(
                    sid, {"action": "move", "index": index, "delta": delta}
                )
            )
        return moved

    def recall_queued_steer(self, index: int | None = None) -> SteerItem | None:
        sid = self._require_session_id()
        item = (
            self.steer_queue.pop_last()
            if index is None
            else self.steer_queue.remove(index)
        )
        if item is None:
            return None
        self.queue_paused = True
        payload: dict[str, Any] = {"action": "recall"}
        if index is not None:
            payload["index"] = index
        self._submit_background_rpc(lambda: self._client.queue_action(sid, payload))
        return item

    def discard_queued_input(self) -> None:
        sid = self._require_session_id()
        self.steer_queue.clear()
        self.queue_paused = False
        self._submit_background_rpc(
            lambda: self._client.queue_action(sid, {"action": "discard"})
        )

    def resume_queued_input(self) -> None:
        sid = self._require_session_id()
        self.queue_paused = False
        self._submit_background_rpc(lambda: self._client.resume_queue(sid))

    def attach_context_path(self, raw_path: str | Path) -> Path:
        sid = self._require_session_id()
        resolved = self.workspace.resolve(str(raw_path))
        if resolved not in self._pending_attach_paths:
            self._pending_attach_paths.append(resolved)
        self._submit_background_rpc(
            lambda: self._client.queue_action(sid, {"action": "attach", "path": str(raw_path)})
        )
        return resolved

    def remove_pending_attach(self, index: int) -> Path | None:
        sid = self._require_session_id()
        if not 0 <= index < len(self._pending_attach_paths):
            return None
        removed_path = self._pending_attach_paths.pop(index)
        self._submit_background_rpc(
            lambda: self._client.queue_action(sid, {"action": "remove_attach", "index": index})
        )
        return removed_path

    # ------------------------------------------------------------------
    # Diff review & undo / checkpoints RPCs
    # ------------------------------------------------------------------

    async def diff_review(self) -> DiffReview:
        sid = self._require_session_id()
        resp = await asyncio.to_thread(self._client.diff_action, sid, {"action": "review"})
        return _deserialize_diff_review(resp.get("review"))

    async def diff_review_file(self, item: DiffFile) -> None:
        sid = self._require_session_id()
        resp = await asyncio.to_thread(
            self._client.diff_action,
            sid,
            {
                "action": "review_file",
                "path": item.path,
                "scope": item.scope,
                "status": item.status,
            },
        )
        raw_file = resp.get("file")
        if isinstance(raw_file, Mapping):
            loaded = _deserialize_diff_file(raw_file)
            item.patch = loaded.patch
            item.loaded = loaded.loaded
            item.truncated = loaded.truncated
            item.additions = loaded.additions
            item.deletions = loaded.deletions
            item.captured_at = loaded.captured_at
            item.revision = loaded.revision
            item.diagnostics = loaded.diagnostics

    async def diff_diagnostics(self, item: DiffFile) -> None:
        sid = self._require_session_id()
        resp = await asyncio.to_thread(
            self._client.diff_action,
            sid,
            {
                "action": "diagnostics",
                "path": item.path,
                "scope": item.scope,
                "status": item.status,
            },
        )
        item.diagnostics = str(resp.get("diagnostics", "clean"))

    async def revert_diff_file(
        self,
        rel_path: str,
        scope: str,
        *,
        expected_revision: str | None = None,
    ) -> str:
        sid = self._require_session_id()
        payload: dict[str, Any] = {
            "action": "revert_file",
            "path": rel_path,
            "scope": scope,
        }
        if expected_revision is not None:
            payload["expected_revision"] = expected_revision
        resp = await asyncio.to_thread(self._client.diff_action, sid, payload)
        return str(resp.get("message", "reverted"))

    async def stage_diff_hunk(
        self,
        rel_path: str,
        scope: str,
        hunk_patch: str,
        *,
        expected_revision: str | None = None,
    ) -> str:
        sid = self._require_session_id()
        payload: dict[str, Any] = {
            "action": "stage_hunk",
            "path": rel_path,
            "scope": scope,
            "hunk_patch": hunk_patch,
        }
        if expected_revision is not None:
            payload["expected_revision"] = expected_revision
        resp = await asyncio.to_thread(self._client.diff_action, sid, payload)
        return str(resp.get("message", "staged"))

    async def revert_diff_hunk(
        self,
        rel_path: str,
        scope: str,
        hunk_patch: str,
        *,
        expected_revision: str | None = None,
    ) -> str:
        sid = self._require_session_id()
        payload: dict[str, Any] = {
            "action": "revert_hunk",
            "path": rel_path,
            "scope": scope,
            "hunk_patch": hunk_patch,
        }
        if expected_revision is not None:
            payload["expected_revision"] = expected_revision
        resp = await asyncio.to_thread(self._client.diff_action, sid, payload)
        return str(resp.get("message", "reverted"))

    async def undo_last_turn_async(
        self,
        *,
        use_checkpoint: bool = False,
        rewind_conversation: bool = False,
    ) -> str:
        sid = self._require_session_id()
        resp = await asyncio.to_thread(
            self._client.undo_action,
            sid,
            {
                "action": "undo",
                "use_checkpoint": bool(use_checkpoint),
                "rewind_conversation": bool(rewind_conversation),
            },
        )
        await self.refresh_state()
        return str(resp.get("message", "undone"))

    async def redo_last_turn_async(self) -> str:
        sid = self._require_session_id()
        resp = await asyncio.to_thread(self._client.undo_action, sid, {"action": "redo"})
        await self.refresh_state()
        return str(resp.get("message", "redone"))

    async def restore_checkpoint_async(self, ref_or_seq: str | int) -> CheckpointRestoreResult:
        sid = self._require_session_id()
        resp = await asyncio.to_thread(
            self._client.undo_action,
            sid,
            {"action": "restore_checkpoint", "ref": ref_or_seq},
        )
        await self.refresh_state()
        raw = resp.get("result")
        data = raw if isinstance(raw, Mapping) else {}
        return CheckpointRestoreResult(
            ref=str(data.get("ref", ref_or_seq)),
            commit=str(data.get("commit", "")),
            seq=int(data.get("seq", 0) or 0),
            label=str(data.get("label", "")),
            restored_tracked=int(data.get("restored_tracked", 0) or 0),
            restored_untracked=int(data.get("restored_untracked", 0) or 0),
            removed_tracked=int(data.get("removed_tracked", 0) or 0),
            removed_untracked=int(data.get("removed_untracked", 0) or 0),
            message=str(data.get("message", "checkpoint restored")),
            ok=bool(data.get("ok", True)),
        )

    # ------------------------------------------------------------------
    # Work ledger RPCs
    # ------------------------------------------------------------------

    def work_job_logs(self, job_id: str, *, max_chars: int = 8000) -> str:
        sid = self._require_session_id()
        resp = self._client.work_action(
            sid, {"action": "logs", "job_id": job_id, "max_chars": max_chars}
        )
        return str(resp.get("logs", ""))

    async def stop_work_item(self, unit: str, item_id: str) -> str:
        sid = self._require_session_id()
        resp = await asyncio.to_thread(
            self._client.work_action,
            sid,
            {"action": "stop", "unit": unit, "item_id": item_id},
        )
        await self.refresh_state()
        return str(resp.get("message", "stopped"))

    async def work_agent_diff(self, task_id: str) -> str:
        sid = self._require_session_id()
        resp = await asyncio.to_thread(
            self._client.work_action,
            sid,
            {"action": "diff", "task_id": task_id},
        )
        return str(resp.get("diff", ""))

    async def apply_work_agent(self, task_id: str) -> str:
        sid = self._require_session_id()
        resp = await asyncio.to_thread(
            self._client.work_action,
            sid,
            {"action": "apply", "task_id": task_id},
        )
        await self.refresh_state()
        return str(resp.get("message", "applied"))

    async def cleanup_work_agent(self, task_id: str) -> str:
        sid = self._require_session_id()
        resp = await asyncio.to_thread(
            self._client.work_action,
            sid,
            {"action": "cleanup", "task_id": task_id},
        )
        await self.refresh_state()
        return str(resp.get("message", "cleaned up"))

    async def follow_up_work_agent(self, task_id: str, prompt: str) -> str:
        sid = self._require_session_id()
        resp = await asyncio.to_thread(
            self._client.work_action,
            sid,
            {"action": "follow_up", "task_id": task_id, "prompt": prompt},
        )
        await self.refresh_state()
        return str(resp.get("message", "sent"))

    # ------------------------------------------------------------------
    # Sessions, history, worktrees, stash, prompt history
    # ------------------------------------------------------------------

    def list_session_metas(self) -> list[SessionMeta]:
        rows = self._client.list_sessions(cwd=str(self.workspace.root))
        metas: list[SessionMeta] = []
        owners: dict[str, str] = {}
        for row in rows:
            if not isinstance(row, Mapping):
                continue
            meta = _session_meta_from_dict(
                row,
                default_workspace=self.workspace.root,
                default_model=self.config.model,
            )
            metas.append(meta)
            owner = str(row.get("lock_owner") or "")
            if owner:
                owners[meta.session_id] = owner
        self._cached_lock_owners = owners
        return metas

    def recent_repo_sessions(self, limit: int = 3) -> list[tuple[SessionMeta, str]]:
        rows = self._client.list_sessions(
            cwd=str(self.workspace.root), recent=True, limit=limit
        )
        out: list[tuple[SessionMeta, str]] = []
        for row in rows:
            if not isinstance(row, Mapping):
                continue
            meta = _session_meta_from_dict(
                row,
                default_workspace=self.workspace.root,
                default_model=self.config.model,
            )
            out.append((meta, str(row.get("preview") or "")))
        return out

    def session_lock_owner_label(
        self, session_id: str, *, check_active: bool = True
    ) -> str:
        _ = check_active
        return self._cached_lock_owners.get(session_id, "")

    async def start_new_session(
        self,
        *,
        workspace: Workspace | None = None,
        worktree_name: str = "",
    ) -> SessionMeta:
        sid = self._require_session_id()
        payload: dict[str, Any] = {"new": True}
        if workspace is not None:
            payload["workspace_path"] = str(workspace.root)
        if worktree_name:
            payload["worktree_name"] = worktree_name
        resp = await asyncio.to_thread(self._client.switch_session, sid, payload)
        self.meta = _session_meta_from_dict(
            resp,
            default_workspace=workspace.root if workspace else self.workspace.root,
            default_model=self.config.model,
        )
        self._session_id = self.meta.session_id
        self._last_seq = max(self._last_seq, int(resp.get("sequence", 0) or 0))
        self._replay_cutoff_seq = max(self._replay_cutoff_seq, self._last_seq)
        self._close_active_stream()
        await self.refresh_state()
        if callable(self.on_session_changed):
            self.on_session_changed(self.meta)
        return self.meta

    async def switch_session(self, session_id: str) -> SessionMeta:
        sid = self._require_session_id()
        resp = await asyncio.to_thread(
            self._client.switch_session, sid, {"session_id": session_id}
        )
        self.meta = _session_meta_from_dict(
            resp,
            default_workspace=self.workspace.root,
            default_model=self.config.model,
        )
        self._session_id = self.meta.session_id
        self._last_seq = max(self._last_seq, int(resp.get("sequence", 0) or 0))
        self._replay_cutoff_seq = max(self._replay_cutoff_seq, self._last_seq)
        self._close_active_stream()
        await self.refresh_state()
        if callable(self.on_session_changed):
            self.on_session_changed(self.meta)
        return self.meta

    async def rename_session(self, session_id: str, title: str) -> SessionMeta:
        sid = self._require_session_id()
        resp = await asyncio.to_thread(
            self._client.rename_session,
            sid,
            title,
            target_session_id=session_id,
        )
        renamed = _session_meta_from_dict(
            resp,
            default_workspace=self.workspace.root,
            default_model=self.config.model,
        )
        if self.meta is not None and renamed.session_id == self.meta.session_id:
            self.meta.title = renamed.title
            self.meta.updated_at = renamed.updated_at
        return renamed

    async def delete_session_by_id(self, session_id: str) -> None:
        if session_id == self._session_id:
            raise RuntimeError("cannot delete the currently active session")
        await asyncio.to_thread(self._local_store.delete, session_id)

    async def fork_session(self, session_id: str) -> SessionMeta:
        return await self.fork_session_at(session_id)

    async def fork_session_at(
        self,
        session_id: str,
        *,
        turn: int | None = None,
        before_event_order: int | None = None,
        up_to_event_order: int | None = None,
        title: str | None = None,
    ) -> SessionMeta:
        sid = self._require_session_id()
        payload: dict[str, Any] = {"session_id": session_id}
        if turn is not None:
            payload["turn"] = turn
        if before_event_order is not None:
            payload["before_event_order"] = before_event_order
        if up_to_event_order is not None:
            payload["up_to_event_order"] = up_to_event_order
        if title is not None:
            payload["title"] = title
        resp = await asyncio.to_thread(self._client.fork_session, sid, payload)
        self.meta = _session_meta_from_dict(
            resp,
            default_workspace=self.workspace.root,
            default_model=self.config.model,
        )
        self._session_id = self.meta.session_id
        self._last_seq = max(self._last_seq, int(resp.get("sequence", 0) or 0))
        self._replay_cutoff_seq = max(self._replay_cutoff_seq, self._last_seq)
        self._close_active_stream()
        await self.refresh_state()
        if callable(self.on_session_changed):
            self.on_session_changed(self.meta)
        return self.meta

    async def export_session(
        self,
        fmt: str = "md",
        output_path: str | None = None,
        *,
        session_id: str | None = None,
    ) -> tuple[str, Path | None]:
        sid = self._require_session_id()
        payload: dict[str, Any] = {"format": fmt}
        if output_path is not None:
            payload["output_path"] = output_path
        if session_id is not None:
            payload["session_id"] = session_id
        resp = await asyncio.to_thread(self._client.export_session, sid, payload)
        written_raw = resp.get("output_path")
        written = Path(str(written_raw)) if written_raw else None
        return str(resp.get("content", "")), written

    async def create_worktree_session(
        self,
        name: str | None = None,
        *,
        include_dirty: bool = False,
    ) -> SessionMeta:
        sid = self._require_session_id()
        payload: dict[str, Any] = {"action": "create", "include_dirty": bool(include_dirty)}
        if name is not None:
            payload["name"] = name
        resp = await asyncio.to_thread(self._client.worktree_action, sid, payload)
        self.meta = _session_meta_from_dict(
            resp,
            default_workspace=self.workspace.root,
            default_model=self.config.model,
        )
        self._session_id = self.meta.session_id
        self._last_seq = max(self._last_seq, int(resp.get("sequence", 0) or 0))
        self._replay_cutoff_seq = max(self._replay_cutoff_seq, self._last_seq)
        self._close_active_stream()
        await self.refresh_state()
        if callable(self.on_session_changed):
            self.on_session_changed(self.meta)
        return self.meta

    async def load_history_page(
        self,
        *,
        before: int | None = None,
        limit: int = 50,
    ) -> list[SessionEventRecord]:
        sid = self._session_id
        if not sid:
            return []
        resp = await asyncio.to_thread(
            self._client.get_history, sid, before=before, limit=limit, fmt="raw"
        )
        raw_events = resp.get("events")
        if not isinstance(raw_events, list):
            return []
        records: list[SessionEventRecord] = []
        for item in raw_events:
            if not isinstance(item, Mapping):
                continue
            payload = item.get("payload")
            records.append(
                SessionEventRecord(
                    insertion_order=int(item.get("insertion_order", 0) or 0),
                    event_id=str(item.get("event_id", "")),
                    event_type=str(item.get("event_type", "")),
                    payload=dict(payload) if isinstance(payload, Mapping) else {},
                )
            )
        return records

    def list_prompt_history(self, limit: int = 100) -> list[str]:
        return self._local_store.list_prompt_history(self.workspace, limit=limit)

    def record_prompt(self, text: str) -> None:
        with contextlib.suppress(Exception):
            self._local_store.record_prompt_history(self.workspace, text)

    def prompt_stash_store(self) -> Any:
        from noah_code.ui.composer_stash import PromptStashStore

        return PromptStashStore(self.workspace.root)

    # ------------------------------------------------------------------
    # Providers, MCP, skills, config RPCs (also safe pre-start during onboarding!)
    # ------------------------------------------------------------------

    def list_provider_infos(self) -> list[Any]:
        from noah_code.providers import list_providers

        model = self.meta.model if self.meta else self.config.model
        return list_providers(model)

    def codex_login(self) -> Any:
        from noah_code.codex_account import CodexLogin

        return CodexLogin()

    async def set_provider_api_key(self, provider: str, api_key: str) -> Any:
        if self._session_id is None:
            from noah_code.credentials import store_provider_api_key

            return await asyncio.to_thread(store_provider_api_key, provider, api_key)
        resp = await asyncio.to_thread(
            self._client.config_action,
            self._session_id,
            {"action": "set_provider_api_key", "provider": provider, "api_key": api_key},
        )
        return _RemoteCredentialSaveResult(
            provider=str(resp.get("provider", provider)),
            env_var=str(resp.get("env_var", "")),
            persisted=bool(resp.get("persisted", True)),
            message=str(resp.get("message", "API key saved")),
        )

    async def configure_permission_mode(self, mode: str) -> str:
        if self._session_id is None:
            from noah_code import config as _config_mod

            flags = permission_mode_flags(mode)
            path = await asyncio.to_thread(_config_mod.save_user_permission_mode, mode)
            self.config.auto_approve = flags["auto_approve"]
            self.config.yolo = flags["yolo"]
            self._overrides["permission_mode"] = mode
            return f"Permission mode set to {mode}; default saved in {path}"
        resp = await asyncio.to_thread(
            self._client.config_action,
            self._session_id,
            {"action": "configure_permission_mode", "mode": mode},
        )
        await self.refresh_state()
        return str(resp.get("message", f"Permission mode set to {mode}"))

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
        if self._session_id is None:
            from noah_code.config import (
                REASONING_EFFORTS,
                save_user_default_model,
                save_user_reasoning_effort,
            )
            from noah_code.providers import (
                provider_info_for_model,
                provider_preset,
                resolve_provider_model,
                save_custom_openai_provider,
            )

            if provider == "custom":
                if not alias or not base_url:
                    raise ValueError("custom provider requires an alias and base URL")
                await asyncio.to_thread(
                    save_custom_openai_provider,
                    alias,
                    model,
                    base_url,
                    api_key_env,
                    client_type=client_type,
                )
                selected_model = alias
                provider_label = "Custom OpenAI-compatible"
                cred_hint = api_key_env or "no API key"
            else:
                preset = provider_preset(provider)
                selected_model = resolve_provider_model(provider, model)
                info = await asyncio.to_thread(provider_info_for_model, selected_model)
                cred_hint = info.credential_hint if info else preset.label
                if info is not None:
                    cred_hint += " [ready]" if info.configured else " [missing]"
                provider_label = preset.label

            selected_effort = reasoning_effort or self.config.reasoning_effort
            if selected_effort not in REASONING_EFFORTS:
                raise ValueError(
                    "reasoning effort must be default, none, minimal, low, medium, high, or xhigh"
                )
            default_path = await asyncio.to_thread(save_user_default_model, selected_model)
            if reasoning_effort is not None:
                await asyncio.to_thread(save_user_reasoning_effort, selected_effort)
            self.config.model = selected_model
            self.config.reasoning_effort = cast(Any, selected_effort)
            self._overrides["model"] = selected_model
            self._overrides["reasoning_effort"] = selected_effort
            return (
                f"Using {provider_label}: {selected_model} (reasoning={selected_effort}). "
                f"Global default saved in {default_path}. Credentials: {cred_hint}"
            )

        payload: dict[str, Any] = {
            "action": "configure_provider",
            "provider": provider,
            "model": model,
            "client_type": client_type,
        }
        if alias is not None:
            payload["alias"] = alias
        if base_url is not None:
            payload["base_url"] = base_url
        if api_key_env is not None:
            payload["api_key_env"] = api_key_env
        if reasoning_effort is not None:
            payload["reasoning_effort"] = reasoning_effort
        resp = await asyncio.to_thread(self._client.config_action, self._session_id, payload)
        await self.refresh_state()
        return str(resp.get("message", "Provider configured"))

    async def cycle_reasoning_effort_async(self, *, reverse: bool = False) -> Any:
        sid = self._require_session_id()
        resp = await asyncio.to_thread(
            self._client.config_action,
            sid,
            {"action": "cycle_reasoning", "reverse": bool(reverse)},
        )
        await self.refresh_state()
        effort = str(resp.get("effort", self.config.reasoning_effort))
        return _RemoteReasoningCycleResult(
            effort=effort,
            toast=str(resp.get("toast", f"Reasoning: {effort}")),
        )

    def add_skill_from_path(self, path: str) -> SkillInfo:
        sid = self._require_session_id()
        resp = self._client.skills_action(sid, {"action": "add", "path": path})
        raw = resp.get("skill")
        item = raw if isinstance(raw, Mapping) else {}
        info = SkillInfo(
            registry_name=str(item.get("registry_name", "")),
            name=str(item.get("name", Path(path).name)),
            description=str(item.get("description", "")),
            source=str(item.get("source", path)),
            active=bool(item.get("active", True)),
            document_skill=bool(item.get("document_skill", False)),
        )
        if not any(s.name == info.name for s in self._cached_skills):
            self._cached_skills.append(info)
        return info

    async def _refresh_mcp_infos_async(self) -> list[MCPServerInfo]:
        sid = self._session_id
        if sid is None:
            return []
        try:
            resp = await asyncio.to_thread(self._client.mcp_action, sid, {"action": "list"})
            raw_servers = resp.get("servers")
            if isinstance(raw_servers, list):
                infos = [
                    MCPServerInfo(
                        name=str(row.get("name", "")),
                        transport=str(row.get("transport", "")),
                        target=str(row.get("target", "")),
                        source=str(row.get("source", "")),
                    )
                    for row in raw_servers
                    if isinstance(row, Mapping)
                ]
                self._cached_mcp_infos = infos
                return infos
        except Exception:  # noqa: BLE001
            pass
        return list(self._cached_mcp_infos) if self._cached_mcp_infos is not None else []

    def list_mcp_infos(self) -> list[MCPServerInfo]:
        if self._cached_mcp_infos is not None:
            return list(self._cached_mcp_infos)
        from noah_code.mcp_setup import list_mcp_servers

        return list_mcp_servers(self.workspace.root, self.config)

    def list_mcp_presets(self) -> list[Any]:
        from noah_code.mcp_setup import list_mcp_presets

        return list(list_mcp_presets())

    def list_importable_mcp_servers(self) -> list[tuple[str, dict[str, Any], str]]:
        from noah_code.mcp_setup import discover_external_mcp_servers

        configured = {row.name for row in self.list_mcp_infos()}
        return [
            (name, spec, src)
            for name, (spec, src) in sorted(discover_external_mcp_servers().items())
            if name not in configured
        ]

    async def connect_mcp_server(self, name: str) -> str:
        sid = self._require_session_id()
        resp = await asyncio.to_thread(
            self._client.mcp_action, sid, {"action": "connect", "name": name}
        )
        await self.refresh_state()
        await self._refresh_mcp_infos_async()
        return str(resp.get("message", f"Connected {name}"))

    async def add_mcp_server(self, kind: str, name: str, target: str) -> str:
        sid = self._require_session_id()
        resp = await asyncio.to_thread(
            self._client.mcp_action,
            sid,
            {"action": "add", "kind": kind, "name": name, "target": target},
        )
        await self.refresh_state()
        await self._refresh_mcp_infos_async()
        return str(resp.get("message", f"Added {name}"))

    async def connect_mcp_preset(
        self, preset_key: str, *, env_value: str | None = None
    ) -> str:
        sid = self._require_session_id()
        payload: dict[str, Any] = {"action": "preset", "preset_key": preset_key}
        if env_value is not None:
            payload["env_value"] = env_value
        resp = await asyncio.to_thread(self._client.mcp_action, sid, payload)
        await self.refresh_state()
        await self._refresh_mcp_infos_async()
        return str(resp.get("message", f"Connected preset {preset_key}"))

    async def import_external_mcp_servers(self, names: list[str] | None = None) -> str:
        sid = self._require_session_id()
        payload: dict[str, Any] = {"action": "import"}
        if names is not None:
            payload["names"] = list(names)
        resp = await asyncio.to_thread(self._client.mcp_action, sid, payload)
        await self.refresh_state()
        await self._refresh_mcp_infos_async()
        return str(resp.get("message", "Imported MCP servers"))

    async def remove_mcp_server(self, name: str) -> str:
        sid = self._require_session_id()
        resp = await asyncio.to_thread(
            self._client.mcp_action, sid, {"action": "remove", "name": name}
        )
        await self.refresh_state()
        await self._refresh_mcp_infos_async()
        return str(resp.get("message", f"Removed {name}"))
