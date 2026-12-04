"""Hermetic AF_UNIX tests for RemoteAgentHost + live NoahCodeApp Textual Pilot."""

from __future__ import annotations

import asyncio
import contextlib
import os
import tempfile
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from noah_code.approvals import ApprovalChoice, ApprovalRequest
from noah_code.checkpoints import CheckpointRestoreResult
from noah_code.commands import parse_slash
from noah_code.config import NoahCodeConfig
from noah_code.daemon_client import DaemonClient
from noah_code.events import HostEvent, HostEventKind
from noah_code.host import HostResult
from noah_code.permissions import PermissionDecision
from noah_code.remote_host import RemoteAgentHost
from noah_code.service import AgentService, serve_unix
from noah_code.sessions import SessionEventRecord, SessionMeta, SessionStore
from noah_code.steer import SteerQueue
from noah_code.tools.git_tools import DiffFile, DiffReview
from noah_code.ui.modals import ActionStatic, ApprovalModal
from noah_code.ui.textual_app import (
    AgentDisplayState,
    ComposerTextArea,
    NoahCodeApp,
    TextualUI,
)
from noah_code.ui.transcript import NoahMarkdown
from noah_code.usage import UsageSnapshot
from noah_code.verification import CheckLedger
from noah_code.workspace import Workspace

TOKEN = "r" * 48


@pytest.fixture(autouse=True)
def _disable_network_update_checks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NOAH_CODE_NO_UPDATE_CHECK", "1")


@contextlib.contextmanager
def _short_unix_socket(name: str = "d.sock") -> Iterator[Path]:
    with tempfile.TemporaryDirectory(prefix="noah-rt-", dir="/tmp") as tmp_dir:
        os.chmod(tmp_dir, 0o700)
        yield Path(tmp_dir) / name


@dataclass
class _FakeTodo:
    id: str
    title: str
    status: str = "in_progress"
    notes: str = ""
    priority: str = "high"


@dataclass
class _FakeMutation:
    path: str


@dataclass
class _FakeTurn:
    turn_id: str
    shell_may_bypass: bool = False
    mutations: tuple[_FakeMutation, ...] = ()


class _FakeVerificationLedger(CheckLedger):
    def __init__(self, root: Path) -> None:
        super().__init__(root, runtime=None)
        self.rows: list[dict[str, Any]] = [
            {
                "command": "pytest -q",
                "label": "pytest",
                "source": "shell",
                "state": "passed",
                "returncode": 0,
                "started_at": 10.0,
            }
        ]

    async def snapshot(self, *, since: float = 0) -> list[dict[str, Any]]:
        _ = since
        return list(self.rows)


class _DeterministicServiceHost:
    """Full-contract fake AgentHost served behind real AgentService + AF_UNIX HTTPService."""

    def __init__(
        self,
        workspace: Workspace,
        config: NoahCodeConfig,
        *,
        ui: Any,
        session_meta: SessionMeta | None = None,
        store: SessionStore | None = None,
        turn_gate: asyncio.Event | None = None,
        turn_started: asyncio.Event | None = None,
        require_approval: bool = False,
        stream_preview_text: str | None = None,
        **_kwargs: Any,
    ) -> None:
        self.workspace = workspace
        self.config = config
        self.ui = ui
        self.store = store or SessionStore(config.session_dir)
        self.meta: SessionMeta | None = session_meta
        self.steer_queue = SteerQueue()
        self.queue_paused = False
        self._pending_attach_paths: list[Path] = []
        self._mcp_attached: set[str] = {"demo-mcp"}
        self._mcp_errors: dict[str, str] = {}
        self._custom_commands: dict[str, Any] = {}
        self.last_result: HostResult | None = None
        self.closed = False
        self.cancelled_count = 0

        self._turn_gate = turn_gate
        self._turn_started = turn_started
        self._require_approval = require_approval
        self._stream_preview_text = stream_preview_text
        self._usage = UsageSnapshot(
            calls=1,
            failed_calls=0,
            prompt_tokens=120,
            cached_tokens=40,
            completion_tokens=30,
            reasoning_tokens=0,
            cost_usd=0.0042,
            llm_seconds=0.35,
            tool_output_chars=64,
            last_input_tokens=120,
            context_window=128_000,
        )
        self._todos = [_FakeTodo("t1", "Ship daemon client")]
        self._latest_turn = _FakeTurn(
            "turn-abc12345",
            shell_may_bypass=False,
            mutations=(_FakeMutation(str(workspace.root / "app.py")),),
        )
        self._ledger = _FakeVerificationLedger(workspace.root)
        self._checkpoints = SimpleNamespace(
            list=lambda: [
                {
                    "ref": "refs/noah/checkpoints/s1/0001",
                    "commit": "abcdef123456",
                    "seq": 1,
                    "label": "before turn",
                }
            ]
        )
        self._agent = SimpleNamespace(
            mode=config.mode,
            set_mode=self._set_mode,
            todos=SimpleNamespace(list_todos=lambda: list(self._todos)),
            journal=SimpleNamespace(
                latest_turn=lambda: self._latest_turn,
                can_undo=lambda: True,
                last_turn_reversible=lambda: True,
                validate_undo=lambda: None,
            ),
            git=SimpleNamespace(
                change_fingerprints=self._change_fingerprints,
                _review_signature=self._review_signature,
                _review_path_error=self._review_path_error,
            ),
            lsp=SimpleNamespace(document_symbols=self._document_symbols),
            ws=SimpleNamespace(_verification=self._ledger),
        )
        self._history: list[SessionEventRecord] = [
            SessionEventRecord(1, "ev-1", "Task", {"prompt": "Initial prompt"}),
            SessionEventRecord(2, "ev-2", "Message", {"content": "Initial reply"}),
        ]

    @property
    def agent(self) -> Any:
        return self._agent

    def _set_mode(self, mode: str) -> None:
        self._agent.mode = mode
        if self.meta is not None:
            self.meta.mode = mode

    async def _change_fingerprints(self) -> dict[str, tuple[object, ...]]:
        return {"unstaged:app.py": ("modified", 12, 100)}

    async def _review_signature(self, rel_path: str) -> str:
        return f"sig:{rel_path}"

    def _review_path_error(self, rel_path: str) -> str | None:
        return "outside workspace" if ".." in rel_path else None

    async def _document_symbols(self, rel_path: str) -> str:
        return f"def main() -> None  # {rel_path}"

    async def start(self) -> SessionMeta:
        if self.meta is None:
            self.meta = self.store.create(
                self.workspace, model=self.config.model, mode=self.config.mode
            )
        return self.meta

    async def close(self) -> None:
        self.closed = True

    def cancel_active_turn(self) -> None:
        self.cancelled_count += 1

    def status_prompt(self) -> str:
        mode = self._agent.mode
        model = self.meta.model if self.meta else self.config.model
        return f"[{mode}] {model}"

    def usage_snapshot(self) -> UsageSnapshot:
        return self._usage

    def work_snapshot(self) -> dict[str, Any]:
        return {"agents": [{"id": "a1", "status": "completed"}], "jobs": []}

    def work_job_logs(self, job_id: str, *, max_chars: int = 8000) -> str:
        return f"logs for {job_id}"[:max_chars]

    async def stop_work_item(self, unit: str, item_id: str) -> str:
        return f"stopped {unit}:{item_id}"

    def context_snapshot(self) -> list[dict[str, str]]:
        return [{"kind": "file", "label": "app.py"}]

    def has_git_checkpoint(self) -> bool:
        return True

    def checkpoint_undo_preview(self) -> str:
        return "checkpoint 0001"

    def pending_attach_paths(self) -> tuple[Path, ...]:
        return tuple(self._pending_attach_paths)

    def active_context_paths(self) -> tuple[Path, ...]:
        return (self.workspace.root / "app.py",)

    def enqueue_steer(self, text: str, attach_paths: list[Path] | None = None) -> bool:
        return self.steer_queue.push(text, attach_paths=attach_paths)

    def remove_queued_steer(self, index: int) -> bool:
        return self.steer_queue.remove(index)

    def move_queued_steer(self, index: int, delta: int) -> bool:
        return self.steer_queue.move(index, delta)

    def recall_queued_steer(self, index: int | None = None) -> Any:
        self.queue_paused = True
        return self.steer_queue.pop_last() if index is None else self.steer_queue.pop_at(index)

    def discard_queued_input(self) -> None:
        self.steer_queue.clear()
        self.queue_paused = False

    def resume_queued_input(self) -> None:
        self.queue_paused = False

    def attach_context_path(self, raw_path: str | Path) -> Path:
        path = Path(raw_path)
        self._pending_attach_paths.append(path)
        return path

    def remove_pending_attach(self, index: int) -> Path | None:
        if 0 <= index < len(self._pending_attach_paths):
            return self._pending_attach_paths.pop(index)
        return None

    async def diff_review(self) -> DiffReview:
        return DiffReview(
            files=[
                DiffFile(
                    path="app.py",
                    scope="unstaged",
                    status="modified",
                    additions=3,
                    deletions=1,
                    revision="rev-1",
                )
            ],
            captured_at=time.time(),
        )

    async def diff_review_file(self, item: DiffFile) -> None:
        item.patch = "@@ -1,1 +1,2 @@\n-old\n+new\n"
        item.loaded = True
        item.additions = 1
        item.deletions = 1
        item.revision = "rev-1"

    async def diff_diagnostics(self, item: DiffFile) -> None:
        item.diagnostics = "clean"

    async def revert_diff_file(
        self, rel_path: str, scope: str, *, expected_revision: str | None = None
    ) -> str:
        _ = expected_revision
        return f"reverted {rel_path} ({scope})"

    async def stage_diff_hunk(
        self,
        rel_path: str,
        scope: str,
        hunk_patch: str,
        *,
        expected_revision: str | None = None,
    ) -> str:
        _ = (hunk_patch, expected_revision)
        return f"staged hunk in {rel_path} ({scope})"

    async def revert_diff_hunk(
        self,
        rel_path: str,
        scope: str,
        hunk_patch: str,
        *,
        expected_revision: str | None = None,
    ) -> str:
        _ = (hunk_patch, expected_revision)
        return f"reverted hunk in {rel_path} ({scope})"

    async def undo_last_turn_async(
        self, *, use_checkpoint: bool = False, rewind_conversation: bool = False
    ) -> str:
        _ = (use_checkpoint, rewind_conversation)
        return "undid turn-abc12345"

    async def redo_last_turn_async(self) -> str:
        return "redid turn-abc12345"

    async def restore_checkpoint_async(self, ref_or_seq: str | int) -> CheckpointRestoreResult:
        return CheckpointRestoreResult(
            ref=str(ref_or_seq),
            commit="abcdef123456",
            seq=1,
            label="before turn",
            restored_tracked=1,
            restored_untracked=0,
            removed_tracked=0,
            removed_untracked=0,
            message="restored checkpoint",
            ok=True,
        )

    async def cycle_reasoning_effort_async(self, *, reverse: bool = False) -> Any:
        nxt = "low" if reverse else "high"
        if self.meta is not None:
            self.meta.reasoning_effort = nxt
        return SimpleNamespace(effort=nxt, toast=f"Reasoning: {nxt}")

    async def set_provider_api_key(self, provider: str, api_key: str) -> Any:
        _ = api_key
        return SimpleNamespace(
            provider=provider,
            env_var=f"{provider.upper()}_API_KEY",
            persisted=True,
            message=f"Saved {provider} key",
        )

    async def load_history_page(
        self, *, before: int | None = None, limit: int = 50
    ) -> list[SessionEventRecord]:
        rows = [r for r in self._history if before is None or r.insertion_order < before]
        return rows[-limit:]

    async def handle_line(self, line: str) -> str:
        slash = parse_slash(line)
        if slash is not None:
            name, args = slash
            if name == "mode" and args in {"build", "plan"}:
                self._set_mode(args)
                self.ui.render(HostEvent(HostEventKind.STATUS, f"mode: {args}"))
                return "handled"
            if name == "new":
                self.meta = self.store.create(
                    self.workspace, model=self.config.model, mode=self._agent.mode
                )
                return "handled"
            if name == "status":
                self.ui.render(HostEvent(HostEventKind.STATUS, self.status_prompt()))
                return "handled"
            return "handled"
        await self.submit_prompt(line)
        return "continue"

    async def submit_prompt(self, prompt: str) -> HostResult:
        self.ui.set_busy(True)
        try:
            self.ui.render(
                HostEvent(
                    HostEventKind.MODEL_STREAM,
                    "",
                    meta={"call_id": "c1", "phase": "start"},
                )
            )
            self.ui.render(
                HostEvent(
                    HostEventKind.TOOL_START,
                    "run_check",
                    meta={"activity_id": "act-1", "tool": "execute_python"},
                )
            )
            if self._stream_preview_text:
                self.ui.render(
                    HostEvent(
                        HostEventKind.MODEL_STREAM,
                        self._stream_preview_text,
                        meta={"call_id": "c1", "phase": "text"},
                    )
                )
            if self._turn_started is not None:
                self._turn_started.set()

            if self._require_approval:
                loop = asyncio.get_running_loop()
                req = ApprovalRequest(
                    id="appr-multi-1",
                    decision=PermissionDecision(
                        category="bash",
                        target="echo hello-approval",
                        action="ask",
                        matching_rule=None,
                        reason="Shell execution requires approval",
                        remember_pattern="echo *",
                    ),
                    created_at=time.monotonic(),
                    future=loop.create_future(),
                )
                choice = await self.ui.ask_approval(req)
                if choice == ApprovalChoice.REJECT:
                    self.ui.render(HostEvent(HostEventKind.STATUS, "approval rejected"))
                    res = HostResult(
                        1,
                        "rejected",
                        self.meta.session_id if self.meta else None,
                        status="failed",
                    )
                    self.last_result = res
                    return res

            if self._turn_gate is not None:
                await self._turn_gate.wait()

            self.ui.render(
                HostEvent(
                    HostEventKind.TOOL_FINISH,
                    "run_check ok",
                    meta={"activity_id": "act-1", "result_status": "complete"},
                )
            )
            self.ui.render(
                HostEvent(
                    HostEventKind.MODEL_STREAM,
                    f"Done: {prompt}",
                    meta={"call_id": "c1", "phase": "text"},
                )
            )
            self.ui.render(
                HostEvent(
                    HostEventKind.MODEL_STREAM,
                    "",
                    meta={"call_id": "c1", "phase": "finish"},
                )
            )
            self.ui.render(
                HostEvent(
                    HostEventKind.MESSAGE,
                    f"Remote reply for: {prompt}",
                    meta={"format": "markdown"},
                )
            )
            self._usage = UsageSnapshot(
                calls=self._usage.calls + 1,
                failed_calls=0,
                prompt_tokens=self._usage.prompt_tokens + 50,
                cached_tokens=self._usage.cached_tokens + 20,
                completion_tokens=self._usage.completion_tokens + 15,
                reasoning_tokens=0,
                cost_usd=round(self._usage.cost_usd + 0.0025, 6),
                llm_seconds=self._usage.llm_seconds + 0.2,
                tool_output_chars=128,
                last_input_tokens=170,
                context_window=128_000,
            )
            res = HostResult(
                0,
                f"completed:{prompt}",
                self.meta.session_id if self.meta else None,
                status="completed",
                usage=self._usage.to_dict(),
            )
            self.last_result = res
            return res
        finally:
            self.ui.set_busy(False)


async def _wait_until(predicate: Any, *, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.02)
    raise AssertionError("timed out waiting for condition")


@pytest.mark.asyncio
async def test_remote_host_agent_proxy_and_rpcs_over_unix_socket(tmp_path: Path) -> None:
    ws = Workspace(root=tmp_path.resolve())
    cfg = NoahCodeConfig(session_dir=tmp_path / "sessions", model="openai/gpt-5.3-codex")
    service = AgentService(ws, cfg, host_factory=_DeterministicServiceHost)

    with _short_unix_socket() as sock_path:
        endpoint = await serve_unix(service, sock_path, auth_token=TOKEN)
        remote = RemoteAgentHost(ws, cfg, client=DaemonClient(sock_path, TOKEN))
        try:
            meta = await remote.start()
            assert remote.is_remote is True
            assert meta.session_id in service.sessions

            # Exact 5 AST-verified host.agent.* touchpoints
            assert remote.agent.mode == "build"
            todos = remote.agent.todos.list_todos()
            assert len(todos) == 1 and todos[0].title == "Ship daemon client"
            latest = remote.agent.journal.latest_turn()
            assert latest is not None and latest.turn_id == "turn-abc12345"
            remote.agent.journal.validate_undo()  # succeeds from state cache
            fps = await remote.agent.git.change_fingerprints()
            assert fps == {"unstaged:app.py": ("modified", 12, 100)}
            assert await remote.agent.git._review_signature("app.py") == "sig:app.py"
            assert remote.agent.git._review_path_error("app.py") is None
            assert remote.agent.git._review_path_error("../escape") is not None
            assert "def main()" in await remote.agent.lsp.document_symbols("app.py")
            assert isinstance(remote.agent.ws._verification, CheckLedger)
            checks = await remote.agent.ws._verification.snapshot()
            assert checks and checks[0]["label"] == "pytest"

            # Diff, undo, checkpoint, work, queue, reasoning, history RPCs
            review = await remote.diff_review()
            assert len(review.files) == 1 and review.files[0].path == "app.py"
            await remote.diff_review_file(review.files[0])
            assert review.files[0].loaded is True and "+new" in review.files[0].patch
            await remote.diff_diagnostics(review.files[0])
            assert review.files[0].diagnostics == "clean"
            assert "staged hunk" in await remote.stage_diff_hunk("app.py", "unstaged", "@@")
            assert "reverted hunk" in await remote.revert_diff_hunk("app.py", "unstaged", "@@")
            assert "reverted app.py" in await remote.revert_diff_file("app.py", "unstaged")
            assert remote.has_git_checkpoint() is True
            assert remote.checkpoint_undo_preview() == "checkpoint 0001"
            assert "undid" in await remote.undo_last_turn_async()
            assert "redid" in await remote.redo_last_turn_async()
            cp_res = await remote.restore_checkpoint_async("refs/noah/checkpoints/s1/0001")
            assert cp_res.ok is True and cp_res.restored_tracked == 1

            assert remote.work_snapshot()["agents"][0]["id"] == "a1"
            assert "logs for job-1" in await asyncio.to_thread(remote.work_job_logs, "job-1")
            assert "stopped" in await remote.stop_work_item("job", "job-1")

            remote.enqueue_steer("queued prompt")
            assert len(remote.steer_queue.items()) == 1
            recalled = remote.recall_queued_steer()
            assert recalled is not None and recalled.text == "queued prompt"
            remote.discard_queued_input()
            assert remote.steer_queue.items() == []

            (tmp_path / "app.py").write_text("print('hi')\n")
            attached = remote.attach_context_path(tmp_path / "app.py")
            assert attached == (tmp_path / "app.py").resolve()
            assert remote.remove_pending_attach(0) == (tmp_path / "app.py").resolve()
            await remote.flush_pending_rpcs()

            cycled = await remote.cycle_reasoning_effort_async()
            assert cycled.effort == "high"
            saved_key = await remote.set_provider_api_key("openai", "sk-test-fake")
            assert saved_key.persisted is True

            history = await remote.load_history_page(limit=10)
            assert [ev.event_id for ev in history] == ["ev-1", "ev-2"]

            # Mode slash command updates cached agent.mode via state_sync
            assert await remote.handle_line("/mode plan") == "handled"
            assert remote.agent.mode == "plan"
        finally:
            await remote.detach()
            await endpoint.close()


@pytest.mark.asyncio
async def test_remote_host_live_textual_app_pilot_turn_and_streaming(tmp_path: Path) -> None:
    ws = Workspace(root=tmp_path.resolve())
    cfg = NoahCodeConfig(session_dir=tmp_path / "sessions", model="openai/gpt-5.3-codex")
    service = AgentService(ws, cfg, host_factory=_DeterministicServiceHost)

    with _short_unix_socket() as sock_path:
        endpoint = await serve_unix(service, sock_path, auth_token=TOKEN)
        ui = TextualUI()
        remote = RemoteAgentHost(ws, cfg, client=DaemonClient(sock_path, TOKEN), ui=ui)
        app = NoahCodeApp(
            cast(Any, remote),
            ui,
            onboarding_required=False,
            permission_setup_required=False,
        )
        try:
            async with app.run_test(size=(120, 36)) as pilot:
                await _wait_until(lambda: app._agent_ready is True, timeout=5.0)
                assert remote.meta is not None
                before_calls = remote.usage_snapshot().calls

                result = await remote.handle_line("Summarize this workspace")
                assert result == "continue"
                await pilot.pause()

                await _wait_until(
                    lambda: any(
                        "Remote reply for: Summarize this workspace" in entry.text
                        for entry in app._transcript_entries
                    ),
                    timeout=5.0,
                )
                assert remote.usage_snapshot().calls > before_calls
                assert remote.last_result is not None
                assert remote.last_result.status == "completed"
        finally:
            await remote.detach()
            await endpoint.close()


@pytest.mark.asyncio
async def test_remote_host_detach_preserves_running_turn_and_reattach_replays(
    tmp_path: Path,
) -> None:
    ws = Workspace(root=tmp_path.resolve())
    cfg = NoahCodeConfig(session_dir=tmp_path / "sessions", model="openai/gpt-5.3-codex")
    turn_gate = asyncio.Event()
    turn_started = asyncio.Event()

    def _factory(*args: Any, **kwargs: Any) -> _DeterministicServiceHost:
        return _DeterministicServiceHost(
            *args, turn_gate=turn_gate, turn_started=turn_started, **kwargs
        )

    service = AgentService(ws, cfg, host_factory=_factory)

    with _short_unix_socket() as sock_path:
        endpoint = await serve_unix(service, sock_path, auth_token=TOKEN)
        client1_events: list[HostEvent] = []
        client2_events: list[HostEvent] = []

        class _RecordingUI:
            def __init__(self, sink: list[HostEvent]) -> None:
                self.sink = sink
                self.busy = False

            def render(self, event: HostEvent) -> None:
                self.sink.append(event)

            def set_status(self, _text: str) -> None:
                return None

            def set_busy(self, busy: bool) -> None:
                self.busy = busy

            async def ask_approval(self, _req: ApprovalRequest) -> ApprovalChoice:
                return ApprovalChoice.REJECT

            async def ask_questions(self, _prompts: list[Any]) -> Any:
                return SimpleNamespace(selections=[], custom="")

        c1 = RemoteAgentHost(
            ws,
            cfg,
            client=DaemonClient(sock_path, TOKEN),
            ui=_RecordingUI(client1_events),
            client_id="client-one",
        )
        c2 = RemoteAgentHost(
            ws,
            cfg,
            client=DaemonClient(sock_path, TOKEN),
            ui=_RecordingUI(client2_events),
            reattach_workspace=True,
            client_id="client-two",
        )
        try:
            meta1 = await c1.start()
            # Start turn on Client 1 without awaiting completion yet.
            turn_task = asyncio.create_task(c1.submit_prompt("long background job"))
            await asyncio.wait_for(turn_started.wait(), timeout=5.0)
            await _wait_until(
                lambda: any(e.kind == HostEventKind.TOOL_START for e in client1_events)
            )

            # Detach Client 1 mid-turn — daemon turn MUST stay alive!
            await c1.detach()
            with contextlib.suppress(asyncio.CancelledError):
                await turn_task

            session = service.sessions[meta1.session_id]
            assert session.active is True
            assert session.closed is False
            await _wait_until(lambda: len(session.attached_clients) == 0)

            # Reattach Client 2 to the SAME running session!
            meta2 = await c2.start()
            assert meta2.session_id == meta1.session_id
            assert c2.is_busy is True

            # Buffered events from the in-flight turn replay to Client 2!
            await _wait_until(
                lambda: any(e.kind == HostEventKind.TOOL_START for e in client2_events)
            )

            # Release turn gate -> Client 2 receives completion & final message!
            turn_gate.set()
            await _wait_until(
                lambda: any(
                    e.kind == HostEventKind.MESSAGE and "long background job" in e.text
                    for e in client2_events
                )
            )
            await _wait_until(lambda: c2.is_busy is False)
            assert c2.last_result is not None
            assert c2.last_result.status == "completed"
        finally:
            turn_gate.set()
            await c1.detach()
            await c2.detach()
            await endpoint.close()


@pytest.mark.asyncio
async def test_remote_host_multi_client_interaction_closed_auto_dismisses_modal(
    tmp_path: Path,
) -> None:
    ws = Workspace(root=tmp_path.resolve())
    cfg = NoahCodeConfig(session_dir=tmp_path / "sessions", model="openai/gpt-5.3-codex")

    def _factory(*args: Any, **kwargs: Any) -> _DeterministicServiceHost:
        return _DeterministicServiceHost(*args, require_approval=True, **kwargs)

    service = AgentService(ws, cfg, host_factory=_factory)

    with _short_unix_socket() as sock_path:
        endpoint = await serve_unix(service, sock_path, auth_token=TOKEN)
        ui_a = TextualUI()
        ui_b = TextualUI()
        host_a = RemoteAgentHost(
            ws,
            cfg,
            client=DaemonClient(sock_path, TOKEN),
            ui=ui_a,
            reattach_workspace=True,
            client_id="tui-client-a",
        )
        host_b = RemoteAgentHost(
            ws,
            cfg,
            client=DaemonClient(sock_path, TOKEN),
            ui=ui_b,
            reattach_workspace=True,
            client_id="tui-client-b",
        )
        app_a = NoahCodeApp(
            cast(Any, host_a),
            ui_a,
            onboarding_required=False,
            permission_setup_required=False,
        )
        app_b = NoahCodeApp(
            cast(Any, host_b),
            ui_b,
            onboarding_required=False,
            permission_setup_required=False,
        )
        try:
            async with (
                app_a.run_test(size=(120, 36)) as pilot_a,
                app_b.run_test(size=(120, 36)) as pilot_b,
            ):
                await _wait_until(lambda: app_a._agent_ready and app_b._agent_ready, timeout=5.0)
                assert host_a.meta is not None and host_b.meta is not None
                assert host_a.meta.session_id == host_b.meta.session_id

                # Kick off a turn that requires approval.
                turn_task = asyncio.create_task(host_a.submit_prompt("needs approval"))

                # Both TUI clients pop ApprovalModal!
                await _wait_until(
                    lambda: (
                        any(isinstance(s, ApprovalModal) for s in app_a.screen_stack)
                        and any(isinstance(s, ApprovalModal) for s in app_b.screen_stack)
                    ),
                    timeout=5.0,
                )

                # Client A approves with key "1" -> daemon broadcasts interaction_closed!
                await pilot_a.press("1")
                await pilot_a.pause()
                await pilot_b.pause()

                # Client B's ApprovalModal MUST auto-dismiss without any keypress on B!
                await _wait_until(
                    lambda: not any(isinstance(s, ApprovalModal) for s in app_b.screen_stack),
                    timeout=5.0,
                )
                result = await asyncio.wait_for(turn_task, timeout=5.0)
                assert result is not None and result.status == "completed"
        finally:
            await host_a.detach()
            await host_b.detach()
            await endpoint.close()


@pytest.mark.asyncio
async def test_remote_host_sse_reconnects_from_last_seq(tmp_path: Path) -> None:
    ws = Workspace(root=tmp_path.resolve())
    cfg = NoahCodeConfig(session_dir=tmp_path / "sessions", model="openai/gpt-5.3-codex")
    service = AgentService(ws, cfg, host_factory=_DeterministicServiceHost)

    with _short_unix_socket() as sock_path:
        endpoint = await serve_unix(service, sock_path, auth_token=TOKEN)
        seen: list[str] = []

        class _SimpleUI:
            def render(self, event: HostEvent) -> None:
                if event.kind == HostEventKind.MESSAGE:
                    seen.append(event.text)

            def set_status(self, _text: str) -> None:
                return None

            def set_busy(self, _busy: bool) -> None:
                return None

        remote = RemoteAgentHost(
            ws, cfg, client=DaemonClient(sock_path, TOKEN), ui=_SimpleUI()
        )
        try:
            await remote.start()
            res1 = await remote.submit_prompt("first")
            assert res1 is not None and res1.status == "completed"
            await _wait_until(lambda: any("first" in msg for msg in seen))
            seq_after_first = remote._last_seq
            assert seq_after_first > 0

            # Force-drop the active SSE stream; background pump must auto-reconnect from last_seq!
            remote._close_active_stream()
            await asyncio.sleep(0.15)

            res2 = await remote.submit_prompt("second")
            assert res2 is not None and res2.status == "completed"
            await _wait_until(lambda: any("second" in msg for msg in seen))
            # First message was NOT duplicated on reconnect.
            assert sum("first" in msg for msg in seen) == 1
            assert sum("second" in msg for msg in seen) == 1
        finally:
            await remote.detach()
            await endpoint.close()


@pytest.mark.asyncio
async def test_remote_host_session_changed_sse_does_not_reconnect_loop(tmp_path: Path) -> None:
    ws = Workspace(root=tmp_path.resolve())
    cfg = NoahCodeConfig(session_dir=tmp_path / "sessions", model="openai/gpt-5.3-codex")
    service = AgentService(ws, cfg, host_factory=_DeterministicServiceHost)

    with _short_unix_socket() as sock_path:
        endpoint = await serve_unix(service, sock_path, auth_token=TOKEN)
        client = DaemonClient(sock_path, TOKEN)
        open_events_calls: list[tuple[str, int]] = []
        real_open_events = client.open_events

        def _counting_open_events(
            session_id: str,
            *,
            after: int = 0,
            client_id: str | None = None,
            connect_timeout: float = 15.0,
            read_timeout: float | None = 30.0,
        ) -> Any:
            open_events_calls.append((session_id, after))
            return real_open_events(
                session_id,
                after=after,
                client_id=client_id,
                connect_timeout=connect_timeout,
                read_timeout=read_timeout,
            )

        client.open_events = _counting_open_events  # type: ignore[method-assign]
        seen: list[str] = []

        class _SimpleUI:
            def render(self, event: HostEvent) -> None:
                if event.kind == HostEventKind.MESSAGE:
                    seen.append(event.text)

            def set_status(self, _text: str) -> None:
                return None

            def set_busy(self, _busy: bool) -> None:
                return None

        remote = RemoteAgentHost(ws, cfg, client=client, ui=_SimpleUI())
        changed_ids: list[str] = []
        remote.on_session_changed = lambda meta: changed_ids.append(meta.session_id)
        try:
            first_meta = await remote.start()
            await _wait_until(lambda: len(open_events_calls) >= 1)

            # Trigger server-side _rekey_session() + SSE session_changed via /new
            assert await remote.handle_line("/new") == "handled"
            assert remote.meta is not None
            second_sid = remote.meta.session_id
            assert second_sid != first_meta.session_id

            # Give the SSE pump time to reconnect once on the new session ID and settle.
            await asyncio.sleep(0.35)
            new_sid_opens = [call for call in open_events_calls if call[0] == second_sid]
            # Must reconnect ONCE at seq >= session_changed seq — NEVER loop!
            assert len(new_sid_opens) <= 2, f"infinite SSE reconnect loop: {open_events_calls}"
            assert all(after > 0 for _sid, after in new_sid_opens)
            assert len(changed_ids) <= 1

            # Subsequent prompt on the rekeyed session delivers cleanly.
            res = await remote.submit_prompt("after rekey")
            assert res is not None and res.status == "completed"
            await _wait_until(lambda: any("after rekey" in m for m in seen))
        finally:
            await remote.detach()
            await endpoint.close()


@pytest.mark.asyncio
async def test_remote_host_normal_evicts_idle_yolo_without_inheriting_yolo(
    tmp_path: Path,
) -> None:
    ws = Workspace(root=tmp_path.resolve())
    cfg = NoahCodeConfig(session_dir=tmp_path / "sessions", model="openai/gpt-5.3-codex")
    service = AgentService(ws, cfg, host_factory=_DeterministicServiceHost)

    with _short_unix_socket() as sock_path:
        endpoint = await serve_unix(service, sock_path, auth_token=TOKEN)
        yolo_host = RemoteAgentHost(
            ws,
            cfg,
            client=DaemonClient(sock_path, TOKEN),
            overrides={"permission_mode": "yolo", "unsafe_inprocess_code_execution": False},
            client_id="tui-yolo",
        )
        normal_host = RemoteAgentHost(
            ws,
            cfg,
            client=DaemonClient(sock_path, TOKEN),
            overrides={"permission_mode": "normal", "unsafe_inprocess_code_execution": False},
            client_id="tui-normal",
        )
        try:
            yolo_meta = await yolo_host.start()
            assert service.sessions[yolo_meta.session_id].host.config.yolo is True
            await yolo_host.detach()
            await _wait_until(
                lambda: len(service.sessions[yolo_meta.session_id].attached_clients) == 0
            )

            # Subsequent normal TUI must NOT inherit idle yolo; it evicts and creates normal!
            normal_meta = await normal_host.start()
            assert normal_meta.session_id != yolo_meta.session_id
            assert service.sessions[normal_meta.session_id].host.config.yolo is False
            assert normal_host.config.yolo is False
        finally:
            await yolo_host.detach()
            await normal_host.detach()
            await endpoint.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("detach_method", ["slash_detach", "ctrl_q"])
async def test_textual_app_detach_and_reattach_ctrl_c_cancel_over_remote_host(
    tmp_path: Path,
    detach_method: str,
) -> None:
    """End-to-end TUI + RemoteAgentHost: /detach & Ctrl+Q preserve turns; Ctrl+C cancels on reattach."""
    ws = Workspace(root=tmp_path.resolve())
    cfg = NoahCodeConfig(session_dir=tmp_path / "sessions", model="openai/gpt-5.3-codex")
    turn_gate = asyncio.Event()
    turn_started = asyncio.Event()

    def _factory(*args: Any, **kwargs: Any) -> _DeterministicServiceHost:
        return _DeterministicServiceHost(
            *args,
            turn_gate=turn_gate,
            turn_started=turn_started,
            stream_preview_text="## Streaming\n\nChecking `remote_host.py`…",
            **kwargs,
        )

    service = AgentService(ws, cfg, host_factory=_factory)

    with _short_unix_socket() as sock_path:
        endpoint = await serve_unix(service, sock_path, auth_token=TOKEN)
        ui1 = TextualUI()
        remote1 = RemoteAgentHost(
            ws,
            cfg,
            client=DaemonClient(sock_path, TOKEN),
            ui=ui1,
            client_id="tui-detach-1",
        )
        app1 = NoahCodeApp(
            cast(Any, remote1),
            ui1,
            onboarding_required=False,
            permission_setup_required=False,
        )
        ui2 = TextualUI()
        remote2 = RemoteAgentHost(
            ws,
            cfg,
            client=DaemonClient(sock_path, TOKEN),
            ui=ui2,
            reattach_workspace=True,
            client_id="tui-reattach-2",
        )
        app2 = NoahCodeApp(
            cast(Any, remote2),
            ui2,
            onboarding_required=False,
            permission_setup_required=False,
        )
        try:
            async with app1.run_test(size=(120, 36)) as pilot1:
                await _wait_until(lambda: app1._agent_ready is True, timeout=5.0)
                assert remote1.meta is not None
                sid = remote1.meta.session_id

                # Verify zero-underline ActionStatic chrome pills are mounted.
                assert isinstance(app1.query_one("#welcome"), ActionStatic)
                assert isinstance(app1.query_one("#context-hint"), ActionStatic)
                assert isinstance(app1.query_one("#model-stream-preview"), ActionStatic)

                # Submit a prompt through the real composer and wait for live NoahMarkdown streaming.
                composer = app1.query_one("#composer", ComposerTextArea)
                composer.text = "Investigate daemon lifecycle"
                await pilot1.press("enter")
                await asyncio.wait_for(turn_started.wait(), timeout=5.0)
                await _wait_until(
                    lambda: (
                        app1.query_one("#model-stream-preview", ActionStatic).display
                        and "Streaming" in app1._model_preview
                    ),
                    timeout=5.0,
                )
                preview_renderable = app1.query_one("#model-stream-preview", ActionStatic).content
                renderables = getattr(preview_renderable, "renderables", ())
                assert any(
                    isinstance(getattr(item, "renderable", item), NoahMarkdown)
                    for item in renderables
                )

                # Detach mid-turn via /detach or Ctrl+Q — MUST exit TUI WITHOUT cancelling daemon turn!
                if detach_method == "slash_detach":
                    composer.text = "/detach"
                    await pilot1.pause()
                    app1.close_suggestions()
                    await pilot1.press("enter")
                else:
                    await pilot1.press("ctrl+q")

                await _wait_until(lambda: not app1.is_running, timeout=5.0)

            session = service.sessions[sid]
            assert session.active is True
            assert session.closed is False
            assert cast(_DeterministicServiceHost, session.host).cancelled_count == 0
            await _wait_until(lambda: len(session.attached_clients) == 0, timeout=5.0)

            # Reattach a second real NoahCodeApp to the still-busy daemon session.
            async with app2.run_test(size=(120, 36)) as pilot2:
                await _wait_until(lambda: app2._agent_ready is True, timeout=5.0)
                assert remote2.meta is not None
                assert remote2.meta.session_id == sid
                assert remote2.is_busy is True
                assert app2.ui.busy is True
                assert app2._agent_state == AgentDisplayState.RUNNING
                assert app2._turn_task is None

                # Press Ctrl+C on the reattached busy TUI -> cancels daemon turn & returns to READY!
                await pilot2.press("ctrl+c")
                await _wait_until(lambda: session.active is False, timeout=5.0)
                await _wait_until(lambda: remote2.is_busy is False, timeout=5.0)
                await _wait_until(
                    lambda: app2._agent_state == AgentDisplayState.READY,
                    timeout=5.0,
                )
                assert cast(_DeterministicServiceHost, session.host).cancelled_count >= 1
        finally:
            turn_gate.set()
            await remote1.detach()
            await remote2.detach()
            await endpoint.close()
