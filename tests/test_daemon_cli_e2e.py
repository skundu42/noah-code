"""End-to-end hermetic AF_UNIX daemon + thin CLI tests.

Explicitly unsets ``NOAH_LOCAL`` and ``NOAH_CODE_LOCAL`` (unlike unit tests isolated
by ``conftest.py``) to exercise the real background daemon process, AF_UNIX HTTP+SSE,
``noah daemon``, warm ``noah run``, ``--local``, ``noah doctor --json``, ``noah upgrade``,
auto-env provider detection, and zero leaked child processes after ``noah daemon stop``.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import signal
import stat
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from click.testing import CliRunner

from noah_code import __version__
from noah_code.approvals import ApprovalChoice, ApprovalRequest
from noah_code.cli import _prepare, cli_group
from noah_code.config import NoahCodeConfig
from noah_code.daemon_client import (
    DaemonBusyVersionMismatch,
    DaemonError,
    daemon_status,
    ensure_daemon_running,
    read_daemon_logs,
    restart_daemon_if_idle,
    run_via_daemon,
    stop_daemon,
)
from noah_code.daemon_paths import (
    DAEMON_PROTOCOL_VERSION,
    DaemonMeta,
    acquire_alive_lock,
    ensure_secure_runtime_dir,
    generate_daemon_token,
    is_daemon_lock_held,
    resolve_daemon_paths,
    write_daemon_meta,
    write_daemon_token,
)
from noah_code.events import HostEvent, HostEventKind
from noah_code.host import HostResult
from noah_code.permissions import PermissionDecision
from noah_code.service import AgentService, serve_unix
from noah_code.sessions import SessionMeta, SessionStore
from noah_code.steer import SteerQueue
from noah_code.updates import UpdateStatus
from noah_code.workspace import Workspace


def _pid_alive(pid: int) -> bool:
    with contextlib.suppress(ChildProcessError, OSError):
        os.waitpid(pid, os.WNOHANG)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    proc = subprocess.run(
        ["ps", "-o", "stat=", "-p", str(pid)],
        capture_output=True,
        text=True,
        check=False,
    )
    stat_text = proc.stdout.strip()
    return bool(stat_text) and not stat_text.startswith("Z")


def _child_pids(parent_pid: int) -> list[int]:
    proc = subprocess.run(
        ["ps", "-o", "pid=,ppid="],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return []
    children: list[int] = []
    for line in proc.stdout.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit() and int(parts[1]) == parent_pid:
            children.append(int(parts[0]))
    return children


@pytest.fixture
def daemon_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Isolate a fresh daemon runtime dir and enable daemon mode (unset NOAH_LOCAL)."""
    daemon_dir = tmp_path / "daemon-rt"
    daemon_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    monkeypatch.delenv("NOAH_LOCAL", raising=False)
    monkeypatch.delenv("NOAH_CODE_LOCAL", raising=False)
    monkeypatch.setenv("NOAH_DAEMON_DIR", str(daemon_dir))
    monkeypatch.setenv("NOAH_DAEMON_IDLE_TIMEOUT", "120")
    yield daemon_dir
    with contextlib.suppress(Exception):
        stop_daemon(resolve_daemon_paths(daemon_dir), force=True, timeout=5.0)


def test_daemon_cli_start_status_restart_logs_stop_and_no_leaked_children(
    daemon_env: Path,
) -> None:
    runner = CliRunner()
    paths = resolve_daemon_paths(daemon_env)

    # Initially not running
    st0 = runner.invoke(cli_group, ["daemon", "status", "--json"])
    assert st0.exit_code == 0, st0.output
    parsed0 = json.loads(st0.output)
    assert parsed0["running"] is False

    # `restart --if-running` is a clean no-op when stopped
    noop = runner.invoke(cli_group, ["daemon", "restart", "--if-running"])
    assert noop.exit_code == 0, noop.output
    assert "not running" in noop.output.lower()
    assert not is_daemon_lock_held(paths)

    # `start` spawns a real detached daemon over 0600 AF_UNIX socket
    started = runner.invoke(cli_group, ["daemon", "start"])
    assert started.exit_code == 0, started.output
    assert "Noah daemon running" in started.output

    st1 = runner.invoke(cli_group, ["daemon", "status", "--json"])
    assert st1.exit_code == 0, st1.output
    parsed1 = json.loads(st1.output)
    assert parsed1["running"] is True
    assert parsed1["version"] == __version__
    assert parsed1["protocol_version"] == DAEMON_PROTOCOL_VERSION
    pid1 = int(parsed1["pid"])
    assert pid1 > 0 and _pid_alive(pid1)

    sock_path = Path(parsed1["socket_path"])
    assert stat.S_IMODE(os.lstat(sock_path).st_mode) == 0o600
    assert stat.S_IMODE(os.lstat(paths.token_path).st_mode) == 0o600
    assert stat.S_IMODE(os.lstat(paths.meta_path).st_mode) == 0o600

    # Lock-free fast path reuses the same running daemon
    conn = ensure_daemon_running(paths)
    assert conn.health["pid"] == pid1

    # `restart --if-running` recycles into a fresh PID
    restarted = runner.invoke(cli_group, ["daemon", "restart", "--if-running"])
    assert restarted.exit_code == 0, restarted.output
    assert "restarted" in restarted.output.lower()
    st2 = daemon_status(paths)
    assert st2.running is True
    assert st2.pid is not None and st2.pid != pid1
    pid2 = st2.pid

    # Old daemon PID exited cleanly
    deadline = time.monotonic() + 5.0
    while _pid_alive(pid1) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not _pid_alive(pid1)

    # `logs` succeeds cleanly
    logs = runner.invoke(cli_group, ["daemon", "logs", "--lines", "20"])
    assert logs.exit_code == 0, logs.output
    assert isinstance(read_daemon_logs(paths, lines=20), str)

    # `stop` tears down cleanly with zero leaked children
    stopped = runner.invoke(cli_group, ["daemon", "stop"])
    assert stopped.exit_code == 0, stopped.output
    assert "stopped" in stopped.output.lower()

    deadline = time.monotonic() + 5.0
    while _pid_alive(pid2) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not _pid_alive(pid2)
    assert _child_pids(pid2) == []
    assert not is_daemon_lock_held(paths)
    assert not sock_path.exists()
    assert daemon_status(paths).running is False


class _FakeWarmHost:
    """Fast deterministic host served by a live AF_UNIX AgentService."""

    def __init__(
        self,
        workspace: Workspace,
        config: NoahCodeConfig,
        *,
        ui: Any,
        session_meta: SessionMeta | None = None,
        store: SessionStore | None = None,
        gate: asyncio.Event | None = None,
        started: asyncio.Event | None = None,
        ask_approval: bool = False,
        **_kwargs: Any,
    ) -> None:
        self.workspace = workspace
        self.config = config
        self.ui = ui
        self.store = store or SessionStore(config.session_dir)
        self.meta: SessionMeta | None = session_meta
        self.steer_queue = SteerQueue()
        self.queue_paused = False
        self.closed = False
        self.prompts_seen: list[str] = []
        self.cancelled = False
        self._gate = gate
        self._started = started
        self._ask_approval = ask_approval

    async def start(self) -> SessionMeta:
        if self.meta is None:
            self.meta = self.store.create(
                self.workspace, model=self.config.model, mode=self.config.mode
            )
        return self.meta

    async def close(self) -> None:
        self.closed = True

    def cancel_active_turn(self) -> None:
        self.cancelled = True

    async def submit_prompt(self, prompt: str) -> HostResult:
        self.prompts_seen.append(prompt)
        self.ui.set_busy(True)
        try:
            self.ui.render(HostEvent(HostEventKind.TOOL_START, f"running:{prompt}"))
            if self._started is not None:
                self._started.set()
            if self._ask_approval:
                loop = asyncio.get_running_loop()
                req = ApprovalRequest(
                    id="appr-run-1",
                    decision=PermissionDecision(
                        category="bash",
                        target="rm -rf /tmp/demo",
                        action="ask",
                        matching_rule=None,
                        reason="approval test",
                        remember_pattern="rm *",
                    ),
                    created_at=time.monotonic(),
                    future=loop.create_future(),
                )
                ans = await self.ui.ask_approval(req)
                if ans == ApprovalChoice.REJECT:
                    self.ui.render(HostEvent(HostEventKind.ERROR, "denied by client"))
                    return HostResult(
                        1,
                        "denied",
                        self.meta.session_id if self.meta else None,
                        status="failed",
                    )
            if self._gate is not None:
                await self._gate.wait()
            self.ui.render(
                HostEvent(
                    HostEventKind.MESSAGE,
                    f"warm-ok:{prompt}:model={self.config.model}:mode={self.config.mode}:yolo={self.config.yolo}",
                    meta={"format": "markdown"},
                )
            )
            return HostResult(
                0,
                f"ok:{prompt}",
                self.meta.session_id if self.meta else None,
                status="completed",
                run_id="run-warm-1",
            )
        finally:
            self.ui.set_busy(False)


@pytest.mark.asyncio
async def test_warm_daemon_noah_run_reuses_session_and_skips_heavy_imports(
    daemon_env: Path, tmp_path: Path
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    paths = resolve_daemon_paths(daemon_env)
    ensure_secure_runtime_dir(paths.runtime_dir)
    if paths.socket_path.parent != paths.runtime_dir:
        ensure_secure_runtime_dir(paths.socket_path.parent)

    token = generate_daemon_token()
    write_daemon_token(paths, token)
    alive_lock = acquire_alive_lock(paths)

    ws = Workspace(root=repo.resolve())
    cfg = NoahCodeConfig(session_dir=tmp_path / "sessions", model="openai/gpt-5.3-codex")
    service = AgentService(ws, cfg, host_factory=_FakeWarmHost)
    endpoint = await serve_unix(service, paths.socket_path, auth_token=token)
    write_daemon_meta(
        paths,
        DaemonMeta(
            pid=os.getpid(),
            version=__version__,
            protocol_version=DAEMON_PROTOCOL_VERSION,
            started_at=time.time(),
            socket_path=str(paths.socket_path),
            python=sys.executable,
            idle_timeout_seconds=120.0,
        ),
    )

    try:
        # Run a REAL fresh subprocess `noah run --json` against our live AF_UNIX daemon,
        # asserting BOTH JSON outcome AND zero heavy SDK imports in the thin CLI client!
        sub_env = {
            **os.environ,
            "NOAH_DAEMON_DIR": str(daemon_env),
            "NOAH_CODE_CONFIG": str(tmp_path / "missing-config.toml"),
            "XDG_DATA_HOME": str(tmp_path / "data"),
            "XDG_STATE_HOME": str(tmp_path / "state"),
            "NOAH_CODE_NO_UPDATE_CHECK": "1",
        }
        sub_env.pop("NOAH_LOCAL", None)
        sub_env.pop("NOAH_CODE_LOCAL", None)
        sub_env.pop("ANTHROPIC_API_KEY", None)
        sub_env.pop("OPENAI_API_KEY", None)

        script = f"""
import io, json, sys, contextlib, noah_code.cli
out = io.StringIO()
err = io.StringIO()
code = 0
with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
    try:
        noah_code.cli.main(["run", "--json", "first warm prompt", {str(repo)!r}])
    except SystemExit as exc:
        code = int(exc.code or 0)
forbidden = ("nooa", "litellm", "pydantic", "httpx", "rich", "textual", "asyncio", "noah_code.host", "noah_code.service")
loaded = [m for m in forbidden if m in sys.modules]
print(json.dumps({{"code": code, "stdout": out.getvalue(), "stderr": err.getvalue(), "loaded": loaded}}))
"""
        proc = await asyncio.to_thread(
            subprocess.run,
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            env=sub_env,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        outer = json.loads(proc.stdout)
        assert outer["code"] == 0, outer
        assert outer["loaded"] == [], f"thin `noah run` loaded heavy modules: {outer['loaded']}"
        result1 = json.loads(outer["stdout"])
        assert result1["status"] == "completed"
        assert result1["exit_code"] == 0
        sid1 = result1["session_id"]
        assert sid1 in service.sessions
        # Warm host stays alive with 0 attached clients after thin client exits!
        assert service.sessions[sid1].closed is False
        assert len(service.sessions[sid1].attached_clients) == 0
        # Default `noah run` starts in auto mode (auto_approve=True, yolo=False).
        assert service.sessions[sid1].host.config.auto_approve is True
        assert service.sessions[sid1].host.config.yolo is False

        # Second `noah run` reuses the EXACT same warm session!
        proc2 = await asyncio.to_thread(
            subprocess.run,
            [sys.executable, "-c", script.replace("first warm prompt", "second warm prompt")],
            capture_output=True,
            text=True,
            env=sub_env,
            check=False,
        )
        assert proc2.returncode == 0, proc2.stderr
        result2 = json.loads(json.loads(proc2.stdout)["stdout"])
        assert result2["session_id"] == sid1
        assert service.sessions[sid1].host.prompts_seen == [
            "first warm prompt",
            "second warm prompt",
        ]

        # Reusing idle session with different --model and --mode applies both!
        model_switch_script = script.replace(
            '["run", "--json", "first warm prompt"',
            '["run", "--json", "--model", "anthropic/model-b", "--mode", "plan", "switched prompt"',
        )
        proc_switch = await asyncio.to_thread(
            subprocess.run,
            [sys.executable, "-c", model_switch_script],
            capture_output=True,
            text=True,
            env=sub_env,
            check=False,
        )
        assert proc_switch.returncode == 0, proc_switch.stderr
        outer_sw = json.loads(proc_switch.stdout)
        result_sw = json.loads(outer_sw["stdout"])
        assert result_sw["status"] == "completed"
        assert result_sw["session_id"] == sid1
        assert "model=anthropic/model-b:mode=plan:yolo=False" in outer_sw["stderr"]

        # Escalating with `--yolo` evicts idle normal session and creates a fresh isolated yolo session!
        yolo_script = script.replace(
            '["run", "--json", "first warm prompt"',
            '["run", "--json", "--yolo", "yolo prompt"',
        )
        proc3 = await asyncio.to_thread(
            subprocess.run,
            [sys.executable, "-c", yolo_script],
            capture_output=True,
            text=True,
            env=sub_env,
            check=False,
        )
        assert proc3.returncode == 0, proc3.stderr
        outer3 = json.loads(proc3.stdout)
        result3 = json.loads(outer3["stdout"])
        assert result3["status"] == "completed"
        yolo_sid = result3["session_id"]
        assert yolo_sid != sid1
        assert "yolo=True" in outer3["stderr"]

        # CRITICAL SECURITY: Subsequent default `noah run` after idle `--yolo` MUST NOT
        # silently reattach to the yolo session — it must evict and run in auto with yolo=False!
        normal_after_yolo_script = script.replace("first warm prompt", "default after yolo")
        proc4 = await asyncio.to_thread(
            subprocess.run,
            [sys.executable, "-c", normal_after_yolo_script],
            capture_output=True,
            text=True,
            env=sub_env,
            check=False,
        )
        assert proc4.returncode == 0, proc4.stderr
        outer4 = json.loads(proc4.stdout)
        result4 = json.loads(outer4["stdout"])
        assert result4["status"] == "completed"
        assert result4["session_id"] != yolo_sid
        assert "yolo=False" in outer4["stderr"]
        assert service.sessions[result4["session_id"]].host.config.yolo is False
        assert service.sessions[result4["session_id"]].host.config.auto_approve is True

        # Explicit `--permissions normal` evicts idle default-auto session and runs in normal mode!
        explicit_normal_script = script.replace(
            '["run", "--json", "first warm prompt"',
            '["run", "--json", "--permissions", "normal", "explicit normal prompt"',
        )
        proc5 = await asyncio.to_thread(
            subprocess.run,
            [sys.executable, "-c", explicit_normal_script],
            capture_output=True,
            text=True,
            env=sub_env,
            check=False,
        )
        assert proc5.returncode == 0, proc5.stderr
        outer5 = json.loads(proc5.stdout)
        result5 = json.loads(outer5["stdout"])
        assert result5["status"] == "completed"
        assert result5["session_id"] != result4["session_id"]
        assert service.sessions[result5["session_id"]].host.config.auto_approve is False
        assert service.sessions[result5["session_id"]].host.config.yolo is False
    finally:
        await endpoint.close()
        alive_lock.release()


@pytest.mark.asyncio
async def test_run_via_daemon_non_tty_approval_and_sighup_keeps_turn_alive(
    daemon_env: Path, tmp_path: Path
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    paths = resolve_daemon_paths(daemon_env)
    ensure_secure_runtime_dir(paths.runtime_dir)
    if paths.socket_path.parent != paths.runtime_dir:
        ensure_secure_runtime_dir(paths.socket_path.parent)

    token = generate_daemon_token()
    write_daemon_token(paths, token)
    alive_lock = acquire_alive_lock(paths)

    ws = Workspace(root=repo.resolve())
    cfg = NoahCodeConfig(session_dir=tmp_path / "sessions", model="openai/gpt-5.3-codex")

    # 1. Non-TTY approval auto-denies without --auto/--yolo, auto-approves with --auto!
    service_appr = AgentService(
        ws,
        cfg,
        host_factory=lambda *a, **kw: _FakeWarmHost(*a, ask_approval=True, **kw),
    )
    endpoint = await serve_unix(service_appr, paths.socket_path, auth_token=token)
    write_daemon_meta(
        paths,
        DaemonMeta(
            pid=os.getpid(),
            version=__version__,
            protocol_version=DAEMON_PROTOCOL_VERSION,
            started_at=time.time(),
            socket_path=str(paths.socket_path),
            python=sys.executable,
            idle_timeout_seconds=120.0,
        ),
    )
    try:
        sub_env = {
            **os.environ,
            "NOAH_DAEMON_DIR": str(daemon_env),
            "NOAH_CODE_CONFIG": str(tmp_path / "missing-config.toml"),
            "NOAH_CODE_NO_UPDATE_CHECK": "1",
        }
        sub_env.pop("NOAH_LOCAL", None)
        sub_env.pop("NOAH_CODE_LOCAL", None)

        # 1. Non-TTY escalated approval auto-denies under normal AND --auto; approves under --yolo!
        denied_proc = await asyncio.to_thread(
            subprocess.run,
            [
                sys.executable,
                "-m",
                "noah_code",
                "run",
                "--json",
                "needs-approval",
                str(repo),
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            env=sub_env,
            check=False,
        )
        assert denied_proc.returncode == 1
        assert json.loads(denied_proc.stdout)["status"] == "failed"

        auto_proc = await asyncio.to_thread(
            subprocess.run,
            [
                sys.executable,
                "-m",
                "noah_code",
                "run",
                "--json",
                "--auto",
                "needs-approval",
                str(repo),
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            env=sub_env,
            check=False,
        )
        assert auto_proc.returncode == 1
        assert json.loads(auto_proc.stdout)["status"] == "failed"

        yolo_proc = await asyncio.to_thread(
            subprocess.run,
            [
                sys.executable,
                "-m",
                "noah_code",
                "run",
                "--json",
                "--yolo",
                "needs-approval",
                str(repo),
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            env=sub_env,
            check=False,
        )
        assert yolo_proc.returncode == 0, yolo_proc.stderr
        assert json.loads(yolo_proc.stdout)["status"] == "completed"
    finally:
        await endpoint.close()

    # 2. Terminal SIGHUP detaches thin client while leaving daemon turn alive!
    gate = asyncio.Event()
    started = asyncio.Event()
    service_hup = AgentService(
        ws,
        cfg,
        host_factory=lambda *a, **kw: _FakeWarmHost(*a, gate=gate, started=started, **kw),
    )
    endpoint2 = await serve_unix(service_hup, paths.socket_path, auth_token=token)
    try:
        child = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "noah_code",
                "run",
                "keep-running-on-sighup",
                str(repo),
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=sub_env,
        )
        await asyncio.wait_for(started.wait(), timeout=5.0)
        child.send_signal(signal.SIGHUP)
        rc = await asyncio.to_thread(child.wait, 5.0)
        assert rc == 129
        # Turn MUST still be active inside the daemon!
        active_sess = next(iter(service_hup.sessions.values()))
        assert active_sess.active is True
        assert active_sess.host.cancelled is False
        gate.set()
        if active_sess.task is not None:
            await asyncio.wait_for(active_sess.task, timeout=5.0)
        assert active_sess.result is not None and active_sess.result.status == "completed"
    finally:
        gate.set()
        await endpoint2.close()

    # 3. Ctrl+C (SIGINT) cancels active turn on the daemon and exits 130!
    gate_int = asyncio.Event()
    started_int = asyncio.Event()
    service_int = AgentService(
        ws,
        cfg,
        host_factory=lambda *a, **kw: _FakeWarmHost(*a, gate=gate_int, started=started_int, **kw),
    )
    endpoint3 = await serve_unix(service_int, paths.socket_path, auth_token=token)
    try:
        child_int = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "noah_code",
                "run",
                "--json",
                "cancel-on-sigint",
                str(repo),
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=sub_env,
        )
        await asyncio.wait_for(started_int.wait(), timeout=5.0)
        child_int.send_signal(signal.SIGINT)
        out_int, _err_int = await asyncio.to_thread(child_int.communicate, timeout=5.0)
        assert child_int.returncode == 130
        parsed_int = json.loads(out_int)
        assert parsed_int["status"] == "cancelled"
        assert parsed_int["exit_code"] == 130
        sess_int = next(iter(service_int.sessions.values()))
        deadline = time.monotonic() + 5.0
        while sess_int.active and time.monotonic() < deadline:
            await asyncio.sleep(0.02)
        assert sess_int.host.cancelled is True
        assert sess_int.active is False
    finally:
        gate_int.set()
        await endpoint3.close()
        alive_lock.release()


@pytest.mark.asyncio
async def test_version_mismatch_busy_falls_back_to_local_and_idle_recycles(
    daemon_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    paths = resolve_daemon_paths(daemon_env)
    ensure_secure_runtime_dir(paths.runtime_dir)
    if paths.socket_path.parent != paths.runtime_dir:
        ensure_secure_runtime_dir(paths.socket_path.parent)

    token = generate_daemon_token()
    write_daemon_token(paths, token)
    alive_lock = acquire_alive_lock(paths)

    gate = asyncio.Event()
    started = asyncio.Event()
    ws = Workspace(root=repo.resolve())
    cfg = NoahCodeConfig(session_dir=tmp_path / "sessions", model="openai/gpt-5.3-codex")
    service = AgentService(
        ws,
        cfg,
        host_factory=lambda *a, **kw: _FakeWarmHost(*a, gate=gate, started=started, **kw),
    )

    # Serve a daemon pretending to be an older version ("0.0.1")!
    import noah_code.service as service_mod

    monkeypatch.setattr(service_mod, "__version__", "0.0.1")
    endpoint = await serve_unix(service, paths.socket_path, auth_token=token)
    write_daemon_meta(
        paths,
        DaemonMeta(
            pid=os.getpid(),
            version="0.0.1",
            protocol_version=DAEMON_PROTOCOL_VERSION,
            started_at=time.time(),
            socket_path=str(paths.socket_path),
            python=sys.executable,
            idle_timeout_seconds=120.0,
        ),
    )
    try:
        sess = await service.open_session(cwd=str(repo))
        service.submit(sess.meta.session_id, "busy turn")
        await asyncio.wait_for(started.wait(), timeout=5.0)

        # Busy version mismatch -> raises DaemonBusyVersionMismatch, NEVER kills live turn!
        with pytest.raises(DaemonBusyVersionMismatch) as exc_info:
            await asyncio.to_thread(ensure_daemon_running, paths, timeout=3.0)
        assert exc_info.value.active_turns == 1
        assert sess.active is True

        # restart_daemon_if_idle() must also leave busy daemon untouched!
        assert await asyncio.to_thread(restart_daemon_if_idle, paths) is False
        assert sess.active is True

        # `stop_daemon(force=False)` refuses while active turns exist
        with pytest.raises(DaemonError):
            await asyncio.to_thread(stop_daemon, paths, force=False, timeout=2.0)

        gate.set()
        if sess.task is not None:
            await asyncio.wait_for(sess.task, timeout=5.0)
    finally:
        gate.set()
        await endpoint.close()
        alive_lock.release()


def test_local_flag_doctor_json_upgrade_alias_and_auto_env_provider(
    daemon_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    runner = CliRunner()
    paths = resolve_daemon_paths(daemon_env)

    # 1. `noah doctor --json` includes daemon check (not running -> ok)
    monkeypatch.setenv("GH_TOKEN", "stub-gh-token")
    doc_res = runner.invoke(cli_group, ["doctor", "--json", str(repo)])
    assert doc_res.exit_code == 0, doc_res.output
    doc_payload = json.loads(doc_res.output)
    checks_by_name = {c["name"]: c for c in doc_payload["checks"]}
    assert "daemon" in checks_by_name
    assert checks_by_name["daemon"]["status"] == "ok"

    # 2. `noah upgrade --check` aliases `noah update --check`
    monkeypatch.setattr(
        "noah_code.cli.check_for_update",
        lambda: UpdateStatus(current=__version__, latest=__version__),
    )
    up_res = runner.invoke(cli_group, ["upgrade", "--check"])
    assert up_res.exit_code == 0, up_res.output
    assert "up to date" in up_res.output.lower()

    # 3. `--local` bypasses daemon without ever spawning one!
    called_local: list[str] = []

    class _LocalSpyHost:
        def __init__(self, _ws: Any, config: Any, **_kw: Any) -> None:
            self.config = config

        async def run_once(self, prompt: str) -> HostResult:
            called_local.append(f"{self.config.model}:{prompt}")
            return HostResult(0, "done", status="completed")

        async def close(self) -> None:
            return None

    # Clear provider keys first, then set ANTHROPIC_API_KEY to verify zero-config auto-detect!
    for key in (
        "NOAH_CODE_MODEL",
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "OPENAI_API_KEY",
        "OPENROUTER_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "DEEPSEEK_API_KEY",
        "XAI_API_KEY",
        "MISTRAL_API_KEY",
        "GROQ_API_KEY",
        "TOGETHERAI_API_KEY",
        "PERPLEXITYAI_API_KEY",
        "OLLAMA_API_BASE",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-demo-not-printed")
    monkeypatch.setattr("noah_code.cli.AgentHost", _LocalSpyHost)

    run_res = runner.invoke(cli_group, ["run", "--local", "explain repo", str(repo)])
    assert run_res.exit_code == 0, run_res.output
    assert not is_daemon_lock_held(paths)
    assert called_local == ["anthropic/claude-sonnet-5-5:explain repo"]
    assert "Using anthropic/claude-sonnet-5-5 (from ANTHROPIC_API_KEY" in run_res.output
    assert "sk-ant-demo-not-printed" not in run_res.output

    # 4. `_prepare()` also auto-detects ready provider default with unset user_default_model()
    prepared, code = asyncio.run(
        _prepare(
            path=str(repo),
            model=None,
            reasoning_effort=None,
            auto=False,
            yolo=False,
            mode=None,
            allow_auto_install=False,
        )
    )
    assert code == 0 and prepared is not None
    assert prepared[1].model == "anthropic/claude-sonnet-5-5"


def test_run_via_daemon_invalid_workspace_returns_exit_config(tmp_path: Path) -> None:
    missing = tmp_path / "does-not-exist"
    code = run_via_daemon(prompt="hi", path=str(missing), json_output=False)
    assert code == 2


def test_config_daemon_disabled_bypasses_daemon(
    daemon_env: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    cfg_path = tmp_path / "user-config.toml"
    cfg_path.write_text("[daemon]\nenabled = false\n")
    monkeypatch.setenv("NOAH_CODE_CONFIG", str(cfg_path))

    from noah_code.daemon_client import read_daemon_enabled

    assert read_daemon_enabled() is False
    paths = resolve_daemon_paths(daemon_env)
    assert not is_daemon_lock_held(paths)


def test_stdlib_cached_update_notice_honors_check_enabled_not_auto_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from noah_code.daemon_client import _read_cached_update_notice_stdlib

    monkeypatch.delenv("NOAH_CODE_NO_UPDATE_CHECK", raising=False)
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.delenv("NOAH_CODE_AUTO_UPDATE", raising=False)

    state_file = tmp_path / "state" / "noah-code" / "update.json"
    state_file.parent.mkdir(parents=True)
    state_file.write_text(json.dumps({"latest": "99.0.0"}))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))

    cfg_path = tmp_path / "user-config.toml"
    # Default auto_install = false must NOT suppress update notices!
    cfg_path.write_text("[updates]\nauto_install = false\n")
    monkeypatch.setenv("NOAH_CODE_CONFIG", str(cfg_path))
    notice = _read_cached_update_notice_stdlib()
    assert notice is not None and "99.0.0" in notice

    # check_enabled = false MUST suppress update notices!
    cfg_path.write_text("[updates]\ncheck_enabled = false\n")
    assert _read_cached_update_notice_stdlib() is None


def test_stop_daemon_waits_for_pid_exit_and_immediate_stop_leaves_no_lingering_pid(
    daemon_env: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """stop_daemon() must wait until the daemon PID actually exits; immediate stop never lingers."""
    import noah_code.daemon_client as dc

    paths = resolve_daemon_paths(daemon_env)

    # 1. Live daemon with prewarm enabled: start -> immediate stop must leave 0 lingering PIDs.
    conn = ensure_daemon_running(paths, timeout=10.0)
    live_pid = int(conn.health["pid"])
    assert _pid_alive(live_pid)

    t0 = time.monotonic()
    res = stop_daemon(paths, timeout=5.0)
    stop_elapsed = time.monotonic() - t0
    assert res["stopped"] is True
    assert res["pid"] == live_pid
    assert stop_elapsed < 2.0, f"immediate daemon stop took too long ({stop_elapsed:.2f}s)"
    # Must ALREADY be dead upon return (no polling loop needed).
    assert not _pid_alive(live_pid), f"daemon pid {live_pid} lingered after stop_daemon returned"

    # 2. Synthetic delayed process exit: stop_daemon() must wait for PID exit after lock release.
    sleeper = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(0.35)"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        fake_client = SimpleNamespace(shutdown=lambda **_kw: {"status": "shutting_down"})
        fake_conn = SimpleNamespace(
            health={"pid": sleeper.pid, "version": "test"},
            socket_path=paths.socket_path,
            client=lambda **_kw: fake_client,
        )
        monkeypatch.setattr(dc, "_probe_running", lambda *_a, **_kw: (fake_conn, None, None))
        monkeypatch.setattr(dc, "_wait_for_lock_release", lambda *_a, **_kw: True)
        monkeypatch.setattr(dc, "_cleanup_stale_files", lambda *_a, **_kw: None)

        wait_start = time.monotonic()
        result = stop_daemon(paths, timeout=5.0)
        wait_elapsed = time.monotonic() - wait_start
        assert result["stopped"] is True
        assert result["pid"] == sleeper.pid
        assert wait_elapsed >= 0.25
        assert not _pid_alive(sleeper.pid)
    finally:
        if sleeper.poll() is None:
            sleeper.kill()
            sleeper.wait(timeout=2.0)


@pytest.mark.parametrize(
    ("toml_text", "expected"),
    [
        (None, "auto"),
        ("", "auto"),
        ('model = "openai/gpt-5"\n', "auto"),
        ("auto_approve = true\n", "auto"),
        ("auto_approve = false\n", "normal"),
        ("auto_approve = false\nyolo = false\n", "normal"),
        ("yolo = false\n", "auto"),
        ("yolo = true\n", "yolo"),
        ("auto_approve = false\nyolo = true\n", "yolo"),
    ],
)
def test_stdlib_permission_mode_resolution_defaults_to_auto_and_honors_overrides(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    toml_text: str | None,
    expected: str,
) -> None:
    import io

    from noah_code.daemon_client import (
        _build_run_overrides,
        _resolve_user_permission_mode_stdlib,
    )

    cfg_path = tmp_path / "user-config.toml"
    if toml_text is not None:
        cfg_path.write_text(toml_text, encoding="utf-8")
    monkeypatch.setenv("NOAH_CODE_CONFIG", str(cfg_path))
    monkeypatch.delenv("NOAH_CODE_AUTO", raising=False)
    monkeypatch.delenv("NOAH_CODE_MODEL", raising=False)
    monkeypatch.delenv("NOAH_CODE_REASONING_EFFORT", raising=False)
    monkeypatch.delenv("NOAH_CODE_MODE", raising=False)
    monkeypatch.delenv("NOAH_CODE_UNSAFE_INPROCESS", raising=False)

    assert _resolve_user_permission_mode_stdlib() == expected

    overrides, is_auto, is_yolo = _build_run_overrides(
        workspace_root=tmp_path,
        model=None,
        reasoning_effort=None,
        auto=False,
        yolo=False,
        permissions=None,
        mode=None,
        max_iterations=None,
        unsafe_inprocess_code_execution=False,
        err_stream=io.StringIO(),
    )
    assert overrides["permission_mode"] == expected
    assert is_auto is (expected == "auto")
    assert is_yolo is (expected == "yolo")

    # Explicit `--permissions normal` and `NOAH_CODE_AUTO=0` ALWAYS force normal mode.
    norm_ov, norm_auto, norm_yolo = _build_run_overrides(
        workspace_root=tmp_path,
        model=None,
        reasoning_effort=None,
        auto=False,
        yolo=False,
        permissions="normal",
        mode=None,
        max_iterations=None,
        unsafe_inprocess_code_execution=False,
        err_stream=io.StringIO(),
    )
    assert norm_ov["permission_mode"] == "normal"
    assert norm_auto is False and norm_yolo is False

    monkeypatch.setenv("NOAH_CODE_AUTO", "0")
    env_ov, env_auto, env_yolo = _build_run_overrides(
        workspace_root=tmp_path,
        model=None,
        reasoning_effort=None,
        auto=False,
        yolo=False,
        permissions=None,
        mode=None,
        max_iterations=None,
        unsafe_inprocess_code_execution=False,
        err_stream=io.StringIO(),
    )
    assert env_ov["permission_mode"] == "normal"
    assert env_auto is False and env_yolo is False
