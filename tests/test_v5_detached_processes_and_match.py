"""Tests for Noah Code v5.0.0 detached processes, shell timeout reaping, and WorkspaceMatch ergonomics."""

from __future__ import annotations

import asyncio
import contextlib
import os
import shlex
import shutil
import signal
import sqlite3
import sys
import time
from pathlib import Path

import pytest
from nooa.tools.shell_tools import Match, ShellTools

from noah_code.approvals import ApprovalBroker, ApprovalChoice
from noah_code.config import DEFAULT_PERMISSION_RULES
from noah_code.permissions import PermissionEngine
from noah_code.runtime_state import RuntimeStateStore
from noah_code.snapshots import SnapshotJournal
from noah_code.tools.process_tools import ProcessTools
from noah_code.tools.workspace_tools import WorkspaceMatch, WorkspaceTools
from noah_code.workspace import Workspace


async def _approve_once(_request: object) -> ApprovalChoice:
    return ApprovalChoice.ONCE


def _make_ws(
    tmp_path: Path,
    *,
    auto: bool = False,
    runtime: RuntimeStateStore | None = None,
) -> WorkspaceTools:
    workspace = Workspace(root=tmp_path.resolve())
    engine = PermissionEngine(DEFAULT_PERMISSION_RULES, mode="build", auto_approve=auto)
    approvals = ApprovalBroker(engine, handler=None if auto else _approve_once)
    journal = SnapshotJournal()
    journal.begin_turn()
    shell = ShellTools(cwd=str(workspace.root))
    return WorkspaceTools(workspace, shell, engine, approvals, journal, runtime=runtime)


def _make_proc(
    tmp_path: Path,
    *,
    auto: bool = False,
    runtime: RuntimeStateStore | None = None,
    max_runtime_seconds: float = 30.0,
    stop_grace_seconds: float = 0.2,
) -> tuple[WorkspaceTools, ProcessTools]:
    ws = _make_ws(tmp_path, auto=auto, runtime=runtime)
    proc = ProcessTools(
        ws,
        max_runtime_seconds=max_runtime_seconds,
        stop_grace_seconds=stop_grace_seconds,
        runtime=runtime,
    )
    return ws, proc


def _is_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _force_kill_pid(pid: int) -> None:
    if pid <= 0:
        return
    if os.name != "nt":
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            pgid = os.getpgid(pid)
            if pgid > 0 and pgid != os.getpgrp():
                os.killpg(pgid, signal.SIGKILL)
    with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
        os.kill(pid, signal.SIGKILL)
    if os.name != "nt":
        with contextlib.suppress(ChildProcessError, OSError):
            os.waitpid(pid, os.WNOHANG)


async def _wait_for_file(path: Path, *, timeout: float = 5.0) -> str:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.is_file():
            content = path.read_text().strip()
            if content:
                return content
        await asyncio.sleep(0.02)
    raise AssertionError(f"timed out waiting for non-empty file: {path}")


# ---------------------------------------------------------------------------
# 1. Detached background server persistence in ProcessTools + RuntimeStateStore
# ---------------------------------------------------------------------------


@pytest.mark.skipif(os.name == "nt", reason="POSIX session/signal verification")
@pytest.mark.asyncio
async def test_detached_job_survives_close_while_non_detached_is_terminated(
    tmp_path: Path,
) -> None:
    runtime = RuntimeStateStore(tmp_path / "session")
    ws, proc = _make_proc(tmp_path, runtime=runtime)
    detached_pid = 0
    attached_pid = 0
    try:
        assert "detach=True" in (ProcessTools.start.__doc__ or "")

        detached_pid_file = tmp_path / "detached.pid"
        detached_cmd = (
            f"{shlex.quote(sys.executable)} -u -c "
            + shlex.quote(
                f"import os, pathlib, time; "
                f"pathlib.Path({str(detached_pid_file)!r}).write_text(str(os.getpid())); "
                f"print('daemon-ready', flush=True); "
                f"time.sleep(0.15); "
                f"print('daemon-still-alive', flush=True); "
                f"time.sleep(30)"
            )
        )
        attached_cmd = f"{shlex.quote(sys.executable)} -u -c " + shlex.quote(
            "import time; print('attached-ready', flush=True); time.sleep(30)"
        )

        started_detached = await proc.start(detached_cmd, name="grpc-server", detach=True)
        detached_id = started_detached.split()[1]
        assert "detached" in started_detached

        started_attached = await proc.start(attached_cmd, name="ephemeral-worker", detach=False)
        attached_id = started_attached.split()[1]
        assert "detached" not in started_attached

        detached_job = proc._jobs[detached_id]
        attached_job = proc._jobs[attached_id]
        assert detached_job.detached is True
        assert attached_job.detached is False
        attached_pid = attached_job.process.pid

        # Wait until the detached daemon has written its PID and startup log line.
        detached_pid = int(await _wait_for_file(detached_pid_file))
        assert os.getsid(detached_job.process.pid) == detached_job.process.pid

        # Live logs & peek_logs read from the detached durable log file.
        live_logs = await proc.logs(detached_id, cursor=0)
        assert "daemon-ready" in live_logs
        assert "detached" in live_logs
        assert "daemon-ready" in proc.peek_logs(detached_id)

        # Detached jobs reject interactive stdin input cleanly.
        with pytest.raises(RuntimeError, match="detached"):
            await proc.input(detached_id, "hello")

        # Closing ProcessTools MUST kill detach=False and MUST preserve detach=True.
        await proc.close()
        await ws.close()

        assert _is_alive(detached_pid), "detached server was killed by ProcessTools.close()"
        assert not _is_alive(attached_pid), "non-detached job survived ProcessTools.close()"

        # Runtime DB preserves the detached job in 'running' state with detached=1.
        record = runtime.job(detached_id)
        assert record is not None
        assert record["state"] == "running"
        assert int(record["detached"]) == 1

        # Reopening runtime and running orphan recovery MUST NOT kill detached jobs.
        reopened_runtime = RuntimeStateStore(tmp_path / "session")
        try:
            recovered = reopened_runtime.recover_orphan_jobs(grace_seconds=0.2)
            assert detached_id not in recovered
            assert _is_alive(detached_pid)

            # A reopened ProcessTools instance can inspect logs/status and stop it explicitly.
            ws2, proc2 = _make_proc(tmp_path, runtime=reopened_runtime)
            try:
                status_text = await proc2.status(detached_id)
                assert "[running]" in status_text
                assert "detached" in status_text

                # Give daemon time to emit post-close log line and confirm no SIGPIPE/EPIPE.
                deadline = time.monotonic() + 3.0
                reopened_logs = ""
                while time.monotonic() < deadline:
                    reopened_logs = await proc2.logs(detached_id, cursor=0)
                    if "daemon-still-alive" in reopened_logs:
                        break
                    await asyncio.sleep(0.05)
                assert "daemon-still-alive" in reopened_logs

                stopped_text = await proc2.stop(detached_id)
                assert "[stopped]" in stopped_text
                assert not _is_alive(detached_pid)
            finally:
                await proc2.close()
                await ws2.close()
        finally:
            reopened_runtime.close()
    finally:
        _force_kill_pid(detached_pid)
        _force_kill_pid(attached_pid)
        runtime.close()


@pytest.mark.skipif(os.name == "nt", reason="POSIX signal/process-group verification")
@pytest.mark.asyncio
async def test_detached_job_without_runtime_survives_close_and_explicit_stop_kills_it(
    tmp_path: Path,
) -> None:
    ws, proc = _make_proc(tmp_path, runtime=None)
    surviving_pid = 0
    stopped_pid = 0
    surviving_log: Path | None = None
    stopped_log: Path | None = None
    try:
        # 1. Explicit stop() terminates a detached job cleanly (including its child tree).
        child_pid_file = tmp_path / "detached-child.pid"
        stop_cmd = f"sh -c 'sleep 30 & echo $! > {shlex.quote(str(child_pid_file))}; wait'"
        started_stop = await proc.start(stop_cmd, name="stoppable-daemon", detach=True)
        stop_id = started_stop.split()[1]
        stopped_log = proc._jobs[stop_id].log_path
        stopped_pid = int(await _wait_for_file(child_pid_file))
        assert _is_alive(stopped_pid)

        stop_status = await proc.stop(stop_id)
        assert "[stopped]" in stop_status
        assert not _is_alive(stopped_pid)

        # 2. A second detached job survives close() even without RuntimeStateStore.
        survive_pid_file = tmp_path / "survive.pid"
        survive_cmd = (
            f"{shlex.quote(sys.executable)} -u -c "
            + shlex.quote(
                f"import os, pathlib, time; "
                f"pathlib.Path({str(survive_pid_file)!r}).write_text(str(os.getpid())); "
                f"print('no-runtime-daemon', flush=True); time.sleep(30)"
            )
        )
        started_survive = await proc.start(survive_cmd, name="survive-daemon", detach=True)
        survive_id = started_survive.split()[1]
        surviving_log = proc._jobs[survive_id].log_path
        surviving_pid = int(await _wait_for_file(survive_pid_file))

        await proc.close()
        await ws.close()

        assert _is_alive(surviving_pid)
    finally:
        _force_kill_pid(surviving_pid)
        _force_kill_pid(stopped_pid)
        for path in (surviving_log, stopped_log):
            if path is not None:
                with contextlib.suppress(OSError):
                    path.unlink(missing_ok=True)


@pytest.mark.skipif(os.name == "nt", reason="POSIX process-group reaping")
@pytest.mark.asyncio
async def test_process_terminate_reaps_stubborn_child_after_leader_exits(tmp_path: Path) -> None:
    ws, proc = _make_proc(tmp_path, stop_grace_seconds=0.15)
    stubborn_child_pid = 0
    try:
        child_pid_file = tmp_path / "stubborn-worker.pid"
        # Child ignores SIGTERM; leader shell exits immediately on SIGTERM.
        cmd = (
            f"{shlex.quote(sys.executable)} -c "
            + shlex.quote(
                f"import os, pathlib, signal, subprocess, time; "
                f"child = subprocess.Popen([{sys.executable!r}, '-c', "
                f"'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(30)']); "
                f"pathlib.Path({str(child_pid_file)!r}).write_text(str(child.pid)); "
                f"time.sleep(30)"
            )
        )
        started = await proc.start(cmd, name="worker-tree")
        job_id = started.split()[1]
        stubborn_child_pid = int(await _wait_for_file(child_pid_file))
        assert _is_alive(stubborn_child_pid)

        await proc.stop(job_id)
        # Allow kernel a moment to finalize SIGKILL reaping.
        deadline = time.monotonic() + 2.0
        while _is_alive(stubborn_child_pid) and time.monotonic() < deadline:
            await asyncio.sleep(0.02)
        assert not _is_alive(stubborn_child_pid), "stubborn child worker survived process-group kill"
    finally:
        _force_kill_pid(stubborn_child_pid)
        await proc.close()
        await ws.close()


# ---------------------------------------------------------------------------
# 2. Backwards-compatible runtime_state.py schema migration
# ---------------------------------------------------------------------------


def test_runtime_state_migrates_legacy_jobs_table_without_detached_column(tmp_path: Path) -> None:
    session_dir = tmp_path / "legacy-session"
    session_dir.mkdir(parents=True)
    db_path = session_dir / "runtime.db"

    # Build a v4.x database missing the `detached` column on `jobs`.
    with contextlib.closing(sqlite3.connect(db_path)) as conn:
        conn.executescript(
            """
            CREATE TABLE schema_version (version INTEGER NOT NULL);
            INSERT INTO schema_version(version) VALUES (1);
            CREATE TABLE jobs (
                job_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                command TEXT NOT NULL,
                pid INTEGER,
                pgid INTEGER,
                process_token TEXT NOT NULL DEFAULT '',
                state TEXT NOT NULL,
                started_at REAL NOT NULL,
                finished_at REAL,
                returncode INTEGER,
                log_path TEXT NOT NULL,
                timeout_seconds REAL NOT NULL,
                updated_at REAL NOT NULL
            );
            INSERT INTO jobs(
                job_id, name, command, pid, pgid, process_token, state,
                started_at, log_path, timeout_seconds, updated_at
            ) VALUES (
                'legacy01', 'old-worker', 'sleep 1', 999999, 999999, '',
                'completed', 1000.0, '/tmp/legacy01.jsonl', 60.0, 1001.0
            );
            """
        )
        conn.commit()

    store = RuntimeStateStore(session_dir)
    try:
        legacy = store.job("legacy01")
        assert legacy is not None
        assert legacy["name"] == "old-worker"
        assert int(legacy["detached"]) == 0

        log_path = store.process_log_dir / "newdet01.log"
        log_path.touch()
        store.register_job(
            job_id="newdet01",
            name="grpc-server",
            command="python server.py",
            pid=os.getpid(),
            timeout_seconds=3600.0,
            log_path=log_path,
            detached=True,
        )
        new_job = store.job("newdet01")
        assert new_job is not None
        assert int(new_job["detached"]) == 1
        assert new_job["state"] == "running"
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 3. WorkspaceTools.run process-group timeout reaping & nohup/setsid safety
# ---------------------------------------------------------------------------


@pytest.mark.skipif(os.name == "nt", reason="POSIX process-group reaping")
@pytest.mark.asyncio
async def test_workspace_run_timeout_kills_parent_child_and_reparented_pgid_tree(
    tmp_path: Path,
) -> None:
    ws = _make_ws(tmp_path, auto=False)
    tracked_pids: list[int] = []
    try:
        # Case A: parent shell + child sleep
        parent_pf = tmp_path / "parent.pid"
        child_pf = tmp_path / "child.pid"
        cmd = (
            f"sh -c 'echo $$ > {shlex.quote(str(parent_pf))}; "
            f"sleep 30 & echo $! > {shlex.quote(str(child_pf))}; wait'"
        )
        res = await ws.run(cmd, timeout=0.35)
        assert res.timed_out is True
        assert res.returncode == 124

        parent_pid = int(parent_pf.read_text().strip())
        child_pid = int(child_pf.read_text().strip())
        tracked_pids.extend([parent_pid, child_pid])
        assert not _is_alive(parent_pid), "timed-out parent shell survived"
        assert not _is_alive(child_pid), "timed-out child sleep survived"

        # Case B: child reparented to PID 1 inside the same process group while command hangs
        reparented_pf = tmp_path / "reparented.pid"
        cmd_reparent = (
            f"{shlex.quote(sys.executable)} -c "
            + shlex.quote(
                f"import pathlib, subprocess; "
                f"p = subprocess.Popen(['sleep', '30']); "
                f"pathlib.Path({str(reparented_pf)!r}).write_text(str(p.pid))"
            )
            + " && sleep 30"
        )
        res2 = await ws.run(cmd_reparent, timeout=0.35)
        assert res2.timed_out is True
        assert res2.returncode == 124

        reparented_pid = int(reparented_pf.read_text().strip())
        tracked_pids.append(reparented_pid)
        deadline = time.monotonic() + 2.0
        while _is_alive(reparented_pid) and time.monotonic() < deadline:
            await asyncio.sleep(0.02)
        assert not _is_alive(reparented_pid), "reparented pgid straggler survived timeout"

        # Persistent shell remains healthy after timeout recovery.
        ok = await ws.run("echo still-healthy", timeout=3.0)
        assert ok.returncode == 0
        assert ok.stdout.strip() == "still-healthy"
    finally:
        for pid in tracked_pids:
            _force_kill_pid(pid)
        await ws.close()


@pytest.mark.skipif(os.name == "nt", reason="POSIX nohup/setsid daemon verification")
@pytest.mark.asyncio
async def test_workspace_run_nohup_and_setsid_daemons_return_promptly_and_survive(
    tmp_path: Path,
) -> None:
    ws = _make_ws(tmp_path, auto=False)
    daemon_pids: list[int] = []
    try:
        # 1. `nohup ... >/log 2>&1 </dev/null &` returns promptly and stays alive.
        nohup_pid_file = tmp_path / "nohup.pid"
        nohup_log = tmp_path / "nohup.log"
        nohup_script = (
            f"{shlex.quote(sys.executable)} -u -c "
            + shlex.quote("import time; print('nohup-up', flush=True); time.sleep(30)")
        )
        t0 = time.monotonic()
        res = await ws.run(
            f"nohup {nohup_script} >{shlex.quote(str(nohup_log))} 2>&1 </dev/null & "
            f"echo $! > {shlex.quote(str(nohup_pid_file))}",
            timeout=5.0,
        )
        elapsed = time.monotonic() - t0
        assert res.returncode == 0
        assert res.timed_out is False
        assert elapsed < 3.0

        nohup_pid = int(await _wait_for_file(nohup_pid_file))
        daemon_pids.append(nohup_pid)
        assert _is_alive(nohup_pid)

        # 2. `setsid` (or POSIX start_new_session equivalent when `setsid` binary is absent)
        setsid_pid_file = tmp_path / "setsid.pid"
        setsid_log = tmp_path / "setsid.log"
        t0 = time.monotonic()
        if shutil.which("setsid") is not None:
            res_sid = await ws.run(
                f"setsid sleep 30 >{shlex.quote(str(setsid_log))} 2>&1 </dev/null & "
                f"echo $! > {shlex.quote(str(setsid_pid_file))}",
                timeout=5.0,
            )
        else:
            res_sid = await ws.run(
                f"{shlex.quote(sys.executable)} -c "
                + shlex.quote(
                    f"import pathlib, subprocess; "
                    f"f = open({str(setsid_log)!r}, 'wb'); "
                    f"p = subprocess.Popen(['sleep', '30'], stdin=subprocess.DEVNULL, "
                    f"stdout=f, stderr=f, start_new_session=True); "
                    f"pathlib.Path({str(setsid_pid_file)!r}).write_text(str(p.pid))"
                ),
                timeout=5.0,
            )
        elapsed_sid = time.monotonic() - t0
        assert res_sid.returncode == 0
        assert res_sid.timed_out is False
        assert elapsed_sid < 3.0

        setsid_pid = int(await _wait_for_file(setsid_pid_file))
        daemon_pids.append(setsid_pid)
        assert _is_alive(setsid_pid)

        # 3. A subsequent timed-out command reaps its own hung child WITHOUT killing the daemons.
        hung_pf = tmp_path / "hung.pid"
        timeout_res = await ws.run(
            f"sh -c 'sleep 30 & echo $! > {shlex.quote(str(hung_pf))}; wait'",
            timeout=0.35,
        )
        assert timeout_res.timed_out is True
        hung_pid = int(hung_pf.read_text().strip())
        daemon_pids.append(hung_pid)
        assert not _is_alive(hung_pid)
        assert _is_alive(nohup_pid), "timeout reaper killed previously launched nohup daemon"
        assert _is_alive(setsid_pid), "timeout reaper killed previously launched setsid daemon"

        # 4. Closing WorkspaceTools preserves both daemons cleanly.
        await ws.close()
        await asyncio.sleep(0.05)
        assert _is_alive(nohup_pid), "WorkspaceTools.close() killed nohup daemon"
        assert _is_alive(setsid_pid), "WorkspaceTools.close() killed setsid daemon"
    finally:
        for pid in daemon_pids:
            _force_kill_pid(pid)
        with contextlib.suppress(Exception):
            await ws.close()


# ---------------------------------------------------------------------------
# 4. WorkspaceMatch string ergonomics & Match protocol compatibility
# ---------------------------------------------------------------------------


def test_workspace_match_string_delegation_and_match_protocol(tmp_path: Path) -> None:
    target = tmp_path / "sample.py"
    sample_text = "  Hello World\nfoo_bar baz  \n"
    target.write_text(sample_text)
    m = WorkspaceMatch("sample.py", 1, 2, sample_text, resolved_path=target)

    # Delegated string-inspection helpers operate on m.text.
    assert m.split() == ["Hello", "World", "foo_bar", "baz"]
    assert m.split("\n") == ["  Hello World", "foo_bar baz  ", ""]
    assert m.split(" ", 2) == ["", "", "Hello World\nfoo_bar baz  \n"]
    assert m.rsplit(" ", 2) == ["  Hello World\nfoo_bar baz", "", "\n"]
    assert m.strip() == "Hello World\nfoo_bar baz"
    assert m.lstrip() == "Hello World\nfoo_bar baz  \n"
    assert m.rstrip() == "  Hello World\nfoo_bar baz"
    assert m.strip(" \nH") == "ello World\nfoo_bar baz"
    assert m.startswith("  Hello") is True
    assert m.startswith(("nope", "  Hello")) is True
    assert m.startswith("Hello", 2) is True
    assert m.endswith("baz  \n") is True
    assert m.endswith(("foo", "baz  \n")) is True
    assert m.replace("World", "Noah") == "  Hello Noah\nfoo_bar baz  \n"
    assert m.replace(" ", "_", 2) == "__Hello World\nfoo_bar baz  \n"
    assert m.find("foo_bar") == sample_text.find("foo_bar")
    assert m.find("missing") == -1
    assert m.rfind(" ") == sample_text.rfind(" ")
    assert m.lower() == sample_text.lower()
    assert m.upper() == sample_text.upper()
    assert m.count(" ") == sample_text.count(" ")
    assert "foo_bar" in m
    assert "not_present" not in m
    assert m.splitlines() == ["  Hello World", "foo_bar baz  "]

    # Match base protocol, slicing, str/repr, and truthiness remain untouched.
    assert isinstance(m, Match)
    assert str(m) == m.numbered
    assert repr(m) == "Match('sample.py', lines 1-2)"
    assert m.content == m.text == sample_text
    assert m.file == m.path == "sample.py"
    assert m.lineno == m.line_number == 1
    assert m.line == "  Hello World"

    sliced = m[1:1]
    assert type(sliced) is Match
    assert sliced.text == "  Hello World\n"

    empty = WorkspaceMatch("empty.py", 1, 0, "", resolved_path=tmp_path / "empty.py")
    assert bool(empty) is True
    assert "" in empty
    assert empty.split() == []


@pytest.mark.asyncio
async def test_workspace_match_replace_roundtrip_with_ws_read_and_replace(tmp_path: Path) -> None:
    target = tmp_path / "config.py"
    target.write_text("HOST = 'localhost'\nPORT = 5000\n")
    ws = _make_ws(tmp_path, auto=True)
    try:
        m = await ws.read("config.py")
        assert isinstance(m, WorkspaceMatch)
        assert "PORT = 5000" in m
        assert m.split("\n")[0] == "HOST = 'localhost'"
        updated = m.replace("PORT = 5000", "PORT = 8080")
        await ws.replace(m, updated)
        assert target.read_text() == "HOST = 'localhost'\nPORT = 8080\n"
    finally:
        await ws.close()
