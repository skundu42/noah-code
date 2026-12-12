"""Owned background process tests."""

from __future__ import annotations

import asyncio
import json
import os
import shlex
import sys
from pathlib import Path

import pytest
from nooa.tools.shell_tools import ShellTools

from noah_code.approvals import ApprovalBroker, ApprovalChoice
from noah_code.config import DEFAULT_PERMISSION_RULES
from noah_code.permissions import PermissionEngine
from noah_code.runtime_state import RuntimeStateStore
from noah_code.snapshots import SnapshotJournal
from noah_code.tools.process_tools import BackgroundJob, ProcessTools
from noah_code.tools.workspace_tools import WorkspaceTools
from noah_code.workspace import Workspace


async def _approve_once(_request) -> ApprovalChoice:
    return ApprovalChoice.ONCE


def _manager(
    tmp_path: Path,
    *,
    auto: bool = False,
    runtime: RuntimeStateStore | None = None,
    max_log_bytes: int = 4_000_000,
    max_jobs: int = 8,
    max_buffer_chars: int = 64_000,
    max_runtime_seconds: float = 5,
) -> ProcessTools:
    workspace = Workspace(tmp_path.resolve())
    engine = PermissionEngine(DEFAULT_PERMISSION_RULES, auto_approve=auto)
    journal = SnapshotJournal()
    journal.begin_turn()
    tools = WorkspaceTools(
        workspace,
        ShellTools(cwd=str(tmp_path)),
        engine,
        ApprovalBroker(engine, handler=None if auto else _approve_once),
        journal,
    )
    return ProcessTools(
        tools,
        max_jobs=max_jobs,
        max_runtime_seconds=max_runtime_seconds,
        max_buffer_chars=max_buffer_chars,
        max_log_bytes=max_log_bytes,
        stop_grace_seconds=0.2,
        runtime=runtime,
    )


@pytest.mark.asyncio
async def test_auto_rejects_interpreter_background_job(tmp_path: Path) -> None:
    manager = _manager(tmp_path, auto=True)
    command = f"{shlex.quote(sys.executable)} -c " + shlex.quote("print('not allowed')")
    try:
        with pytest.raises(PermissionError, match="interpreter"):
            await manager.start(command, name="blocked")
    finally:
        await manager.close()


@pytest.mark.asyncio
async def test_background_logs_are_cursor_based_and_job_completes(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    try:
        command = f"{shlex.quote(sys.executable)} -u -c " + shlex.quote(
            "import time; print('ready'); time.sleep(.05); print('done')"
        )
        started = await manager.start(command, name="fixture")
        job_id = started.split()[1]

        async with asyncio.timeout(10):
            while "completed" not in await manager.status(job_id):
                await asyncio.sleep(0.02)

        output = await manager.logs(job_id, cursor=0)
        assert "ready" in output
        assert "done" in output
        assert "next_cursor=" in output
        assert "[completed]" in output
        assert manager._jobs[job_id].process._transport.is_closing()
    finally:
        await manager.close()


@pytest.mark.asyncio
async def test_background_job_accepts_input_and_stop_owns_process_group(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    try:
        command = f"{shlex.quote(sys.executable)} -u -c " + shlex.quote(
            "import sys,time; print(sys.stdin.readline().strip()); time.sleep(10)"
        )
        started = await manager.start(command, name="interactive")
        job_id = started.split()[1]

        await manager.input(job_id, "hello")
        async with asyncio.timeout(10):
            while True:
                output = await manager.logs(job_id)
                if "hello" in output:
                    break
                await asyncio.sleep(0.02)
        assert "hello" in output
        stopped = await manager.stop(job_id)
        assert "[stopped]" in stopped
        assert not manager.has_running()
    finally:
        await manager.close()


@pytest.mark.asyncio
async def test_named_terminals_keep_independent_shell_state(tmp_path: Path) -> None:
    manager = _manager(tmp_path, auto=True)
    try:
        first = await manager.open_terminal("build", shell="/bin/sh")
        second = await manager.open_terminal("tests", shell="/bin/sh")
        assert "terminal build opened" in first
        assert "terminal tests opened" in second

        build_dir = tmp_path / "build-dir"
        tests_dir = tmp_path / "tests-dir"
        build_dir.mkdir()
        tests_dir.mkdir()
        await manager.terminal_run("build", f"cd {shlex.quote(str(build_dir))}")
        await manager.terminal_run("tests", f"cd {shlex.quote(str(tests_dir))}")
        build = await manager.terminal_run("build", "pwd")
        tests = await manager.terminal_run("tests", "pwd")

        assert str(build_dir) in build and "exit=0" in build
        assert str(tests_dir) in tests and "exit=0" in tests
        assert (await manager.terminal_status()).count("terminal ·") == 2
        snapshot = manager.snapshot()
        assert {item["name"] for item in snapshot if item["kind"] == "terminal"} == {
            "build",
            "tests",
        }
    finally:
        await manager.close()


@pytest.mark.asyncio
async def test_terminal_blocks_unapproved_raw_input_and_supports_named_close(tmp_path: Path) -> None:
    manager = _manager(tmp_path, auto=True)
    try:
        opened = await manager.open_terminal("server", shell="/bin/sh")
        job_id = opened.split("id=", 1)[1].split(" ·", 1)[0]
        with pytest.raises(RuntimeError, match="use terminal_run"):
            await manager.input(job_id, "echo bypass")
        with pytest.raises(PermissionError, match="denied"):
            await manager.terminal_run("server", "rm -rf /")
        with pytest.raises(ValueError, match="already exists"):
            await manager.open_terminal("server", shell="/bin/sh")

        closed = await manager.close_terminal("server")
        assert "terminal server closed" in closed
        assert "[stopped]" in closed
        reopened = await manager.open_terminal("server", shell="/bin/sh")
        assert "terminal server opened" in reopened
        with pytest.raises(ValueError, match="terminal name"):
            await manager.open_terminal("bad name", shell="/bin/sh")
    finally:
        await manager.close()


@pytest.mark.skipif(os.name == "nt", reason="process groups are POSIX-only")
@pytest.mark.asyncio
async def test_terminal_close_falls_back_when_group_signal_is_denied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = _manager(tmp_path, auto=True)
    try:
        await manager.open_terminal("server", shell="/bin/sh")

        def deny_group_signal(_pid: int, _signal: int) -> None:
            raise PermissionError(1, "Operation not permitted")

        monkeypatch.setattr(os, "killpg", deny_group_signal)

        closed = await manager.close_terminal("server")

        assert "terminal server closed" in closed
        assert "[stopped]" in closed
    finally:
        await manager.close()


@pytest.mark.asyncio
async def test_background_job_status_and_logs_survive_manager_restart(tmp_path: Path) -> None:
    runtime = RuntimeStateStore(tmp_path / "session")
    manager = _manager(tmp_path, runtime=runtime)
    try:
        command = f"{shlex.quote(sys.executable)} -u -c " + shlex.quote(
            "print('durable output')"
        )
        started = await manager.start(command, name="durable")
        job_id = started.split()[1]
        async with asyncio.timeout(10):
            while "completed" not in await manager.status(job_id):
                await asyncio.sleep(0.02)
    finally:
        await manager.close()

    reopened = _manager(tmp_path, runtime=RuntimeStateStore(tmp_path / "session"))
    try:
        assert "[completed]" in await reopened.status(job_id)
        assert "durable output" in await reopened.logs(job_id)
    finally:
        await reopened.close()


@pytest.mark.asyncio
async def test_durable_log_is_capped_and_keeps_latest_lines(tmp_path: Path) -> None:
    runtime = RuntimeStateStore(tmp_path / "session")
    manager = _manager(tmp_path, runtime=runtime, max_log_bytes=2_000)
    command = f"{shlex.quote(sys.executable)} -u -c " + shlex.quote(
        "for i in range(400): print(f'line-{i:04d}-' + 'x' * 40)"
    )
    started = await manager.start(command, name="spammy")
    job_id = started.split()[1]
    try:
        async with asyncio.timeout(5):
            while "completed" not in await manager.status(job_id):
                await asyncio.sleep(0.02)
    finally:
        await manager.close()

    log_path = runtime.process_log_dir / f"{job_id}.jsonl"
    raw = log_path.read_text()
    assert "truncated" in raw
    assert log_path.stat().st_size <= 2_000 + 8_192

    reopened = _manager(tmp_path, runtime=RuntimeStateStore(tmp_path / "session"))
    try:
        output = await reopened.logs(job_id, cursor=0)
        assert "line-0399" in output
        assert "next_cursor=" in output
    finally:
        await reopened.close()


def test_durable_log_rotation_keeps_predecessor_of_tiny_tail(tmp_path: Path) -> None:
    manager = _manager(tmp_path, max_log_bytes=2_000)
    log_path = tmp_path / "durable.jsonl"
    log_path.touch()
    job = BackgroundJob(
        id="fixture",
        name="fixture",
        command="fixture",
        process=None,  # type: ignore[arg-type]
        log_path=log_path,
    )

    manager._append(job, "stdout", "x" * 4_000 + "line-0399-")
    manager._append(job, "stdout", "xx\n")

    events = [json.loads(line) for line in log_path.read_text().splitlines()]
    assert any("line-0399" in event["text"] for event in events)
    assert events[-1]["text"] == "xx\n"
    assert log_path.stat().st_size <= 2_000 + 8_192


@pytest.mark.asyncio
async def test_terminal_event_fires_when_runtime_update_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = RuntimeStateStore(tmp_path / "session")
    manager = _manager(tmp_path, runtime=runtime)
    events: list[tuple] = []
    manager.set_lifecycle_handler(lambda *args: events.append(args))

    def boom(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("simulated SQLite failure")

    monkeypatch.setattr(runtime, "update_job", boom)
    try:
        command = f"{shlex.quote(sys.executable)} -u -c " + shlex.quote("print('hi')")
        started = await manager.start(command, name="fragile")
        job_id = started.split()[1]
        async with asyncio.timeout(5):
            while not any(len(event) >= 4 and event[3] for event in events):
                await asyncio.sleep(0.02)
        terminal = [event for event in events if len(event) >= 4 and event[3]]
        assert any("completed" in event[2] for event in terminal)
        async with asyncio.timeout(5):
            while manager._jobs[job_id].state == "running":
                await asyncio.sleep(0.02)
        assert manager._jobs[job_id].returncode == 0
    finally:
        await manager.close()


@pytest.mark.asyncio
async def test_start_rejects_empty_command_and_enforces_job_limit(tmp_path: Path) -> None:
    manager = _manager(tmp_path, max_jobs=1)
    try:
        with pytest.raises(ValueError, match="command is required"):
            await manager.start("   ")
        command = f"{shlex.quote(sys.executable)} -u -c " + shlex.quote("import time; time.sleep(5)")
        started = await manager.start(command, name="holder")
        job_id = started.split()[1]
        with pytest.raises(RuntimeError, match="job limit reached"):
            await manager.start(command, name="extra")
        manager._jobs[job_id].state = "stopping"
        with pytest.raises(RuntimeError, match="job limit reached"):
            await manager.start(command, name="extra-while-stopping")
    finally:
        await manager.stop(job_id)
        await manager.close()
    assert len(manager._jobs) == 1


@pytest.mark.asyncio
async def test_register_failure_cleans_up_process_log_and_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = RuntimeStateStore(tmp_path / "session")
    manager = _manager(tmp_path, runtime=runtime)

    def boom(**_kwargs: object) -> None:
        raise RuntimeError("simulated registration failure")

    monkeypatch.setattr(runtime, "register_job", boom)
    command = f"{shlex.quote(sys.executable)} -u -c " + shlex.quote("print('never seen')")
    with pytest.raises(RuntimeError, match="registration failure"):
        await manager.start(command, name="ghost")
    assert manager._jobs == {}
    assert list(runtime.process_log_dir.glob("*.jsonl")) == []


@pytest.mark.asyncio
async def test_log_creation_failure_terminates_unregistered_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = RuntimeStateStore(tmp_path / "session")
    manager = _manager(tmp_path, runtime=runtime)
    created: list[asyncio.subprocess.Process] = []
    original_spawn = asyncio.create_subprocess_exec
    original_touch = Path.touch

    async def capture_spawn(*args, **kwargs):  # noqa: ANN002, ANN003
        process = await original_spawn(*args, **kwargs)
        created.append(process)
        return process

    def fail_process_log(path: Path, *args, **kwargs):  # noqa: ANN002, ANN003
        if path.parent == runtime.process_log_dir:
            raise OSError("simulated log creation failure")
        return original_touch(path, *args, **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", capture_spawn)
    monkeypatch.setattr(Path, "touch", fail_process_log)
    command = f"{shlex.quote(sys.executable)} -u -c " + shlex.quote(
        "import time; time.sleep(30)"
    )

    with pytest.raises(OSError, match="log creation failure"):
        await manager.start(command, name="unlogged")

    assert len(created) == 1
    assert created[0].returncode is not None
    assert created[0]._transport.is_closing()
    assert manager._jobs == {}
    assert list(runtime.process_log_dir.glob("*.jsonl")) == []


@pytest.mark.asyncio
async def test_buffer_overflow_evicts_head_and_flags_expired_cursor(tmp_path: Path) -> None:
    manager = _manager(tmp_path, max_buffer_chars=300)
    try:
        script = (
            "import time; print('head-marker', flush=True); time.sleep(0.15); "
            "[print(f'y{i}-' + 'y' * 245, flush=True) or time.sleep(0.05) for i in range(5)]; "
            "print('tail-marker', flush=True)"
        )
        command = f"{shlex.quote(sys.executable)} -u -c " + shlex.quote(script)
        started = await manager.start(command, name="chatty")
        job_id = started.split()[1]
        async with asyncio.timeout(5):
            while "completed" not in await manager.status(job_id):
                await asyncio.sleep(0.02)

        job = manager._jobs[job_id]
        assert job.event_chars <= 300
        fresh = await manager.logs(job_id)
        assert "tail-marker" in fresh
        assert "head-marker" not in fresh
        assert "y0-" not in fresh
        assert "y4-" in fresh
        expired = await manager.logs(job_id, cursor=2)
        assert "earlier output expired" in expired
        assert "tail-marker" in expired
    finally:
        await manager.close()


@pytest.mark.asyncio
async def test_timeout_expiry_terminates_job_without_zombie(tmp_path: Path) -> None:
    manager = _manager(tmp_path, max_runtime_seconds=0.3)
    try:
        command = (
            f"{shlex.quote(sys.executable)} -u -c "
            + shlex.quote("print('ready'); import time; time.sleep(30)")
        )
        started = await manager.start(command, name="forever")
        job_id = started.split()[1]
        async with asyncio.timeout(10):
            while manager._jobs[job_id].returncode is None:
                await asyncio.sleep(0.05)
        job = manager._jobs[job_id]
        assert "[timed_out]" in await manager.status(job_id)
        assert job.returncode != 0
        assert not manager.has_running()
        logs = await manager.logs(job_id)
        assert "timed_out" in logs
    finally:
        await manager.close()


@pytest.mark.asyncio
async def test_stop_racing_a_fast_exit_stays_consistent(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    try:
        command = f"{shlex.quote(sys.executable)} -u -c " + shlex.quote("print('bye')")
        started = await manager.start(command, name="racer")
        job_id = started.split()[1]
        stopped, status_text = await asyncio.gather(manager.stop(job_id), manager.status(job_id))
        final = await manager.status(job_id)
        for line in (stopped, status_text, final):
            assert any(
                f"[{state}]" in line for state in ("completed", "failed", "stopped", "stopping")
            )
        async with asyncio.timeout(5):
            while manager.has_running():
                await asyncio.sleep(0.02)
        job = manager._jobs[job_id]
        assert job.returncode is not None
        assert job.finished_at is not None
        assert job.process._transport.is_closing()
    finally:
        await manager.close()


@pytest.mark.asyncio
async def test_input_after_process_death_reports_clean_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = _manager(tmp_path)
    try:
        command = f"{shlex.quote(sys.executable)} -u -c " + shlex.quote("print('alive')")
        started = await manager.start(command, name="dying")
        job_id = started.split()[1]
        async with asyncio.timeout(5):
            while "completed" not in await manager.status(job_id):
                await asyncio.sleep(0.02)

        # Simulate the race window: state still says running but the pipe died.
        job = manager._jobs[job_id]
        job.state = "running"

        def reset(_data: bytes) -> None:
            raise ConnectionResetError()

        monkeypatch.setattr(job.process.stdin, "write", reset)
        with pytest.raises(RuntimeError, match="not accepting input"):
            await manager.input(job_id, "too late")
    finally:
        await manager.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal", [False, True])
async def test_concurrent_launches_preserve_capacity_and_unique_names(
    tmp_path: Path, terminal: bool
) -> None:
    manager = _manager(tmp_path, max_jobs=8 if terminal else 1)
    try:
        results = await asyncio.gather(
            *(
                manager.open_terminal("same", shell="/bin/sh")
                if terminal else manager.start("sleep 30")
                for _ in range(2)
            ),
            return_exceptions=True,
        )
        assert sum(isinstance(result, str) for result in results) == 1
        failures = [result for result in results if isinstance(result, Exception)]
        assert len(failures) == 1
        assert ("already exists" if terminal else "job limit reached") in str(failures[0])
        assert len(manager._jobs) == 1
    finally:
        await manager.close()


@pytest.mark.asyncio
async def test_terminal_exit_marker_waits_for_complete_line(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    job = BackgroundJob(id="test", name="test", command="test", process=None)  # type: ignore[arg-type]
    waiting = asyncio.create_task(
        manager._wait_for_terminal_marker(job, cursor=0, marker="MARKER", timeout=1)
    )
    manager._append(job, "stdout", "ready\nMARKER:")
    await asyncio.sleep(0)
    assert not waiting.done()
    manager._append(job, "stdout", "1")
    await asyncio.sleep(0)
    assert not waiting.done()
    manager._append(job, "stdout", "2\n")
    assert await waiting == ("ready\n", 12)


@pytest.mark.asyncio
async def test_terminal_wait_bounds_noisy_output(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    job = BackgroundJob(id="test", name="test", command="test", process=None)  # type: ignore[arg-type]
    waiting = asyncio.create_task(
        manager._wait_for_terminal_marker(job, cursor=0, marker="MARKER", timeout=1)
    )
    for _ in range(40):
        manager._append(job, "stdout", "x" * 4000)
        await asyncio.sleep(0)
    manager._append(job, "stdout", "tail\nMARKER:0\n")
    output, returncode = await waiting
    assert returncode == 0
    assert output.startswith("… earlier terminal output truncated …")
    assert output.endswith("tail\n")
    assert len(output) < 65_000


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout", [0, -1, float("nan")])
async def test_invalid_process_timeouts_are_rejected(tmp_path: Path, timeout: float) -> None:
    manager = _manager(tmp_path)
    try:
        with pytest.raises(ValueError, match="timeout must be positive"):
            await manager.start("sleep 30", timeout=timeout)
        with pytest.raises(ValueError, match="timeout must be positive"):
            await manager.open_terminal("invalid", shell="/bin/sh", timeout=timeout)
        assert not manager._jobs
        await manager.open_terminal("valid", shell="/bin/sh")
        with pytest.raises(ValueError, match="timeout must be positive"):
            await manager.terminal_run("valid", "touch unexpected.txt", timeout=timeout)
        assert not (tmp_path / "unexpected.txt").exists()
    finally:
        await manager.close()


@pytest.mark.asyncio
async def test_durable_log_failure_does_not_stop_draining_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = RuntimeStateStore(tmp_path / "session")
    manager = _manager(tmp_path, runtime=runtime)
    original_open = Path.open
    events: list[tuple] = []
    manager.set_lifecycle_handler(lambda *args: events.append(args))

    def fail_log_append(path: Path, mode="r", *args, **kwargs):
        if path.parent == runtime.process_log_dir and mode == "a":
            raise OSError("disk full")
        return original_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", fail_log_append)
    command = f"{shlex.quote(sys.executable)} -u -c " + shlex.quote(
        "print('x' * 200000); print('finished-marker')"
    )
    try:
        started = await manager.start(command)
        job = manager._jobs[started.split()[1]]
        async with asyncio.timeout(3):
            while job.state == "running":
                await asyncio.sleep(0.01)
        assert job.state == "completed"
        assert job.log_path is None
        assert any("logging disabled" in event[2] for event in events)
        assert any("finished-marker" in event.text for event in job.events)
    finally:
        await manager.close()


@pytest.mark.asyncio
async def test_large_event_log_pages_advance_live_and_after_restart(tmp_path: Path) -> None:
    runtime = RuntimeStateStore(tmp_path / "session")
    manager = _manager(tmp_path, runtime=runtime)
    log_path = runtime.process_log_dir / "test.jsonl"
    job = BackgroundJob(
        id="test", name="test", command="test", process=None, log_path=log_path,  # type: ignore[arg-type]
    )
    runtime.register_job(
        job_id=job.id, name=job.name, command=job.command, pid=os.getpid(),
        timeout_seconds=5, log_path=log_path,
    )
    runtime.update_job(job.id, "completed", returncode=0)
    manager._jobs[job.id] = job
    manager._append(job, "stdout", "x" * 4000)
    manager._append(job, "stdout", "tail\n")
    for durable in (False, True):
        if durable:
            manager._jobs.clear()
        page = await manager.logs(job.id, max_chars=1000)
        assert "event truncated" in page
        assert "next_cursor=1" in page
        assert len(page.split("\n\n", 1)[0]) <= 1000
        assert "tail" in await manager.logs(job.id, cursor=1, max_chars=1000)
        assert "x" * 4000 in await manager.logs(job.id, max_chars=8000)


def test_single_oversized_event_retains_its_tail(tmp_path: Path) -> None:
    manager = _manager(tmp_path, max_buffer_chars=300)
    job = BackgroundJob(id="test", name="test", command="test", process=None)  # type: ignore[arg-type]
    manager._append(job, "stdout", "x" * 4000 + "tail-marker")
    assert job.event_chars == 300
    assert len(job.events) == 1
    assert job.events[0].text.endswith("tail-marker")
    assert "output truncated" in job.events[0].text


@pytest.mark.asyncio
@pytest.mark.parametrize("close_all", [False, True])
async def test_stopping_survives_runtime_storage_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, close_all: bool
) -> None:
    runtime = RuntimeStateStore(tmp_path / "session")
    manager = _manager(tmp_path, runtime=runtime)
    started = await manager.start("sleep 30")
    job = manager._jobs[started.split()[1]]

    def fail_update(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("database is unavailable")

    monkeypatch.setattr(runtime, "update_job", fail_update)
    try:
        if close_all:
            await manager.close()
        else:
            assert "[stopped]" in await manager.stop(job.id)
        assert job.process.returncode is not None
        assert not manager.has_running()
    finally:
        await manager.close()


@pytest.mark.asyncio
async def test_process_tools_scrubs_secrets_and_rotates_off_event_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    from noah_code import credentials

    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    monkeypatch.setattr(credentials, "_HYDRATED_ENV_VARS", set())
    credentials.store_provider_api_key("openai", "openai-secret")
    monkeypatch.setenv("NOAH_CODE_SERVER_TOKEN", "server-secret")
    monkeypatch.setenv("PUBLIC_ENV_VAR", "public-value")

    runtime = RuntimeStateStore(tmp_path / "session")
    manager = _manager(tmp_path, runtime=runtime, max_log_bytes=1_500)
    rotation_threads: list[threading.Thread] = []
    real_cap = manager._cap_durable_log

    def spy_cap(job: BackgroundJob) -> None:
        rotation_threads.append(threading.current_thread())
        real_cap(job)

    monkeypatch.setattr(manager, "_cap_durable_log", spy_cap)
    loop_thread = threading.current_thread()
    try:
        cmd = f"{shlex.quote(sys.executable)} -u -c " + shlex.quote(
            "import os; "
            "print('ENV:' + str(os.environ.get('NOAH_CODE_SERVER_TOKEN')) + ':' "
            "+ str(os.environ.get('OPENAI_API_KEY')) + ':' "
            "+ str(os.environ.get('PUBLIC_ENV_VAR'))); "
            "[print('pad-' + 'z' * 80) for _ in range(30)]"
        )
        started = await manager.start(cmd, name="check-scrub")
        job_id = started.split()[1]
        async with asyncio.timeout(5):
            while "completed" not in await manager.status(job_id):
                await asyncio.sleep(0.02)
        logs = await manager.logs(job_id, cursor=0)
        assert "ENV:None:None:public-value" in logs
        assert rotation_threads
        assert all(t is not loop_thread for t in rotation_threads)
    finally:
        await manager.close()


@pytest.mark.skipif(os.name == "nt", reason="process groups are POSIX-only")
@pytest.mark.asyncio
async def test_terminate_uses_actual_pgid_and_skips_exited_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = _manager(tmp_path)
    signaled: list[tuple[int, int]] = []
    real_killpg = os.killpg

    def spy_killpg(pgid: int, sig: int) -> None:
        signaled.append((pgid, int(sig)))
        real_killpg(pgid, sig)

    monkeypatch.setattr(os, "killpg", spy_killpg)
    try:
        started = await manager.start("sleep 30", name="sleeper")
        job_id = started.split()[1]
        job = manager._jobs[job_id]
        expected_pgid = os.getpgid(job.process.pid)
        await manager.stop(job_id)
        assert signaled
        assert signaled[0][0] == expected_pgid

        signaled.clear()
        await manager._terminate(job)
        assert signaled == []
    finally:
        await manager.close()


@pytest.mark.asyncio
async def test_terminal_run_routes_overflow_through_tool_output_store(tmp_path: Path) -> None:
    import re

    workspace = Workspace(tmp_path.resolve())
    engine = PermissionEngine(DEFAULT_PERMISSION_RULES, auto_approve=False)
    journal = SnapshotJournal()
    journal.begin_turn()
    ws = WorkspaceTools(
        workspace,
        ShellTools(cwd=str(tmp_path)),
        engine,
        ApprovalBroker(engine, handler=_approve_once),
        journal,
        output_store_root=tmp_path / "tool-outputs",
    )
    manager = ProcessTools(ws, max_runtime_seconds=10, stop_grace_seconds=0.2)
    try:
        await manager.open_terminal("noisy", shell="/bin/sh")
        cmd = (
            f"{shlex.quote(sys.executable)} -c "
            + shlex.quote("for i in range(1, 501): print(f'row-{i:04d} ' + 'x' * 80)")
        )
        output = await manager.terminal_run("noisy", cmd, timeout=10.0)
        assert "terminal noisy · exit=0" in output
        assert "full output id=" in output
        assert "self.ws.read_output" in output
        match = re.search(r"full output id=([0-9a-f]{20})", output)
        assert match is not None
        recalled = await ws.read_output(match.group(1), lines=(250, 252))
        assert "row-0250" in recalled
        assert "row-0252" in recalled
    finally:
        await manager.close()
        await ws.close()


async def test_summary_prioritizes_live_jobs_without_ticking_in_prompt(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    active = BackgroundJob("live", "dev server", "serve", process=None)  # type: ignore[arg-type]
    manager._jobs[active.id] = active
    for index in range(6):
        job = BackgroundJob(
            f"done-{index}", "check", "test", process=None,  # type: ignore[arg-type]
            state="completed", returncode=0, finished_at=float(index + 1),
        )
        manager._jobs[job.id] = job

    summary = manager.summary()
    assert "live [running]" in summary and "done-5" in summary
    assert "done-0" not in summary
    active.started_at -= 60
    assert manager.summary() == summary
    assert (await manager.status(active.id)).startswith("live [running] dev server · ")
    active.state = "failed"
    active.returncode = 1
    active.finished_at = active.started_at + 60
    assert "live [failed] dev server exit=1" in manager.summary()
