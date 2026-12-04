"""Tests for stdlib daemon paths, security primitives, DaemonConfig, and NoahDaemon lifecycle."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import shutil
import signal
import socket
import stat
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from noah_code import __version__
from noah_code.config import (
    ConfigError,
    DaemonConfig,
    NoahCodeConfig,
    UpdateConfig,
    UpdatesConfig,
    load_config,
)
from noah_code.daemon import (
    EXIT_ALREADY_RUNNING,
    EXIT_OK,
    NoahDaemon,
    _scrub_transient_process_env,
    build_neutral_daemon_config,
    main,
)
from noah_code.daemon_paths import (
    DAEMON_PROTOCOL_VERSION,
    MAX_UNIX_SOCKET_PATH_BYTES,
    DaemonLockError,
    DaemonMeta,
    DaemonPaths,
    acquire_alive_lock,
    acquire_spawn_lock,
    ensure_secure_runtime_dir,
    generate_daemon_token,
    is_daemon_lock_held,
    peer_uid_from_socket,
    read_daemon_meta,
    read_daemon_token,
    resolve_daemon_paths,
    rotate_daemon_log,
    sanitized_daemon_env,
    write_daemon_meta,
    write_daemon_token,
)

# ---------------------------------------------------------------------------
# 1. Stdlib-only import guard
# ---------------------------------------------------------------------------


def test_daemon_paths_is_strictly_stdlib_only() -> None:
    forbidden = (
        "pydantic",
        "httpx",
        "nooa",
        "litellm",
        "textual",
        "rich",
        "click",
        "tomlkit",
        "yaml",
        "asyncio",
        "ctypes",
        "noah_code.config",
        "noah_code.service",
        "noah_code.host",
        "noah_code.agent",
        "noah_code.daemon",
    )
    script = (
        "import json, sys, noah_code.daemon_paths as dp; "
        f"forbidden = {forbidden!r}; "
        "loaded = [m for m in forbidden if m in sys.modules]; "
        "print(json.dumps({'loaded': loaded, 'proto': dp.DAEMON_PROTOCOL_VERSION}))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["proto"] == DAEMON_PROTOCOL_VERSION
    assert payload["loaded"] == [], f"daemon_paths eagerly imported forbidden modules: {payload['loaded']}"


# ---------------------------------------------------------------------------
# 2. Path resolution, macOS sun_path guard, symlink & UID validation
# ---------------------------------------------------------------------------


def test_resolve_daemon_paths_precedence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    explicit = tmp_path / "explicit"
    env_primary = tmp_path / "env1"
    env_secondary = tmp_path / "env2"
    xdg_rt = tmp_path / "xdg-rt"
    xdg_state = tmp_path / "xdg-state"
    fake_home = tmp_path / "home"

    full_env = {
        "NOAH_DAEMON_DIR": str(env_primary),
        "NOAH_CODE_DAEMON_DIR": str(env_secondary),
        "XDG_RUNTIME_DIR": str(xdg_rt),
        "XDG_STATE_HOME": str(xdg_state),
        "HOME": str(fake_home),
    }
    assert resolve_daemon_paths(explicit, env=full_env).runtime_dir == explicit
    assert resolve_daemon_paths(env=full_env).runtime_dir == env_primary

    env_no_primary = {k: v for k, v in full_env.items() if k != "NOAH_DAEMON_DIR"}
    assert resolve_daemon_paths(env=env_no_primary).runtime_dir == env_secondary

    env_xdg_rt = {
        "XDG_RUNTIME_DIR": str(xdg_rt),
        "XDG_STATE_HOME": str(xdg_state),
        "HOME": str(fake_home),
    }
    assert resolve_daemon_paths(env=env_xdg_rt).runtime_dir == xdg_rt / "noah-code"

    monkeypatch.setattr("noah_code.daemon_paths.sys.platform", "darwin")
    env_xdg_state = {"XDG_STATE_HOME": str(xdg_state), "HOME": str(fake_home)}
    assert resolve_daemon_paths(env=env_xdg_state).runtime_dir == xdg_state / "noah-code" / "run"

    env_home_only = {"HOME": str(fake_home)}
    assert (
        resolve_daemon_paths(env=env_home_only).runtime_dir
        == fake_home / ".local" / "state" / "noah-code" / "run"
    )


def test_resolve_daemon_paths_linux_run_user_uid_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    uid = os.getuid()
    monkeypatch.setattr("noah_code.daemon_paths.sys.platform", "linux")
    real_lstat = os.lstat

    def owned_lstat(path: os.PathLike[str] | str) -> os.stat_result:
        if str(path) == f"/run/user/{uid}":
            return SimpleNamespace(st_mode=stat.S_IFDIR | 0o700, st_uid=uid)  # type: ignore[return-value]
        return real_lstat(path)

    monkeypatch.setattr("noah_code.daemon_paths.os.lstat", owned_lstat)
    resolved = resolve_daemon_paths(env={"XDG_STATE_HOME": str(tmp_path / "state")})
    assert resolved.runtime_dir == Path(f"/run/user/{uid}/noah-code")

    def other_uid_lstat(path: os.PathLike[str] | str) -> os.stat_result:
        if str(path) == f"/run/user/{uid}":
            return SimpleNamespace(st_mode=stat.S_IFDIR | 0o700, st_uid=uid + 999)  # type: ignore[return-value]
        return real_lstat(path)

    monkeypatch.setattr("noah_code.daemon_paths.os.lstat", other_uid_lstat)
    fallback = resolve_daemon_paths(env={"XDG_STATE_HOME": str(tmp_path / "state")})
    assert fallback.runtime_dir == tmp_path / "state" / "noah-code" / "run"


def test_long_path_sun_path_fallback_and_symlink_rejection(tmp_path: Path) -> None:
    # Short runtime dir keeps socket inside runtime_dir.
    short_dir = Path("/tmp") / f"noah-short-{os.getpid()}"
    try:
        short_paths = resolve_daemon_paths(short_dir)
        assert short_paths.socket_path == short_dir / "daemon.sock"
        assert len(os.fsencode(short_paths.socket_path)) < MAX_UNIX_SOCKET_PATH_BYTES
    finally:
        shutil.rmtree(short_dir, ignore_errors=True)

    # Long runtime dir (>= 96 bytes for daemon.sock) redirects to /tmp/noah-<uid>-<sha256[:12]>/d.sock
    long_dir = tmp_path / ("nested_directory_" * 6) / "run"
    assert len(os.fsencode(long_dir / "daemon.sock")) >= MAX_UNIX_SOCKET_PATH_BYTES

    digest = hashlib.sha256(os.fsencode(long_dir)).hexdigest()[:12]
    expected_fallback_dir = Path("/tmp") / f"noah-{os.getuid()}-{digest}"
    try:
        paths = resolve_daemon_paths(long_dir)
        assert paths.runtime_dir == long_dir
        assert paths.socket_path == expected_fallback_dir / "d.sock"
        assert len(os.fsencode(paths.socket_path)) < MAX_UNIX_SOCKET_PATH_BYTES

        # Creating a symlink at the fallback directory must be rejected.
        decoy = tmp_path / "decoy"
        decoy.mkdir()
        os.symlink(decoy, expected_fallback_dir)
        with pytest.raises(PermissionError, match="symlink"):
            resolve_daemon_paths(long_dir)
        with pytest.raises(PermissionError, match="symlink"):
            ensure_secure_runtime_dir(expected_fallback_dir)
    finally:
        if expected_fallback_dir.is_symlink():
            expected_fallback_dir.unlink(missing_ok=True)
        else:
            shutil.rmtree(expected_fallback_dir, ignore_errors=True)


def test_ensure_secure_runtime_dir_perms_symlink_and_uid_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    loose = tmp_path / "loose"
    loose.mkdir(mode=0o755)
    os.chmod(loose, 0o755)
    secured = ensure_secure_runtime_dir(loose)
    assert secured == loose
    assert stat.S_IMODE(loose.stat().st_mode) == 0o700

    # Reject symlink runtime dir (both live and dangling symlinks).
    sym = tmp_path / "sym-run"
    os.symlink(loose, sym)
    with pytest.raises(PermissionError, match="symlink"):
        ensure_secure_runtime_dir(sym)
    with pytest.raises(PermissionError, match="symlink"):
        resolve_daemon_paths(sym)

    dangling = tmp_path / "dangling-run"
    os.symlink(tmp_path / "does-not-exist", dangling)
    with pytest.raises(PermissionError, match="symlink"):
        ensure_secure_runtime_dir(dangling)
    with pytest.raises(PermissionError, match="symlink"):
        resolve_daemon_paths(dangling)

    # Reject regular file at runtime dir.
    reg = tmp_path / "not-a-dir"
    reg.write_text("x")
    with pytest.raises(PermissionError, match="not a directory"):
        ensure_secure_runtime_dir(reg)

    # Reject directory owned by a different UID.
    wrong_uid_dir = tmp_path / "other-owner"
    wrong_uid_dir.mkdir(mode=0o700)
    real_lstat = os.lstat

    def fake_lstat(path: os.PathLike[str] | str) -> os.stat_result:
        st = real_lstat(path)
        if Path(path) == wrong_uid_dir:
            return SimpleNamespace(st_mode=st.st_mode, st_uid=os.getuid() + 1)  # type: ignore[return-value]
        return st

    monkeypatch.setattr("noah_code.daemon_paths.os.lstat", fake_lstat)
    with pytest.raises(PermissionError, match="owned by uid"):
        ensure_secure_runtime_dir(wrong_uid_dir)


# ---------------------------------------------------------------------------
# 3. Atomic 0600 helpers & log rotation
# ---------------------------------------------------------------------------


def test_atomic_token_and_meta_helpers_permissions_and_roundtrip(tmp_path: Path) -> None:
    paths = resolve_daemon_paths(tmp_path / "run")
    assert read_daemon_token(paths) is None
    assert read_daemon_meta(paths) is None

    token = generate_daemon_token()
    assert len(token) == 48
    assert token.isascii()
    assert not any(c.isspace() for c in token)
    assert token != generate_daemon_token()

    written_token = write_daemon_token(paths, token)
    assert written_token == paths.token_path
    assert stat.S_IMODE(paths.runtime_dir.stat().st_mode) == 0o700
    assert stat.S_IMODE(paths.token_path.stat().st_mode) == 0o600
    assert read_daemon_token(paths) == token
    assert read_daemon_token(paths.token_path) == token

    meta = DaemonMeta(
        pid=os.getpid(),
        version=__version__,
        protocol_version=DAEMON_PROTOCOL_VERSION,
        started_at=1_700_000_000.5,
        socket_path=str(paths.socket_path),
        python=sys.executable,
        idle_timeout_seconds=1200.0,
    )
    written_meta = write_daemon_meta(paths, meta)
    assert written_meta == paths.meta_path
    assert stat.S_IMODE(paths.meta_path.stat().st_mode) == 0o600
    assert token not in paths.meta_path.read_text()
    assert read_daemon_meta(paths) == meta
    assert read_daemon_meta(paths.meta_path) == meta

    # Corrupt metadata returns None instead of crashing.
    paths.meta_path.write_text("{bad json")
    assert read_daemon_meta(paths) is None
    paths.meta_path.write_text(json.dumps({"pid": True}))
    assert read_daemon_meta(paths) is None

    # Invalid token format is rejected on write.
    with pytest.raises(ValueError, match="32 to 1024"):
        write_daemon_token(paths, "too-short")

    # Symlink control file is rejected on both read and write.
    target = tmp_path / "target.txt"
    target.write_text("secret")
    sym_token = paths.runtime_dir / "sym.token"
    os.symlink(target, sym_token)
    with pytest.raises(PermissionError, match="symlink"):
        read_daemon_token(sym_token)
    with pytest.raises(PermissionError, match="symlink"):
        write_daemon_token(sym_token, token)


def test_rotate_daemon_log_preserves_inode_and_permissions(tmp_path: Path) -> None:
    paths = resolve_daemon_paths(tmp_path / "run")
    ensure_secure_runtime_dir(paths.runtime_dir)

    assert rotate_daemon_log(paths, max_bytes=1024) is False

    paths.log_path.write_bytes(b"a" * 512)
    os.chmod(paths.log_path, 0o644)
    assert rotate_daemon_log(paths, max_bytes=1024) is False
    assert stat.S_IMODE(paths.log_path.stat().st_mode) == 0o600

    # Grow past max_bytes and rotate while holding an O_APPEND writer.
    inode_before = paths.log_path.stat().st_ino
    with paths.log_path.open("ab") as appender:
        appender.write(b"x" * 2048 + b"TAIL_MARKER\n")
        appender.flush()
        assert rotate_daemon_log(paths, max_bytes=1024) is True
        assert paths.log_path.stat().st_ino == inode_before
        assert paths.log_path.stat().st_size == 0
        assert stat.S_IMODE(paths.log_path.stat().st_mode) == 0o600

        backup = paths.log_path.with_name("daemon.log.1")
        assert backup.is_file()
        assert stat.S_IMODE(backup.stat().st_mode) == 0o600
        assert b"TAIL_MARKER" in backup.read_bytes()

        appender.write(b"post-rotate\n")
        appender.flush()
    assert paths.log_path.read_bytes() == b"post-rotate\n"


# ---------------------------------------------------------------------------
# 4. peer_uid_from_socket
# ---------------------------------------------------------------------------


def test_peer_uid_from_socket_real_unix_socketpair(monkeypatch: pytest.MonkeyPatch) -> None:
    a, b = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        expected_uid = os.getuid()
        assert peer_uid_from_socket(a) == expected_uid
        assert peer_uid_from_socket(b) == expected_uid

        if sys.platform == "darwin":
            # Force LOCAL_PEERCRED getsockopt failure to verify libc.getpeereid fallback.
            class _SocketFallbackProxy:
                family = socket.AF_UNIX

                def fileno(self) -> int:
                    return a.fileno()

                def getsockopt(self, *_args: object) -> bytes:
                    raise OSError("LOCAL_PEERCRED unavailable")

            assert peer_uid_from_socket(_SocketFallbackProxy()) == expected_uid  # type: ignore[arg-type]
    finally:
        a.close()
        b.close()

    # Closed socket returns None cleanly.
    assert peer_uid_from_socket(a) is None

    # Verify Linux SO_PEERCRED unpacking branch cleanly.
    monkeypatch.setattr("noah_code.daemon_paths.sys.platform", "linux")

    class _FakeLinuxSock:
        family = socket.AF_UNIX

        def fileno(self) -> int:
            return 3

        def getsockopt(self, level: int, optname: int, buflen: int) -> bytes:
            assert level == socket.SOL_SOCKET
            assert buflen == struct.calcsize("=iII")
            return struct.pack("=iII", 9999, 1042, 1042)

    assert peer_uid_from_socket(_FakeLinuxSock()) == 1042  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 5. spawn.lock & alive.lock contention
# ---------------------------------------------------------------------------


def test_alive_lock_and_spawn_lock_contention(tmp_path: Path) -> None:
    paths = resolve_daemon_paths(tmp_path / "run")
    assert is_daemon_lock_held(paths.alive_lock_path) is False
    assert not paths.alive_lock_path.exists()

    with acquire_alive_lock(paths) as lock:
        assert lock.locked is True
        assert os.get_inheritable(lock.fileno()) is False
        assert stat.S_IMODE(paths.alive_lock_path.stat().st_mode) == 0o600
        assert is_daemon_lock_held(paths.alive_lock_path) is True
        assert is_daemon_lock_held(paths) is True

        with pytest.raises(DaemonLockError):
            acquire_alive_lock(paths)

    assert lock.locked is False
    assert is_daemon_lock_held(paths.alive_lock_path) is False

    # spawn.lock non-blocking, timeout, and blocking handoff across threads.
    with acquire_spawn_lock(paths) as s_lock:
        assert stat.S_IMODE(paths.spawn_lock_path.stat().st_mode) == 0o600
        assert is_daemon_lock_held(paths.spawn_lock_path) is True
        with pytest.raises(DaemonLockError):
            acquire_spawn_lock(paths, blocking=False)
        with pytest.raises(DaemonLockError):
            acquire_spawn_lock(paths, blocking=True, timeout=0.05)

        released_at: list[float] = []
        acquired_at: list[float] = []

        def _waiter() -> None:
            with acquire_spawn_lock(paths, blocking=True, timeout=2.0):
                acquired_at.append(time.monotonic())

        worker = threading.Thread(target=_waiter)
        worker.start()
        time.sleep(0.05)
        released_at.append(time.monotonic())
        s_lock.release()
        worker.join(timeout=2.0)
        assert not worker.is_alive()
        assert len(acquired_at) == 1
        assert acquired_at[0] >= released_at[0] - 0.005


def test_alive_lock_cross_process_kernel_release(tmp_path: Path) -> None:
    paths = resolve_daemon_paths(tmp_path / "run")
    holder_script = (
        "import sys, time; "
        "from pathlib import Path; "
        "from noah_code.daemon_paths import acquire_alive_lock; "
        "lock = acquire_alive_lock(Path(sys.argv[1])); "
        "print('LOCKED', flush=True); "
        "time.sleep(30)"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", holder_script, str(paths.alive_lock_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdout is not None
        ready = proc.stdout.readline().strip()
        assert ready == "LOCKED", proc.stderr.read() if proc.stderr else ""
        assert is_daemon_lock_held(paths.alive_lock_path) is True
        with pytest.raises(DaemonLockError):
            acquire_alive_lock(paths)
    finally:
        proc.kill()
        proc.wait(timeout=5)

    # Kernel releases flock immediately upon SIGKILL.
    assert is_daemon_lock_held(paths.alive_lock_path) is False
    with acquire_alive_lock(paths):
        assert is_daemon_lock_held(paths.alive_lock_path) is True


# ---------------------------------------------------------------------------
# 6. sanitized_daemon_env
# ---------------------------------------------------------------------------


def test_sanitized_daemon_env_strips_transient_and_preserves_credentials() -> None:
    raw = {
        "HOME": "/Users/tester",
        "PATH": "/usr/bin:/bin",
        "XDG_RUNTIME_DIR": "/tmp/rt",
        "XDG_STATE_HOME": "/tmp/state",
        "NOAH_CODE_CONFIG": "/tmp/config.toml",
        "NOAH_DAEMON_DIR": "/tmp/daemon",
        "NOAH_DAEMON_IDLE_TIMEOUT": "600",
        "OPENAI_API_KEY": "sk-test-openai",
        "ANTHROPIC_API_KEY": "sk-ant-test",
        "NOAH_CODE_MODEL": "openai/gpt-5",
        "NOAH_CODE_MODE": "plan",
        "NOAH_CODE_AUTO": "1",
        "NOAH_CODE_YOLO": "1",
        "NOAH_LOCAL": "1",
        "NOAH_CODE_LOCAL": "true",
        "NOAH_CODE_UNSAFE_INPROCESS": "1",
    }
    cleaned = sanitized_daemon_env(raw)
    for stripped in (
        "NOAH_CODE_MODEL",
        "NOAH_CODE_MODE",
        "NOAH_CODE_AUTO",
        "NOAH_CODE_YOLO",
        "NOAH_LOCAL",
        "NOAH_CODE_LOCAL",
        "NOAH_CODE_UNSAFE_INPROCESS",
    ):
        assert stripped not in cleaned

    for kept in (
        "HOME",
        "PATH",
        "XDG_RUNTIME_DIR",
        "XDG_STATE_HOME",
        "NOAH_CODE_CONFIG",
        "NOAH_DAEMON_DIR",
        "NOAH_DAEMON_IDLE_TIMEOUT",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
    ):
        assert cleaned[kept] == raw[kept]


# ---------------------------------------------------------------------------
# 7. DaemonConfig & UpdatesConfig.check_enabled & NOAH_DAEMON_IDLE_TIMEOUT
# ---------------------------------------------------------------------------


def test_daemon_config_and_updates_check_enabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("NOAH_DAEMON_IDLE_TIMEOUT", raising=False)
    monkeypatch.delenv("NOAH_CODE_DAEMON_IDLE_TIMEOUT", raising=False)
    assert UpdatesConfig is UpdateConfig

    default_cfg = NoahCodeConfig()
    assert isinstance(default_cfg.daemon, DaemonConfig)
    assert default_cfg.daemon.enabled is True
    assert default_cfg.daemon.idle_timeout_seconds == 1200.0
    assert default_cfg.daemon.max_sessions == 16
    assert default_cfg.daemon.history_limit == 4096
    assert default_cfg.updates.check_enabled is True

    # User config overrides daemon & updates.check_enabled.
    user_cfg = tmp_path / "user-config.toml"
    user_cfg.write_text(
        "[daemon]\n"
        "enabled = false\n"
        "idle_timeout_seconds = 300\n"
        "max_sessions = 24\n"
        "history_limit = 2048\n"
        "\n"
        "[updates]\n"
        "check_enabled = false\n"
    )
    monkeypatch.setattr("noah_code.config._user_config_path", lambda: user_cfg)
    loaded = load_config(tmp_path)
    assert loaded.daemon.enabled is False
    assert loaded.daemon.idle_timeout_seconds == 300.0
    assert loaded.daemon.max_sessions == 24
    assert loaded.daemon.history_limit == 2048
    assert loaded.updates.check_enabled is False

    # Env NOAH_DAEMON_IDLE_TIMEOUT overrides user config (including "0" to disable).
    monkeypatch.setenv("NOAH_DAEMON_IDLE_TIMEOUT", "0")
    assert load_config(tmp_path).daemon.idle_timeout_seconds == 0.0
    monkeypatch.setenv("NOAH_DAEMON_IDLE_TIMEOUT", "42.5")
    assert load_config(tmp_path).daemon.idle_timeout_seconds == 42.5

    for bad in ("not-a-number", "-1", "nan", "inf"):
        monkeypatch.setenv("NOAH_DAEMON_IDLE_TIMEOUT", bad)
        with pytest.raises(ConfigError, match="NOAH_DAEMON_IDLE_TIMEOUT"):
            load_config(tmp_path)

    # Repository config must NOT be able to alter [daemon] or [updates].
    monkeypatch.delenv("NOAH_DAEMON_IDLE_TIMEOUT", raising=False)
    user_cfg.unlink()
    proj = tmp_path / ".noah-code"
    proj.mkdir()
    (proj / "config.toml").write_text(
        "[daemon]\n"
        "enabled = false\n"
        "idle_timeout_seconds = 1\n"
        "max_sessions = 64\n"
        "[updates]\n"
        "check_enabled = false\n"
    )
    repo_loaded = load_config(tmp_path)
    assert repo_loaded.daemon.enabled is True
    assert repo_loaded.daemon.idle_timeout_seconds == 1200.0
    assert repo_loaded.daemon.max_sessions == 16
    assert repo_loaded.updates.check_enabled is True


# ---------------------------------------------------------------------------
# 8. NoahDaemon lifecycle, neutral base config, pre-warm, watchdog & shutdown
# ---------------------------------------------------------------------------


class _FakeService:
    def __init__(self, workspace: Any, config: NoahCodeConfig, **_kwargs: Any) -> None:
        self.workspace = workspace
        self.config = config
        self.closed = False
        self.close_calls = 0
        self.stats: dict[str, Any] = {
            "active_turns": 0,
            "attached_clients": 0,
            "pending_interactions": 0,
            "session_count": 0,
            "last_activity_at": 0.0,
        }

    def daemon_stats(self) -> dict[str, Any]:
        return dict(self.stats)

    async def close(self) -> None:
        self.closed = True
        self.close_calls += 1


class _FakeEndpoint:
    def __init__(self, socket_path: Path) -> None:
        self.socket_path = socket_path
        self.closed = False
        self.close_calls = 0
        self.server: asyncio.Server | None = None

    async def bind(self) -> None:
        async def _noop(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            writer.close()
            await writer.wait_closed()

        self.server = await asyncio.start_unix_server(_noop, path=str(self.socket_path))

    async def close(self) -> None:
        self.closed = True
        self.close_calls += 1
        if self.server is not None:
            self.server.close()
            await self.server.wait_closed()


def _make_short_paths(tmp_path: Path, name: str = "run") -> DaemonPaths:
    paths = resolve_daemon_paths(tmp_path / name)
    return paths


async def test_daemon_start_neutral_config_prewarm_and_clean_shutdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = _make_short_paths(tmp_path)
    ensure_secure_runtime_dir(paths.runtime_dir)
    # Seed an oversized log to verify startup rotation.
    paths.log_path.write_bytes(b"L" * (5 * 1024 * 1024 + 128))

    # Even when user config requests yolo=True and auto_approve=True, daemon stays neutral.
    elevated = NoahCodeConfig(auto_approve=True, yolo=True, unsafe_inprocess_code_execution=True)

    timeline: list[str] = []
    prewarm_done = threading.Event()
    serve_calls: list[dict[str, Any]] = []
    endpoints: list[_FakeEndpoint] = []

    async def fake_serve_unix(
        service: Any,
        socket_path: Path,
        *,
        auth_token: str,
        verify_peer_uid: bool = True,
        on_shutdown: Any = None,
    ) -> _FakeEndpoint:
        timeline.append("bind")
        ep = _FakeEndpoint(socket_path)
        await ep.bind()
        endpoints.append(ep)
        serve_calls.append(
            {
                "service": service,
                "socket_path": socket_path,
                "auth_token": auth_token,
                "verify_peer_uid": verify_peer_uid,
                "on_shutdown": on_shutdown,
            }
        )
        return ep

    def fake_prewarm() -> None:
        timeline.append("prewarm")
        prewarm_done.set()

    cleanup_calls: list[bool] = []
    fake_agent_mod = SimpleNamespace(
        _cleanup_all_prewarm_pools=lambda: cleanup_calls.append(True)
    )
    monkeypatch.setitem(sys.modules, "noah_code.agent", fake_agent_mod)  # type: ignore[arg-type]

    daemon = NoahDaemon(
        paths,
        config=elevated,
        idle_timeout_seconds=0.0,
        prewarm=True,
        prewarm_fn=fake_prewarm,
        serve_unix_fn=fake_serve_unix,
        service_factory=_FakeService,
    )
    meta = await daemon.start()

    try:
        # Neutral non-elevated base config enforced.
        assert daemon.config is not None
        assert daemon.config.auto_approve is False
        assert daemon.config.yolo is False
        assert daemon.config.unsafe_inprocess_code_execution is False
        assert daemon.service is not None
        assert daemon.service.config.auto_approve is False
        assert daemon.service.config.yolo is False

        # Log was rotated on startup.
        assert paths.log_path.stat().st_size == 0

        # Lock, token, socket, and metadata all exist with strict 0600 permissions.
        assert is_daemon_lock_held(paths.alive_lock_path) is True
        assert stat.S_IMODE(paths.token_path.stat().st_mode) == 0o600
        assert stat.S_IMODE(paths.meta_path.stat().st_mode) == 0o600
        assert stat.S_IMODE(paths.socket_path.stat().st_mode) == 0o600
        assert read_daemon_token(paths) == daemon.token
        assert read_daemon_meta(paths) == meta
        assert meta.pid == os.getpid()
        assert meta.version == __version__
        assert meta.protocol_version == DAEMON_PROTOCOL_VERSION
        assert meta.socket_path == str(paths.socket_path)

        # serve_unix received exact contract arguments.
        assert len(serve_calls) == 1
        assert serve_calls[0]["auth_token"] == daemon.token
        assert serve_calls[0]["verify_peer_uid"] is True
        assert callable(serve_calls[0]["on_shutdown"])

        # Pre-warm runs AFTER bind without blocking start().
        assert daemon.prewarm_task is not None
        await asyncio.wait_for(daemon.prewarm_task, timeout=2.0)
        assert prewarm_done.is_set()
        assert timeline == ["bind", "prewarm"]

        # Watchdog is disabled when idle_timeout_seconds == 0.
        assert daemon.watchdog_task is None

        # A second daemon on the same paths fails with DaemonLockError without disturbing live files.
        second = NoahDaemon(
            paths,
            idle_timeout_seconds=0.0,
            prewarm=False,
            serve_unix_fn=fake_serve_unix,
            service_factory=_FakeService,
        )
        with pytest.raises(DaemonLockError):
            await second.start()
        assert paths.meta_path.exists()
        assert paths.socket_path.exists()
        assert read_daemon_token(paths) == daemon.token
    finally:
        await daemon.close()

    # Clean shutdown verified: listener stopped, service closed, prewarm pools cleaned,
    # daemon.sock & daemon.json unlinked, alive lock released.
    assert endpoints[0].closed is True
    assert daemon.service is None
    assert serve_calls[0]["service"].closed is True
    assert cleanup_calls == [True]
    assert not paths.socket_path.exists()
    assert not paths.meta_path.exists()
    assert is_daemon_lock_held(paths.alive_lock_path) is False
    # Cleanup fallback dir if sun_path fallback triggered.
    if paths.socket_path.parent != paths.runtime_dir:
        shutil.rmtree(paths.socket_path.parent, ignore_errors=True)


async def test_daemon_idle_watchdog_respects_activity_and_shuts_down(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = _make_short_paths(tmp_path, "idle")
    now = [1000.0]
    created_services: list[_FakeService] = []
    endpoints: list[_FakeEndpoint] = []

    def make_service(workspace: Any, config: NoahCodeConfig, **kwargs: Any) -> _FakeService:
        svc = _FakeService(workspace, config, **kwargs)
        svc.stats["last_activity_at"] = now[0]
        created_services.append(svc)
        return svc

    async def fake_serve_unix(
        service: Any,
        socket_path: Path,
        *,
        auth_token: str,
        verify_peer_uid: bool = True,
        on_shutdown: Any = None,
    ) -> _FakeEndpoint:
        ep = _FakeEndpoint(socket_path)
        await ep.bind()
        endpoints.append(ep)
        return ep

    cleanup_calls: list[bool] = []
    fake_agent_mod = SimpleNamespace(
        _cleanup_all_prewarm_pools=lambda: cleanup_calls.append(True)
    )
    monkeypatch.setitem(sys.modules, "noah_code.agent", fake_agent_mod)  # type: ignore[arg-type]

    daemon = NoahDaemon(
        paths,
        idle_timeout_seconds=10.0,
        watchdog_interval_seconds=0.02,
        prewarm=False,
        serve_unix_fn=fake_serve_unix,
        service_factory=make_service,
        clock=lambda: now[0],
    )
    serve_task = asyncio.create_task(daemon.serve_forever(install_signals=False))
    try:
        # Wait until started.
        for _ in range(100):
            if daemon.is_running:
                break
            await asyncio.sleep(0.01)
        assert daemon.is_running is True
        svc = created_services[0]

        # Advance past idle timeout while active_turns > 0: must stay alive.
        svc.stats["active_turns"] = 1
        now[0] = 1050.0
        await asyncio.sleep(0.08)
        assert not serve_task.done()

        # Advance while attached_clients > 0: must stay alive.
        svc.stats["active_turns"] = 0
        svc.stats["attached_clients"] = 1
        now[0] = 1100.0
        await asyncio.sleep(0.08)
        assert not serve_task.done()

        # Advance while pending_interactions > 0: must stay alive.
        svc.stats["attached_clients"] = 0
        svc.stats["pending_interactions"] = 1
        now[0] = 1150.0
        await asyncio.sleep(0.08)
        assert not serve_task.done()

        # All clear, but recent activity (< idle_timeout_seconds): must stay alive.
        svc.stats["pending_interactions"] = 0
        svc.stats["last_activity_at"] = 1145.0
        now[0] = 1150.0
        await asyncio.sleep(0.08)
        assert not serve_task.done()

        # Cross idle threshold -> watchdog triggers graceful shutdown.
        now[0] = 1155.0
        await asyncio.wait_for(serve_task, timeout=2.0)

        assert endpoints[0].closed is True
        assert svc.closed is True
        assert cleanup_calls == [True]
        assert not paths.socket_path.exists()
        assert not paths.meta_path.exists()
        assert is_daemon_lock_held(paths.alive_lock_path) is False
    finally:
        if not serve_task.done():
            await daemon.request_shutdown()
            await asyncio.wait_for(serve_task, timeout=2.0)
        if paths.socket_path.parent != paths.runtime_dir:
            shutil.rmtree(paths.socket_path.parent, ignore_errors=True)


async def test_daemon_graceful_shutdown_via_on_shutdown_and_sigterm(tmp_path: Path) -> None:
    # 1. Shutdown triggered by serve_unix on_shutdown callback.
    paths1 = _make_short_paths(tmp_path, "cb")
    captured_on_shutdown: list[Any] = []

    async def fake_serve_unix(
        service: Any,
        socket_path: Path,
        *,
        auth_token: str,
        verify_peer_uid: bool = True,
        on_shutdown: Any = None,
    ) -> _FakeEndpoint:
        captured_on_shutdown.append(on_shutdown)
        ep = _FakeEndpoint(socket_path)
        await ep.bind()
        return ep

    daemon1 = NoahDaemon(
        paths1,
        idle_timeout_seconds=0.0,
        prewarm=False,
        serve_unix_fn=fake_serve_unix,
        service_factory=_FakeService,
    )
    task1 = asyncio.create_task(daemon1.serve_forever(install_signals=False))
    try:
        for _ in range(100):
            if daemon1.is_running:
                break
            await asyncio.sleep(0.01)
        assert len(captured_on_shutdown) == 1
        await captured_on_shutdown[0]()
        await asyncio.wait_for(task1, timeout=2.0)
        assert not paths1.socket_path.exists()
        assert not paths1.meta_path.exists()
        assert is_daemon_lock_held(paths1.alive_lock_path) is False
    finally:
        if paths1.socket_path.parent != paths1.runtime_dir:
            shutil.rmtree(paths1.socket_path.parent, ignore_errors=True)

    # 2. Shutdown triggered via real SIGTERM signal handler on event loop.
    paths2 = _make_short_paths(tmp_path, "sig")
    daemon2 = NoahDaemon(
        paths2,
        idle_timeout_seconds=0.0,
        prewarm=False,
        serve_unix_fn=fake_serve_unix,
        service_factory=_FakeService,
    )
    task2 = asyncio.create_task(daemon2.serve_forever(install_signals=True))
    try:
        for _ in range(100):
            if daemon2.is_running:
                break
            await asyncio.sleep(0.01)
        os.kill(os.getpid(), signal.SIGTERM)
        await asyncio.wait_for(task2, timeout=2.0)
        assert not paths2.socket_path.exists()
        assert not paths2.meta_path.exists()
        assert is_daemon_lock_held(paths2.alive_lock_path) is False
    finally:
        if paths2.socket_path.parent != paths2.runtime_dir:
            shutil.rmtree(paths2.socket_path.parent, ignore_errors=True)


async def test_daemon_start_failure_rolls_back_lock_and_files(tmp_path: Path) -> None:
    paths = _make_short_paths(tmp_path, "rollback")

    async def failing_serve_unix(
        service: Any,
        socket_path: Path,
        *,
        auth_token: str,
        verify_peer_uid: bool = True,
        on_shutdown: Any = None,
    ) -> _FakeEndpoint:
        raise OSError("simulated bind failure")

    daemon = NoahDaemon(
        paths,
        idle_timeout_seconds=0.0,
        prewarm=False,
        serve_unix_fn=failing_serve_unix,
        service_factory=_FakeService,
    )
    with pytest.raises(OSError, match="simulated bind failure"):
        await daemon.start()

    assert is_daemon_lock_held(paths.alive_lock_path) is False
    assert not paths.meta_path.exists()
    assert not paths.socket_path.exists()
    if paths.socket_path.parent != paths.runtime_dir:
        shutil.rmtree(paths.socket_path.parent, ignore_errors=True)


def test_build_neutral_daemon_config_and_cli_entrypoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = build_neutral_daemon_config(
        tmp_path,
        base_config=NoahCodeConfig(auto_approve=True, yolo=True, mode="plan"),
        idle_timeout_seconds=90.0,
        max_sessions=12,
        history_limit=2000,
    )
    assert cfg.auto_approve is False
    assert cfg.yolo is False
    assert cfg.unsafe_inprocess_code_execution is False
    assert cfg.mode == "build"
    assert cfg.daemon.idle_timeout_seconds == 90.0
    assert cfg.daemon.max_sessions == 12
    assert cfg.daemon.history_limit == 2000

    # Scrubbing transient process env removes per-invocation overrides only.
    monkeypatch.setenv("NOAH_CODE_YOLO", "1")
    monkeypatch.setenv("NOAH_CODE_MODEL", "openai/gpt-5")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-keep")
    _scrub_transient_process_env()
    assert "NOAH_CODE_YOLO" not in os.environ
    assert "NOAH_CODE_MODEL" not in os.environ
    assert os.environ.get("OPENAI_API_KEY") == "sk-keep"

    # CLI main() returns EXIT_ALREADY_RUNNING when daemon.alive.lock is already held.
    paths = _make_short_paths(tmp_path, "cli-lock")
    with acquire_alive_lock(paths):
        rc = main(["--runtime-dir", str(paths.runtime_dir), "--no-prewarm"])
        assert rc == EXIT_ALREADY_RUNNING

    # CLI main() returns EXIT_OK on graceful serve_forever completion.
    async def _immediate_serve(self: NoahDaemon, *, install_signals: bool = True) -> None:
        return None

    monkeypatch.setattr(NoahDaemon, "serve_forever", _immediate_serve)
    assert main(["--runtime-dir", str(paths.runtime_dir), "--idle-timeout", "0", "--no-prewarm"]) == EXIT_OK

    # `python -m noah_code.daemon --help` runs cleanly in a fresh subprocess.
    proc = subprocess.run(
        [sys.executable, "-m", "noah_code.daemon", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "--runtime-dir" in proc.stdout
    assert "--idle-timeout" in proc.stdout


def test_idle_elapsed_supports_wall_clock_and_monotonic_timestamps(tmp_path: Path) -> None:
    paths = _make_short_paths(tmp_path, "clocks")
    daemon = NoahDaemon(paths, idle_timeout_seconds=60.0, prewarm=False)
    epoch_elapsed = daemon._idle_elapsed_seconds(time.time() - 25.0)
    assert 24.0 <= epoch_elapsed <= 30.0
    mono_elapsed = daemon._idle_elapsed_seconds(max(1.0, time.monotonic() - 12.0))
    assert 11.0 <= mono_elapsed <= 17.0


def test_daemon_shutdown_does_not_block_asyncio_run_on_slow_prewarm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Slow/blocked prewarm must run on a daemon thread so asyncio.run() exits immediately."""
    from noah_code.daemon import _prewarm_agent_runtime

    paths = _make_short_paths(tmp_path, "slowpw")
    prewarm_started = threading.Event()
    release_prewarm = threading.Event()

    async def fake_serve_unix(
        service: Any,
        socket_path: Path,
        *,
        auth_token: str,
        verify_peer_uid: bool = True,
        on_shutdown: Any = None,
    ) -> _FakeEndpoint:
        _ = (service, auth_token, verify_peer_uid, on_shutdown)
        ep = _FakeEndpoint(socket_path)
        await ep.bind()
        return ep

    def slow_prewarm() -> None:
        prewarm_started.set()
        release_prewarm.wait(timeout=10.0)

    daemon = NoahDaemon(
        paths,
        config=NoahCodeConfig(),
        idle_timeout_seconds=0.0,
        prewarm=True,
        prewarm_fn=slow_prewarm,
        serve_unix_fn=fake_serve_unix,
        service_factory=_FakeService,
    )

    async def _run_and_stop_immediately() -> None:
        serve_task = asyncio.create_task(daemon.serve_forever(install_signals=False))
        deadline = time.monotonic() + 2.0
        while not prewarm_started.is_set() and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        assert prewarm_started.is_set()
        assert daemon._prewarm_thread is not None
        assert daemon._prewarm_thread.daemon is True
        await daemon.request_shutdown()
        await serve_task

    try:
        started_at = time.monotonic()
        asyncio.run(_run_and_stop_immediately())
        elapsed = time.monotonic() - started_at
        # Must NOT block on release_prewarm (10s) inside loop.shutdown_default_executor().
        assert elapsed < 1.5, f"asyncio.run stalled {elapsed:.2f}s waiting on prewarm thread"
        assert not is_daemon_lock_held(paths)
        assert daemon._prewarm_cancel.is_set()
    finally:
        release_prewarm.set()

    # Cancel event prevents _prewarm_agent_runtime from importing litellm after shutdown starts.
    called: list[str] = []
    cancel_ev = threading.Event()

    def _fake_load_agent() -> None:
        called.append("agent")
        cancel_ev.set()

    def _fake_litellm() -> None:
        called.append("litellm")

    monkeypatch.setattr("noah_code.host._load_agent_runtime", _fake_load_agent)
    monkeypatch.setattr("noah_code.llm._litellm", _fake_litellm)
    _prewarm_agent_runtime(cancel_ev)
    assert called == ["agent"]
