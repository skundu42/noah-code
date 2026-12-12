"""Stdlib-only paths, locks, metadata, and peer-UID security helpers for the Noah daemon.

This module MUST remain 100% Python standard library with zero third-party or
heavy ``noah_code`` imports so CLI entrypoints stay fast (~30ms cold start).
"""

from __future__ import annotations

import contextlib
import errno
import fcntl
import hashlib
import json
import math
import os
import secrets
import socket
import stat
import struct
import sys
import tempfile
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DAEMON_PROTOCOL_VERSION = 1
MAX_UNIX_SOCKET_PATH_BYTES = 96
DAEMON_LOG_MAX_BYTES = 5 * 1024 * 1024
_LOG_ROTATE_TAIL_BYTES = 512 * 1024
_MAX_CONTROL_FILE_BYTES = 64 * 1024

# macOS <sys/ucred.h> struct xucred + <sys/un.h> SOL_LOCAL / LOCAL_PEERCRED
_DARWIN_SOL_LOCAL = 0
_DARWIN_LOCAL_PEERCRED = 0x001
_DARWIN_XUCRED_SIZE = 76
_DARWIN_XUCRED_VERSION = 0

TRANSIENT_DAEMON_ENV_KEYS: frozenset[str] = frozenset(
    {
        "NOAH_CODE_MODEL",
        "NOAH_CODE_MODE",
        "NOAH_CODE_AUTO",
        "NOAH_CODE_YOLO",
        "NOAH_LOCAL",
        "NOAH_CODE_LOCAL",
        "NOAH_CODE_COMPUTER",
        "NOAH_CODE_UNSAFE_INPROCESS",
    }
)


class DaemonLockError(BlockingIOError):
    """Raised when a daemon lock cannot be acquired without blocking."""


@dataclass(frozen=True)
class DaemonPaths:
    """Resolved filesystem paths for one Noah daemon instance."""

    runtime_dir: Path
    socket_path: Path
    token_path: Path
    meta_path: Path
    spawn_lock_path: Path
    alive_lock_path: Path
    log_path: Path


@dataclass(frozen=True)
class DaemonMeta:
    """Serialized metadata recorded in ``daemon.json`` (never contains secrets)."""

    pid: int
    version: str
    protocol_version: int
    started_at: float
    socket_path: str
    python: str
    idle_timeout_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "pid": self.pid,
            "version": self.version,
            "protocol_version": self.protocol_version,
            "started_at": self.started_at,
            "socket_path": self.socket_path,
            "python": self.python,
            "idle_timeout_seconds": self.idle_timeout_seconds,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DaemonMeta:
        pid = data.get("pid")
        version = data.get("version")
        protocol_version = data.get("protocol_version")
        started_at = data.get("started_at")
        socket_path = data.get("socket_path")
        python = data.get("python")
        idle_timeout_seconds = data.get("idle_timeout_seconds")

        if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
            raise ValueError("invalid daemon pid")
        if not isinstance(version, str) or not version.strip():
            raise ValueError("invalid daemon version")
        if (
            isinstance(protocol_version, bool)
            or not isinstance(protocol_version, int)
            or protocol_version <= 0
        ):
            raise ValueError("invalid daemon protocol_version")
        if (
            isinstance(started_at, bool)
            or not isinstance(started_at, int | float)
            or not math.isfinite(float(started_at))
        ):
            raise ValueError("invalid daemon started_at")
        if not isinstance(socket_path, str) or not socket_path.strip():
            raise ValueError("invalid daemon socket_path")
        if not isinstance(python, str) or not python.strip():
            raise ValueError("invalid daemon python")
        if (
            isinstance(idle_timeout_seconds, bool)
            or not isinstance(idle_timeout_seconds, int | float)
            or not math.isfinite(float(idle_timeout_seconds))
            or float(idle_timeout_seconds) < 0.0
        ):
            raise ValueError("invalid daemon idle_timeout_seconds")

        return cls(
            pid=pid,
            version=version,
            protocol_version=protocol_version,
            started_at=float(started_at),
            socket_path=socket_path,
            python=python,
            idle_timeout_seconds=float(idle_timeout_seconds),
        )


class DaemonLock:
    """An acquired non-inheritable ``fcntl.flock`` lock handle."""

    def __init__(self, path: Path, fd: int) -> None:
        self.path = path
        self._fd: int | None = fd

    @property
    def locked(self) -> bool:
        return self._fd is not None

    def fileno(self) -> int:
        if self._fd is None:
            raise ValueError("daemon lock has already been released")
        return self._fd

    def release(self) -> None:
        fd = self._fd
        if fd is None:
            return
        self._fd = None
        try:
            with contextlib.suppress(OSError):
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            with contextlib.suppress(OSError):
                os.close(fd)

    def close(self) -> None:
        self.release()

    def __enter__(self) -> DaemonLock:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.release()

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.release()


def _current_uid() -> int | None:
    getuid = getattr(os, "getuid", None)
    return int(getuid()) if callable(getuid) else None


def _normalize_path(raw: Path | str) -> Path:
    return Path(os.path.abspath(os.path.expanduser(str(raw))))


def _validate_existing_dir_lstat(path: Path) -> None:
    """Validate an already-existing directory path without following symlinks."""
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return
    if stat.S_ISLNK(st.st_mode):
        raise PermissionError(f"daemon runtime directory must not be a symlink: {path}")
    if not stat.S_ISDIR(st.st_mode):
        raise PermissionError(f"daemon runtime path is not a directory: {path}")
    uid = _current_uid()
    if uid is not None and st.st_uid != uid:
        raise PermissionError(
            f"daemon runtime directory {path} is owned by uid {st.st_uid}, expected {uid}"
        )


def _validate_not_symlink(path: Path, label: str = "daemon path") -> None:
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return
    if stat.S_ISLNK(st.st_mode):
        raise PermissionError(f"{label} must not be a symlink: {path}")


def ensure_secure_runtime_dir(path: Path) -> Path:
    """Create (if needed) and verify a symlink-safe, uid-owned ``0700`` directory."""
    target = _normalize_path(path)
    _validate_existing_dir_lstat(target)

    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with contextlib.suppress(FileExistsError):
            os.mkdir(target, 0o700)

    _validate_existing_dir_lstat(target)

    open_flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    try:
        fd = os.open(target, open_flags)
    except OSError as exc:
        if exc.errno in {errno.ELOOP, errno.ENOTDIR}:
            raise PermissionError(
                f"daemon runtime directory must be a real directory (not symlink): {target}"
            ) from exc
        raise

    try:
        st = os.fstat(fd)
        if not stat.S_ISDIR(st.st_mode):
            raise PermissionError(f"daemon runtime path is not a directory: {target}")
        uid = _current_uid()
        if uid is not None and st.st_uid != uid:
            raise PermissionError(
                f"daemon runtime directory {target} is owned by uid {st.st_uid}, expected {uid}"
            )
        if stat.S_IMODE(st.st_mode) != 0o700:
            os.fchmod(fd, 0o700)
            st = os.fstat(fd)
        if stat.S_IMODE(st.st_mode) & 0o077 != 0:
            raise PermissionError(
                f"daemon runtime directory {target} permissions too open: "
                f"{oct(stat.S_IMODE(st.st_mode))}"
            )
    finally:
        os.close(fd)
    return target


def _resolve_base_runtime_dir(
    runtime_dir: Path | None,
    env: Mapping[str, str],
) -> Path:
    if runtime_dir is not None:
        return _normalize_path(runtime_dir)

    for key in ("NOAH_DAEMON_DIR", "NOAH_CODE_DAEMON_DIR"):
        if raw := env.get(key):
            return _normalize_path(raw)

    if xdg_runtime := env.get("XDG_RUNTIME_DIR"):
        return _normalize_path(Path(xdg_runtime) / "noah-code")

    uid = _current_uid()
    if sys.platform.startswith("linux") and uid is not None:
        run_user = Path(f"/run/user/{uid}")
        try:
            st = os.lstat(run_user)
        except OSError:
            st = None
        if st is not None and stat.S_ISDIR(st.st_mode) and st.st_uid == uid:
            return run_user / "noah-code"

    if xdg_state := env.get("XDG_STATE_HOME"):
        state_root = _normalize_path(xdg_state)
    else:
        home_raw = env.get("HOME")
        home = _normalize_path(home_raw) if home_raw else Path.home()
        state_root = home / ".local" / "state"
    return _normalize_path(state_root / "noah-code" / "run")


def resolve_daemon_paths(
    runtime_dir: Path | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> DaemonPaths:
    """Resolve daemon runtime paths with macOS/POSIX 104-byte ``sun_path`` guard."""
    source_env: Mapping[str, str] = os.environ if env is None else env
    base_dir = _resolve_base_runtime_dir(runtime_dir, source_env)
    _validate_existing_dir_lstat(base_dir)

    default_socket = base_dir / "daemon.sock"
    if len(os.fsencode(default_socket)) >= MAX_UNIX_SOCKET_PATH_BYTES:
        uid = _current_uid()
        uid_label = str(uid if uid is not None else 0)
        digest = hashlib.sha256(os.fsencode(base_dir)).hexdigest()[:12]
        fallback_dir = Path("/tmp") / f"noah-{uid_label}-{digest}"
        _validate_existing_dir_lstat(fallback_dir)
        socket_path = fallback_dir / "d.sock"
    else:
        socket_path = default_socket

    _validate_not_symlink(socket_path, label="daemon socket")

    return DaemonPaths(
        runtime_dir=base_dir,
        socket_path=socket_path,
        token_path=base_dir / "daemon.token",
        meta_path=base_dir / "daemon.json",
        spawn_lock_path=base_dir / "spawn.lock",
        alive_lock_path=base_dir / "daemon.alive.lock",
        log_path=base_dir / "daemon.log",
    )


def generate_daemon_token() -> str:
    """Generate a 48-character URL-safe ASCII bearer token."""
    return secrets.token_urlsafe(36)


def _validate_token_format(token: str) -> str:
    if (
        not isinstance(token, str)
        or not 32 <= len(token) <= 1024
        or not token.isascii()
        or any(char.isspace() for char in token)
    ):
        raise ValueError("daemon token must be 32 to 1024 non-whitespace ASCII characters")
    return token


def _atomic_write_0600(path: Path, content: str) -> Path:
    target = _normalize_path(path)
    ensure_secure_runtime_dir(target.parent)
    _validate_not_symlink(target, label=f"daemon file {target.name}")

    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            os.fchmod(stream.fileno(), 0o600)
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp_path, target)
    finally:
        tmp_path.unlink(missing_ok=True)
    return target


def _read_regular_text_safe(path: Path) -> str | None:
    target = _normalize_path(path)
    open_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open(target, open_flags)
    except FileNotFoundError:
        return None
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise PermissionError(f"refusing to follow daemon symlink: {target}") from exc
        raise

    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise PermissionError(f"daemon control file is not a regular file: {target}")
        uid = _current_uid()
        if uid is not None and st.st_uid != uid:
            raise PermissionError(
                f"daemon control file {target} is owned by uid {st.st_uid}, expected {uid}"
            )
        if st.st_size > _MAX_CONTROL_FILE_BYTES:
            return None
        with os.fdopen(fd, "r", encoding="utf-8") as stream:
            fd = -1
            return stream.read(_MAX_CONTROL_FILE_BYTES + 1)
    finally:
        if fd >= 0:
            os.close(fd)


def _meta_target(target: Path | DaemonPaths) -> Path:
    return target.meta_path if isinstance(target, DaemonPaths) else Path(target)


def _token_target(target: Path | DaemonPaths) -> Path:
    return target.token_path if isinstance(target, DaemonPaths) else Path(target)


def write_daemon_token(target: Path | DaemonPaths, token: str) -> Path:
    """Atomically write ``daemon.token`` with ``0600`` permissions."""
    cleaned = _validate_token_format(token)
    return _atomic_write_0600(_token_target(target), cleaned + "\n")


def read_daemon_token(target: Path | DaemonPaths) -> str | None:
    """Read and validate ``daemon.token`` safely, or return ``None`` if absent/invalid."""
    raw = _read_regular_text_safe(_token_target(target))
    if raw is None:
        return None
    token = raw.strip()
    try:
        return _validate_token_format(token)
    except ValueError:
        return None


def write_daemon_meta(target: Path | DaemonPaths, meta: DaemonMeta) -> Path:
    """Atomically write ``daemon.json`` with ``0600`` permissions."""
    payload = json.dumps(meta.to_dict(), sort_keys=True, indent=2) + "\n"
    return _atomic_write_0600(_meta_target(target), payload)


def read_daemon_meta(target: Path | DaemonPaths) -> DaemonMeta | None:
    """Read and validate ``daemon.json`` safely, or return ``None`` if absent/corrupt."""
    raw = _read_regular_text_safe(_meta_target(target))
    if raw is None:
        return None
    try:
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            return None
        return DaemonMeta.from_dict(parsed)
    except (json.JSONDecodeError, ValueError, TypeError):
        return None


def _open_lock_fd(lock_path: Path) -> int:
    target = _normalize_path(lock_path)
    ensure_secure_runtime_dir(target.parent)
    _validate_not_symlink(target, label=f"daemon lock {target.name}")

    open_flags = (
        os.O_CREAT
        | os.O_RDWR
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    try:
        fd = os.open(target, open_flags, 0o600)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise PermissionError(f"daemon lock must not be a symlink: {target}") from exc
        raise

    try:
        os.set_inheritable(fd, False)
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise PermissionError(f"daemon lock path is not a regular file: {target}")
        uid = _current_uid()
        if uid is not None and st.st_uid != uid:
            raise PermissionError(
                f"daemon lock {target} is owned by uid {st.st_uid}, expected {uid}"
            )
        if stat.S_IMODE(st.st_mode) != 0o600:
            os.fchmod(fd, 0o600)
    except BaseException:
        os.close(fd)
        raise
    return fd


def _acquire_flock(
    lock_path: Path,
    *,
    blocking: bool,
    timeout: float | None = None,
) -> DaemonLock:
    target = _normalize_path(lock_path)
    fd = _open_lock_fd(target)
    try:
        if blocking and timeout is None:
            fcntl.flock(fd, fcntl.LOCK_EX)
        elif not blocking or timeout is None:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                if exc.errno in {errno.EAGAIN, errno.EWOULDBLOCK, errno.EACCES}:
                    raise DaemonLockError(f"daemon lock already held: {target}") from exc
                raise
        else:
            deadline = time.monotonic() + max(0.0, float(timeout))
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except OSError as exc:
                    if exc.errno not in {errno.EAGAIN, errno.EWOULDBLOCK, errno.EACCES}:
                        raise
                    if time.monotonic() >= deadline:
                        raise DaemonLockError(
                            f"timed out acquiring daemon lock: {target}"
                        ) from exc
                    time.sleep(0.02)
        with contextlib.suppress(OSError):
            os.ftruncate(fd, 0)
            os.lseek(fd, 0, os.SEEK_SET)
            os.write(fd, f"{os.getpid()}\n".encode("ascii"))
    except BaseException:
        os.close(fd)
        raise
    return DaemonLock(target, fd)


def acquire_spawn_lock(
    paths: DaemonPaths | Path,
    *,
    blocking: bool = True,
    timeout: float | None = None,
) -> DaemonLock:
    """Acquire ``spawn.lock`` (blocking by default) for serialized daemon spawning."""
    lock_path = paths.spawn_lock_path if isinstance(paths, DaemonPaths) else Path(paths)
    return _acquire_flock(lock_path, blocking=blocking, timeout=timeout)


def acquire_alive_lock(paths: DaemonPaths | Path) -> DaemonLock:
    """Acquire ``daemon.alive.lock`` non-blockingly for the lifetime of a daemon."""
    lock_path = paths.alive_lock_path if isinstance(paths, DaemonPaths) else Path(paths)
    return _acquire_flock(lock_path, blocking=False)


def is_daemon_lock_held(path: Path | DaemonPaths) -> bool:
    """Return ``True`` if another file description currently holds ``LOCK_EX`` on ``path``."""
    lock_path = path.alive_lock_path if isinstance(path, DaemonPaths) else Path(path)
    target = _normalize_path(lock_path)
    open_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open(target, open_flags)
    except FileNotFoundError:
        return False
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise PermissionError(f"daemon lock must not be a symlink: {target}") from exc
        raise

    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno in {errno.EAGAIN, errno.EWOULDBLOCK, errno.EACCES}:
                return True
            raise
        with contextlib.suppress(OSError):
            fcntl.flock(fd, fcntl.LOCK_UN)
        return False
    finally:
        os.close(fd)


def _peer_uid_via_getpeereid(fd: int) -> int | None:
    import ctypes

    try:
        libc = ctypes.CDLL(None)
        getpeereid = libc.getpeereid
    except (OSError, AttributeError):
        return None
    getpeereid.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    getpeereid.restype = ctypes.c_int
    euid = ctypes.c_uint32()
    egid = ctypes.c_uint32()
    if getpeereid(fd, ctypes.byref(euid), ctypes.byref(egid)) != 0:
        return None
    return int(euid.value)


def peer_uid_from_socket(sock: socket.socket) -> int | None:
    """Return the effective peer UID of a connected AF_UNIX socket, or ``None``."""
    if sock.family != socket.AF_UNIX:
        return None
    fd = sock.fileno()
    if fd < 0:
        return None

    if sys.platform == "darwin":
        try:
            raw = sock.getsockopt(_DARWIN_SOL_LOCAL, _DARWIN_LOCAL_PEERCRED, _DARWIN_XUCRED_SIZE)
            if len(raw) >= 8:
                version, uid = struct.unpack_from("=II", raw, 0)
                if version == _DARWIN_XUCRED_VERSION:
                    return int(uid)
        except OSError:
            pass
        return _peer_uid_via_getpeereid(fd)

    if sys.platform.startswith("linux"):
        so_peercred = getattr(socket, "SO_PEERCRED", 17)
        size = struct.calcsize("=iII")
        try:
            raw = sock.getsockopt(socket.SOL_SOCKET, so_peercred, size)
            if len(raw) == size:
                _pid, uid, _gid = struct.unpack("=iII", raw)
                return int(uid)
        except OSError:
            return None
        return None

    return _peer_uid_via_getpeereid(fd)


def sanitized_daemon_env(env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return a daemon-safe environment stripping transient per-invocation overrides."""
    source: Mapping[str, str] = os.environ if env is None else env
    return {
        str(key): str(value)
        for key, value in source.items()
        if key not in TRANSIENT_DAEMON_ENV_KEYS
    }


def rotate_daemon_log(
    target: Path | DaemonPaths,
    *,
    max_bytes: int = DAEMON_LOG_MAX_BYTES,
) -> bool:
    """Rotate/truncate ``daemon.log`` in-place if it exceeds ``max_bytes``.

    In-place truncation preserves the file's inode so an already-redirected
    ``O_APPEND`` stdout/stderr descriptor continues writing into ``daemon.log``.
    Returns ``True`` if rotation occurred.
    """
    log_path = target.log_path if isinstance(target, DaemonPaths) else Path(target)
    resolved = _normalize_path(log_path)
    open_flags = os.O_RDWR | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open(resolved, open_flags)
    except FileNotFoundError:
        return False
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise PermissionError(f"daemon log must not be a symlink: {resolved}") from exc
        raise

    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise PermissionError(f"daemon log is not a regular file: {resolved}")
        uid = _current_uid()
        if uid is not None and st.st_uid != uid:
            raise PermissionError(
                f"daemon log {resolved} is owned by uid {st.st_uid}, expected {uid}"
            )
        if stat.S_IMODE(st.st_mode) != 0o600:
            os.fchmod(fd, 0o600)
        if st.st_size <= max_bytes:
            return False

        tail_size = min(st.st_size, _LOG_ROTATE_TAIL_BYTES)
        os.lseek(fd, st.st_size - tail_size, os.SEEK_SET)
        tail_bytes = os.read(fd, tail_size)

        backup_path = resolved.with_name(resolved.name + ".1")
        with contextlib.suppress(OSError, PermissionError):
            _validate_not_symlink(backup_path, label="daemon backup log")
            tmp_fd, tmp_name = tempfile.mkstemp(
                prefix=f".{backup_path.name}.", dir=resolved.parent
            )
            tmp_path = Path(tmp_name)
            try:
                with os.fdopen(tmp_fd, "wb") as stream:
                    os.fchmod(stream.fileno(), 0o600)
                    stream.write(tail_bytes)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(tmp_path, backup_path)
            finally:
                tmp_path.unlink(missing_ok=True)

        os.ftruncate(fd, 0)
        os.lseek(fd, 0, os.SEEK_SET)
        return True
    finally:
        os.close(fd)
