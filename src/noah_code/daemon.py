"""On-demand background daemon lifecycle and ``python -m noah_code.daemon`` entrypoint."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import logging
import math
import os
import signal
import stat
import sys
import threading
import time
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any, Protocol, cast

from noah_code import __version__
from noah_code.config import ConfigError, NoahCodeConfig, load_config
from noah_code.daemon_paths import (
    DAEMON_LOG_MAX_BYTES,
    DAEMON_PROTOCOL_VERSION,
    TRANSIENT_DAEMON_ENV_KEYS,
    DaemonLock,
    DaemonLockError,
    DaemonMeta,
    DaemonPaths,
    acquire_alive_lock,
    ensure_secure_runtime_dir,
    generate_daemon_token,
    resolve_daemon_paths,
    rotate_daemon_log,
    write_daemon_meta,
    write_daemon_token,
)
from noah_code.service import AgentService
from noah_code.workspace import Workspace, open_workspace

logger = logging.getLogger(__name__)

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_ALREADY_RUNNING = 2

_EPOCH_THRESHOLD_SECONDS = 1_000_000_000.0
_PREWARM_CANCEL_TIMEOUT_SECONDS = 1.0


class _UnixEndpointProtocol(Protocol):
    async def close(self) -> None: ...


class _ServeUnixProtocol(Protocol):
    async def __call__(
        self,
        service: AgentService,
        socket_path: Path,
        *,
        auth_token: str,
        verify_peer_uid: bool = True,
        on_shutdown: Callable[[], Awaitable[None]] | None = None,
    ) -> _UnixEndpointProtocol: ...


def _prewarm_agent_runtime(cancel_event: threading.Event | None = None) -> None:
    """Load heavy agent/LLM modules off the event loop so first turn is warm."""
    if cancel_event is not None and cancel_event.is_set():
        return
    from noah_code.host import _load_agent_runtime
    from noah_code.llm import _litellm

    _load_agent_runtime()
    if cancel_event is not None and cancel_event.is_set():
        return
    with contextlib.suppress(Exception):
        _litellm()


def _cleanup_prewarm_pools() -> None:
    """Clean up any live sandbox pre-warm worker pools without forcing cold imports."""
    agent_mod = sys.modules.get("noah_code.agent")
    if agent_mod is None:
        return
    cleanup_fn = getattr(agent_mod, "_cleanup_all_prewarm_pools", None)
    if callable(cleanup_fn):
        with contextlib.suppress(Exception):
            cleanup_fn()


def build_neutral_daemon_config(
    workspace_root: Path,
    *,
    base_config: NoahCodeConfig | None = None,
    idle_timeout_seconds: float | None = None,
    max_sessions: int | None = None,
    history_limit: int | None = None,
) -> NoahCodeConfig:
    """Build a neutral, non-elevated base config for the shared daemon process."""
    config = (
        base_config.model_copy(deep=True)
        if base_config is not None
        else load_config(workspace_root)
    )
    # Never carry elevated privilege defaults across workspaces in the daemon.
    config.auto_approve = False
    config.yolo = False
    config.unsafe_inprocess_code_execution = False
    config.mode = "build"

    if idle_timeout_seconds is not None:
        if not math.isfinite(idle_timeout_seconds) or idle_timeout_seconds < 0.0:
            raise ValueError("idle_timeout_seconds must be a finite number >= 0")
        config.daemon.idle_timeout_seconds = float(idle_timeout_seconds)
    if max_sessions is not None:
        if not 1 <= max_sessions <= 64:
            raise ValueError("max_sessions must be between 1 and 64")
        config.daemon.max_sessions = max_sessions
    if history_limit is not None:
        if not 1 <= history_limit <= 10_000:
            raise ValueError("history_limit must be between 1 and 10000")
        config.daemon.history_limit = history_limit
    return config


def _remove_stale_socket(socket_path: Path) -> None:
    """Safely remove a stale Unix socket path after ``daemon.alive.lock`` is held."""
    try:
        st = os.lstat(socket_path)
    except FileNotFoundError:
        return
    if stat.S_ISLNK(st.st_mode):
        raise PermissionError(f"refusing to unlink symlink at daemon socket: {socket_path}")
    if not stat.S_ISSOCK(st.st_mode):
        raise PermissionError(f"non-socket file exists at daemon socket path: {socket_path}")
    getuid = getattr(os, "getuid", None)
    if callable(getuid) and st.st_uid != int(getuid()):
        raise PermissionError(
            f"daemon socket {socket_path} is owned by uid {st.st_uid}, expected {int(getuid())}"
        )
    socket_path.unlink(missing_ok=True)


def _unlink_non_symlink(path: Path) -> None:
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return
    if stat.S_ISLNK(st.st_mode):
        return
    with contextlib.suppress(OSError):
        path.unlink(missing_ok=True)


def _harden_socket_mode(socket_path: Path) -> None:
    """Ensure a bound AF_UNIX socket file has ``0600`` permissions."""
    try:
        st = os.lstat(socket_path)
    except FileNotFoundError:
        return
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISSOCK(st.st_mode):
        return
    if stat.S_IMODE(st.st_mode) != 0o600:
        with contextlib.suppress(OSError):
            os.chmod(socket_path, 0o600)


def _resolve_serve_unix() -> _ServeUnixProtocol:
    """Lazily resolve ``noah_code.service.serve_unix``."""
    from noah_code import service as service_mod

    serve_unix_fn = getattr(service_mod, "serve_unix", None)
    if not callable(serve_unix_fn):
        raise RuntimeError("noah_code.service.serve_unix is not available")
    return cast(_ServeUnixProtocol, serve_unix_fn)


class NoahDaemon:
    """Long-lived background Noah Code daemon serving over AF_UNIX."""

    def __init__(
        self,
        paths: DaemonPaths | None = None,
        *,
        config: NoahCodeConfig | None = None,
        workspace_root: Path | None = None,
        idle_timeout_seconds: float | None = None,
        max_sessions: int | None = None,
        history_limit: int | None = None,
        watchdog_interval_seconds: float = 1.0,
        prewarm: bool = True,
        prewarm_fn: Callable[[], Any] | None = None,
        serve_unix_fn: _ServeUnixProtocol | None = None,
        service_factory: Callable[..., Any] | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if watchdog_interval_seconds <= 0.0 or not math.isfinite(watchdog_interval_seconds):
            raise ValueError("watchdog_interval_seconds must be a positive finite number")
        self.paths = paths or resolve_daemon_paths()
        self._input_config = config
        self._workspace_root = workspace_root
        self._idle_timeout_override = idle_timeout_seconds
        self._max_sessions_override = max_sessions
        self._history_limit_override = history_limit
        self._watchdog_interval = float(watchdog_interval_seconds)
        self._prewarm_enabled = prewarm
        self._prewarm_fn = prewarm_fn
        self._prewarm_cancel = threading.Event()
        self._prewarm_thread: threading.Thread | None = None
        self._serve_unix_fn = serve_unix_fn
        self._service_factory = service_factory or AgentService
        self._clock = clock

        self._alive_lock: DaemonLock | None = None
        self._config: NoahCodeConfig | None = None
        self._service: AgentService | None = None
        self._endpoint: _UnixEndpointProtocol | None = None
        self._token: str | None = None
        self._meta: DaemonMeta | None = None
        self._started_wall: float = 0.0
        self._last_activity_fallback: float = 0.0
        self._idle_timeout_seconds: float = 1200.0
        self._shutdown_event: asyncio.Event | None = None
        self._prewarm_task: asyncio.Task[None] | None = None
        self._watchdog_task: asyncio.Task[None] | None = None
        self._started = False
        self._closing = False
        self._closed = False
        self._close_lock: asyncio.Lock | None = None

    @property
    def config(self) -> NoahCodeConfig | None:
        return self._config

    @property
    def meta(self) -> DaemonMeta | None:
        return self._meta

    @property
    def token(self) -> str | None:
        return self._token

    @property
    def service(self) -> AgentService | None:
        return self._service

    @property
    def idle_timeout_seconds(self) -> float:
        return self._idle_timeout_seconds

    @property
    def started_at(self) -> float:
        return self._started_wall

    @property
    def is_running(self) -> bool:
        return self._started and not self._closing and not self._closed

    @property
    def prewarm_task(self) -> asyncio.Task[None] | None:
        return self._prewarm_task

    @property
    def watchdog_task(self) -> asyncio.Task[None] | None:
        return self._watchdog_task

    def _now_clock(self) -> float:
        if self._clock is not None:
            return float(self._clock())
        return time.monotonic()

    def _now_wall(self) -> float:
        if self._clock is not None:
            return float(self._clock())
        return time.time()

    async def start(self) -> DaemonMeta:
        """Acquire locks, write credentials/metadata, bind AF_UNIX, and start tasks."""
        if self._started or self._closed:
            raise RuntimeError("NoahDaemon cannot be started more than once")

        ensure_secure_runtime_dir(self.paths.runtime_dir)
        if self.paths.socket_path.parent != self.paths.runtime_dir:
            ensure_secure_runtime_dir(self.paths.socket_path.parent)

        # Acquire daemon.alive.lock BEFORE touching log, token, socket, or metadata.
        self._alive_lock = acquire_alive_lock(self.paths)
        self._shutdown_event = asyncio.Event()
        self._close_lock = asyncio.Lock()

        try:
            rotate_daemon_log(self.paths.log_path, max_bytes=DAEMON_LOG_MAX_BYTES)

            base_root = self._workspace_root or self.paths.runtime_dir
            workspace: Workspace = open_workspace(base_root)
            self._config = build_neutral_daemon_config(
                workspace.root,
                base_config=self._input_config,
                idle_timeout_seconds=self._idle_timeout_override,
                max_sessions=self._max_sessions_override,
                history_limit=self._history_limit_override,
            )
            self._idle_timeout_seconds = float(self._config.daemon.idle_timeout_seconds)

            self._token = generate_daemon_token()
            write_daemon_token(self.paths.token_path, self._token)

            _remove_stale_socket(self.paths.socket_path)
            self._service = self._build_service(workspace, self._config)

            serve_unix_fn = self._serve_unix_fn or _resolve_serve_unix()
            self._endpoint = await serve_unix_fn(
                self._service,
                self.paths.socket_path,
                auth_token=self._token,
                verify_peer_uid=True,
                on_shutdown=self.request_shutdown,
            )
            _harden_socket_mode(self.paths.socket_path)

            self._started_wall = self._now_wall()
            self._last_activity_fallback = self._now_clock()
            self._meta = DaemonMeta(
                pid=os.getpid(),
                version=__version__,
                protocol_version=DAEMON_PROTOCOL_VERSION,
                started_at=self._started_wall,
                socket_path=str(self.paths.socket_path),
                python=sys.executable,
                idle_timeout_seconds=self._idle_timeout_seconds,
            )
            write_daemon_meta(self.paths.meta_path, self._meta)

            self._started = True

            # Launch background pre-warm AFTER UDS bind so healthchecks respond immediately.
            if self._prewarm_enabled:
                self._prewarm_task = asyncio.create_task(
                    self._run_prewarm(), name="noah-daemon-prewarm"
                )
            if self._idle_timeout_seconds > 0.0:
                self._watchdog_task = asyncio.create_task(
                    self._idle_watchdog(), name="noah-daemon-watchdog"
                )
            return self._meta
        except BaseException:
            await self.close()
            raise

    def _build_service(self, workspace: Workspace, config: NoahCodeConfig) -> AgentService:
        try:
            return self._service_factory(
                workspace,
                config,
                max_sessions=config.daemon.max_sessions,
                history_limit=config.daemon.history_limit,
                restrict_workspace=False,
            )
        except TypeError:
            return self._service_factory(workspace, config)

    async def _run_prewarm(self) -> None:
        """Run runtime pre-warming on a dedicated daemon thread so shutdown never stalls."""
        loop = asyncio.get_running_loop()
        done: asyncio.Future[None] = loop.create_future()

        def _finish() -> None:
            if not done.done():
                done.set_result(None)

        def _worker() -> None:
            try:
                if self._prewarm_cancel.is_set():
                    return
                if self._prewarm_fn is not None:
                    self._prewarm_fn()
                else:
                    _prewarm_agent_runtime(self._prewarm_cancel)
            except Exception as exc:  # noqa: BLE001
                if not self._prewarm_cancel.is_set():
                    logger.warning("background runtime pre-warm failed: %s", exc)
            finally:
                with contextlib.suppress(RuntimeError):
                    loop.call_soon_threadsafe(_finish)

        thread = threading.Thread(
            target=_worker,
            name="noah-daemon-prewarm",
            daemon=True,
        )
        self._prewarm_thread = thread
        thread.start()
        try:
            await done
        except asyncio.CancelledError:
            self._prewarm_cancel.set()
            raise

    def _read_service_stats(self) -> dict[str, Any]:
        service = self._service
        if service is None:
            return {
                "active_turns": 0,
                "attached_clients": 0,
                "pending_interactions": 0,
                "session_count": 0,
                "last_activity_at": self._last_activity_fallback,
            }
        stats_fn = getattr(service, "daemon_stats", None)
        if callable(stats_fn):
            raw = stats_fn()
            if isinstance(raw, dict):
                return raw

        sessions = getattr(service, "sessions", {})
        values = list(sessions.values()) if isinstance(sessions, dict) else []
        active_turns = sum(1 for item in values if getattr(item, "active", False))
        attached_clients = sum(len(getattr(item, "attached_clients", ())) for item in values)
        pending_interactions = sum(
            len(getattr(getattr(item, "ui", None), "pending", {})) for item in values
        )
        if active_turns > 0 or attached_clients > 0 or pending_interactions > 0:
            self._last_activity_fallback = self._now_clock()
        return {
            "active_turns": active_turns,
            "attached_clients": attached_clients,
            "pending_interactions": pending_interactions,
            "session_count": len(values),
            "last_activity_at": self._last_activity_fallback,
        }

    def _idle_elapsed_seconds(self, last_activity_at: Any) -> float:
        if (
            isinstance(last_activity_at, int | float)
            and not isinstance(last_activity_at, bool)
            and math.isfinite(float(last_activity_at))
            and float(last_activity_at) > 0.0
        ):
            ts = float(last_activity_at)
            if self._clock is not None:
                return max(0.0, float(self._clock()) - ts)
            if ts >= _EPOCH_THRESHOLD_SECONDS:
                return max(0.0, time.time() - ts)
            return max(0.0, time.monotonic() - ts)
        return max(0.0, self._now_clock() - self._last_activity_fallback)

    async def _idle_watchdog(self) -> None:
        poll_interval = max(
            0.01, min(self._watchdog_interval, self._idle_timeout_seconds / 2.0)
        )
        while not self._closing and not self._closed:
            await asyncio.sleep(poll_interval)
            if self._closing or self._closed:
                break
            stats = self._read_service_stats()
            active_turns = int(stats.get("active_turns", 0) or 0)
            attached_clients = int(stats.get("attached_clients", 0) or 0)
            pending_interactions = int(stats.get("pending_interactions", 0) or 0)
            if active_turns > 0 or attached_clients > 0 or pending_interactions > 0:
                self._last_activity_fallback = self._now_clock()
                continue
            elapsed = self._idle_elapsed_seconds(stats.get("last_activity_at"))
            if elapsed >= self._idle_timeout_seconds:
                logger.info(
                    "daemon idle for %.1fs (timeout %.1fs); shutting down",
                    elapsed,
                    self._idle_timeout_seconds,
                )
                await self.request_shutdown()
                return

    async def request_shutdown(self) -> None:
        """Signal the daemon loop to initiate graceful shutdown."""
        if self._shutdown_event is not None:
            self._shutdown_event.set()

    def _handle_signal(self, signum: int) -> None:
        logger.info("received signal %s; shutting down daemon", signum)
        if self._shutdown_event is not None:
            self._shutdown_event.set()

    async def serve_forever(self, *, install_signals: bool = True) -> None:
        """Start (if needed) and serve until signal, idle timeout, or shutdown request."""
        if not self._started:
            await self.start()
        assert self._shutdown_event is not None

        loop = asyncio.get_running_loop()
        installed: list[signal.Signals] = []
        if install_signals:
            for sig in (signal.SIGTERM, signal.SIGINT):
                try:
                    loop.add_signal_handler(sig, self._handle_signal, int(sig))
                    installed.append(sig)
                except (NotImplementedError, RuntimeError, ValueError):
                    pass

        try:
            await self._shutdown_event.wait()
        finally:
            for sig in installed:
                with contextlib.suppress(NotImplementedError, RuntimeError, ValueError):
                    loop.remove_signal_handler(sig)
            await self.close()

    async def close(self) -> None:
        """Gracefully stop listener, close sessions, reap pre-warm pools, and release locks."""
        if self._closed:
            return
        if self._close_lock is None:
            self._close_lock = asyncio.Lock()

        async with self._close_lock:
            if self._closed:
                return
            self._closing = True
            if self._shutdown_event is not None:
                self._shutdown_event.set()

            current = asyncio.current_task()
            if self._watchdog_task is not None and self._watchdog_task is not current:
                self._watchdog_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await self._watchdog_task
            self._watchdog_task = None

            self._prewarm_cancel.set()
            if self._prewarm_task is not None and self._prewarm_task is not current:
                if not self._prewarm_task.done():
                    self._prewarm_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, TimeoutError, Exception):
                    await asyncio.wait_for(
                        asyncio.shield(self._prewarm_task),
                        timeout=_PREWARM_CANCEL_TIMEOUT_SECONDS,
                    )
            self._prewarm_task = None

            endpoint = self._endpoint
            self._endpoint = None
            if endpoint is not None:
                try:
                    await endpoint.close()
                except Exception as exc:  # noqa: BLE001
                    logger.warning("error closing daemon listener: %s", exc)

            service = self._service
            self._service = None
            if service is not None:
                try:
                    await service.close()
                except Exception as exc:  # noqa: BLE001
                    logger.warning("error closing agent service: %s", exc)

            _cleanup_prewarm_pools()

            alive_lock = self._alive_lock
            self._alive_lock = None
            if alive_lock is not None:
                # Only unlink control files if this instance owned the live lock.
                _unlink_non_symlink(self.paths.socket_path)
                _unlink_non_symlink(self.paths.meta_path)
                alive_lock.release()

            self._closed = True


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m noah_code.daemon",
        description="Run the on-demand Noah Code background daemon over AF_UNIX.",
    )
    parser.add_argument(
        "--runtime-dir",
        type=Path,
        default=None,
        help="Override daemon runtime directory (defaults to NOAH_DAEMON_DIR / XDG).",
    )
    parser.add_argument(
        "--idle-timeout",
        type=float,
        default=None,
        help="Idle auto-shutdown timeout in seconds (0 disables).",
    )
    parser.add_argument(
        "--max-sessions",
        type=int,
        default=None,
        help="Maximum concurrent open workspace sessions (1-64).",
    )
    parser.add_argument(
        "--history-limit",
        type=int,
        default=None,
        help="Per-session SSE replay ring buffer size (1-10000).",
    )
    parser.add_argument(
        "--no-prewarm",
        action="store_true",
        help="Disable background NOOA/LiteLLM runtime pre-warming.",
    )
    parser.add_argument(
        "--log-level",
        choices=("debug", "info", "warning", "error"),
        default="info",
        help="Logging verbosity on stderr.",
    )
    return parser


def _scrub_transient_process_env() -> None:
    """Remove per-invocation override variables from the daemon process environment."""
    for key in TRANSIENT_DAEMON_ENV_KEYS:
        os.environ.pop(key, None)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``python -m noah_code.daemon``."""
    args = _build_arg_parser().parse_args(list(argv) if argv is not None else None)
    logging.basicConfig(
        stream=sys.stderr,
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s noah.daemon: %(message)s",
    )
    _scrub_transient_process_env()

    try:
        paths = resolve_daemon_paths(args.runtime_dir)
        daemon = NoahDaemon(
            paths,
            idle_timeout_seconds=args.idle_timeout,
            max_sessions=args.max_sessions,
            history_limit=args.history_limit,
            prewarm=not args.no_prewarm,
        )
        asyncio.run(daemon.serve_forever(install_signals=True))
    except DaemonLockError as exc:
        logger.info("daemon already running (%s)", exc)
        return EXIT_ALREADY_RUNNING
    except KeyboardInterrupt:
        return EXIT_OK
    except (ConfigError, PermissionError, OSError, ValueError, RuntimeError) as exc:
        logger.error("daemon failed: %s", exc)
        return EXIT_ERROR
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
