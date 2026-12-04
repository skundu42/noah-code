"""100% stdlib AF_UNIX client, daemon lifecycle helpers, and thin ``noah run`` client.

This module MUST remain 100% Python standard library (plus ``noah_code.__version__``
and ``noah_code.daemon_paths``) so warm-daemon CLI invocations skip importing
``nooa``, ``litellm``, ``pydantic``, ``httpx``, ``rich``, and ``textual``.
"""

from __future__ import annotations

import contextlib
import errno
import http.client
import json
import os
import signal
import socket
import stat
import subprocess
import sys
import threading
import time
import tomllib
import urllib.parse
import uuid
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TextIO

from noah_code import __version__
from noah_code.daemon_paths import (
    DAEMON_PROTOCOL_VERSION,
    DaemonLockError,
    DaemonMeta,
    DaemonPaths,
    acquire_spawn_lock,
    ensure_secure_runtime_dir,
    is_daemon_lock_held,
    read_daemon_meta,
    read_daemon_token,
    resolve_daemon_paths,
    sanitized_daemon_env,
)

EXIT_OK = 0
EXIT_AGENT = 1
EXIT_CONFIG = 2
EXIT_SIGINT = 130
EXIT_SIGHUP = 129

_MAX_HTTP_RESPONSE_BYTES = 16 * 1024 * 1024
_MAX_LOG_READ_BYTES = 256 * 1024

# Kept in sync with noah_code.providers (stdlib mirror to avoid importing providers/pydantic).
_STDLIB_PROVIDER_PRIORITY: tuple[tuple[str, str, tuple[tuple[str, ...], ...]], ...] = (
    (
        "anthropic",
        "anthropic/claude-sonnet-5-5",
        (("ANTHROPIC_API_KEY",), ("ANTHROPIC_AUTH_TOKEN",)),
    ),
    ("openai", "openai/gpt-5.3-codex", (("OPENAI_API_KEY",),)),
    ("openrouter", "openrouter/openrouter/auto-code", (("OPENROUTER_API_KEY",),)),
    (
        "gemini",
        "gemini/gemini-4-hydrogen",
        (("GEMINI_API_KEY",), ("GOOGLE_API_KEY",)),
    ),
    ("deepseek", "deepseek/deepseek-v4.1-flash", (("DEEPSEEK_API_KEY",),)),
    ("xai", "xai/grok-build-0.1", (("XAI_API_KEY",),)),
    ("mistral", "mistral/devstral-2512", (("MISTRAL_API_KEY",),)),
    ("groq", "groq/moonshotai/kimi-k2-instruct-0905", (("GROQ_API_KEY",),)),
    (
        "together",
        "together_ai/Qwen/Qwen3-Coder-480B-A35B-Instruct-FP8",
        (("TOGETHERAI_API_KEY",),),
    ),
    ("perplexity", "perplexity/sonar-pro", (("PERPLEXITYAI_API_KEY",),)),
)


class DaemonError(RuntimeError):
    """Error raised when communicating with or managing the background Noah daemon."""

    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        payload: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.payload = payload


class DaemonUnavailableError(DaemonError):
    """Raised when the daemon cannot be reached or failed to start."""


class DaemonBusyVersionMismatch(DaemonError):
    """Raised when an older/newer daemon has active turns and cannot be recycled."""

    def __init__(
        self,
        message: str,
        *,
        daemon_version: str | None = None,
        cli_version: str = __version__,
        protocol_version: int | None = None,
        active_turns: int = 0,
        pid: int | None = None,
    ) -> None:
        super().__init__(message, status=409)
        self.daemon_version = daemon_version
        self.cli_version = cli_version
        self.protocol_version = protocol_version
        self.active_turns = active_turns
        self.pid = pid


@dataclass(frozen=True)
class DaemonConnection:
    """Verified connection details for a live Noah background daemon."""

    paths: DaemonPaths
    socket_path: Path
    token: str
    meta: DaemonMeta | None = None
    health: dict[str, Any] = field(default_factory=dict)

    def client(self, *, timeout: float = 30.0) -> DaemonClient:
        return DaemonClient(self.socket_path, self.token, timeout=timeout)


@dataclass(frozen=True)
class DaemonStatus:
    """Read-only status snapshot returned by ``daemon_status()``."""

    running: bool
    pid: int | None = None
    version: str | None = None
    protocol_version: int | None = None
    socket_path: Path | None = None
    started_at: float | None = None
    idle_timeout_seconds: float | None = None
    active_turns: int = 0
    attached_clients: int = 0
    pending_interactions: int = 0
    session_count: int = 0
    stale: bool = False
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "running": self.running,
            "pid": self.pid,
            "version": self.version,
            "protocol_version": self.protocol_version,
            "socket_path": str(self.socket_path) if self.socket_path is not None else None,
            "started_at": self.started_at,
            "idle_timeout_seconds": self.idle_timeout_seconds,
            "active_turns": self.active_turns,
            "attached_clients": self.attached_clients,
            "pending_interactions": self.pending_interactions,
            "session_count": self.session_count,
            "stale": self.stale,
            "error": self.error,
        }


def _current_uid() -> int | None:
    getuid = getattr(os, "getuid", None)
    return int(getuid()) if callable(getuid) else None


def _validate_socket_for_connect(socket_path: Path) -> None:
    """Verify the target AF_UNIX socket is a user-owned non-symlink socket."""
    try:
        st = os.lstat(socket_path)
    except FileNotFoundError as exc:
        raise DaemonUnavailableError(f"daemon socket not found: {socket_path}") from exc
    if stat.S_ISLNK(st.st_mode):
        raise PermissionError(f"refusing to connect to symlink daemon socket: {socket_path}")
    if not stat.S_ISSOCK(st.st_mode):
        raise PermissionError(f"daemon socket path is not a Unix socket: {socket_path}")
    uid = _current_uid()
    if uid is not None and st.st_uid != uid:
        raise PermissionError(
            f"daemon socket {socket_path} is owned by uid {st.st_uid}, expected {uid}"
        )


class _UnixHTTPConnection(http.client.HTTPConnection):
    """Stdlib ``http.client.HTTPConnection`` speaking HTTP/1.1 over ``AF_UNIX``."""

    def __init__(self, socket_path: Path | str, timeout: float | None = 30.0) -> None:
        super().__init__("localhost", timeout=timeout)
        self._socket_path = Path(socket_path)

    def connect(self) -> None:
        _validate_socket_for_connect(self._socket_path)
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            if self.timeout is not None:
                sock.settimeout(self.timeout)
            sock.connect(str(self._socket_path))
        except BaseException:
            with contextlib.suppress(OSError):
                sock.close()
            raise
        self.sock = sock


class SSEStream:
    """Thread-safe closeable stdlib Server-Sent Events reader over ``AF_UNIX``."""

    def __init__(
        self,
        conn: _UnixHTTPConnection,
        response: http.client.HTTPResponse,
        raw_sock: socket.socket | None = None,
    ) -> None:
        self._conn = conn
        self._response = response
        fp_raw = getattr(response.fp, "raw", None)
        self._sock: socket.socket | None = (
            raw_sock
            or conn.sock
            or getattr(fp_raw, "_sock", None)
        )
        self._lock = threading.Lock()
        self._closed = False

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            sock = self._sock or self._conn.sock
            self._sock = None
        if sock is not None:
            with contextlib.suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)
            with contextlib.suppress(OSError):
                sock.close()
        with contextlib.suppress(Exception):
            self._response.close()
        with contextlib.suppress(Exception):
            self._conn.close()

    def __enter__(self) -> SSEStream:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __iter__(self) -> Iterator[dict[str, Any]]:
        fp = self._response.fp
        if fp is None:
            return
        data_lines: list[str] = []
        try:
            while not self._closed:
                try:
                    raw_line = fp.readline()
                except TimeoutError:
                    if self._closed:
                        return
                    raise
                except OSError:
                    if self._closed:
                        return
                    raise
                if not raw_line:
                    if data_lines:
                        payload = "\n".join(data_lines)
                        data_lines.clear()
                        parsed = self._parse_payload(payload)
                        if parsed is not None:
                            yield parsed
                    return
                line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                if not line:
                    if data_lines:
                        payload = "\n".join(data_lines)
                        data_lines.clear()
                        parsed = self._parse_payload(payload)
                        if parsed is not None:
                            yield parsed
                    continue
                if line.startswith(":"):
                    continue
                if line.startswith("data:"):
                    value = line[5:]
                    if value.startswith(" "):
                        value = value[1:]
                    data_lines.append(value)
        finally:
            self.close()

    @staticmethod
    def _parse_payload(payload: str) -> dict[str, Any] | None:
        stripped = payload.strip()
        if not stripped:
            return None
        try:
            decoded = json.loads(stripped)
        except json.JSONDecodeError:
            return None
        return decoded if isinstance(decoded, dict) else None


class DaemonClient:
    """Stdlib HTTP/1.1 + SSE client over ``AF_UNIX`` for ``AgentService``."""

    def __init__(
        self,
        socket_path: Path | str,
        token: str,
        *,
        timeout: float = 30.0,
    ) -> None:
        self.socket_path = Path(socket_path)
        self.token = token
        self.timeout = float(timeout)

    def _base_headers(self, *, accept: str = "application/json") -> dict[str, str]:
        return {
            "Host": "localhost",
            "Authorization": f"Bearer {self.token}",
            "Accept": accept,
            "Connection": "close",
        }

    def request_json(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        *,
        timeout: float | None = None,
    ) -> tuple[int, dict[str, Any]]:
        effective_timeout = self.timeout if timeout is None else float(timeout)
        headers = self._base_headers(accept="application/json")
        body: bytes | None = None
        if payload is not None:
            body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            headers["Content-Type"] = "application/json"
            headers["Content-Length"] = str(len(body))
        conn = _UnixHTTPConnection(self.socket_path, timeout=effective_timeout)
        try:
            conn.request(method.upper(), path, body=body, headers=headers)
            response = conn.getresponse()
            raw = response.read(_MAX_HTTP_RESPONSE_BYTES + 1)
            if len(raw) > _MAX_HTTP_RESPONSE_BYTES:
                raise DaemonError("daemon response exceeded size limit", status=response.status)
            if not raw.strip():
                return response.status, {}
            try:
                decoded = json.loads(raw.decode("utf-8", errors="replace"))
            except json.JSONDecodeError as exc:
                raise DaemonError(
                    f"invalid JSON response from daemon (HTTP {response.status})",
                    status=response.status,
                ) from exc
            if isinstance(decoded, dict):
                return response.status, decoded
            return response.status, {"data": decoded}
        except DaemonError:
            raise
        except PermissionError:
            raise
        except (OSError, http.client.HTTPException) as exc:
            raise DaemonUnavailableError(f"daemon request failed: {exc}") from exc
        finally:
            with contextlib.suppress(Exception):
                conn.close()

    def call_json(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        *,
        timeout: float | None = None,
        expected_statuses: tuple[int, ...] = (200, 201, 202),
    ) -> dict[str, Any]:
        status, data = self.request_json(method, path, payload, timeout=timeout)
        if status not in expected_statuses:
            detail = str(data.get("error") or f"HTTP {status} for {method.upper()} {path}")
            raise DaemonError(detail, status=status, payload=data)
        return data

    def open_events(
        self,
        session_id: str,
        *,
        after: int = 0,
        client_id: str | None = None,
        connect_timeout: float = 15.0,
        read_timeout: float | None = 30.0,
    ) -> SSEStream:
        params: dict[str, str] = {"after": str(max(0, int(after)))}
        if client_id:
            params["client_id"] = client_id
        query = urllib.parse.urlencode(params)
        target = f"/v1/sessions/{urllib.parse.quote(session_id, safe='')}/events?{query}"
        headers = self._base_headers(accept="text/event-stream")
        conn = _UnixHTTPConnection(self.socket_path, timeout=connect_timeout)
        try:
            conn.request("GET", target, headers=headers)
            raw_sock = conn.sock
            response = conn.getresponse()
            if response.status != 200:
                raw = response.read(65_536)
                detail = raw.decode("utf-8", errors="replace").strip() or f"HTTP {response.status}"
                with contextlib.suppress(json.JSONDecodeError):
                    parsed = json.loads(detail)
                    if isinstance(parsed, dict) and parsed.get("error"):
                        detail = str(parsed["error"])
                conn.close()
                raise DaemonError(detail, status=response.status)
            fp_raw = getattr(response.fp, "raw", None)
            active_sock = getattr(fp_raw, "_sock", None) or conn.sock or raw_sock
            if active_sock is not None:
                active_sock.settimeout(read_timeout)
            return SSEStream(conn, response, raw_sock=active_sock)
        except DaemonError:
            raise
        except PermissionError:
            with contextlib.suppress(Exception):
                conn.close()
            raise
        except (OSError, http.client.HTTPException) as exc:
            with contextlib.suppress(Exception):
                conn.close()
            raise DaemonUnavailableError(f"daemon event stream failed: {exc}") from exc

    # --- Daemon routes ---

    def health(self, *, timeout: float = 2.0) -> dict[str, Any]:
        return self.call_json("GET", "/v1/daemon/health", timeout=timeout, expected_statuses=(200,))

    def shutdown(self, *, force: bool = False, timeout: float = 5.0) -> dict[str, Any]:
        return self.call_json(
            "POST",
            "/v1/daemon/shutdown",
            {"force": bool(force)},
            timeout=timeout,
            expected_statuses=(200,),
        )

    # --- Session lifecycle routes ---

    def open_session(
        self,
        *,
        cwd: str | Path | None = None,
        session_id: str | None = None,
        continue_session: bool = False,
        reattach_workspace: bool = False,
        reuse_idle: bool = False,
        force_new: bool = False,
        overrides: dict[str, Any] | None = None,
        mcp_servers: dict[str, dict[str, Any]] | None = None,
        client_id: str | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {}
        if cwd is not None:
            body["cwd"] = str(cwd)
        if session_id is not None:
            body["session_id"] = session_id
        if continue_session:
            body["continue_session"] = True
        if reattach_workspace:
            body["reattach_workspace"] = True
        if reuse_idle:
            body["reuse_idle"] = True
        if force_new:
            body["force_new"] = True
        if overrides:
            body["overrides"] = overrides
        if mcp_servers:
            body["mcp_servers"] = mcp_servers
        if client_id:
            body["client_id"] = client_id
        return self.call_json(
            "POST",
            "/v1/sessions",
            body,
            timeout=timeout,
            expected_statuses=(200, 201),
        )

    def list_sessions(
        self,
        *,
        cwd: str | Path | None = None,
        recent: bool = False,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        params: dict[str, str] = {}
        if cwd is not None:
            params["cwd"] = str(cwd)
        if recent:
            params["recent"] = "true"
        if limit is not None:
            params["limit"] = str(limit)
        query = f"?{urllib.parse.urlencode(params)}" if params else ""
        data = self.call_json("GET", f"/v1/sessions{query}", expected_statuses=(200,))
        sessions = data.get("sessions")
        return sessions if isinstance(sessions, list) else []

    def get_session(self, session_id: str) -> dict[str, Any]:
        sid = urllib.parse.quote(session_id, safe="")
        return self.call_json("GET", f"/v1/sessions/{sid}", expected_statuses=(200,))

    def close_session(self, session_id: str) -> dict[str, Any]:
        sid = urllib.parse.quote(session_id, safe="")
        return self.call_json("DELETE", f"/v1/sessions/{sid}", expected_statuses=(200,))

    def detach_session(self, session_id: str, client_id: str) -> dict[str, Any]:
        sid = urllib.parse.quote(session_id, safe="")
        return self.call_json(
            "POST",
            f"/v1/sessions/{sid}/detach",
            {"client_id": client_id},
            timeout=5.0,
            expected_statuses=(200,),
        )

    def submit_prompt(
        self,
        session_id: str,
        prompt: str,
        *,
        queue: bool = False,
    ) -> dict[str, Any]:
        sid = urllib.parse.quote(session_id, safe="")
        return self.call_json(
            "POST",
            f"/v1/sessions/{sid}/prompt",
            {"prompt": prompt, "queue": bool(queue)},
            expected_statuses=(202,),
        )

    def execute_command(
        self,
        session_id: str,
        line: str,
        *,
        queue: bool = False,
    ) -> tuple[int, dict[str, Any]]:
        sid = urllib.parse.quote(session_id, safe="")
        status, data = self.request_json(
            "POST",
            f"/v1/sessions/{sid}/command",
            {"line": line, "queue": bool(queue)},
        )
        if status not in (200, 202):
            detail = str(data.get("error") or f"HTTP {status} executing command")
            raise DaemonError(detail, status=status, payload=data)
        return status, data

    def cancel(self, session_id: str, *, request_id: str | None = None) -> dict[str, Any]:
        sid = urllib.parse.quote(session_id, safe="")
        payload = {"request_id": request_id} if request_id is not None else {}
        return self.call_json(
            "POST",
            f"/v1/sessions/{sid}/cancel",
            payload,
            timeout=10.0,
            expected_statuses=(200,),
        )

    def recover(self, session_id: str) -> dict[str, Any]:
        sid = urllib.parse.quote(session_id, safe="")
        return self.call_json(
            "POST",
            f"/v1/sessions/{sid}/recover",
            {},
            expected_statuses=(202,),
        )

    def resume_queue(self, session_id: str) -> dict[str, Any]:
        sid = urllib.parse.quote(session_id, safe="")
        return self.call_json(
            "POST",
            f"/v1/sessions/{sid}/queue/resume",
            {},
            expected_statuses=(200, 202),
        )

    def answer_interaction(
        self,
        session_id: str,
        interaction_id: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        sid = urllib.parse.quote(session_id, safe="")
        iid = urllib.parse.quote(interaction_id, safe="")
        return self.call_json(
            "POST",
            f"/v1/sessions/{sid}/interactions/{iid}",
            payload,
            timeout=10.0,
            expected_statuses=(200,),
        )

    def get_state(self, session_id: str) -> dict[str, Any]:
        sid = urllib.parse.quote(session_id, safe="")
        return self.call_json("GET", f"/v1/sessions/{sid}/state", expected_statuses=(200,))

    def get_history(
        self,
        session_id: str,
        *,
        before: int | None = None,
        limit: int = 50,
        fmt: str = "raw",
    ) -> dict[str, Any]:
        sid = urllib.parse.quote(session_id, safe="")
        params: dict[str, str] = {"limit": str(limit), "format": fmt}
        if before is not None:
            params["before"] = str(before)
        query = urllib.parse.urlencode(params)
        return self.call_json(
            "GET",
            f"/v1/sessions/{sid}/history?{query}",
            expected_statuses=(200,),
        )

    def switch_session(self, session_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        sid = urllib.parse.quote(session_id, safe="")
        return self.call_json(
            "POST", f"/v1/sessions/{sid}/switch", payload, expected_statuses=(200,)
        )

    def rename_session(
        self,
        session_id: str,
        title: str,
        *,
        target_session_id: str | None = None,
    ) -> dict[str, Any]:
        sid = urllib.parse.quote(session_id, safe="")
        body: dict[str, Any] = {"title": title}
        if target_session_id is not None:
            body["session_id"] = target_session_id
        return self.call_json("POST", f"/v1/sessions/{sid}/rename", body, expected_statuses=(200,))

    def fork_session(self, session_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        sid = urllib.parse.quote(session_id, safe="")
        return self.call_json(
            "POST", f"/v1/sessions/{sid}/fork", payload, expected_statuses=(200,)
        )

    def export_session(self, session_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        sid = urllib.parse.quote(session_id, safe="")
        return self.call_json(
            "POST", f"/v1/sessions/{sid}/export", payload, expected_statuses=(200,)
        )

    def worktree_action(self, session_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        sid = urllib.parse.quote(session_id, safe="")
        return self.call_json(
            "POST", f"/v1/sessions/{sid}/worktree", payload, expected_statuses=(200,)
        )

    def queue_action(self, session_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        sid = urllib.parse.quote(session_id, safe="")
        return self.call_json(
            "POST", f"/v1/sessions/{sid}/queue/action", payload, expected_statuses=(200,)
        )

    def diff_action(self, session_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        sid = urllib.parse.quote(session_id, safe="")
        return self.call_json(
            "POST", f"/v1/sessions/{sid}/diff", payload, expected_statuses=(200,)
        )

    def undo_action(self, session_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        sid = urllib.parse.quote(session_id, safe="")
        return self.call_json(
            "POST", f"/v1/sessions/{sid}/undo", payload, expected_statuses=(200,)
        )

    def work_action(self, session_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        sid = urllib.parse.quote(session_id, safe="")
        return self.call_json(
            "POST", f"/v1/sessions/{sid}/work", payload, expected_statuses=(200,)
        )

    def config_action(self, session_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        sid = urllib.parse.quote(session_id, safe="")
        return self.call_json(
            "POST", f"/v1/sessions/{sid}/config", payload, expected_statuses=(200,)
        )

    def mcp_action(self, session_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        sid = urllib.parse.quote(session_id, safe="")
        return self.call_json("POST", f"/v1/sessions/{sid}/mcp", payload, expected_statuses=(200,))

    def skills_action(self, session_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        sid = urllib.parse.quote(session_id, safe="")
        return self.call_json(
            "POST", f"/v1/sessions/{sid}/skills", payload, expected_statuses=(200,)
        )


# ---------------------------------------------------------------------------
# Daemon lifecycle management (ensure / status / stop / restart / logs)
# ---------------------------------------------------------------------------


def _effective_socket_path(paths: DaemonPaths, meta: DaemonMeta | None) -> Path:
    if meta is not None and meta.socket_path:
        return Path(meta.socket_path)
    return paths.socket_path


def _version_matches(health: Mapping[str, Any]) -> bool:
    return (
        health.get("version") == __version__
        and health.get("protocol_version") == DAEMON_PROTOCOL_VERSION
    )


def _probe_running(
    paths: DaemonPaths,
    *,
    timeout: float = 1.5,
) -> tuple[DaemonConnection | None, DaemonMeta | None, str | None]:
    """Perform a lock-free health probe against an existing daemon."""
    try:
        meta = read_daemon_meta(paths)
        token = read_daemon_token(paths)
    except PermissionError as exc:
        return None, None, str(exc)

    if token is None:
        return None, meta, None

    socket_path = _effective_socket_path(paths, meta)
    if not os.path.lexists(socket_path):
        return None, meta, None

    try:
        health = DaemonClient(socket_path, token, timeout=timeout).health(timeout=timeout)
    except (DaemonError, PermissionError, OSError) as exc:
        return None, meta, str(exc)

    if health.get("status") != "ok":
        return None, meta, f"unexpected daemon health status: {health.get('status')!r}"

    return (
        DaemonConnection(
            paths=paths,
            socket_path=socket_path,
            token=token,
            meta=meta,
            health=health,
        ),
        meta,
        None,
    )


def _cleanup_stale_files(paths: DaemonPaths, meta: DaemonMeta | None = None) -> None:
    """Unlink stale user-owned non-symlink socket and metadata when daemon lock is free."""
    candidates = [paths.socket_path]
    if meta is not None and meta.socket_path:
        meta_sock = Path(meta.socket_path)
        if meta_sock != paths.socket_path:
            candidates.append(meta_sock)

    uid = _current_uid()
    for sock_path in candidates:
        try:
            st = os.lstat(sock_path)
        except FileNotFoundError:
            continue
        except OSError:
            continue
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISSOCK(st.st_mode):
            continue
        if uid is not None and st.st_uid != uid:
            continue
        with contextlib.suppress(OSError):
            sock_path.unlink(missing_ok=True)

    try:
        meta_st = os.lstat(paths.meta_path)
    except OSError:
        return
    if (
        not stat.S_ISLNK(meta_st.st_mode)
        and stat.S_ISREG(meta_st.st_mode)
        and (uid is None or meta_st.st_uid == uid)
    ):
        with contextlib.suppress(OSError):
            paths.meta_path.unlink(missing_ok=True)


def _open_daemon_log_fd(log_path: Path) -> int:
    ensure_secure_runtime_dir(log_path.parent)
    open_flags = (
        os.O_CREAT
        | os.O_APPEND
        | os.O_WRONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    try:
        fd = os.open(log_path, open_flags, 0o600)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise PermissionError(f"daemon log must not be a symlink: {log_path}") from exc
        raise
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise PermissionError(f"daemon log path is not a regular file: {log_path}")
        uid = _current_uid()
        if uid is not None and st.st_uid != uid:
            raise PermissionError(
                f"daemon log {log_path} is owned by uid {st.st_uid}, expected {uid}"
            )
        if stat.S_IMODE(st.st_mode) != 0o600:
            os.fchmod(fd, 0o600)
    except BaseException:
        os.close(fd)
        raise
    return fd


def read_daemon_logs(
    paths: DaemonPaths | None = None,
    *,
    lines: int = 100,
) -> str:
    """Read the last ``lines`` lines of ``daemon.log`` safely (bounded, symlink-safe)."""
    resolved = paths or resolve_daemon_paths()
    log_path = resolved.log_path
    open_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open(log_path, open_flags)
    except FileNotFoundError:
        return ""
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise PermissionError(f"daemon log must not be a symlink: {log_path}") from exc
        raise

    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise PermissionError(f"daemon log is not a regular file: {log_path}")
        uid = _current_uid()
        if uid is not None and st.st_uid != uid:
            raise PermissionError(
                f"daemon log {log_path} is owned by uid {st.st_uid}, expected {uid}"
            )
        if st.st_size > _MAX_LOG_READ_BYTES:
            os.lseek(fd, st.st_size - _MAX_LOG_READ_BYTES, os.SEEK_SET)
        chunks: list[bytes] = []
        remaining = _MAX_LOG_READ_BYTES
        while remaining > 0:
            chunk = os.read(fd, min(65_536, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        text = b"".join(chunks).decode("utf-8", errors="replace")
    finally:
        os.close(fd)

    if lines <= 0:
        return ""
    split_lines = text.splitlines()
    return "\n".join(split_lines[-lines:])


def _reap_child_pid(pid: Any) -> None:
    if isinstance(pid, int) and not isinstance(pid, bool) and pid > 0:
        with contextlib.suppress(ChildProcessError, OSError):
            os.waitpid(pid, os.WNOHANG)


def _pid_is_alive(pid: int) -> bool:
    """Return True if *pid* still exists after reaping if it is our child."""
    _reap_child_pid(pid)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _wait_for_pid_exit(pid: Any, *, timeout: float) -> bool:
    """Poll until *pid* has actually exited (or *timeout* elapses)."""
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return True
    if pid == os.getpid():
        return True
    deadline = time.monotonic() + max(0.0, timeout)
    delay = 0.01
    while True:
        if not _pid_is_alive(pid):
            return True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        time.sleep(min(delay, remaining))
        delay = min(delay * 1.5, 0.05)


def _wait_for_lock_release(paths: DaemonPaths, *, timeout: float) -> bool:
    deadline = time.monotonic() + max(0.0, timeout)
    delay = 0.02
    while True:
        if not is_daemon_lock_held(paths):
            return True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        time.sleep(min(delay, remaining))
        delay = min(delay * 1.5, 0.1)


def _format_mismatch_error(health: Mapping[str, Any]) -> DaemonBusyVersionMismatch:
    daemon_ver = str(health.get("version", "unknown"))
    proto = health.get("protocol_version")
    proto_int = int(proto) if isinstance(proto, int) and not isinstance(proto, bool) else None
    active_turns = int(health.get("active_turns", 0) or 0)
    pid = health.get("pid")
    pid_int = int(pid) if isinstance(pid, int) and not isinstance(pid, bool) else None
    return DaemonBusyVersionMismatch(
        f"running daemon (pid={pid_int}, version={daemon_ver}, protocol={proto_int}) does not "
        f"match CLI ({__version__}, protocol={DAEMON_PROTOCOL_VERSION}) and has "
        f"{active_turns} active turn(s)",
        daemon_version=daemon_ver,
        cli_version=__version__,
        protocol_version=proto_int,
        active_turns=active_turns,
        pid=pid_int,
    )


def ensure_daemon_running(
    paths: DaemonPaths | None = None,
    *,
    timeout: float = 10.0,
    extra_args: Sequence[str] | None = None,
) -> DaemonConnection:
    """Return a healthy ``DaemonConnection``, spawning or recycling the daemon if needed.

    Fast path is lock-free (~2-4 ms). Slow path serializes under ``spawn.lock``
    with double-checked locking, never kills a daemon with active turns on version
    mismatch (raises ``DaemonBusyVersionMismatch`` instead), and surfaces the
    ``daemon.log`` tail on early startup crash.
    """
    resolved = paths or resolve_daemon_paths()
    deadline = time.monotonic() + max(0.5, float(timeout))

    # 1. Lock-free fast path (~2-4 ms).
    conn, _meta, _err = _probe_running(resolved, timeout=min(1.5, max(0.2, timeout)))
    if conn is not None and _version_matches(conn.health):
        return conn

    # 2. Serialized slow path under spawn.lock.
    ensure_secure_runtime_dir(resolved.runtime_dir)
    if resolved.socket_path.parent != resolved.runtime_dir:
        ensure_secure_runtime_dir(resolved.socket_path.parent)

    remaining = max(0.1, deadline - time.monotonic())
    try:
        spawn_lock = acquire_spawn_lock(resolved, blocking=True, timeout=remaining)
    except DaemonLockError as exc:
        raise DaemonUnavailableError(f"timed out waiting for daemon spawn lock: {exc}") from exc

    with spawn_lock:
        # Double-check after acquiring spawn.lock.
        conn, meta, _err = _probe_running(
            resolved, timeout=min(1.5, max(0.2, deadline - time.monotonic()))
        )
        if conn is not None:
            if _version_matches(conn.health):
                return conn
            active_turns = int(conn.health.get("active_turns", 0) or 0)
            if active_turns > 0:
                raise _format_mismatch_error(conn.health)
            # Idle version/protocol mismatch: shut down gracefully and respawn.
            try:
                conn.client(timeout=min(5.0, max(0.5, deadline - time.monotonic()))).shutdown(
                    force=False,
                    timeout=min(5.0, max(0.5, deadline - time.monotonic())),
                )
            except DaemonError as exc:
                if exc.status == 409:
                    # A turn started between health check and shutdown; do not kill it.
                    refreshed, _, _ = _probe_running(resolved, timeout=1.0)
                    if refreshed is not None:
                        raise _format_mismatch_error(refreshed.health) from exc
                    raise DaemonBusyVersionMismatch(
                        f"running daemon became busy during version upgrade: {exc}"
                    ) from exc
            if not _wait_for_lock_release(
                resolved, timeout=min(5.0, max(0.2, deadline - time.monotonic()))
            ):
                raise DaemonUnavailableError(
                    "previous Noah daemon did not finish shutting down in time"
                )
            _reap_child_pid(conn.health.get("pid"))
            _cleanup_stale_files(resolved, meta)
        else:
            # No healthy response: either daemon is starting up or stale files exist.
            if is_daemon_lock_held(resolved):
                wait_until = min(deadline, time.monotonic() + 2.0)
                while time.monotonic() < wait_until:
                    conn, meta, _err = _probe_running(resolved, timeout=0.5)
                    if conn is not None:
                        if _version_matches(conn.health):
                            return conn
                        if int(conn.health.get("active_turns", 0) or 0) > 0:
                            raise _format_mismatch_error(conn.health)
                        break
                    if not is_daemon_lock_held(resolved):
                        break
                    time.sleep(0.04)
                if is_daemon_lock_held(resolved):
                    tail = ""
                    with contextlib.suppress(Exception):
                        tail = read_daemon_logs(resolved, lines=20)
                    suffix = f"\n--- daemon.log ---\n{tail}" if tail else ""
                    raise DaemonUnavailableError(
                        "Noah daemon lock is held but health endpoint is unresponsive" + suffix
                    )
            _cleanup_stale_files(resolved, meta)

        # Spawn detached daemon subprocess.
        cmd = [
            sys.executable,
            "-m",
            "noah_code.daemon",
            "--runtime-dir",
            str(resolved.runtime_dir),
        ]
        if extra_args:
            cmd.extend(extra_args)

        log_fd = _open_daemon_log_fd(resolved.log_path)
        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=log_fd,
                stderr=log_fd,
                env=sanitized_daemon_env(),
                start_new_session=True,
                close_fds=True,
            )
        finally:
            os.close(log_fd)

        # Poll /v1/daemon/health with gentle backoff until ready or early exit.
        delay = 0.02
        while True:
            conn, _meta, _err = _probe_running(resolved, timeout=0.5)
            if conn is not None and _version_matches(conn.health):
                return conn

            exit_code = proc.poll()
            if exit_code is not None:
                # Re-probe once in case another instance won the race (EXIT_ALREADY_RUNNING).
                conn, _meta, _err = _probe_running(resolved, timeout=0.5)
                if conn is not None and _version_matches(conn.health):
                    return conn
                tail = ""
                with contextlib.suppress(Exception):
                    tail = read_daemon_logs(resolved, lines=25)
                suffix = f"\n--- daemon.log ---\n{tail}" if tail else ""
                raise DaemonUnavailableError(
                    f"Noah daemon exited early with status {exit_code}{suffix}"
                )

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                with contextlib.suppress(OSError):
                    proc.terminate()
                tail = ""
                with contextlib.suppress(Exception):
                    tail = read_daemon_logs(resolved, lines=25)
                suffix = f"\n--- daemon.log ---\n{tail}" if tail else ""
                raise DaemonUnavailableError(
                    f"timed out after {timeout:.1f}s waiting for Noah daemon to start{suffix}"
                )
            time.sleep(min(delay, remaining))
            delay = min(delay * 1.5, 0.1)


def daemon_status(
    paths: DaemonPaths | None = None,
    *,
    timeout: float = 1.5,
) -> DaemonStatus:
    """Return a read-only status snapshot of the Noah background daemon."""
    resolved = paths or resolve_daemon_paths()
    try:
        meta = read_daemon_meta(resolved)
    except PermissionError as exc:
        return DaemonStatus(running=False, socket_path=resolved.socket_path, error=str(exc))

    try:
        lock_held = is_daemon_lock_held(resolved)
    except (PermissionError, OSError) as exc:
        return DaemonStatus(
            running=False,
            pid=meta.pid if meta else None,
            version=meta.version if meta else None,
            protocol_version=meta.protocol_version if meta else None,
            socket_path=_effective_socket_path(resolved, meta),
            error=str(exc),
        )

    conn, meta, probe_error = _probe_running(resolved, timeout=timeout)
    if conn is not None:
        health = conn.health
        pid = health.get("pid")
        proto = health.get("protocol_version")
        started_at = health.get("started_at")
        idle_timeout = health.get("idle_timeout_seconds")
        return DaemonStatus(
            running=True,
            pid=int(pid) if isinstance(pid, int) and not isinstance(pid, bool) else None,
            version=str(health["version"]) if health.get("version") is not None else None,
            protocol_version=(
                int(proto) if isinstance(proto, int) and not isinstance(proto, bool) else None
            ),
            socket_path=conn.socket_path,
            started_at=float(started_at) if isinstance(started_at, int | float) else None,
            idle_timeout_seconds=(
                float(idle_timeout) if isinstance(idle_timeout, int | float) else None
            ),
            active_turns=int(health.get("active_turns", 0) or 0),
            attached_clients=int(health.get("attached_clients", 0) or 0),
            pending_interactions=int(health.get("pending_interactions", 0) or 0),
            session_count=int(health.get("session_count", 0) or 0),
            stale=False,
            error=None,
        )

    socket_path = _effective_socket_path(resolved, meta)
    stale = (meta is not None or os.path.lexists(socket_path)) and not lock_held
    return DaemonStatus(
        running=False,
        pid=meta.pid if meta else None,
        version=meta.version if meta else None,
        protocol_version=meta.protocol_version if meta else None,
        socket_path=socket_path,
        started_at=meta.started_at if meta else None,
        idle_timeout_seconds=meta.idle_timeout_seconds if meta else None,
        stale=stale,
        error=probe_error if lock_held else None,
    )


def _read_lock_pid(lock_path: Path) -> int | None:
    try:
        raw = lock_path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if raw.isdigit():
        val = int(raw)
        return val if val > 0 else None
    return None


def stop_daemon(
    paths: DaemonPaths | None = None,
    *,
    force: bool = False,
    timeout: float = 10.0,
) -> dict[str, Any]:
    """Stop a running Noah daemon gracefully (or with ``force=True``)."""
    resolved = paths or resolve_daemon_paths()
    deadline = time.monotonic() + max(0.0, timeout)
    conn, meta, _err = _probe_running(resolved, timeout=min(1.5, timeout))
    if conn is not None:
        pid = conn.health.get("pid")
        conn.client(timeout=min(5.0, timeout)).shutdown(
            force=force,
            timeout=min(5.0, timeout),
        )
        stopped = _wait_for_lock_release(resolved, timeout=max(0.0, deadline - time.monotonic()))
        remote_pid: int | None = (
            pid
            if isinstance(pid, int) and not isinstance(pid, bool) and pid > 0 and pid != os.getpid()
            else None
        )
        if not stopped and force and remote_pid is not None and is_daemon_lock_held(resolved):
            with contextlib.suppress(OSError):
                os.kill(remote_pid, signal.SIGTERM)
            stopped = _wait_for_lock_release(
                resolved, timeout=max(2.0, deadline - time.monotonic())
            )
        if not stopped:
            raise DaemonError(f"daemon (pid={pid}) did not stop within {timeout:.1f}s")
        exited = _wait_for_pid_exit(pid, timeout=max(0.5, deadline - time.monotonic()))
        if not exited and force and remote_pid is not None:
            with contextlib.suppress(OSError):
                os.kill(remote_pid, signal.SIGTERM)
            exited = _wait_for_pid_exit(remote_pid, timeout=2.0)
        if not exited:
            raise DaemonError(f"daemon (pid={pid}) did not exit within {timeout:.1f}s")
        _cleanup_stale_files(resolved, meta)
        return {"stopped": True, "was_running": True, "pid": pid}

    if is_daemon_lock_held(resolved):
        lock_pid = _read_lock_pid(resolved.alive_lock_path) or (meta.pid if meta else None)
        if not force:
            raise DaemonError(
                "daemon lock is held but HTTP endpoint is unresponsive; pass force=True to signal it"
            )
        if lock_pid is not None and lock_pid > 0:
            if lock_pid != os.getpid():
                with contextlib.suppress(OSError):
                    os.kill(lock_pid, signal.SIGTERM)
            if not _wait_for_lock_release(resolved, timeout=max(0.0, deadline - time.monotonic())):
                raise DaemonError(f"unresponsive daemon (pid={lock_pid}) did not stop")
            if not _wait_for_pid_exit(lock_pid, timeout=max(0.5, deadline - time.monotonic())):
                raise DaemonError(f"unresponsive daemon (pid={lock_pid}) did not exit")
        _cleanup_stale_files(resolved, meta)
        return {"stopped": True, "was_running": True, "pid": lock_pid}

    _cleanup_stale_files(resolved, meta)
    return {"stopped": False, "was_running": False, "pid": None}


def restart_daemon(
    paths: DaemonPaths | None = None,
    *,
    if_running: bool = False,
    force: bool = False,
    timeout: float = 10.0,
) -> DaemonConnection | None:
    """Restart the Noah daemon (or no-op if ``if_running=True`` and none is running)."""
    resolved = paths or resolve_daemon_paths()
    status = daemon_status(resolved, timeout=min(1.5, timeout))
    running_or_locked = status.running or is_daemon_lock_held(resolved)
    if if_running and not running_or_locked:
        return None
    if running_or_locked:
        stop_daemon(resolved, force=force, timeout=timeout)
    return ensure_daemon_running(resolved, timeout=timeout)


def restart_daemon_if_idle(
    paths: DaemonPaths | None = None,
    *,
    timeout: float = 10.0,
) -> bool:
    """Recycle a running daemon after an upgrade ONLY when no turns are active."""
    resolved = paths or resolve_daemon_paths()
    status = daemon_status(resolved, timeout=min(1.5, timeout))
    if not status.running:
        return False
    if status.active_turns > 0:
        return False
    try:
        stop_daemon(resolved, force=False, timeout=timeout)
    except DaemonError:
        return False
    ensure_daemon_running(resolved, timeout=timeout)
    return True


# ---------------------------------------------------------------------------
# Lightweight stdlib config/provider/update helpers (for thin `noah run`)
# ---------------------------------------------------------------------------


def _user_config_path() -> Path:
    if configured := os.environ.get("NOAH_CODE_CONFIG"):
        return Path(configured).expanduser().resolve()
    return Path.home() / ".config" / "noah-code" / "config.toml"


def _load_toml_strict(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        with path.open("rb") as fh:
            data = tomllib.load(fh)
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"invalid TOML in {path}: {exc}") from exc
    return data if isinstance(data, dict) else {}


def read_daemon_enabled() -> bool:
    """Read ``[daemon].enabled`` from user config using stdlib ``tomllib`` only."""
    try:
        data = _load_toml_strict(_user_config_path())
    except (OSError, ValueError):
        return True
    daemon_tbl = data.get("daemon")
    if isinstance(daemon_tbl, dict) and isinstance(daemon_tbl.get("enabled"), bool):
        return bool(daemon_tbl["enabled"])
    return True


def _read_stored_providers_stdlib() -> set[str]:
    xdg_data = os.environ.get("XDG_DATA_HOME", "").strip()
    root = Path(xdg_data).expanduser() if xdg_data else Path.home() / ".local" / "share"
    auth_path = root / "noah-code" / "auth.json"
    try:
        parsed = json.loads(auth_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return set()
    if not isinstance(parsed, dict):
        return set()
    stored: set[str] = set()
    for key, record in parsed.items():
        if (
            isinstance(key, str)
            and isinstance(record, dict)
            and record.get("type") == "api"
            and isinstance(record.get("key"), str)
            and record["key"].strip()
        ):
            stored.add(key)
    return stored


def detect_stdlib_provider_default(
    workspace_root: Path | None = None,
) -> tuple[str, str, str] | None:
    """Pure-stdlib equivalent of ``providers.detect_ready_provider_default()``.

    Returns ``(provider_key, default_model_route, source_label)`` ONLY when no
    user/project/env default model is configured. Zero heavy imports, zero network.
    """
    if os.environ.get("NOAH_CODE_MODEL", "").strip():
        return None
    user_data = _load_toml_strict(_user_config_path())
    user_model = user_data.get("model")
    if isinstance(user_model, str) and user_model.strip():
        return None
    if workspace_root is not None:
        proj_data = _load_toml_strict(workspace_root / ".noah-code" / "config.toml")
        proj_model = proj_data.get("model")
        if isinstance(proj_model, str) and proj_model.strip():
            return None

    stored: set[str] | None = None
    for provider_key, model_route, cred_groups in _STDLIB_PROVIDER_PRIORITY:
        for group in cred_groups:
            if all(os.environ.get(var, "").strip() for var in group):
                return (provider_key, model_route, " + ".join(group))
        if stored is None:
            stored = _read_stored_providers_stdlib()
        if provider_key in stored:
            return (provider_key, model_route, "auth.json")
    if os.environ.get("OLLAMA_API_BASE", "").strip():
        return ("ollama", "ollama/qwen3-coder", "OLLAMA_API_BASE")
    return None


def _read_cached_update_notice_stdlib() -> str | None:
    """Read local ``update.json`` without network or ``packaging`` imports."""
    for name in ("NOAH_CODE_NO_UPDATE_CHECK", "CI"):
        raw = os.environ.get(name, "").strip().lower()
        if raw not in {"", "0", "false", "no", "off"}:
            return None
    try:
        user_data = _load_toml_strict(_user_config_path())
    except (OSError, ValueError):
        user_data = {}
    updates_tbl = user_data.get("updates")
    if isinstance(updates_tbl, dict) and updates_tbl.get("check_enabled") is False:
        return None

    xdg_state = os.environ.get("XDG_STATE_HOME", "").strip()
    state_root = Path(xdg_state).expanduser() if xdg_state else Path.home() / ".local" / "state"
    state_path = state_root / "noah-code" / "update.json"
    try:
        payload = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    latest = payload.get("latest")
    if not isinstance(latest, str) or not latest.strip() or latest == __version__:
        return None

    def _ver_tuple(ver: str) -> tuple[int, ...] | None:
        parts = ver.strip().split(".")
        if not parts or any(not p.isdigit() for p in parts):
            return None
        return tuple(int(p) for p in parts)

    cur_t = _ver_tuple(__version__)
    lat_t = _ver_tuple(latest)
    if cur_t is not None and lat_t is not None and lat_t > cur_t:
        return f"update available: {__version__} -> {latest} (install with `noah update`)"
    return None


# ---------------------------------------------------------------------------
# Thin stdlib `noah run` client over AF_UNIX
# ---------------------------------------------------------------------------


def _use_ansi(stream: TextIO) -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    isatty = getattr(stream, "isatty", None)
    return bool(callable(isatty) and isatty())


def _render_cli_event(event: Mapping[str, Any], stream: TextIO) -> None:
    kind = str(event.get("kind", ""))
    text = str(event.get("text", ""))
    meta = event.get("meta")
    meta_dict: Mapping[str, Any] = meta if isinstance(meta, dict) else {}
    ansi = _use_ansi(stream)

    def _write(line: str, *, end: str = "\n") -> None:
        stream.write(line + end)
        stream.flush()

    if kind == "model_stream":
        # Non-interactive thin client renders finalized MESSAGE blocks cleanly.
        return
    if kind == "message":
        _write(text)
    elif kind == "reasoning":
        prefix = "\033[2mthinking:\033[0m " if ansi else "thinking: "
        _write(f"{prefix}{text}")
    elif kind == "tool_start":
        prefix = "\033[36m→\033[0m " if ansi else "→ "
        _write(f"{prefix}{text}")
    elif kind == "tool_finish":
        prefix = "\033[32m✓\033[0m " if ansi else "✓ "
        _write(f"{prefix}{text}")
    elif kind == "shell_chunk":
        _write(text, end="")
    elif kind == "error":
        prefix = "\033[1;31merror:\033[0m " if ansi else "error: "
        _write(f"{prefix}{text}")
    elif kind == "summary":
        _write(f"[summary]\n{text}")
    elif kind == "status":
        if ansi:
            _write(f"\033[2m{text}\033[0m")
        else:
            _write(text)
    elif kind == "stop":
        if str(meta_dict.get("reason", "")).upper() != "DONE" and text:
            _write(f"stop: {text}")
    elif kind == "diff_review":
        _write(text or "(no changes)")


def _prompt_tty_approval(event: Mapping[str, Any], out: TextIO) -> str:
    iid = str(event.get("interaction_id", ""))[:8]
    category = str(event.get("category", "bash"))
    target = str(event.get("target", ""))
    reason = str(event.get("reason", ""))
    out.write(f"\n[Approval {iid}] {category}: {target}\n")
    if reason:
        out.write(f"  {reason}\n")
    out.write("[1] once  [2] session  [3] reject\n")
    out.flush()
    while True:
        try:
            out.write("approve> ")
            out.flush()
            line = sys.stdin.readline()
        except EOFError:
            return "reject"
        if not line:
            return "reject"
        choice = line.strip().lower()
        if choice in {"1", "once", "o", "y", "yes"}:
            return "once"
        if choice in {"2", "session", "s"}:
            return "session"
        if choice in {"3", "reject", "r", "n", "no"}:
            return "reject"
        out.write("Enter 1/2/3\n")
        out.flush()


def _prompt_tty_questions(event: Mapping[str, Any], out: TextIO) -> tuple[list[str], str]:
    raw_prompts = event.get("prompts")
    if not isinstance(raw_prompts, list):
        return [], ""
    selections: list[str] = []
    custom_parts: list[str] = []
    for item in raw_prompts:
        if not isinstance(item, dict):
            continue
        header = str(item.get("header", "Question"))
        question = str(item.get("prompt", item.get("question", "")))
        raw_options = item.get("options")
        options = [str(o) for o in raw_options] if isinstance(raw_options, list) else []
        out.write(f"\n[{header}] {question}\n")
        for idx, opt in enumerate(options, start=1):
            out.write(f"  [{idx}] {opt}\n")
        out.write("answer (number or text)> ")
        out.flush()
        line = sys.stdin.readline()
        if not line:
            continue
        answer = line.strip()
        if not answer:
            continue
        if answer.isdigit():
            pos = int(answer) - 1
            if 0 <= pos < len(options):
                selections.append(options[pos])
                continue
        if answer in options:
            selections.append(answer)
        else:
            custom_parts.append(answer)
    return selections, " ".join(custom_parts).strip()


def _env_truthy(name: str) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def _resolve_user_permission_mode_stdlib() -> str:
    """Resolve saved user permission preference from user config.toml (stdlib only)."""
    data = _load_toml_strict(_user_config_path())
    for key in ("auto_approve", "yolo"):
        if key in data and not isinstance(data[key], bool):
            raise ValueError(f"invalid configuration: {key} must be a boolean")
    if data.get("yolo"):
        return "yolo"
    if data.get("auto_approve") is False:
        return "normal"
    return "auto"


def _build_run_overrides(
    *,
    workspace_root: Path,
    model: str | None,
    reasoning_effort: str | None,
    auto: bool,
    yolo: bool,
    permissions: str | None,
    mode: str | None,
    max_iterations: int | None,
    unsafe_inprocess_code_execution: bool,
    err_stream: TextIO,
) -> tuple[dict[str, Any], bool, bool]:
    """Build session overrides purely in stdlib; return ``(overrides, eff_auto, eff_yolo)``."""
    overrides: dict[str, Any] = {}

    effective_model = model or os.environ.get("NOAH_CODE_MODEL", "").strip() or None
    if effective_model is None:
        detected = detect_stdlib_provider_default(workspace_root)
        if detected is not None:
            _provider_key, detected_model, source = detected
            effective_model = detected_model
            err_stream.write(
                f"Using {detected_model} (from {source}; override with --model)\n"
            )
            err_stream.flush()
    if effective_model:
        overrides["model"] = effective_model

    eff_reasoning = reasoning_effort or os.environ.get("NOAH_CODE_REASONING_EFFORT", "").strip()
    if eff_reasoning:
        overrides["reasoning_effort"] = eff_reasoning.lower()

    eff_mode = mode or os.environ.get("NOAH_CODE_MODE", "").strip()
    if eff_mode:
        overrides["mode"] = eff_mode.lower()

    eff_perm: str
    if yolo:
        eff_perm = "yolo"
    elif auto:
        eff_perm = "auto"
    elif permissions is not None:
        eff_perm = permissions
    elif os.environ.get("NOAH_CODE_AUTO", "").strip():
        eff_perm = "auto" if _env_truthy("NOAH_CODE_AUTO") else "normal"
    else:
        eff_perm = _resolve_user_permission_mode_stdlib()

    # Always send resolved permission_mode & sandbox posture so a default/normal
    # invocation can NEVER silently reattach to a previous idle --yolo / unsafe session.
    overrides["permission_mode"] = eff_perm
    overrides["unsafe_inprocess_code_execution"] = bool(
        unsafe_inprocess_code_execution or _env_truthy("NOAH_CODE_UNSAFE_INPROCESS")
    )

    if max_iterations is not None:
        overrides["max_iterations"] = max_iterations

    is_yolo = eff_perm == "yolo"
    is_auto = eff_perm == "auto"
    return overrides, is_auto, is_yolo


def _emit_json_result(result: dict[str, Any]) -> None:
    payload: dict[str, Any] = {
        "exit_code": int(result.get("exit_code", 0)),
        "explanation": str(result.get("explanation", "")),
        "session_id": result.get("session_id"),
        "status": str(result.get("status", "completed")),
        "run_id": result.get("run_id"),
        "usage": result.get("usage") if isinstance(result.get("usage"), dict) else {},
        "checks": result.get("checks") if isinstance(result.get("checks"), list) else [],
    }
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def run_via_daemon(
    *,
    prompt: str,
    path: str | None = None,
    model: str | None = None,
    reasoning_effort: str | None = None,
    auto: bool = False,
    yolo: bool = False,
    permissions: str | None = None,
    mode: str | None = None,
    max_iterations: int | None = None,
    session_id: str | None = None,
    unsafe_inprocess_code_execution: bool = False,
    json_output: bool = False,
    paths: DaemonPaths | None = None,
    connection: DaemonConnection | None = None,
    connect_timeout: float = 10.0,
) -> int:
    """Execute one ``noah run`` task against the warm AF_UNIX daemon (100% stdlib).

    - Skips importing ``nooa``, ``litellm``, ``pydantic``, ``httpx``, ``rich``, and ``textual``.
    - Leaves the warm workspace host alive in the daemon on exit (detaches client only).
    - Cancels the active turn on ``Ctrl+C`` (``KeyboardInterrupt``).
    - Leaves the turn running in the daemon on terminal ``SIGHUP``.
    """
    out_stream: TextIO = sys.stderr if json_output else sys.stdout
    err_stream: TextIO = sys.stderr

    # Validate workspace path and user/project TOML upfront so errors return EXIT_CONFIG.
    try:
        workspace_root = Path(path).expanduser().resolve() if path else Path.cwd().resolve()
        if not workspace_root.exists():
            raise ValueError(f"workspace path does not exist: {workspace_root}")
        if not workspace_root.is_dir():
            raise ValueError(f"workspace path is not a directory: {workspace_root}")
        overrides, _eff_auto, eff_yolo = _build_run_overrides(
            workspace_root=workspace_root,
            model=model,
            reasoning_effort=reasoning_effort,
            auto=auto,
            yolo=yolo,
            permissions=permissions,
            mode=mode,
            max_iterations=max_iterations,
            unsafe_inprocess_code_execution=unsafe_inprocess_code_execution,
            err_stream=err_stream,
        )
    except (OSError, ValueError) as exc:
        err_msg = str(exc)
        err_stream.write(f"error: {err_msg}\n")
        err_stream.flush()
        if json_output:
            _emit_json_result(
                {
                    "exit_code": EXIT_CONFIG,
                    "explanation": err_msg,
                    "session_id": session_id,
                    "status": "failed",
                }
            )
        return EXIT_CONFIG

    if notice := _read_cached_update_notice_stdlib():
        err_stream.write(notice + "\n")
        err_stream.flush()

    conn = connection or ensure_daemon_running(paths, timeout=connect_timeout)
    client = conn.client(timeout=30.0)
    client_id = f"run-{os.getpid()}-{uuid.uuid4().hex[:8]}"

    active_sid: str | None = session_id
    active_req_id: str | None = None
    stream: SSEStream | None = None
    sighup_received = False

    previous_sighup: Any = None
    installed_sighup = False
    if hasattr(signal, "SIGHUP") and threading.current_thread() is threading.main_thread():
        def _on_sighup(_signum: int, _frame: Any) -> None:
            nonlocal sighup_received
            sighup_received = True
            active_stream = stream
            if active_stream is not None:
                active_stream.close()

        with contextlib.suppress(ValueError, OSError):
            previous_sighup = signal.signal(signal.SIGHUP, _on_sighup)
            installed_sighup = True

    result_payload: dict[str, Any] | None = None
    try:
        try:
            open_kwargs: dict[str, Any] = {
                "cwd": str(workspace_root),
                "client_id": client_id,
                "overrides": overrides or None,
            }
            if session_id is not None:
                open_kwargs["session_id"] = session_id
            elif max_iterations is not None:
                # max_iterations has no live RPC mutation; evict idle session to apply cleanly.
                open_kwargs["force_new"] = True
            else:
                open_kwargs["reuse_idle"] = True

            try:
                opened = client.open_session(**open_kwargs)
            except DaemonError as exc:
                if exc.status == 409 and session_id is None and open_kwargs.get("reuse_idle"):
                    # Incompatible overrides on an idle unattached session -> evict & open fresh.
                    open_kwargs.pop("reuse_idle", None)
                    open_kwargs["force_new"] = True
                    opened = client.open_session(**open_kwargs)
                else:
                    raise

            active_sid = str(opened["session_id"])
            after_seq = int(opened.get("sequence", 0))

            # When reusing an idle session, explicitly apply any differing model/reasoning/mode.
            if opened.get("reattached") and not opened.get("active"):
                mutated = False
                desired_model = overrides.get("model")
                desired_effort = overrides.get("reasoning_effort")
                if (
                    isinstance(desired_model, str)
                    and desired_model != opened.get("model")
                ) or (
                    isinstance(desired_effort, str)
                    and desired_effort != opened.get("reasoning_effort")
                ):
                    switch_payload: dict[str, Any] = {
                        "action": "switch_model",
                        "model": (
                            desired_model
                            if isinstance(desired_model, str)
                            else str(opened.get("model", ""))
                        ),
                    }
                    if isinstance(desired_effort, str):
                        switch_payload["reasoning_effort"] = desired_effort
                    client.config_action(active_sid, switch_payload)
                    mutated = True
                desired_mode = overrides.get("mode")
                if isinstance(desired_mode, str) and desired_mode != opened.get("mode"):
                    client.config_action(active_sid, {"action": "set_mode", "mode": desired_mode})
                    mutated = True
                if mutated:
                    refreshed = client.get_session(active_sid)
                    after_seq = int(refreshed.get("sequence", after_seq) or after_seq)

            submitted = client.submit_prompt(active_sid, prompt, queue=False)
            raw_req_id = submitted.get("request_id")
            active_req_id = str(raw_req_id) if raw_req_id is not None else None

            is_tty = sys.stdin is not None and bool(
                getattr(sys.stdin, "isatty", lambda: False)()
            )

            while result_payload is None and not sighup_received:
                stream = client.open_events(
                    active_sid,
                    after=after_seq,
                    client_id=client_id,
                    connect_timeout=15.0,
                    read_timeout=30.0,
                )
                try:
                    for event in stream:
                        if sighup_received:
                            break
                        seq = event.get("sequence")
                        if isinstance(seq, int) and seq > after_seq:
                            after_seq = seq
                        kind = str(event.get("kind", ""))
                        if kind in {"heartbeat", "state_sync", "replay_gap"}:
                            continue
                        if kind == "session_closed":
                            break
                        if kind == "turn_complete" and (
                            active_req_id is None or event.get("request_id") == active_req_id
                        ):
                            raw_res = event.get("result")
                            result_payload = raw_res if isinstance(raw_res, dict) else {}
                            result_payload.setdefault("session_id", active_sid)
                            break
                        if kind == "interaction":
                            iid = str(event.get("interaction_id", ""))
                            itype = str(event.get("type", ""))
                            if itype == "approval":
                                if eff_yolo:
                                    choice = "once"
                                elif is_tty:
                                    choice = _prompt_tty_approval(event, out_stream)
                                else:
                                    # Non-TTY escalated approvals (including under --auto, where
                                    # routine asks are already auto-approved server-side) reject.
                                    choice = "reject"
                                with contextlib.suppress(DaemonError):
                                    client.answer_interaction(
                                        active_sid, iid, {"choice": choice}
                                    )
                            elif itype == "question":
                                if is_tty:
                                    selections, custom = _prompt_tty_questions(event, out_stream)
                                else:
                                    selections, custom = [], ""
                                with contextlib.suppress(DaemonError):
                                    client.answer_interaction(
                                        active_sid,
                                        iid,
                                        {"selections": selections, "custom": custom},
                                    )
                            continue
                        _render_cli_event(event, out_stream)
                except TimeoutError:
                    # Heartbeat missed; reconnect from after_seq unless SIGHUP arrived.
                    continue
                finally:
                    stream.close()
                    stream = None

                if result_payload is None and not sighup_received:
                    # Stream closed cleanly before turn_complete -> check session snapshot once.
                    snap = client.get_session(active_sid)
                    if not snap.get("active") and isinstance(snap.get("result"), dict):
                        result_payload = snap["result"]
                        result_payload.setdefault("session_id", active_sid)
                        break
                    raise DaemonError("daemon event stream closed before turn_complete")

        except KeyboardInterrupt:
            if active_sid is not None:
                with contextlib.suppress(Exception):
                    client.cancel(active_sid, request_id=active_req_id)
            result_payload = {
                "exit_code": EXIT_SIGINT,
                "explanation": "cancelled",
                "session_id": active_sid,
                "status": "cancelled",
            }
        except DaemonError as exc:
            if sighup_received:
                return EXIT_SIGHUP
            err_code = EXIT_CONFIG if exc.status in {400, 403, 404} else EXIT_AGENT
            err_msg = str(exc)
            err_stream.write(f"error: {err_msg}\n")
            err_stream.flush()
            result_payload = {
                "exit_code": err_code,
                "explanation": err_msg,
                "session_id": active_sid,
                "status": "failed",
            }
        except Exception as exc:  # noqa: BLE001
            if sighup_received:
                return EXIT_SIGHUP
            err_msg = str(exc)
            err_stream.write(f"error: {err_msg}\n")
            err_stream.flush()
            result_payload = {
                "exit_code": EXIT_AGENT,
                "explanation": err_msg,
                "session_id": active_sid,
                "status": "failed",
            }
    finally:
        if stream is not None:
            stream.close()
        if active_sid is not None:
            # Always detach (never DELETE session!) so warm host stays alive in daemon.
            with contextlib.suppress(Exception):
                client.detach_session(active_sid, client_id)
        if installed_sighup and hasattr(signal, "SIGHUP"):
            with contextlib.suppress(ValueError, OSError):
                signal.signal(signal.SIGHUP, previous_sighup)

    if sighup_received:
        # Terminal hung up: leave the turn running in the daemon without cancelling!
        return EXIT_SIGHUP

    assert result_payload is not None
    if json_output:
        _emit_json_result(result_payload)
    return int(result_payload.get("exit_code", 0))
