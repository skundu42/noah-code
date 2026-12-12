"""Lazy Language Server Protocol navigation and compact repository symbols."""

from __future__ import annotations

import ast
import asyncio
import atexit
import contextlib
import hashlib
import json
import os
import re
import signal
import subprocess
import threading
import time
from collections import Counter, OrderedDict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import urlparse
from urllib.request import url2pathname

from nooa import Skill, hidden, spec

from noah_code.approvals import ApprovalBroker
from noah_code.credentials import scrubbed_subprocess_env
from noah_code.lsp_catalog import (
    LANGUAGE_EXTENSIONS,
    ResolvedServer,
    detect_project_root,
    detect_workspace_language_samples,
    install_hint_for_language,
    language_family,
    language_for_path,
    normalize_language,
    resolve_server_command,
    server_candidates_for_language,
)
from noah_code.permissions import PermissionCategory, PermissionEngine, is_secret_path
from noah_code.secure_files import read_text_bounded
from noah_code.workspace import Workspace, parse_porcelain_z

_LANGUAGES: dict[str, str] = LANGUAGE_EXTENSIONS

_FILE_CHANGE_CREATED = 1
_FILE_CHANGE_CHANGED = 2
_FILE_CHANGE_DELETED = 3

_MAX_CONSECUTIVE_START_FAILURES = 2

_ACTIVE_PIDS_LOCK = threading.Lock()
_ACTIVE_LSP_PIDS: set[int] = set()


def _register_lsp_pid(pid: int) -> None:
    with _ACTIVE_PIDS_LOCK:
        _ACTIVE_LSP_PIDS.add(pid)


def _unregister_lsp_pid(pid: int) -> None:
    with _ACTIVE_PIDS_LOCK:
        _ACTIVE_LSP_PIDS.discard(pid)


def _cleanup_active_lsp_processes() -> None:
    with _ACTIVE_PIDS_LOCK:
        pids = list(_ACTIVE_LSP_PIDS)
        _ACTIVE_LSP_PIDS.clear()
    for pid in pids:
        with contextlib.suppress(OSError):
            if os.name != "nt":
                os.killpg(pid, signal.SIGKILL)
            else:
                os.kill(pid, signal.SIGTERM)


atexit.register(_cleanup_active_lsp_processes)

_SYMBOL_KINDS = {
    2: "module",
    5: "class",
    6: "method",
    7: "property",
    8: "field",
    9: "constructor",
    10: "enum",
    11: "interface",
    12: "function",
    13: "variable",
    14: "constant",
    23: "struct",
    26: "type",
}

_SEVERITY = {1: "error", 2: "warning", 3: "info", 4: "hint"}


def _diagnostic_key(item: dict[str, Any]) -> tuple[int, str, str, str]:
    """Stable identity for delta comparisons across edits (invariant to line shifts)."""
    severity = int(item.get("severity", 3))
    source = str(item.get("source") or "").strip()
    raw_code = item.get("code")
    code = str(raw_code).strip() if raw_code is not None else ""
    message = " ".join(str(item.get("message", "diagnostic")).split())
    return (severity, source, code, message)


def _format_diagnostic_line(
    rel: str,
    item: dict[str, Any],
    *,
    is_new: bool = False,
) -> str:
    start = (item.get("range") or {}).get("start") or {}
    line_no = int(start.get("line", 0)) + 1
    col_no = int(start.get("character", 0)) + 1
    severity = _SEVERITY.get(int(item.get("severity", 3)), "info")
    sev_label = f"new {severity}" if is_new else severity
    source = str(item.get("source") or "").strip()
    raw_code = item.get("code")
    code = str(raw_code).strip() if raw_code is not None and str(raw_code).strip() else ""
    if source and code:
        origin = f" [{source}({code})]"
    elif source:
        origin = f" [{source}]"
    elif code:
        origin = f" [{code}]"
    else:
        origin = ""
    message = " ".join(str(item.get("message", "diagnostic")).split())
    return f"{rel}:{line_no}:{col_no} [{sev_label}]{origin} {message}"


@dataclass(frozen=True)
class RepositorySymbol:
    path: str
    line: int
    kind: str
    name: str
    detail: str = ""

    def render(self) -> str:
        suffix = f" — {self.detail}" if self.detail else ""
        return f"{self.path}:{self.line}  {self.kind} {self.name}{suffix}"


def _path_uri(path: Path) -> str:
    return path.resolve().as_uri()


def _uri_path(uri: str) -> Path:
    parsed = urlparse(uri)
    if parsed.scheme != "file":
        raise ValueError(f"unsupported LSP URI: {uri}")
    path_part = url2pathname(parsed.path)
    if parsed.netloc and parsed.netloc not in {"", "localhost"}:
        path_part = f"//{parsed.netloc}{path_part}"
    return Path(path_part)


def _is_secret_uri(uri: str, root: Path) -> bool:
    try:
        path = _uri_path(uri)
    except ValueError:
        return False
    try:
        rel = path.resolve().relative_to(root.resolve())
        return is_secret_path(rel)
    except (OSError, ValueError):
        return is_secret_path(path.name)


def _position_for_file(resolved: Path, line: int, column: int) -> dict[str, int]:
    if line < 1 or column < 1:
        raise ValueError("line and column are 1-indexed and must be positive")
    try:
        lines = resolved.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return {"line": line - 1, "character": column - 1}
    if 1 <= line <= len(lines):
        prefix = lines[line - 1][: column - 1]
        utf16_col = len(prefix.encode("utf-16-le")) // 2
        return {"line": line - 1, "character": utf16_col}
    return {"line": line - 1, "character": column - 1}


def _utf16_offset_to_index(line: str, utf16_col: int) -> int:
    """Translate an LSP UTF-16 code-unit offset into a Python string index."""
    if utf16_col <= 0:
        return 0
    units = 0
    for idx, ch in enumerate(line):
        if units >= utf16_col:
            return idx
        units += 2 if ord(ch) > 0xFFFF else 1
    return len(line)


def _apply_lsp_text_edits(text: str, edits: list[dict[str, Any]]) -> str:
    """Apply LSP TextEdits to a UTF-8 file string, rejecting overlapping ranges."""
    if not edits:
        return text
    lines = text.splitlines(keepends=True)
    line_starts: list[int] = []
    offset = 0
    for line in lines:
        line_starts.append(offset)
        offset += len(line)
    line_starts.append(offset)

    def _to_char_offset(pos: dict[str, Any]) -> int:
        lineno = int(pos.get("line", 0))
        char = int(pos.get("character", 0))
        if lineno < 0:
            return 0
        if lineno >= len(lines):
            return len(text)
        line_body = lines[lineno].rstrip("\r\n")
        return line_starts[lineno] + _utf16_offset_to_index(line_body, char)

    spans: list[tuple[int, int, str]] = []
    for edit in edits:
        rng = edit.get("range") or {}
        start = _to_char_offset(rng.get("start") or {})
        end = _to_char_offset(rng.get("end") or rng.get("start") or {})
        if end < start:
            raise ValueError("invalid LSP TextEdit range: end precedes start")
        spans.append((start, end, str(edit.get("newText", ""))))

    spans.sort(key=lambda item: (item[0], item[1]))
    for prev, nxt in zip(spans, spans[1:], strict=False):
        if nxt[0] < prev[1]:
            raise ValueError("overlapping LSP TextEdits cannot be applied safely")

    updated = text
    for start, end, new_text in reversed(spans):
        updated = updated[:start] + new_text + updated[end:]
    return updated


def _location_text(item: dict[str, Any], root: Path) -> str:
    target = item.get("targetUri") or item.get("uri") or ""
    target_range = item.get("targetSelectionRange") or item.get("range") or {}
    start = target_range.get("start", {})
    try:
        path = _uri_path(target)
        display = str(path.relative_to(root)) if path.is_relative_to(root) else str(path)
    except (ValueError, TypeError):
        display = str(target)
    return f"{display}:{int(start.get('line', 0)) + 1}:{int(start.get('character', 0)) + 1}"


class _LSPClient:
    """Small JSON-RPC stdio client with owned process lifecycle."""

    def __init__(
        self,
        root: Path,
        command: tuple[str, ...],
        *,
        timeout: float,
        initialization_options: dict[str, Any] | None = None,
        workspace_settings: dict[str, Any] | None = None,
        source: str = "PATH",
    ) -> None:
        self.root = root
        self.command = command
        self.timeout = timeout
        self.source = source
        self._initialization_options: dict[str, Any] = dict(initialization_options or {})
        self._workspace_settings: dict[str, Any] = dict(workspace_settings or {})
        self.server_capabilities: dict[str, Any] = {}
        self.process: asyncio.subprocess.Process | None = None
        self._reader_task: asyncio.Task[None] | None = None
        self._stderr_task: asyncio.Task[None] | None = None
        self._background_tasks: set[asyncio.Task[Any]] = set()
        self._pending: dict[int, asyncio.Future[Any]] = {}
        self._next_id = 0
        self._start_lock = asyncio.Lock()
        self._write_lock = asyncio.Lock()
        self._diagnostics: dict[str, list[dict[str, Any]]] = {}
        self._pull_diagnostics: dict[str, list[dict[str, Any]]] = {}
        self._diagnostic_result_ids: dict[str, str] = {}
        self._diagnostic_events: dict[str, asyncio.Event] = {}
        self._open_documents: dict[str, tuple[tuple[int, int], int, Path, str]] = {}
        self._open_document_hashes: dict[str, str] = {}
        self._active_progress: dict[str, dict[str, Any]] = {}
        self._seen_diagnostics = False
        self._started_at = 0.0
        self._closing = False
        self._closed = False

    def _healthy(self) -> bool:
        """True only while the transport can still deliver responses."""

        return (
            not self._closed
            and not self._closing
            and self.process is not None
            and self.process.returncode is None
            and self._reader_task is not None
            and not self._reader_task.done()
        )

    @staticmethod
    def _close_process_stdin(process: asyncio.subprocess.Process) -> None:
        if process.stdin is not None:
            with contextlib.suppress(Exception):
                process.stdin.close()

    @staticmethod
    def _close_process_transport(process: asyncio.subprocess.Process) -> None:
        _LSPClient._close_process_stdin(process)
        transport = getattr(process, "_transport", None)
        if transport is not None:
            with contextlib.suppress(Exception):
                transport.close()

    @staticmethod
    def _kill_sync(process: asyncio.subprocess.Process) -> None:
        """Synchronously terminate a subprocess group (safe inside cancellation handlers)."""
        _LSPClient._close_process_stdin(process)
        if process.returncode is None:
            with contextlib.suppress(OSError):
                if os.name != "nt":
                    os.killpg(process.pid, signal.SIGKILL)
                else:
                    process.kill()

    async def _terminate(self, process: asyncio.subprocess.Process) -> None:
        """Kill a process and its whole session group, reap it, and close pipes cleanly."""

        self._close_process_stdin(process)
        if process.returncode is None:
            self._kill_sync(process)
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(process.wait(), timeout=1.0)
        _unregister_lsp_pid(process.pid)
        self._close_process_transport(process)

    def _fail_pending(self, exc: BaseException) -> None:
        for future in list(self._pending.values()):
            if not future.done():
                future.set_exception(exc)

    async def _cancel_pump_tasks(self) -> None:
        reader, self._reader_task = self._reader_task, None
        stderr, self._stderr_task = self._stderr_task, None
        bg = list(self._background_tasks)
        self._background_tasks.clear()
        for task in (reader, stderr, *bg):
            if task is not None:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task

    async def start(self) -> None:
        if self._closed or self._closing:
            raise RuntimeError("LSP client is closed")
        if self._healthy():
            return
        async with self._start_lock:
            if self._closed or self._closing:
                raise RuntimeError("LSP client is closed")
            if self._healthy():
                return
            stale, self.process = self.process, None
            await self._cancel_pump_tasks()
            reopen: list[tuple[Path, str]] = [
                (doc_path, doc_lang)
                for _stamp, _version, doc_path, doc_lang in self._open_documents.values()
            ]
            self._open_documents.clear()
            self._open_document_hashes.clear()
            self._diagnostics.clear()
            self._pull_diagnostics.clear()
            self._diagnostic_result_ids.clear()
            self._diagnostic_events.clear()
            self._active_progress.clear()
            self.server_capabilities = {}
            self._seen_diagnostics = False
            self._started_at = time.monotonic()
            if stale is not None:
                # Never drop a live handle: the old server would leak.
                await self._terminate(stale)
            proc = await asyncio.create_subprocess_exec(
                *self.command,
                cwd=self.root,
                env=scrubbed_subprocess_env(),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                start_new_session=os.name != "nt",
            )
            _register_lsp_pid(proc.pid)
            self.process = proc
            try:
                if self._closed or self._closing:
                    raise RuntimeError("LSP client is closed")
                self._reader_task = asyncio.create_task(self._read_loop(), name="noah-lsp-reader")
                self._stderr_task = asyncio.create_task(
                    self._drain_stderr(), name="noah-lsp-stderr"
                )
                initialize: dict[str, Any] = {
                    "processId": os.getpid(),
                    "clientInfo": {"name": "noah-code", "version": "0.2"},
                    "rootUri": _path_uri(self.root),
                    "workspaceFolders": [{"uri": _path_uri(self.root), "name": self.root.name}],
                    "capabilities": {
                        "workspace": {
                            "workspaceFolders": True,
                            "configuration": True,
                            "didChangeWatchedFiles": {"dynamicRegistration": False},
                            "symbol": {"dynamicRegistration": False},
                        },
                        "window": {
                            "workDoneProgress": True,
                        },
                        "textDocument": {
                            "definition": {"linkSupport": True},
                            "typeDefinition": {"linkSupport": True},
                            "implementation": {"linkSupport": True},
                            "references": {},
                            "hover": {"contentFormat": ["markdown", "plaintext"]},
                            "documentSymbol": {"hierarchicalDocumentSymbolSupport": True},
                            "rename": {"prepareSupport": True},
                            "callHierarchy": {"dynamicRegistration": False},
                            "codeAction": {
                                "codeActionLiteralSupport": {
                                    "codeActionKind": {
                                        "valueSet": [
                                            "quickfix",
                                            "refactor",
                                            "refactor.extract",
                                            "refactor.inline",
                                            "refactor.rewrite",
                                            "source",
                                            "source.organizeImports",
                                            "source.fixAll",
                                        ]
                                    }
                                }
                            },
                            "diagnostic": {"dynamicRegistration": False},
                            "publishDiagnostics": {
                                "relatedInformation": True,
                                "versionSupport": True,
                                "codeDescriptionSupport": True,
                            },
                            "synchronization": {
                                "didSave": True,
                                "willSave": False,
                                "willSaveWaitUntil": False,
                            },
                        },
                    },
                }
                if self._initialization_options:
                    initialize["initializationOptions"] = dict(self._initialization_options)
                init_result = await self._request_started(
                    "initialize", initialize, timeout=max(self.timeout, 10.0)
                )
                if self._closed or self._closing:
                    raise RuntimeError("LSP client is closed")
                if isinstance(init_result, dict):
                    caps = init_result.get("capabilities")
                    if isinstance(caps, dict):
                        self.server_capabilities = dict(caps)
                await self._notify_started("initialized", {})
            except BaseException:
                process, self.process = self.process, None
                if process is not None:
                    self._kill_sync(process)
                    with contextlib.suppress(BaseException):
                        await self._terminate(process)
                with contextlib.suppress(BaseException):
                    await self._cancel_pump_tasks()
                raise
            for doc_path, doc_lang in reopen:
                if doc_path.is_file():
                    with contextlib.suppress(Exception):
                        await self.open_document(doc_path, doc_lang)

    async def request(
        self, method: str, params: dict[str, Any], *, timeout: float | None = None
    ) -> Any:
        await self.start()
        try:
            return await self._request_started(method, params, timeout=timeout)
        except (BrokenPipeError, ConnectionResetError, RuntimeError):
            if self._healthy() or self._closed or self._closing:
                raise
            await self.start()
            return await self._request_started(method, params, timeout=timeout)

    async def _request_started(
        self, method: str, params: dict[str, Any], *, timeout: float | None = None
    ) -> Any:
        self._next_id += 1
        request_id = self._next_id
        future = asyncio.get_running_loop().create_future()
        self._pending[request_id] = future
        await self._send({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params})
        try:
            return await asyncio.wait_for(future, timeout=timeout or self.timeout)
        finally:
            self._pending.pop(request_id, None)

    async def notify(self, method: str, params: dict[str, Any]) -> None:
        await self.start()
        await self._notify_started(method, params)

    async def _notify_started(self, method: str, params: dict[str, Any]) -> None:
        await self._send({"jsonrpc": "2.0", "method": method, "params": params})

    def _wants_save_text(self) -> bool:
        sync_cap = self.server_capabilities.get("textDocumentSync")
        if isinstance(sync_cap, dict):
            save_cap = sync_cap.get("save")
            if isinstance(save_cap, dict):
                return bool(save_cap.get("includeText"))
        return False

    async def _send_did_save(self, uri: str, text: str) -> None:
        params: dict[str, Any] = {"textDocument": {"uri": uri}}
        if self._wants_save_text():
            params["text"] = text
        await self.notify("textDocument/didSave", params)

    async def open_document(
        self, path: Path, language: str, *, notify_save: bool = False
    ) -> str:
        uri = _path_uri(path)
        previous = self._open_documents.get(uri)
        if not path.is_file():
            if previous is not None:
                self._open_documents.pop(uri, None)
                self._open_document_hashes.pop(uri, None)
                self._diagnostics.pop(uri, None)
                self._pull_diagnostics.pop(uri, None)
                self._diagnostic_result_ids.pop(uri, None)
                self._diagnostic_events.pop(uri, None)
                with contextlib.suppress(Exception):
                    await self.notify("textDocument/didClose", {"textDocument": {"uri": uri}})
            raise FileNotFoundError(f"document does not exist: {path}")
        stat = path.stat()
        stamp = (stat.st_mtime_ns, stat.st_size)
        if previous and previous[0] == stamp and not notify_save:
            return uri
        text = path.read_text(errors="replace")
        digest = hashlib.blake2b(text.encode("utf-8", errors="replace"), digest_size=16).hexdigest()
        if previous and previous[0] == stamp and self._open_document_hashes.get(uri) == digest:
            if notify_save:
                self._diagnostic_events.setdefault(uri, asyncio.Event()).clear()
                await self._send_did_save(uri, text)
            return uri
        version = (previous[1] + 1) if previous else 1
        # Update version and clear event before sending so version-tagged
        # synchronous diagnostics match while stale older-version publishes are ignored.
        self._open_documents[uri] = (stamp, version, path, language)
        self._open_document_hashes[uri] = digest
        self._diagnostic_events.setdefault(uri, asyncio.Event()).clear()
        try:
            if previous:
                await self.notify(
                    "textDocument/didChange",
                    {
                        "textDocument": {"uri": uri, "version": version},
                        "contentChanges": [{"text": text}],
                    },
                )
            else:
                await self.notify(
                    "textDocument/didOpen",
                    {
                        "textDocument": {
                            "uri": uri,
                            "languageId": language,
                            "version": version,
                            "text": text,
                        }
                    },
                )
            if notify_save:
                await self._send_did_save(uri, text)
        except Exception:
            if previous is not None:
                self._open_documents[uri] = previous
            else:
                self._open_documents.pop(uri, None)
                self._open_document_hashes.pop(uri, None)
            raise
        return uri

    async def sync_document(self, path: Path) -> None:
        uri = _path_uri(path)
        previous = self._open_documents.get(uri)
        if previous is None:
            return
        if not path.is_file():
            self._open_documents.pop(uri, None)
            self._open_document_hashes.pop(uri, None)
            self._diagnostics.pop(uri, None)
            self._pull_diagnostics.pop(uri, None)
            self._diagnostic_result_ids.pop(uri, None)
            self._diagnostic_events.pop(uri, None)
            with contextlib.suppress(Exception):
                await self.notify("textDocument/didClose", {"textDocument": {"uri": uri}})
            return
        language = previous[3] if len(previous) >= 4 else "plaintext"
        with contextlib.suppress(Exception):
            await self.open_document(path, language, notify_save=True)

    async def notify_watched_files(self, changes: Sequence[tuple[Path, int]]) -> None:
        """Send ``workspace/didChangeWatchedFiles`` to an already-healthy server."""
        if not changes or not self._healthy():
            return
        payload = [
            {"uri": _path_uri(path), "type": int(change_type)} for path, change_type in changes
        ]
        with contextlib.suppress(Exception):
            await self._notify_started("workspace/didChangeWatchedFiles", {"changes": payload})

    def cached_diagnostics_for_uri(self, uri: str) -> list[dict[str, Any]] | None:
        """Return currently cached diagnostics for ``uri`` if the document was already tracked."""
        has_pull = uri in self._pull_diagnostics
        has_push = uri in self._diagnostics
        if not has_pull and not has_push and uri not in self._open_documents:
            return None
        combined: list[dict[str, Any]] = []
        seen: set[tuple[int, str, str, str]] = set()
        for bucket in (self._pull_diagnostics.get(uri) or (), self._diagnostics.get(uri) or ()):
            for item in bucket:
                key = _diagnostic_key(item)
                if key not in seen:
                    seen.add(key)
                    combined.append(item)
        return combined

    async def wait_diagnostics(
        self,
        uri: str,
        timeout: float | None = None,
        *,
        retries: int = 3,
    ) -> list[dict[str, Any]]:
        """Wait for pushed diagnostics with adaptive retry slices for cold LSP servers."""
        event = self._diagnostic_events.setdefault(uri, asyncio.Event())
        if event.is_set():
            return self._diagnostics.get(uri, [])

        is_cold = not self._seen_diagnostics or (
            self._started_at > 0.0 and (time.monotonic() - self._started_at) < 5.0
        )
        if timeout is None:
            slices: tuple[float, ...] = (0.35, 0.75, 1.4) if is_cold else (0.35, 0.45)
        else:
            budget = max(float(timeout), 0.0)
            attempts = max(int(retries), 1)
            if attempts == 1 or budget <= 0.0:
                slices = (budget,)
            else:
                weights = [2**idx for idx in range(attempts)]
                total_w = sum(weights)
                slices = tuple(budget * (w / total_w) for w in weights)

        for slice_timeout in slices:
            if event.is_set():
                break
            try:
                await asyncio.wait_for(event.wait(), timeout=slice_timeout)
                break
            except TimeoutError:
                continue
        return self._diagnostics.get(uri, [])

    async def _send(self, message: dict[str, Any]) -> None:
        if (
            self.process is None
            or self.process.stdin is None
            or self.process.returncode is not None
        ):
            raise RuntimeError(f"LSP server exited: {' '.join(self.command)}")
        body = json.dumps(message, separators=(",", ":")).encode()
        frame = f"Content-Length: {len(body)}\r\n\r\n".encode() + body
        async with self._write_lock:
            self.process.stdin.write(frame)
            await self.process.stdin.drain()

    async def _read_loop(self) -> None:
        assert self.process is not None and self.process.stdout is not None
        stream = self.process.stdout
        try:
            while True:
                headers: dict[str, str] = {}
                while True:
                    line = await stream.readline()
                    if not line:
                        raise EOFError
                    if line in {b"\r\n", b"\n"}:
                        break
                    key, _, value = line.decode(errors="replace").partition(":")
                    headers[key.lower().strip()] = value.strip()
                length = int(headers.get("content-length", "0"))
                if length <= 0:
                    continue
                message = json.loads(await stream.readexactly(length))
                self._handle_message(message)
        except (EOFError, asyncio.CancelledError):
            pass
        except Exception as exc:  # noqa: BLE001
            self._fail_pending(exc)
        finally:
            self._fail_pending(RuntimeError("LSP server closed"))
            if self.process is not None and self.process.returncode is not None:
                _unregister_lsp_pid(self.process.pid)

    def _schedule_send(self, message: dict[str, Any]) -> None:
        if not self._healthy():
            return
        with contextlib.suppress(RuntimeError):
            loop = asyncio.get_running_loop()
            task = loop.create_task(self._send_response_safe(message))
            self._background_tasks.add(task)
            task.add_done_callback(self._background_tasks.discard)

    async def _send_response_safe(self, message: dict[str, Any]) -> None:
        with contextlib.suppress(Exception):
            await self._send(message)

    def _lookup_workspace_setting(self, section: str | None) -> Any:
        if not section:
            return dict(self._workspace_settings)
        current: Any = self._workspace_settings
        for part in section.split("."):
            if isinstance(current, dict) and part in current:
                current = current[part]
            else:
                return {}
        return dict(current) if isinstance(current, dict) else current

    def _handle_message(self, message: dict[str, Any]) -> None:
        method = message.get("method")
        if isinstance(method, str) and "id" in message and message["id"] is not None:
            params = message.get("params") or {}
            msg_id = message["id"]
            if method == "workspace/configuration":
                items = params.get("items") or []
                reply: dict[str, Any] = {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": [
                        self._lookup_workspace_setting(
                            item.get("section") if isinstance(item, dict) else None
                        )
                        for item in items
                    ],
                }
            elif method == "workspace/workspaceFolders":
                reply = {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": [{"uri": _path_uri(self.root), "name": self.root.name}],
                }
            elif method in {
                "window/showMessageRequest",
                "client/registerCapability",
                "client/unregisterCapability",
                "window/workDoneProgress/create",
                "workspace/semanticTokens/refresh",
                "workspace/diagnostic/refresh",
                "workspace/codeLens/refresh",
                "workspace/inlayHint/refresh",
                "workspace/foldingRange/refresh",
            }:
                reply = {"jsonrpc": "2.0", "id": msg_id, "result": None}
            else:
                reply = {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "error": {"code": -32601, "message": f"Method not found: {method}"},
                }
            self._schedule_send(reply)
            return
        try:
            request_id = int(message["id"])
        except (KeyError, TypeError, ValueError):
            request_id = None
        future = self._pending.pop(request_id, None) if request_id is not None else None
        if future is not None:
            # wait_for cancels the future on timeout before the caller can pop
            # it; a response landing in that window must not crash the loop.
            if future.done():
                return
            if "error" in message:
                future.set_exception(RuntimeError(str(message["error"])))
            else:
                future.set_result(message.get("result"))
            return
        if method == "textDocument/publishDiagnostics":
            params = message.get("params", {})
            uri = str(params.get("uri", ""))
            pub_version = params.get("version")
            open_doc = self._open_documents.get(uri)
            if (
                pub_version is not None
                and open_doc is not None
                and isinstance(pub_version, int)
                and pub_version < open_doc[1]
            ):
                # Discard stale diagnostics published for a superseded document version.
                return
            self._seen_diagnostics = True
            self._diagnostics[uri] = list(params.get("diagnostics") or [])
            self._diagnostic_events.setdefault(uri, asyncio.Event()).set()
        elif method == "$/progress":
            params = message.get("params") or {}
            token = str(params.get("token", ""))
            value = params.get("value")
            if token and isinstance(value, dict):
                kind = value.get("kind")
                if kind == "begin":
                    self._active_progress[token] = dict(value)
                elif kind == "report":
                    self._active_progress.setdefault(token, {}).update(value)
                elif kind == "end":
                    self._active_progress.pop(token, None)

    async def _drain_stderr(self) -> None:
        assert self.process is not None and self.process.stderr is not None
        try:
            while await self.process.stderr.read(4096):
                pass
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - draining is best-effort
            pass

    async def close(self) -> None:
        if self._closed:
            return
        self._closing = True
        if self._start_lock.locked():
            # Unblock any concurrent `start()` stuck waiting on `initialize`.
            self._fail_pending(RuntimeError("LSP client closed"))
            if self.process is not None and self.process.returncode is None:
                self._kill_sync(self.process)
        async with self._start_lock:
            if self._closed:
                return
            if self.process is not None and self.process.returncode is None:
                with contextlib.suppress(Exception):
                    # Use the already-started transport directly: setting
                    # ``_closed`` first makes the public request path reject its
                    # own graceful-shutdown request.
                    await self._request_started("shutdown", {}, timeout=1.0)
                with contextlib.suppress(Exception):
                    await self._notify_started("exit", {})
            self._closed = True
            if self.process is not None and self.process.returncode is None:
                self._close_process_stdin(self.process)
                with contextlib.suppress(OSError):
                    if os.name != "nt":
                        os.killpg(self.process.pid, signal.SIGTERM)
                    else:
                        self.process.terminate()
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(self.process.wait(), timeout=1.0)
            if self.process is not None:
                # Escalate to a process-group SIGKILL and reap; the server may have
                # spawned children of its own that would otherwise linger.
                await self._terminate(self.process)
            await self._cancel_pump_tasks()
            self._fail_pending(RuntimeError("LSP client closed"))
            self._active_progress.clear()


_IDENT_RE = re.compile(r"[A-Za-z_$][A-Za-z0-9_$]*")
_CONTROL_KEYWORDS = frozenset(
    {
        "if",
        "else",
        "for",
        "while",
        "switch",
        "catch",
        "synchronized",
        "return",
        "sizeof",
        "alignof",
        "decltype",
        "throw",
        "new",
        "delete",
        "case",
        "do",
        "try",
    }
)

_RUST_DECL_RE = re.compile(
    r"^\s*(?:pub(?:\s*\([^)]*\))?\s+)?"
    r"(?:(?:default|const|async|unsafe|extern(?:\s+\"[^\"]*\")?)\s+)*"
    r"(?P<kind>fn|struct|enum|trait|type|mod)\s+"
    r"(?P<name>[A-Za-z_]\w*)",
    re.MULTILINE,
)

_GO_METHOD_RE = re.compile(
    r"^\s*func\s*\(\s*(?:[A-Za-z_]\w*\s+)?\*?\s*(?P<recv>[A-Za-z_]\w*)(?:\[[^\]]*\])?\s*\)\s*"
    r"(?P<name>[A-Za-z_]\w*)\s*(?:\[[^\]]*\])?\s*\(",
    re.MULTILINE,
)
_GO_FUNC_RE = re.compile(
    r"^\s*func\s+(?P<name>[A-Za-z_]\w*)\s*(?:\[[^\]]*\])?\s*\(",
    re.MULTILINE,
)
_GO_TYPE_RE = re.compile(
    r"^\s*type\s+(?P<name>[A-Za-z_]\w*)(?:\s*\[[^\]]*\])?\s+(?:=\s*)?(?P<tkind>struct|interface)\b"
    r"|^\s*type\s+(?P<alias>[A-Za-z_]\w*)(?:\s*\[[^\]]*\])?\s+",
    re.MULTILINE,
)

_TS_FUNC_RE = re.compile(
    r"^\s*(?:export\s+)?(?P<default>default\s+)?(?:declare\s+)?(?:async\s+)?function\s*\*?\s*"
    r"(?P<name>[A-Za-z_$][\w$]*)?\s*(?:<[^>\n]*>)?\s*\("
)
_TS_CLASS_RE = re.compile(
    r"^\s*(?:export\s+)?(?P<default>default\s+)?(?:declare\s+)?(?:abstract\s+)?class\s*"
    r"(?P<name>[A-Za-z_$][\w$]*)?"
)
_TS_TYPE_DECL_RE = re.compile(
    r"^\s*(?:export\s+)?(?:default\s+)?(?:declare\s+)?(?:const\s+)?"
    r"(?P<kind>interface|type|enum)\s+(?P<name>[A-Za-z_$][\w$]*)"
)
_TS_ARROW_RE = re.compile(
    r"^\s*(?:export\s+)?(?:const|let|var)\s+(?P<name>[A-Za-z_$][\w$]*)"
    r"(?:\s*:[^=\n]+)?\s*=\s*(?:async\s+)?"
    r"(?:function\b|(?:<[^>\n]+>\s*)?(?:\([^)\n]*\)|[A-Za-z_$][\w$]*)\s*(?::[^=\n>]+)?\s*=>)"
)
_TS_DEFAULT_ARROW_RE = re.compile(
    r"^\s*export\s+default\s+(?:async\s+)?(?:\([^)\n]*\)|[A-Za-z_$][\w$]*)\s*=>"
)
_TS_EXPORT_DEFAULT_IDENT_RE = re.compile(
    r"^\s*export\s+default\s+(?P<name>[A-Za-z_$][\w$]*)\s*;?\s*$"
)
_TS_METHOD_RE = re.compile(
    r"^\s*(?:(?:public|private|protected|readonly|static|abstract|override|async|get|set)\s+)*"
    r"\*?\s*(?P<name>[A-Za-z_$#][\w$]*)\s*(?:<[^>\n]*>)?\s*\([^;\n]*\)(?:\s*:[^{\n]+)?\s*\{"
)
_TS_ARROW_PROP_RE = re.compile(
    r"^\s*(?:(?:public|private|protected|readonly|static|override)\s+)*"
    r"(?P<name>[A-Za-z_$#][\w$]*)(?:\s*:[^=\n]+)?\s*=\s*(?:async\s+)?"
    r"(?:<[^>\n]+>\s*)?(?:\([^)\n]*\)|[A-Za-z_$][\w$]*)\s*(?::[^=\n>]+)?\s*=>"
)

_RUBY_CONTAINER_RE = re.compile(r"^\s*(?P<kind>class|module)\s+(?P<name>[A-Za-z_][\w:]*)")
_RUBY_DEF_RE = re.compile(r"^\s*def\s+(?:self\.)?(?P<name>[A-Za-z_]\w*[?!=]?)")

_C_TYPE_CONTAINER_RE = re.compile(
    r"^\s*(?:template\s*<[^>]*>\s*)?"
    r"(?:(?:public|private|protected|internal|static|final|abstract|sealed|non-sealed|"
    r"partial|readonly|ref|unsafe|file)\s+)*"
    r"(?P<kind>class|struct|interface|enum|record(?:\s+(?:class|struct))?|namespace)\s+"
    r"(?P<name>[A-Za-z_][\w.]*)"
)
_C_TYPED_FUNC_RE = re.compile(
    r"^\s*(?:@[A-Za-z_][\w.]*(?:\([^)]*\))?\s+)*"
    r"(?:template\s*<[^>]*>\s*)?"
    r"(?:(?:public|private|protected|internal|static|final|abstract|synchronized|native|"
    r"strictfp|default|inline|virtual|explicit|constexpr|consteval|constinit|extern|friend|"
    r"async|override|partial|readonly|unsafe|sealed|new)\s+)*"
    r"(?:(?:const|volatile|unsigned|signed|short|long|struct|enum|typename|ref)\s+)*"
    r"(?P<ret>[A-Za-z_][\w:.]*\s*(?:<[^>{;]*>)?(?:\s*[\*&\[\]?]+)*)\s+"
    r"(?:(?P<qual>[A-Za-z_]\w*)::)?(?P<name>~?[A-Za-z_]\w*)\s*(?:<[^>{;]*>)?\s*"
    r"\((?P<params>[^{;]*)\)"
    r"(?:\s*(?:const|volatile|noexcept(?:\([^)]*\))?|override|final|"
    r"where\s+[^{;]+|throws\s+[A-Za-z0-9_.,\s]+))*\s*(?:\{|=>)"
)
_C_CTOR_RE = re.compile(
    r"^\s*(?:@[A-Za-z_][\w.]*(?:\([^)]*\))?\s+)*"
    r"(?:(?:public|private|protected|internal|explicit|constexpr|inline)\s+)*"
    r"(?P<name>~?[A-Za-z_]\w*)\s*\((?P<params>[^{;]*)\)"
    r"(?:\s*(?::[^{;]+|noexcept(?:\([^)]*\))?|throws\s+[A-Za-z0-9_.,\s]+))*\s*\{"
)

_SFC_SCRIPT_RE = re.compile(
    r"<script\b[^>]*>(?P<body>.*?)</script>", re.IGNORECASE | re.DOTALL
)
_ASTRO_FRONTMATTER_RE = re.compile(r"\A---[ \t]*\r?\n(?P<body>.*?\r?\n)---[ \t]*(?:\r?\n|\Z)", re.DOTALL)

_KOTLIN_CONTAINER_RE = re.compile(
    r"^\s*(?:(?:public|private|protected|internal|open|final|abstract|sealed|data|"
    r"enum|annotation|value|inline|inner|companion|expect|actual)\s+)*"
    r"(?P<kind>class|interface|object)\s+(?P<name>[A-Za-z_]\w*)"
)
_KOTLIN_TYPEALIAS_RE = re.compile(
    r"^\s*(?:(?:public|private|protected|internal|expect|actual)\s+)*"
    r"typealias\s+(?P<name>[A-Za-z_]\w*)"
)
_KOTLIN_FUN_RE = re.compile(
    r"^\s*(?:(?:public|private|protected|internal|open|final|abstract|override|"
    r"suspend|inline|infix|operator|tailrec|external|expect|actual)\s+)*"
    r"fun\s+(?:<[^>\n]+>\s*)?(?:(?P<recv>[A-Za-z_][\w.<>?]*)\.)?(?P<name>[A-Za-z_]\w*)\s*\("
)

_SWIFT_CONTAINER_RE = re.compile(
    r"^\s*(?:@[A-Za-z_]\w*(?:\([^)]*\))?\s+)*"
    r"(?:(?:public|private|fileprivate|internal|open|final|indirect|distributed|nonisolated)\s+)*"
    r"(?P<kind>class|struct|enum|protocol|actor|extension)\s+(?P<name>[A-Za-z_][\w.]*)"
)
_SWIFT_TYPEALIAS_RE = re.compile(
    r"^\s*(?:(?:public|private|fileprivate|internal|open)\s+)*typealias\s+(?P<name>[A-Za-z_]\w*)"
)
_SWIFT_FUNC_RE = re.compile(
    r"^\s*(?:@[A-Za-z_]\w*(?:\([^)]*\))?\s+)*"
    r"(?:(?:public|private|fileprivate|internal|open|static|class|final|override|"
    r"mutating|nonmutating|nonisolated|distributed)\s+)*"
    r"func\s+(?P<name>[A-Za-z_]\w*)\s*(?:<[^>\n]+>)?\s*\("
)

_PHP_NAMESPACE_RE = re.compile(r"^\s*namespace\s+(?P<name>[A-Za-z_][\w\\]*)")
_PHP_CONTAINER_RE = re.compile(
    r"^\s*(?:(?:final|abstract|readonly)\s+)*"
    r"(?P<kind>class|interface|trait|enum)\s+(?P<name>[A-Za-z_]\w*)"
)
_PHP_FUNC_RE = re.compile(
    r"^\s*(?:(?:public|private|protected|static|final|abstract)\s+)*"
    r"function\s+&?\s*(?P<name>[A-Za-z_]\w*)\s*\("
)

_ZIG_FN_RE = re.compile(
    r"^\s*(?:pub\s+)?(?:(?:export|extern(?:\s+\"[^\"]*\")?|inline|noinline|comptime)\s+)*"
    r"fn\s+(?P<name>[A-Za-z_]\w*)\s*\(",
    re.MULTILINE,
)
_ZIG_TYPE_RE = re.compile(
    r"^\s*(?:pub\s+)?const\s+(?P<name>[A-Za-z_]\w*)\s*=\s*"
    r"(?:(?:packed|extern)\s+)?(?P<kind>struct|enum|union|error)\b",
    re.MULTILINE,
)

_ELIXIR_CONTAINER_RE = re.compile(
    r"^\s*(?P<kind>defmodule|defprotocol|defimpl)\s+(?P<name>[A-Za-z_][\w.]*)"
)
_ELIXIR_DEF_RE = re.compile(
    r"^\s*(?P<kind>defp?|defmacrop?|defguardp?|defdelegate)\s+(?P<name>[A-Za-z_]\w*[?!]?)"
)

_LUA_FUNC_RE = re.compile(
    r"^\s*(?:local\s+)?function\s+(?P<name>[A-Za-z_][\w.:]*)\s*\(",
    re.MULTILINE,
)
_LUA_ASSIGN_FUNC_RE = re.compile(
    r"^\s*(?P<name>[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+)\s*=\s*function\s*\(",
    re.MULTILINE,
)

_SHELL_FUNC_RE = re.compile(
    r"^\s*(?:function\s+(?P<fname>[A-Za-z_][\w-]*)(?:\s*\(\s*\))?"
    r"|(?P<pname>[A-Za-z_][\w-]*)\s*\(\s*\))\s*(?:\{|\()",
    re.MULTILINE,
)


def _strip_line_strings_and_comments(line: str) -> str:
    """Strip single-line comments and string literals for lightweight brace counting."""
    out: list[str] = []
    in_quote: str | None = None
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        if in_quote is not None:
            if ch == "\\":
                i += 2
                continue
            if ch == in_quote:
                in_quote = None
            i += 1
            continue
        if ch in {"'", '"', "`"}:
            in_quote = ch
            i += 1
            continue
        if ch == "/" and i + 1 < n and line[i + 1] == "/":
            break
        out.append(ch)
        i += 1
    return "".join(out)


def _format_python_signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    args = node.args
    parts: list[str] = []
    positional = [*args.posonlyargs, *args.args]
    num_defaults = len(args.defaults)
    default_start = len(positional) - num_defaults

    def fmt_arg(arg: ast.arg, has_default: bool = False, prefix: str = "") -> str:
        item = f"{prefix}{arg.arg}"
        if arg.annotation is not None:
            with contextlib.suppress(Exception):
                ann = ast.unparse(arg.annotation)
                if len(ann) <= 24:
                    item += f": {ann}"
        if has_default:
            item += "=..."
        return item

    for idx, arg in enumerate(positional):
        parts.append(fmt_arg(arg, has_default=idx >= default_start))
        if args.posonlyargs and idx == len(args.posonlyargs) - 1:
            parts.append("/")
    if args.vararg is not None:
        parts.append(fmt_arg(args.vararg, prefix="*"))
    elif args.kwonlyargs:
        parts.append("*")
    for kw_arg, kw_def in zip(args.kwonlyargs, args.kw_defaults, strict=False):
        parts.append(fmt_arg(kw_arg, has_default=kw_def is not None))
    if args.kwarg is not None:
        parts.append(fmt_arg(args.kwarg, prefix="**"))

    ret_suffix = ""
    if node.returns is not None:
        with contextlib.suppress(Exception):
            ret_str = ast.unparse(node.returns)
            if len(ret_str) <= 28:
                ret_suffix = f" -> {ret_str}"
    full = f"({', '.join(parts)}){ret_suffix}"
    if len(full) <= 88:
        return full
    bare_names = [a.arg for a in positional]
    if args.vararg is not None:
        bare_names.append(f"*{args.vararg.arg}")
    bare_names.extend(a.arg for a in args.kwonlyargs)
    if args.kwarg is not None:
        bare_names.append(f"**{args.kwarg.arg}")
    compact = f"({', '.join(bare_names)}){ret_suffix}"
    return compact if len(compact) <= 88 else compact[:85] + "...)"


def _walk_python_stmts(
    stmts: list[ast.stmt],
    rel: str,
    class_stack: tuple[str, ...],
    found: list[RepositorySymbol],
) -> None:
    for stmt in stmts:
        if isinstance(stmt, ast.ClassDef):
            qualname = ".".join((*class_stack, stmt.name))
            detail = ""
            if stmt.bases:
                with contextlib.suppress(Exception):
                    bases = ", ".join(ast.unparse(b) for b in stmt.bases)
                    if bases and len(bases) <= 60:
                        detail = f"({bases})"
            found.append(RepositorySymbol(rel, stmt.lineno, "class", qualname, detail))
            _walk_python_stmts(stmt.body, rel, (*class_stack, stmt.name), found)
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            qualname = ".".join((*class_stack, stmt.name))
            kind = "method" if class_stack else "function"
            found.append(
                RepositorySymbol(rel, stmt.lineno, kind, qualname, _format_python_signature(stmt))
            )
        elif isinstance(stmt, (ast.If, ast.For, ast.AsyncFor, ast.While)):
            _walk_python_stmts(stmt.body, rel, class_stack, found)
            _walk_python_stmts(stmt.orelse, rel, class_stack, found)
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            _walk_python_stmts(stmt.body, rel, class_stack, found)
        elif isinstance(stmt, (ast.Try, ast.TryStar)):
            _walk_python_stmts(stmt.body, rel, class_stack, found)
            for handler in stmt.handlers:
                _walk_python_stmts(handler.body, rel, class_stack, found)
            _walk_python_stmts(stmt.orelse, rel, class_stack, found)
            _walk_python_stmts(stmt.finalbody, rel, class_stack, found)
        elif isinstance(stmt, ast.Match):
            for case in stmt.cases:
                _walk_python_stmts(case.body, rel, class_stack, found)


_SOURCE_PATH = re.compile(r"(?<![\w./-])(?:\./)?(?:[\w.-]+/)*[\w-]+\.[a-zA-Z0-9]+\b")
_IMPORT = re.compile(
    r"""(?:\b(?:from|import)\s+["']|\b(?:require|import)\(\s*["']|"""
    r"""^[ \t]*(?:use\s+|#include\s*["'<]|import\s+(?=[\w.]+;)))"""
    r"""([@\w./:-]+)""", re.MULTILINE
)


def _outline(repository: RepositoryMap, path: Path, terms: set[str]) -> str:
    """Extract names only. Never start a language server or import project code."""
    cap = min(repository.max_file_bytes, 128_000)
    if not path.is_file() or path.stat().st_size > cap:
        return ""
    rel = path.relative_to(repository.root)
    source = read_text_bounded(repository.root, rel, max_bytes=cap)
    if source.truncated or "\0" in source.text or "\ufffd" in source.text:
        return ""
    text = source.text
    if path.suffix.lower() in {".py", ".pyi"}:
        tree = ast.parse(text)
        symbols: list[RepositorySymbol] = []
        _walk_python_stmts(tree.body, str(rel), (), symbols)
        imports: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    imports.append("." * node.level + node.module)
                else:
                    imports.extend("." * node.level + alias.name for alias in node.names)
    else:
        symbols = repository._extract(path, text)
        imports = _IMPORT.findall(text)
    symbols.sort(key=lambda item: (
        item.name.rsplit(".", 1)[-1].casefold() not in terms, item.line
    ))
    names = [f"{sym.name[:70]}:{sym.line}" for sym in symbols[:6]]
    dependencies = list(dict.fromkeys(name[:70] for name in imports if name))[:5]
    if not names and not dependencies:
        return ""
    row = f"{rel} — " + ", ".join(names)
    if dependencies:
        row += " | imports " + ", ".join(dependencies)
    return row[:400]


class RepositoryMap:
    """Lazy, mtime-keyed declaration map with cross-file reference ranking."""

    def __init__(self, root: Path, *, max_files: int = 2500, max_file_bytes: int = 512_000) -> None:
        self.root = root
        self.max_files = max_files
        self.max_file_bytes = max_file_bytes
        self._cache: dict[Path, tuple[int, int, list[RepositorySymbol]]] = {}
        self._token_cache: dict[Path, tuple[int, int, frozenset[str]]] = {}

    def _load_file(self, path: Path) -> tuple[list[RepositorySymbol], frozenset[str]]:
        stat = path.stat()
        key = (stat.st_mtime_ns, stat.st_size)
        cached_syms = self._cache.get(path)
        cached_toks = self._token_cache.get(path)
        if cached_syms and cached_syms[:2] == key and cached_toks and cached_toks[:2] == key:
            return cached_syms[2], cached_toks[2]
        if stat.st_size > self.max_file_bytes or language_for_path(path) is None:
            symbols: list[RepositorySymbol] = []
            tokens: frozenset[str] = frozenset()
        else:
            text = path.read_text(errors="replace")
            tokens = frozenset(_IDENT_RE.findall(text))
            symbols = (
                cached_syms[2]
                if cached_syms and cached_syms[:2] == key
                else self._extract(path, text)
            )
        self._cache[path] = (*key, symbols)
        self._token_cache[path] = (*key, tokens)
        return symbols, tokens

    def cached_paths_for(self, identifiers: set[str]) -> list[str]:
        """Use cached names only to select candidates, then authorize and parse fresh."""
        matches: list[str] = []
        for path, (_, _, symbols) in self._cache.copy().items():
            if any(sym.name.rsplit(".", 1)[-1] in identifiers for sym in symbols):
                matches.append(str(path.relative_to(self.root)))
                if len(matches) == 3:
                    break
        return matches

    def symbols_for(self, path: Path) -> list[RepositorySymbol]:
        symbols, _tokens = self._load_file(path)
        return symbols

    @staticmethod
    def _module_stem(rel_path: str) -> str:
        p = Path(rel_path)
        stem = p.stem
        if stem in {"__init__", "index", "mod", "lib", "main"} and len(p.parts) >= 2:
            return p.parts[-2]
        return stem

    def build(self, query: str = "", *, limit: int = 300) -> list[RepositorySymbol]:
        if limit <= 0:
            return []
        lowered = query.strip().casefold()
        file_symbols: dict[str, list[RepositorySymbol]] = {}
        file_tokens: dict[str, frozenset[str]] = {}
        file_stems: dict[str, str] = {}

        for path in self._files():
            if is_secret_path(path) or language_for_path(path) is None:
                continue
            with contextlib.suppress(OSError, UnicodeError, SyntaxError):
                rel = str(path.relative_to(self.root))
                syms, idents = self._load_file(path)
                file_tokens[rel] = idents
                file_stems[rel] = self._module_stem(rel)
                matched = [
                    symbol
                    for symbol in syms
                    if (
                        not lowered
                        or lowered in f"{symbol.name} {symbol.path} {symbol.kind}".casefold()
                    )
                ]
                if matched:
                    file_symbols[rel] = matched

        if not file_symbols:
            return []

        doc_freq: Counter[str] = Counter()
        for idents in file_tokens.values():
            doc_freq.update(idents)

        scored_candidates: list[tuple[float, float, RepositorySymbol]] = []
        for rel, syms in file_symbols.items():
            idents = file_tokens.get(rel, frozenset())
            stem = file_stems.get(rel, "")
            stem_refs = (
                float(max(0, doc_freq[stem] - (1 if stem in idents else 0)))
                if len(stem) >= 3
                else 0.0
            )
            per_file: list[tuple[float, RepositorySymbol]] = []
            for sym in syms:
                short_name = sym.name.rsplit(".", 1)[-1]
                owner_name = sym.name.split(".", 1)[0] if "." in sym.name else ""
                if short_name.startswith("__") and short_name.endswith("__") and owner_name:
                    sym_refs = (
                        max(0, doc_freq[owner_name] - (1 if owner_name in idents else 0)) * 0.5
                    )
                else:
                    sym_refs = float(
                        max(0, doc_freq[short_name] - (1 if short_name in idents else 0))
                    )
                    if owner_name:
                        sym_refs += 0.25 * max(
                            0, doc_freq[owner_name] - (1 if owner_name in idents else 0)
                        )
                kind_bonus = (
                    2.0
                    if sym.kind
                    in {"class", "interface", "struct", "trait", "enum", "type", "module"}
                    else (1.0 if sym.kind == "function" else 0.5)
                )
                query_bonus = 0.0
                if lowered:
                    name_cf = sym.name.casefold()
                    short_cf = short_name.casefold()
                    path_cf = sym.path.casefold()
                    if short_cf == lowered or name_cf == lowered:
                        query_bonus = 1000.0
                    elif short_cf.startswith(lowered) or name_cf.startswith(lowered):
                        query_bonus = 500.0
                    elif lowered in short_cf or lowered in name_cf:
                        query_bonus = 250.0
                    elif stem.casefold() == lowered:
                        query_bonus = 150.0
                    elif lowered in path_cf:
                        query_bonus = 50.0
                    else:
                        query_bonus = 10.0
                raw_score = query_bonus + sym_refs * 10.0 + stem_refs * 3.0 + kind_bonus
                per_file.append((raw_score, sym))

            per_file.sort(key=lambda item: (-item[0], item[1].line, item[1].name))
            for rank_in_file, (raw_score, sym) in enumerate(per_file):
                effective_score = raw_score - 0.3 * rank_in_file
                scored_candidates.append((effective_score, raw_score, sym))

        scored_candidates.sort(
            key=lambda item: (-item[0], -item[1], item[2].path, item[2].line, item[2].name)
        )
        selected = scored_candidates[:limit]

        grouped: dict[str, list[RepositorySymbol]] = {}
        file_top_score: dict[str, float] = {}
        for _effective, raw_score, sym in selected:
            grouped.setdefault(sym.path, []).append(sym)
            if raw_score > file_top_score.get(sym.path, float("-inf")):
                file_top_score[sym.path] = raw_score

        ordered_files = sorted(grouped, key=lambda rel: (-file_top_score[rel], rel))
        output: list[RepositorySymbol] = []
        for rel in ordered_files:
            output.extend(sorted(grouped[rel], key=lambda item: (item.line, item.name)))
        return output

    def _files(self) -> list[Path]:
        try:
            result = subprocess.run(
                ["git", "ls-files", "-co", "--exclude-standard", "-z"],
                cwd=self.root,
                capture_output=True,
                timeout=5,
                check=False,
            )
            if result.returncode == 0:
                names = [
                    name for name in result.stdout.decode(errors="replace").split("\0") if name
                ]
                files: list[Path] = []
                for name in names:
                    if is_secret_path(name):
                        continue
                    candidate = self.root / name
                    with contextlib.suppress(OSError):
                        resolved = candidate.resolve()
                        rel = resolved.relative_to(self.root)
                        if (
                            not candidate.is_symlink()
                            and not is_secret_path(rel)
                            and resolved.is_file()
                        ):
                            files.append(resolved)
                            if len(files) >= self.max_files:
                                break
                return files
        except (OSError, subprocess.SubprocessError):
            pass
        ignored = {".git", ".hg", ".svn", ".venv", "venv", "node_modules", "dist", "build"}
        files = []
        for path in self.root.rglob("*"):
            if path.is_symlink() or not path.is_file():
                continue
            rel = path.relative_to(self.root)
            if ignored.intersection(rel.parts) or is_secret_path(rel):
                continue
            files.append(path)
            if len(files) >= self.max_files:
                break
        return files

    def _extract(self, path: Path, text: str) -> list[RepositorySymbol]:
        rel = str(path.relative_to(self.root))
        suffix = path.suffix.lower()
        if suffix in {".py", ".pyi"}:
            tree = ast.parse(text)
            found: list[RepositorySymbol] = []
            _walk_python_stmts(tree.body, rel, (), found)
            return sorted(found, key=lambda item: (item.line, item.name))
        if suffix == ".rs":
            return self._extract_rust(rel, text)
        if suffix == ".go":
            return self._extract_go(rel, text)
        if suffix in {".ts", ".tsx", ".mts", ".cts", ".js", ".jsx", ".mjs", ".cjs"}:
            return self._extract_ts_js(rel, text)
        if suffix in {".vue", ".svelte", ".astro"}:
            return self._extract_sfc_scripts(rel, text, is_astro=suffix == ".astro")
        if suffix in {".rb", ".rake", ".gemspec"}:
            return self._extract_ruby(rel, text)
        if suffix in {
            ".java",
            ".c",
            ".h",
            ".cc",
            ".cpp",
            ".cxx",
            ".hh",
            ".hpp",
            ".hxx",
            ".m",
            ".mm",
            ".cs",
        }:
            return self._extract_c_family(rel, text)
        if suffix in {".kt", ".kts"}:
            return self._extract_kotlin(rel, text)
        if suffix == ".swift":
            return self._extract_swift(rel, text)
        if suffix == ".php":
            return self._extract_php(rel, text)
        if suffix == ".zig":
            return self._extract_zig(rel, text)
        if suffix in {".ex", ".exs"}:
            return self._extract_elixir(rel, text)
        if suffix == ".lua":
            return self._extract_lua(rel, text)
        if suffix in {".sh", ".bash", ".zsh"}:
            return self._extract_shell(rel, text)
        return []

    @classmethod
    def _extract_sfc_scripts(
        cls, rel: str, text: str, *, is_astro: bool = False
    ) -> list[RepositorySymbol]:
        found: list[RepositorySymbol] = []
        if is_astro and (fm := _ASTRO_FRONTMATTER_RE.match(text)):
                body = fm.group("body")
                line_offset = text.count("\n", 0, fm.start("body"))
                for sym in cls._extract_ts_js(rel, body):
                    found.append(
                        RepositorySymbol(
                            sym.path, sym.line + line_offset, sym.kind, sym.name, sym.detail
                        )
                    )
        for match in _SFC_SCRIPT_RE.finditer(text):
            body = match.group("body")
            line_offset = text.count("\n", 0, match.start("body"))
            for sym in cls._extract_ts_js(rel, body):
                found.append(
                    RepositorySymbol(
                        sym.path, sym.line + line_offset, sym.kind, sym.name, sym.detail
                    )
                )
        return sorted(found, key=lambda item: (item.line, item.name))

    @staticmethod
    def _extract_kotlin(rel: str, text: str) -> list[RepositorySymbol]:
        found: list[RepositorySymbol] = []
        brace_depth = 0
        containers: list[tuple[str, int]] = []
        for lineno, raw_line in enumerate(text.splitlines(), 1):
            cleaned = _strip_line_strings_and_comments(raw_line)
            while containers and brace_depth < containers[-1][1]:
                containers.pop()
            if m := _KOTLIN_CONTAINER_RE.match(cleaned):
                kind = "class" if m.group("kind") == "object" else m.group("kind")
                name = m.group("name")
                qual = f"{containers[-1][0]}.{name}" if containers else name
                found.append(RepositorySymbol(rel, lineno, kind, qual))
                if "{" in cleaned:
                    opens = cleaned.count("{") - cleaned.count("}")
                    containers.append((qual, brace_depth + max(opens, 1)))
            elif m := _KOTLIN_TYPEALIAS_RE.match(cleaned):
                found.append(RepositorySymbol(rel, lineno, "type", m.group("name")))
            elif m := _KOTLIN_FUN_RE.match(cleaned):
                name = m.group("name")
                recv = m.group("recv")
                if recv:
                    found.append(RepositorySymbol(rel, lineno, "method", f"{recv}.{name}"))
                elif containers:
                    found.append(
                        RepositorySymbol(rel, lineno, "method", f"{containers[-1][0]}.{name}")
                    )
                else:
                    found.append(RepositorySymbol(rel, lineno, "function", name))
            brace_depth = max(0, brace_depth + cleaned.count("{") - cleaned.count("}"))
            while containers and brace_depth < containers[-1][1]:
                containers.pop()
        return sorted(found, key=lambda item: (item.line, item.name))

    @staticmethod
    def _extract_swift(rel: str, text: str) -> list[RepositorySymbol]:
        found: list[RepositorySymbol] = []
        brace_depth = 0
        containers: list[tuple[str, int]] = []
        for lineno, raw_line in enumerate(text.splitlines(), 1):
            cleaned = _strip_line_strings_and_comments(raw_line)
            while containers and brace_depth < containers[-1][1]:
                containers.pop()
            if m := _SWIFT_CONTAINER_RE.match(cleaned):
                raw_kind = m.group("kind")
                kind = (
                    "interface"
                    if raw_kind == "protocol"
                    else ("class" if raw_kind in {"actor", "extension"} else raw_kind)
                )
                name = m.group("name")
                qual = f"{containers[-1][0]}.{name}" if containers else name
                if raw_kind != "extension":
                    found.append(RepositorySymbol(rel, lineno, kind, qual))
                if "{" in cleaned:
                    opens = cleaned.count("{") - cleaned.count("}")
                    containers.append((qual, brace_depth + max(opens, 1)))
            elif m := _SWIFT_TYPEALIAS_RE.match(cleaned):
                found.append(RepositorySymbol(rel, lineno, "type", m.group("name")))
            elif m := _SWIFT_FUNC_RE.match(cleaned):
                name = m.group("name")
                if containers:
                    found.append(
                        RepositorySymbol(rel, lineno, "method", f"{containers[-1][0]}.{name}")
                    )
                else:
                    found.append(RepositorySymbol(rel, lineno, "function", name))
            brace_depth = max(0, brace_depth + cleaned.count("{") - cleaned.count("}"))
            while containers and brace_depth < containers[-1][1]:
                containers.pop()
        return sorted(found, key=lambda item: (item.line, item.name))

    @staticmethod
    def _extract_php(rel: str, text: str) -> list[RepositorySymbol]:
        found: list[RepositorySymbol] = []
        brace_depth = 0
        containers: list[tuple[str, int]] = []
        for lineno, raw_line in enumerate(text.splitlines(), 1):
            cleaned = _strip_line_strings_and_comments(raw_line)
            while containers and brace_depth < containers[-1][1]:
                containers.pop()
            if m := _PHP_NAMESPACE_RE.match(cleaned):
                found.append(RepositorySymbol(rel, lineno, "module", m.group("name")))
            elif m := _PHP_CONTAINER_RE.match(cleaned):
                raw_kind = m.group("kind")
                kind = "interface" if raw_kind == "trait" else raw_kind
                name = m.group("name")
                found.append(RepositorySymbol(rel, lineno, kind, name))
                if "{" in cleaned:
                    opens = cleaned.count("{") - cleaned.count("}")
                    containers.append((name, brace_depth + max(opens, 1)))
            elif m := _PHP_FUNC_RE.match(cleaned):
                name = m.group("name")
                if containers:
                    found.append(
                        RepositorySymbol(rel, lineno, "method", f"{containers[-1][0]}.{name}")
                    )
                else:
                    found.append(RepositorySymbol(rel, lineno, "function", name))
            brace_depth = max(0, brace_depth + cleaned.count("{") - cleaned.count("}"))
            while containers and brace_depth < containers[-1][1]:
                containers.pop()
        return sorted(found, key=lambda item: (item.line, item.name))

    @staticmethod
    def _extract_zig(rel: str, text: str) -> list[RepositorySymbol]:
        found: list[RepositorySymbol] = []
        for match in _ZIG_FN_RE.finditer(text):
            lineno = text.count("\n", 0, match.start()) + 1
            found.append(RepositorySymbol(rel, lineno, "function", match.group("name")))
        for match in _ZIG_TYPE_RE.finditer(text):
            lineno = text.count("\n", 0, match.start()) + 1
            raw_kind = match.group("kind")
            kind = "struct" if raw_kind in {"struct", "union"} else ("enum" if raw_kind == "enum" else "type")
            found.append(RepositorySymbol(rel, lineno, kind, match.group("name")))
        return sorted(found, key=lambda item: (item.line, item.name))

    @staticmethod
    def _extract_elixir(rel: str, text: str) -> list[RepositorySymbol]:
        found: list[RepositorySymbol] = []
        modules: list[str] = []
        depth_stack: list[str] = []
        for lineno, raw_line in enumerate(text.splitlines(), 1):
            stripped = raw_line.split("#", 1)[0].strip()
            if not stripped:
                continue
            if m := _ELIXIR_CONTAINER_RE.match(stripped):
                name = m.group("name")
                qual = ".".join((*modules, name)) if modules else name
                kind = "interface" if m.group("kind") == "defprotocol" else "module"
                found.append(RepositorySymbol(rel, lineno, kind, qual))
                if not re.search(r",\s*do:", stripped):
                    modules.append(name)
                    depth_stack.append("module")
                continue
            if m := _ELIXIR_DEF_RE.match(stripped):
                name = m.group("name")
                if modules:
                    found.append(
                        RepositorySymbol(rel, lineno, "method", f"{'.'.join(modules)}.{name}")
                    )
                else:
                    found.append(RepositorySymbol(rel, lineno, "function", name))
                if not re.search(r",\s*do:", stripped) and re.search(r"\bdo\s*$", stripped):
                    depth_stack.append("other")
                continue
            if stripped == "end" or stripped.startswith("end "):
                if depth_stack and depth_stack.pop() == "module" and modules:
                    modules.pop()
                continue
            if re.search(r"\bdo\s*$", stripped):
                depth_stack.append("other")
        return sorted(found, key=lambda item: (item.line, item.name))

    @staticmethod
    def _extract_lua(rel: str, text: str) -> list[RepositorySymbol]:
        found: list[RepositorySymbol] = []
        seen: set[tuple[int, str]] = set()
        for match in _LUA_FUNC_RE.finditer(text):
            lineno = text.count("\n", 0, match.start()) + 1
            raw_name = match.group("name")
            name = raw_name.replace(":", ".")
            kind = "method" if ("." in raw_name or ":" in raw_name) else "function"
            if (lineno, name) not in seen:
                seen.add((lineno, name))
                found.append(RepositorySymbol(rel, lineno, kind, name))
        for match in _LUA_ASSIGN_FUNC_RE.finditer(text):
            lineno = text.count("\n", 0, match.start()) + 1
            name = match.group("name")
            if (lineno, name) not in seen:
                seen.add((lineno, name))
                found.append(RepositorySymbol(rel, lineno, "method", name))
        return sorted(found, key=lambda item: (item.line, item.name))

    @staticmethod
    def _extract_shell(rel: str, text: str) -> list[RepositorySymbol]:
        found: list[RepositorySymbol] = []
        for match in _SHELL_FUNC_RE.finditer(text):
            lineno = text.count("\n", 0, match.start()) + 1
            name = match.group("fname") or match.group("pname") or ""
            if name and name not in _CONTROL_KEYWORDS:
                found.append(RepositorySymbol(rel, lineno, "function", name))
        return sorted(found, key=lambda item: (item.line, item.name))

    @staticmethod
    def _extract_rust(rel: str, text: str) -> list[RepositorySymbol]:
        kind_map = {"fn": "function", "mod": "module"}
        found = [
            RepositorySymbol(
                rel,
                text.count("\n", 0, match.start()) + 1,
                kind_map.get(match.group("kind"), match.group("kind")),
                match.group("name"),
            )
            for match in _RUST_DECL_RE.finditer(text)
        ]
        return sorted(found, key=lambda item: (item.line, item.name))

    @staticmethod
    def _extract_go(rel: str, text: str) -> list[RepositorySymbol]:
        found: list[RepositorySymbol] = []
        for match in _GO_METHOD_RE.finditer(text):
            lineno = text.count("\n", 0, match.start()) + 1
            found.append(
                RepositorySymbol(
                    rel, lineno, "method", f"{match.group('recv')}.{match.group('name')}"
                )
            )
        for match in _GO_FUNC_RE.finditer(text):
            lineno = text.count("\n", 0, match.start()) + 1
            found.append(RepositorySymbol(rel, lineno, "function", match.group("name")))
        for match in _GO_TYPE_RE.finditer(text):
            lineno = text.count("\n", 0, match.start()) + 1
            if match.group("name"):
                found.append(
                    RepositorySymbol(rel, lineno, match.group("tkind"), match.group("name"))
                )
            elif match.group("alias"):
                found.append(RepositorySymbol(rel, lineno, "type", match.group("alias")))
        return sorted(found, key=lambda item: (item.line, item.name))

    @staticmethod
    def _extract_ts_js(rel: str, text: str) -> list[RepositorySymbol]:
        found: list[RepositorySymbol] = []
        brace_depth = 0
        class_stack: list[tuple[str, int]] = []
        for lineno, raw_line in enumerate(text.splitlines(), 1):
            cleaned = _strip_line_strings_and_comments(raw_line)
            while class_stack and brace_depth < class_stack[-1][1]:
                class_stack.pop()

            matched_line = False
            if m := _TS_CLASS_RE.match(cleaned):
                name = m.group("name") or ("default" if m.group("default") else "")
                if name:
                    found.append(RepositorySymbol(rel, lineno, "class", name))
                    opens = cleaned.count("{") - cleaned.count("}")
                    if "{" in cleaned:
                        class_stack.append((name, brace_depth + max(opens, 1)))
                    matched_line = True
            elif m := _TS_FUNC_RE.match(cleaned):
                name = m.group("name") or ("default" if m.group("default") else "")
                if name:
                    found.append(RepositorySymbol(rel, lineno, "function", name))
                    matched_line = True
            elif m := _TS_TYPE_DECL_RE.match(cleaned):
                found.append(RepositorySymbol(rel, lineno, m.group("kind"), m.group("name")))
                matched_line = True
            elif m := _TS_ARROW_RE.match(cleaned):
                if not class_stack:
                    found.append(RepositorySymbol(rel, lineno, "function", m.group("name")))
                    matched_line = True
            elif _TS_DEFAULT_ARROW_RE.match(cleaned):
                found.append(RepositorySymbol(rel, lineno, "function", "default"))
                matched_line = True
            elif m := _TS_EXPORT_DEFAULT_IDENT_RE.match(cleaned):
                found.append(RepositorySymbol(rel, lineno, "variable", m.group("name")))
                matched_line = True

            if not matched_line and class_stack and brace_depth == class_stack[-1][1]:
                cls_name = class_stack[-1][0]
                if (m := _TS_METHOD_RE.match(cleaned)) or (m := _TS_ARROW_PROP_RE.match(cleaned)):
                    mname = m.group("name")
                    if mname not in _CONTROL_KEYWORDS:
                        found.append(RepositorySymbol(rel, lineno, "method", f"{cls_name}.{mname}"))

            brace_depth += cleaned.count("{") - cleaned.count("}")
            if brace_depth < 0:
                brace_depth = 0
            while class_stack and brace_depth < class_stack[-1][1]:
                class_stack.pop()
        return sorted(found, key=lambda item: (item.line, item.name))

    @staticmethod
    def _extract_ruby(rel: str, text: str) -> list[RepositorySymbol]:
        found: list[RepositorySymbol] = []
        containers: list[str] = []
        depth_stack: list[str] = []
        block_openers = re.compile(
            r"^\s*(?:class|module|def|if|unless|case|while|until|for|begin)\b|\bdo(?:\s*\|[^|]*\|)?\s*$"
        )
        for lineno, raw_line in enumerate(text.splitlines(), 1):
            stripped = raw_line.split("#", 1)[0].strip()
            if not stripped:
                continue
            if m := _RUBY_CONTAINER_RE.match(stripped):
                kind = m.group("kind")
                name = m.group("name").rsplit("::", 1)[-1]
                qual = ".".join((*containers, name)) if containers else name
                found.append(RepositorySymbol(rel, lineno, kind, qual))
                containers.append(name)
                depth_stack.append("container")
                continue
            if m := _RUBY_DEF_RE.match(stripped):
                mname = m.group("name")
                if containers:
                    found.append(
                        RepositorySymbol(rel, lineno, "method", f"{'.'.join(containers)}.{mname}")
                    )
                else:
                    found.append(RepositorySymbol(rel, lineno, "function", mname))
                if not stripped.endswith("end"):
                    depth_stack.append("other")
                continue
            if stripped == "end" or stripped.startswith("end "):
                if depth_stack:
                    popped = depth_stack.pop()
                    if popped == "container" and containers:
                        containers.pop()
                continue
            if block_openers.search(stripped) and not stripped.endswith("end"):
                depth_stack.append("other")
        return sorted(found, key=lambda item: (item.line, item.name))

    @staticmethod
    def _extract_c_family(rel: str, text: str) -> list[RepositorySymbol]:
        found: list[RepositorySymbol] = []
        brace_depth = 0
        type_stack: list[tuple[str, str, int]] = []
        lines = text.splitlines()
        total = len(lines)
        for idx, raw_line in enumerate(lines):
            lineno = idx + 1
            cleaned = _strip_line_strings_and_comments(raw_line)
            while type_stack and brace_depth < type_stack[-1][2]:
                type_stack.pop()

            stripped = cleaned.strip()
            if stripped and not stripped.startswith("#"):
                probe = cleaned
                if "(" in cleaned and "{" not in cleaned and ";" not in cleaned and idx + 1 < total:
                    probe = cleaned + " " + _strip_line_strings_and_comments(lines[idx + 1])

                if m := _C_TYPE_CONTAINER_RE.match(cleaned):
                    raw_kind = m.group("kind")
                    kind = (
                        "class"
                        if raw_kind.startswith("record")
                        else ("module" if raw_kind == "namespace" else raw_kind)
                    )
                    name = m.group("name")
                    if "{" in probe or not stripped.endswith(";") or raw_kind == "namespace":
                        found.append(RepositorySymbol(rel, lineno, kind, name))
                        if "{" in probe:
                            opens = cleaned.count("{") - cleaned.count("}")
                            if opens > 0:
                                type_stack.append((name, kind, brace_depth + opens))
                elif m := _C_TYPED_FUNC_RE.match(probe):
                    ret = m.group("ret").strip()
                    name = m.group("name")
                    qual = m.group("qual")
                    if name not in _CONTROL_KEYWORDS and ret not in _CONTROL_KEYWORDS:
                        if qual:
                            found.append(RepositorySymbol(rel, lineno, "method", f"{qual}.{name}"))
                        elif type_stack and type_stack[-1][1] in {
                            "class",
                            "struct",
                            "interface",
                            "enum",
                        }:
                            found.append(
                                RepositorySymbol(
                                    rel, lineno, "method", f"{type_stack[-1][0]}.{name}"
                                )
                            )
                        else:
                            found.append(RepositorySymbol(rel, lineno, "function", name))
                elif (
                    type_stack
                    and type_stack[-1][1] in {"class", "struct"}
                    and (m := _C_CTOR_RE.match(probe))
                ):
                    cname = m.group("name")
                    owner = type_stack[-1][0]
                    if cname in {owner, f"~{owner}"}:
                        found.append(RepositorySymbol(rel, lineno, "method", f"{owner}.{cname}"))

            brace_depth += cleaned.count("{") - cleaned.count("}")
            if brace_depth < 0:
                brace_depth = 0
            while type_stack and brace_depth < type_stack[-1][2]:
                type_stack.pop()
        return sorted(found, key=lambda item: (item.line, item.name))


class LSPTools(Skill):
    """Navigate code semantically; servers launch only for the requested language."""

    def __init__(
        self,
        workspace: Workspace,
        engine: PermissionEngine,
        approvals: ApprovalBroker,
        *,
        timeout: float = 5.0,
        enabled: bool = True,
        server_overrides: dict[str, list[str]] | None = None,
        max_symbols: int = 300,
        max_file_bytes: int = 512_000,
        max_cache_entries: int = 256,
        workspace_tools: Any = None,
        post_edit_diagnostics: bool = True,
        post_edit_timeout_seconds: float = 1.5,
        use_project_binaries: bool = True,
        max_clients: int = 12,
        disabled_languages: Iterable[str] = (),
    ) -> None:
        super().__init__()
        self._workspace = workspace
        self._engine = engine
        self._approvals = approvals
        self._timeout = timeout
        self._enabled = enabled
        self._overrides = server_overrides or {}
        self._max_symbols = max_symbols
        self._max_cache_entries = max(int(max_cache_entries), 1)
        self._post_edit_diagnostics = bool(post_edit_diagnostics)
        self._post_edit_timeout = max(float(post_edit_timeout_seconds), 0.05)
        self._use_project_binaries = bool(use_project_binaries)
        self._max_clients = max(int(max_clients), 1)
        self._disabled_languages = frozenset(
            normalize_language(str(lang)) for lang in disabled_languages if str(lang).strip()
        )
        self._workspace_revision = 0
        self._ws: Any = workspace_tools
        self._clients: OrderedDict[tuple[Path, tuple[str, ...]], _LSPClient] = OrderedDict()
        self._client_languages: dict[tuple[Path, tuple[str, ...]], set[str]] = {}
        self._missing_keys: set[tuple[Path, str]] = set()
        self._crash_counts: dict[tuple[Path, tuple[str, ...]], int] = {}
        self._broken_keys: set[tuple[Path, tuple[str, ...]]] = set()
        self._warmup_tasks: dict[tuple[Path, tuple[str, ...]], asyncio.Task[None]] = {}
        self._request_cache: OrderedDict[
            tuple[str, str, int, tuple[int, int], str], Any
        ] = OrderedDict()
        self._map = RepositoryMap(workspace.root, max_file_bytes=max_file_bytes)

    @hidden
    async def context_for_prompt(self, prompt: str) -> str:
        """Suggest small outlines for named sources or matching indexed modules."""
        if not self._enabled:
            return ""
        from noah_code.composer import get_cached_workspace_index

        prompt = prompt[:6000]
        words = set(_IDENT_RE.findall(prompt))
        terms = {word.casefold() for word in words}
        candidates = list(dict.fromkeys(
            name for name in _SOURCE_PATH.findall(prompt) if language_for_path(Path(name))
        ))[:8]
        identifiers = {word for word in words if "_" in word or re.search(r"[a-z][A-Z]", word)}
        if not candidates and identifiers:
            candidates = self._map.cached_paths_for(identifiers)
            index = get_cached_workspace_index(self._workspace.root)
            if not candidates and index is not None:
                stems = {word.replace("_", "").lower() for word in identifiers}
                for name in index.files[:2500]:
                    if Path(name).stem.replace("_", "").lower() in stems:
                        candidates.append(name)
                        if len(candidates) >= 3:
                            break
        rows: list[str] = []
        for name in candidates:
            if is_secret_path(name) or ".." in Path(name).parts:
                continue
            try:
                path = self._workspace.resolve(name)
                if path != self._workspace.root / name or is_secret_path(path):
                    continue
                language = language_for_path(path)
                if not language or language in self._disabled_languages:
                    continue
                rel = self._workspace.relpath(path)
                decisions = [
                    self._engine.decide(category, rel, tool="lsp")
                    for category in (PermissionCategory.READ, PermissionCategory.LSP)
                ]
                if not all(decision.allowed for decision in decisions):
                    continue
                for decision in decisions:
                    await self._approvals.require(decision)
                row = await asyncio.to_thread(_outline, self._map, path, terms)
            except (OSError, ValueError, SyntaxError, RecursionError):
                continue
            if row and row not in rows:
                rows.append(row)
            if len(rows) == 3:
                break
        return "\n".join(rows)

    @hidden
    def set_workspace_tools(self, workspace_tools: Any) -> None:
        """Attach WorkspaceTools so ``rename_apply`` routes edits through ``apply_patch``."""
        self._ws = workspace_tools

    @hidden
    def bump_workspace_revision(self) -> int:
        """Invalidate cross-file cached LSP queries after workspace mutations."""
        self._workspace_revision += 1
        return self._workspace_revision

    async def definition(
        self,
        path: Annotated[str, spec(description="Workspace file")],
        line: Annotated[int, spec(description="1-indexed line")],
        column: Annotated[int, spec(description="1-indexed column")],
    ) -> str:
        """Find the definition at a source position."""
        return await self._locations("textDocument/definition", path, line, column)

    async def type_definition(
        self,
        path: Annotated[str, spec(description="Workspace file")],
        line: Annotated[int, spec(description="1-indexed line")],
        column: Annotated[int, spec(description="1-indexed column")],
    ) -> str:
        """Find the type definition at a source position."""
        return await self._locations("textDocument/typeDefinition", path, line, column)

    async def implementation(
        self,
        path: Annotated[str, spec(description="Workspace file")],
        line: Annotated[int, spec(description="1-indexed line")],
        column: Annotated[int, spec(description="1-indexed column")],
    ) -> str:
        """Find implementations at a source position."""
        return await self._locations("textDocument/implementation", path, line, column)

    async def references(
        self,
        path: Annotated[str, spec(description="Workspace file")],
        line: Annotated[int, spec(description="1-indexed line")],
        column: Annotated[int, spec(description="1-indexed column")],
        include_declaration: Annotated[bool, spec(description="Include the declaration")] = True,
    ) -> str:
        """Find references at a source position."""
        resolved, language, client, uri = await self._document(path)
        result = await self._cached_request(
            client,
            "textDocument/references",
            resolved,
            {
                "textDocument": {"uri": uri},
                "position": _position_for_file(resolved, line, column),
                "context": {"includeDeclaration": include_declaration},
            },
        )
        del language
        return self._render_locations(result)

    async def hover(
        self,
        path: Annotated[str, spec(description="Workspace file")],
        line: Annotated[int, spec(description="1-indexed line")],
        column: Annotated[int, spec(description="1-indexed column")],
    ) -> str:
        """Return type and documentation at a source position."""
        resolved, _language, client, uri = await self._document(path)
        result = await self._cached_request(
            client,
            "textDocument/hover",
            resolved,
            {"textDocument": {"uri": uri}, "position": _position_for_file(resolved, line, column)},
        )
        if not result:
            return "(no hover information)"
        contents = result.get("contents", result) if isinstance(result, dict) else result
        if isinstance(contents, str):
            return contents
        if isinstance(contents, dict):
            return str(contents.get("value") or contents.get("language") or contents)
        return "\n".join(
            str(item.get("value", item)) if isinstance(item, dict) else str(item)
            for item in contents
        )

    async def document_symbols(
        self, path: Annotated[str, spec(description="Workspace file")]
    ) -> str:
        """List declarations in one file, using LSP with a parser fallback."""
        resolved = await self._authorize_path(path)
        try:
            _resolved, _language, client, uri = await self._document(path, resolved=resolved)
            result = await self._cached_request(
                client,
                "textDocument/documentSymbol",
                resolved,
                {"textDocument": {"uri": uri}},
            )
            rows = self._flatten_symbols(result or [], resolved)
            if rows:
                return "\n".join(rows[: self._max_symbols])
        except RuntimeError:
            pass
        fallback = self._map.symbols_for(resolved)
        return "\n".join(item.render() for item in fallback[: self._max_symbols]) or "(no symbols)"

    async def workspace_symbols(
        self,
        query: Annotated[str, spec(description="Symbol name or fuzzy query")] = "",
    ) -> str:
        """Search workspace declarations without building an embedding index."""
        await self._authorize_target(query or "*")
        targets: list[tuple[str, Path]] = []
        seen_targets: set[tuple[str, Path]] = set()
        custom_command = "_command" in self.__dict__
        for path in await asyncio.to_thread(self._map._files):  # noqa: SLF001 - bounded git listing
            language = language_for_path(path)
            if language is None or language in self._disabled_languages:
                continue
            project_root = (
                self._workspace.root
                if custom_command
                else detect_project_root(path, self._workspace.root, language)
            )
            target_key = (language, project_root)
            if target_key in seen_targets:
                continue
            if self._resolve_server(language, project_root) is None:
                continue
            seen_targets.add(target_key)
            targets.append(target_key)
            if len(targets) >= 4:
                break

        async def _probe_target(language: str, project_root: Path) -> list[str]:
            client = await self._get_client(language, project_root)
            result = await client.request("workspace/symbol", {"query": query})
            rows: list[str] = []
            for item in list(result or []):
                location = item.get("location", item)
                loc_uri = str(location.get("targetUri") or location.get("uri") or "")
                if loc_uri and _is_secret_uri(loc_uri, self._workspace.root):
                    continue
                prefix = f"{_SYMBOL_KINDS.get(int(item.get('kind', 0)), 'symbol')} "
                rows.append(
                    f"{_location_text(location, self._workspace.root)}  {prefix}{item.get('name', '?')}"
                )
                if len(rows) >= self._max_symbols:
                    break
            return rows

        lsp_rows: list[str] = []
        if targets:
            probes = await asyncio.gather(
                *(_probe_target(language, root) for language, root in targets),
                return_exceptions=True,
            )
            for probe in probes:
                if isinstance(probe, BaseException):
                    continue
                for row in probe:
                    lsp_rows.append(row)
                    if len(lsp_rows) >= self._max_symbols:
                        return "\n".join(lsp_rows)
        if lsp_rows:
            return "\n".join(lsp_rows)
        rows = await asyncio.to_thread(self._map.build, query, limit=self._max_symbols)
        return "\n".join(item.render() for item in rows) or "(no symbols)"

    async def repository_map(
        self,
        query: Annotated[str, spec(description="Optional symbol/path filter")] = "",
    ) -> str:
        """Return a compact, lazy repository declaration map."""
        return await self.workspace_symbols(query)

    async def diagnostics(self, path: Annotated[str, spec(description="Workspace file")]) -> str:
        """Return current LSP diagnostics for a file."""
        resolved, _language, client, uri = await self._document(path)
        diagnostics = await self._fetch_diagnostics(
            client,
            uri,
            pull_timeout=min(self._timeout, 2.0),
            push_timeout=None,
            push_retries=3,
        )
        if not diagnostics:
            return "ok — no diagnostics"
        rel = self._workspace.relpath(resolved)
        rows = [_format_diagnostic_line(rel, item) for item in diagnostics[:100]]
        return "\n".join(rows)

    async def code_actions(
        self,
        path: Annotated[str, spec(description="Workspace file")],
        line: Annotated[int, spec(description="1-indexed start line")],
        column: Annotated[int, spec(description="1-indexed start column")],
        end_line: Annotated[int | None, spec(description="Optional 1-indexed end line")] = None,
        end_column: Annotated[
            int | None, spec(description="Optional 1-indexed end column")
        ] = None,
        only: Annotated[
            str | None,
            spec(description="Optional kind filter, e.g. 'quickfix' or 'source.organizeImports'"),
        ] = None,
    ) -> str:
        """List available LSP code actions (quickfixes/refactors) without applying them."""
        resolved, _language, client, uri = await self._document(path)
        start = _position_for_file(resolved, line, column)
        end = _position_for_file(resolved, end_line or line, end_column or column)
        if (end["line"], end["character"]) < (start["line"], start["character"]):
            raise ValueError("end position precedes start position")

        overlapping_diags: list[dict[str, Any]] = []
        cached = (
            client.cached_diagnostics_for_uri(uri)
            if hasattr(client, "cached_diagnostics_for_uri")
            else None
        )
        for diag in cached or ():
            rng = diag.get("range") or {}
            d_start = rng.get("start") or {}
            d_end = rng.get("end") or d_start
            ds_line = int(d_start.get("line", 0))
            de_line = int(d_end.get("line", ds_line))
            if de_line >= start["line"] and ds_line <= end["line"]:
                overlapping_diags.append(diag)

        context: dict[str, Any] = {"diagnostics": overlapping_diags}
        if only:
            kinds = [kind.strip() for kind in only.split(",") if kind.strip()]
            if kinds:
                context["only"] = kinds

        result = await self._cached_request(
            client,
            "textDocument/codeAction",
            resolved,
            {
                "textDocument": {"uri": uri},
                "range": {"start": start, "end": end},
                "context": context,
            },
            extra=only or "",
        )
        if not result:
            return "(no code actions)"
        items = result if isinstance(result, list) else [result]
        rows: list[str] = []
        for idx, action in enumerate(items[:25], 1):
            if not isinstance(action, dict):
                continue
            title = " ".join(str(action.get("title") or "(untitled)").split())
            kind = str(action.get("kind") or "").strip()
            preferred = " (preferred)" if action.get("isPreferred") else ""
            disabled = action.get("disabled")
            disabled_note = (
                f" [disabled: {disabled.get('reason', 'unavailable')}]"
                if isinstance(disabled, dict)
                else ""
            )

            touched_files: list[str] = []
            has_secret_only = False
            edit = action.get("edit")
            if isinstance(edit, dict):
                raw_uris: list[str] = list((edit.get("changes") or {}).keys())
                for change in edit.get("documentChanges") or ():
                    if isinstance(change, dict):
                        doc_uri = str(
                            (change.get("textDocument") or {}).get("uri")
                            or change.get("uri")
                            or ""
                        )
                        if doc_uri:
                            raw_uris.append(doc_uri)
                visible_uris = [
                    u for u in raw_uris if u and not _is_secret_uri(u, self._workspace.root)
                ]
                if raw_uris and not visible_uris:
                    has_secret_only = True
                for target_uri in dict.fromkeys(visible_uris):
                    try:
                        tpath = _uri_path(target_uri).resolve()
                        display = (
                            self._workspace.relpath(tpath)
                            if tpath.is_relative_to(self._workspace.root)
                            else str(tpath)
                        )
                    except (ValueError, TypeError):
                        display = target_uri
                    touched_files.append(display)
            if has_secret_only:
                continue

            suffix_parts: list[str] = []
            if touched_files:
                suffix_parts.append(f"touches: {', '.join(touched_files[:5])}")
            cmd_obj = action.get("command")
            if isinstance(cmd_obj, dict) and cmd_obj.get("command"):
                suffix_parts.append(f"command: {cmd_obj['command']}")
            elif isinstance(cmd_obj, str) and cmd_obj:
                suffix_parts.append(f"command: {cmd_obj}")

            prefix = f"[{kind}] " if kind else ""
            detail = f" — {'; '.join(suffix_parts)}" if suffix_parts else ""
            rows.append(f"{idx}. {prefix}{title}{preferred}{disabled_note}{detail}")
        return "\n".join(rows) or "(no code actions)"

    async def incoming_calls(
        self,
        path: Annotated[str, spec(description="Workspace file")],
        line: Annotated[int, spec(description="1-indexed line")],
        column: Annotated[int, spec(description="1-indexed column")],
    ) -> str:
        """Find incoming callers of the symbol at a source position."""
        return await self.call_hierarchy(path, line, column, direction="incoming")

    async def outgoing_calls(
        self,
        path: Annotated[str, spec(description="Workspace file")],
        line: Annotated[int, spec(description="1-indexed line")],
        column: Annotated[int, spec(description="1-indexed column")],
    ) -> str:
        """Find outgoing callees invoked from the symbol at a source position."""
        return await self.call_hierarchy(path, line, column, direction="outgoing")

    async def status(self) -> str:
        """Inspect active LSP clients, detected workspace languages, and binary availability."""
        await self._approvals.require(
            self._engine.decide(PermissionCategory.LSP, "status", tool="lsp")
        )
        if not self._enabled:
            return "LSP status: disabled in Noah configuration"

        lines = [
            "LSP status: enabled",
            (
                f"Settings: timeout={self._timeout:.1f}s, "
                f"post_edit={'on' if self._post_edit_diagnostics else 'off'} "
                f"({self._post_edit_timeout:.1f}s), "
                f"project_binaries={'on' if self._use_project_binaries else 'off'}, "
                f"max_clients={self._max_clients}"
            ),
        ]
        if self._disabled_languages:
            lines.append("Disabled languages: " + ", ".join(sorted(self._disabled_languages)))

        if self._clients:
            lines.append(f"Active clients ({len(self._clients)}/{self._max_clients}):")
            for (proj_root, cmd), client in self._clients.items():
                rel_root = (
                    "."
                    if proj_root == self._workspace.root
                    else self._workspace.relpath(proj_root)
                )
                langs = ", ".join(sorted(self._client_languages.get((proj_root, cmd), ())))
                state = "healthy" if client._healthy() else "stopped"
                progress = ""
                if client._active_progress:
                    titles = [
                        str(entry.get("title") or "indexing")
                        for entry in client._active_progress.values()
                    ]
                    progress = f", progress={', '.join(titles[:2])}"
                exe_name = Path(cmd[0]).name if cmd else "?"
                lines.append(
                    f"  - {rel_root} [{langs or '?'}]: {exe_name} "
                    f"(source={client.source}, state={state}, open={len(client._open_documents)}{progress})"
                )
        else:
            lines.append("Active clients: none (servers start lazily on first request)")

        if self._broken_keys:
            lines.append(f"Circuit-broken servers ({len(self._broken_keys)}):")
            for proj_root, cmd in sorted(self._broken_keys, key=lambda item: (str(item[0]), item[1])):
                rel_root = (
                    "."
                    if proj_root == self._workspace.root
                    else self._workspace.relpath(proj_root)
                )
                lines.append(f"  - {rel_root}: {' '.join(cmd)}")

        samples = await asyncio.to_thread(
            detect_workspace_language_samples, self._workspace.root
        )
        if samples:
            lines.append("Workspace languages:")
            seen_families: set[str] = set()
            for language, (count, sample_file) in samples.items():
                fam = language_family(language)
                if fam in seen_families:
                    continue
                seen_families.add(fam)
                if language in self._disabled_languages:
                    lines.append(f"  - {fam} ({count} files): disabled")
                    continue
                proj_root = detect_project_root(sample_file, self._workspace.root, language)
                resolved = resolve_server_command(
                    language,
                    proj_root,
                    self._workspace.root,
                    overrides=self._overrides,
                    use_project_binaries=self._use_project_binaries,
                )
                if resolved is not None:
                    exe_name = Path(resolved.command[0]).name
                    lines.append(
                        f"  - {fam} ({count} files): ready — {exe_name} ({resolved.source})"
                    )
                else:
                    hint = install_hint_for_language(language, proj_root)
                    hint_suffix = f" — install: {hint}" if hint else ""
                    lines.append(f"  - {fam} ({count} files): missing{hint_suffix}")
        else:
            lines.append("Workspace languages: none detected")
        return "\n".join(lines)

    async def rename_preview(
        self,
        path: Annotated[str, spec(description="Workspace file")],
        line: Annotated[int, spec(description="1-indexed line")],
        column: Annotated[int, spec(description="1-indexed column")],
        new_name: Annotated[str, spec(description="Proposed new symbol name")],
    ) -> str:
        """Preview, but never apply, a workspace symbol rename."""
        resolved, _language, client, uri = await self._document(path)
        position = _position_for_file(resolved, line, column)
        with contextlib.suppress(RuntimeError):
            await client.request(
                "textDocument/prepareRename",
                {"textDocument": {"uri": uri}, "position": position},
            )
        result = await self._cached_request(
            client,
            "textDocument/rename",
            resolved,
            {"textDocument": {"uri": uri}, "position": position, "newName": new_name},
            extra=new_name,
        )
        if not isinstance(result, dict):
            return "(rename unavailable)"
        changes = result.get("changes") or {}
        document_changes = result.get("documentChanges") or []
        rows: list[str] = []
        for target_uri, edits in changes.items():
            if _is_secret_uri(target_uri, self._workspace.root):
                continue
            rows.extend(self._render_text_edits(target_uri, edits))
        for change in document_changes:
            if "edits" in change:
                doc_uri = str(change.get("textDocument", {}).get("uri", ""))
                if doc_uri and _is_secret_uri(doc_uri, self._workspace.root):
                    continue
                rows.extend(
                    self._render_text_edits(doc_uri, change["edits"])
                )
        return "Rename preview (not applied):\n" + ("\n".join(rows) or "(no edits)")

    async def rename_apply(
        self,
        path: Annotated[str, spec(description="Workspace file")],
        line: Annotated[int, spec(description="1-indexed line")],
        column: Annotated[int, spec(description="1-indexed column")],
        new_name: Annotated[str, spec(description="New symbol name")],
    ) -> str:
        """Apply an LSP workspace rename atomically via ``apply_patch``."""
        cleaned = new_name.strip()
        if not cleaned:
            raise ValueError("new_name is required")
        if self._ws is None:
            raise RuntimeError("rename_apply requires WorkspaceTools")
        resolved, _language, client, uri = await self._document(path)
        position = _position_for_file(resolved, line, column)
        with contextlib.suppress(RuntimeError):
            await client.request(
                "textDocument/prepareRename",
                {"textDocument": {"uri": uri}, "position": position},
            )
        result = await client.request(
            "textDocument/rename",
            {"textDocument": {"uri": uri}, "position": position, "newName": cleaned},
        )
        if not isinstance(result, dict):
            return "(rename unavailable)"

        edits_by_uri: dict[str, list[dict[str, Any]]] = {}
        for target_uri, edits in (result.get("changes") or {}).items():
            edits_by_uri.setdefault(str(target_uri), []).extend(list(edits or []))
        for change in result.get("documentChanges") or []:
            if "edits" in change:
                doc_uri = str(change.get("textDocument", {}).get("uri", ""))
                if doc_uri:
                    edits_by_uri.setdefault(doc_uri, []).extend(list(change.get("edits") or []))
            elif "kind" in change:
                raise ValueError(
                    f"unsupported LSP rename resource operation: {change.get('kind')}"
                )

        if not edits_by_uri:
            return "(rename produced no edits)"

        patch_changes: list[dict[str, str | None]] = []
        for target_uri, edits in edits_by_uri.items():
            if not edits:
                continue
            if _is_secret_uri(target_uri, self._workspace.root):
                raise PermissionError(f"cannot rename inside protected path: {target_uri}")
            target_path = _uri_path(target_uri).resolve()
            if not target_path.is_relative_to(self._workspace.root):
                raise ValueError(f"LSP rename target escapes workspace: {target_uri}")
            rel = self._workspace.relpath(target_path)
            if not target_path.is_file():
                raise ValueError(f"LSP rename target does not exist: {rel}")
            raw_bytes = target_path.read_bytes()
            if b"\0" in raw_bytes:
                raise ValueError(f"cannot apply LSP rename to binary file: {rel}")
            current_text = raw_bytes.decode("utf-8")
            updated_text = _apply_lsp_text_edits(current_text, edits)
            if updated_text != current_text:
                patch_changes.append({"path": rel, "old": current_text, "new": updated_text})

        if not patch_changes:
            return "(rename produced no changes)"
        report = await self._ws.apply_patch(patch_changes)
        return f"Applied LSP rename to {cleaned!r} ({len(patch_changes)} file(s)):\n{report}"

    async def call_hierarchy(
        self,
        path: Annotated[str, spec(description="Workspace file")],
        line: Annotated[int, spec(description="1-indexed line")],
        column: Annotated[int, spec(description="1-indexed column")],
        direction: Annotated[
            str,
            spec(description="Direction: 'incoming', 'outgoing', or 'both'"),
        ] = "both",
    ) -> str:
        """Inspect incoming callers and/or outgoing callees at a source position."""
        mode = direction.strip().lower()
        if mode not in {"incoming", "outgoing", "both"}:
            raise ValueError("direction must be 'incoming', 'outgoing', or 'both'")
        resolved, _language, client, uri = await self._document(path)
        prepared = await self._cached_request(
            client,
            "textDocument/prepareCallHierarchy",
            resolved,
            {"textDocument": {"uri": uri}, "position": _position_for_file(resolved, line, column)},
        )
        items = prepared if isinstance(prepared, list) else ([prepared] if prepared else [])
        if not items or not isinstance(items[0], dict):
            return "(no call hierarchy item at position)"
        root_item = items[0]

        def _render_item(entry: dict[str, Any]) -> str:
            entry_uri = str(entry.get("uri") or "")
            sel = entry.get("selectionRange") or entry.get("range") or {}
            loc = _location_text({"uri": entry_uri, "range": sel}, self._workspace.root)
            kind = _SYMBOL_KINDS.get(int(entry.get("kind", 0)), "symbol")
            name = str(entry.get("name", "?"))
            return f"{kind} {name} ({loc})"

        incoming_raw: Any = []
        outgoing_raw: Any = []
        if mode == "both":
            pair: tuple[Any, Any] = await asyncio.gather(
                self._cached_request(
                    client,
                    "callHierarchy/incomingCalls",
                    resolved,
                    {"item": root_item},
                ),
                self._cached_request(
                    client,
                    "callHierarchy/outgoingCalls",
                    resolved,
                    {"item": root_item},
                ),
                return_exceptions=True,
            )
            inc_res, out_res = pair[0], pair[1]
            incoming_raw = [] if isinstance(inc_res, BaseException) else (inc_res or [])
            outgoing_raw = [] if isinstance(out_res, BaseException) else (out_res or [])
        elif mode == "incoming":
            incoming_raw = (
                await self._cached_request(
                    client,
                    "callHierarchy/incomingCalls",
                    resolved,
                    {"item": root_item},
                )
                or []
            )
        else:
            outgoing_raw = (
                await self._cached_request(
                    client,
                    "callHierarchy/outgoingCalls",
                    resolved,
                    {"item": root_item},
                )
                or []
            )

        lines = [f"Call hierarchy for {_render_item(root_item)}"]
        if mode in {"incoming", "both"}:
            lines.append("Incoming callers:")
            shown_in = 0
            for call in list(incoming_raw):
                caller = call.get("from") if isinstance(call, dict) else None
                if not isinstance(caller, dict):
                    continue
                caller_uri = str(caller.get("uri") or "")
                if caller_uri and _is_secret_uri(caller_uri, self._workspace.root):
                    continue
                lines.append(f"  <- {_render_item(caller)}")
                shown_in += 1
                if shown_in >= 50:
                    break
            if shown_in == 0:
                lines.append("  (none)")
        if mode in {"outgoing", "both"}:
            lines.append("Outgoing calls:")
            shown_out = 0
            for call in list(outgoing_raw):
                callee = call.get("to") if isinstance(call, dict) else None
                if not isinstance(callee, dict):
                    continue
                callee_uri = str(callee.get("uri") or "")
                if callee_uri and _is_secret_uri(callee_uri, self._workspace.root):
                    continue
                lines.append(f"  -> {_render_item(callee)}")
                shown_out += 1
                if shown_out >= 50:
                    break
            if shown_out == 0:
                lines.append("  (none)")
        return "\n".join(lines)

    async def changed_symbols(self) -> str:
        """Summarize declarations in Git-changed files."""
        await self._authorize_target("changed-files")
        paths = await asyncio.to_thread(self._changed_paths)
        if not paths:
            return "(no changed source files)"
        sections: list[str] = []
        for path in paths[:50]:
            if language_for_path(path) is None or not path.is_file():
                continue
            rel = self._workspace.relpath(path)
            if is_secret_path(rel):
                continue
            try:
                symbols = await self.document_symbols(rel)
            except Exception as exc:  # noqa: BLE001
                symbols = f"unavailable — {exc}"
            sections.append(f"## {rel}\n{symbols}")
        return "\n\n".join(sections) or "(no changed source symbols)"

    @hidden
    async def sync_paths(self, paths: list[str | Path]) -> None:
        """Notify active LSP clients when tracked workspace files change or vanish."""
        self.bump_workspace_revision()
        if not self._clients:
            return
        watched_by_client: dict[tuple[Path, tuple[str, ...]], list[tuple[Path, int]]] = {}
        for raw in paths[:50]:
            try:
                resolved = self._workspace.resolve(raw)
            except ValueError:
                continue
            uri = _path_uri(resolved)
            change_type = _FILE_CHANGE_CHANGED if resolved.is_file() else _FILE_CHANGE_DELETED
            for key, client in list(self._clients.items()):
                if not client._healthy():
                    continue
                if uri in client._open_documents:
                    await client.sync_document(resolved)
                if resolved.is_relative_to(client.root):
                    watched_by_client.setdefault(key, []).append((resolved, change_type))
        for key, changes in watched_by_client.items():
            target_client = self._clients.get(key)
            if target_client is not None and target_client._healthy():
                await target_client.notify_watched_files(changes)

    @hidden
    async def diagnostics_for_paths(self, paths: list[str]) -> dict[str, str]:
        async def one(path: str) -> tuple[str, str]:
            if language_for_path(Path(path)) is None:
                return path, "not supported"
            try:
                return path, await self.diagnostics(path)
            except Exception as exc:  # noqa: BLE001
                return path, f"unavailable — {exc}"

        return dict(await asyncio.gather(*(one(path) for path in paths[:20])))

    @hidden
    async def post_edit_diagnostics(
        self,
        paths: list[str],
        *,
        deleted: list[str] | None = None,
        timeout: float | None = None,
    ) -> dict[str, list[str]]:
        """Fast, bounded post-edit diagnostic feedback for ``edit``/``write``/``apply_patch``.

        - Returns ``{}`` in 0ms when disabled, unsupported, or no server is available.
        - Captures pre-edit cached diagnostic keys before syncing ``didChange`` + ``didSave``
          + ``workspace/didChangeWatchedFiles``.
        - Starts cold servers in tracked background warmup tasks without cancelling warmup on
          a short timeout, so subsequent edits get warm diagnostics without stalling.
        - Prioritizes newly introduced errors (``[new error]``), filters info/hints, and caps
          output at 8 lines per file and 20 lines total.
        """
        if not self._enabled or not self._post_edit_diagnostics:
            return {}
        if not paths and not deleted:
            return {}

        self.bump_workspace_revision()

        # Resolve deleted files first so active clients can close/watch-notify them.
        deleted_resolved: list[Path] = []
        for raw_del in (deleted or [])[:50]:
            try:
                resolved_del = self._workspace.resolve(raw_del)
            except ValueError:
                continue
            deleted_resolved.append(resolved_del)
            uri_del = _path_uri(resolved_del)
            for client in list(self._clients.values()):
                if client._healthy() and uri_del in client._open_documents:
                    await client.sync_document(resolved_del)

        work_items: list[tuple[str, Path, str, str, ResolvedServer]] = []
        for raw in paths[:20]:
            try:
                resolved = self._workspace.resolve(raw)
            except ValueError:
                continue
            if not resolved.is_file():
                continue
            rel = self._workspace.relpath(resolved)
            if is_secret_path(rel):
                continue
            language = language_for_path(resolved)
            if language is None or language in self._disabled_languages:
                continue
            project_root = detect_project_root(resolved, self._workspace.root, language)
            server = self._resolve_server(language, project_root)
            if server is None:
                continue
            client_key = (server.project_root, server.command)
            if client_key in self._broken_keys:
                continue
            work_items.append((raw, resolved, rel, language, server))

        if not work_items:
            if deleted_resolved:
                for client in list(self._clients.values()):
                    if not client._healthy():
                        continue
                    del_changes = [
                        (p, _FILE_CHANGE_DELETED)
                        for p in deleted_resolved
                        if p.is_relative_to(client.root)
                    ]
                    if del_changes:
                        await client.notify_watched_files(del_changes)
            return {}

        budget = self._post_edit_timeout if timeout is None else max(float(timeout), 0.01)
        deadline = time.monotonic() + budget

        # 1. Capture pre-edit diagnostic baselines before syncing documents.
        pre_keys_by_uri: dict[str, set[tuple[int, str, str, str]] | None] = {}
        grouped_items: dict[
            tuple[Path, tuple[str, ...]], list[tuple[str, Path, str, str, ResolvedServer]]
        ] = {}
        for item in work_items:
            _raw, resolved, _rel, _language, server = item
            client_key = (server.project_root, server.command)
            grouped_items.setdefault(client_key, []).append(item)
            existing_client = self._clients.get(client_key)
            uri = _path_uri(resolved)
            if existing_client is not None and existing_client._healthy():
                cached = existing_client.cached_diagnostics_for_uri(uri)
                pre_keys_by_uri[uri] = (
                    {_diagnostic_key(d) for d in cached} if cached is not None else None
                )
            else:
                pre_keys_by_uri[uri] = None

        # 2. Ensure each client is warm (or start background warmup bounded by deadline).
        ready_clients: dict[tuple[Path, tuple[str, ...]], _LSPClient] = {}
        for client_key, items in grouped_items.items():
            sample_server = items[0][4]
            client = await self._ensure_client_entry(client_key, sample_server)
            for _raw, _resolved, _rel, language, _srv in items:
                self._client_languages.setdefault(client_key, set()).add(language)
            if client._healthy():
                ready_clients[client_key] = client
                continue
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                self._ensure_warmup_task(client_key, client)
                continue
            warmup = self._ensure_warmup_task(client_key, client)
            # Use asyncio.wait so a short timeout never cancels the warmup task.
            done, _pending = await asyncio.wait({warmup}, timeout=remaining)
            if warmup in done and client._healthy():
                ready_clients[client_key] = client

        if not ready_clients:
            return {}

        # 3. Sync changed documents (didOpen/didChange + didSave) and watched files, then query.
        per_file_results: dict[str, list[str]] = {}
        total_emitted = 0
        max_per_file = 8
        max_total = 20

        for client_key, client in ready_clients.items():
            items = grouped_items[client_key]
            watched_changes: list[tuple[Path, int]] = [
                (resolved, _FILE_CHANGE_CHANGED) for _raw, resolved, _rel, _lang, _srv in items
            ]
            for del_path in deleted_resolved:
                if del_path.is_relative_to(client.root):
                    watched_changes.append((del_path, _FILE_CHANGE_DELETED))

            synced_uris: list[tuple[str, str, str]] = []
            for raw, resolved, rel, language, _srv in items:
                if deadline - time.monotonic() <= 0.0:
                    break
                try:
                    uri = await client.open_document(resolved, language, notify_save=True)
                    synced_uris.append((raw, rel, uri))
                except Exception:  # noqa: BLE001
                    continue

            if watched_changes and client._healthy():
                await client.notify_watched_files(watched_changes)

            for raw, rel, uri in synced_uris:
                if total_emitted >= max_total:
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    break
                try:
                    diags = await self._fetch_diagnostics(
                        client,
                        uri,
                        pull_timeout=remaining,
                        push_timeout=remaining,
                        push_retries=2,
                    )
                except Exception:  # noqa: BLE001
                    continue

                pre_keys = pre_keys_by_uri.get(uri)
                ranked: list[tuple[int, int, int, str]] = []
                for diag in diags:
                    sev = int(diag.get("severity", 3))
                    if sev >= 3:
                        # Suppress info/hint noise in post-edit summaries.
                        continue
                    is_new = pre_keys is not None and (_diagnostic_key(diag) not in pre_keys)
                    priority = (
                        0
                        if (is_new and sev == 1)
                        else (1 if sev == 1 else (2 if is_new else 3))
                    )
                    start = (diag.get("range") or {}).get("start") or {}
                    line_no = int(start.get("line", 0))
                    col_no = int(start.get("character", 0))
                    rendered = _format_diagnostic_line(rel, diag, is_new=is_new)
                    ranked.append((priority, line_no, col_no, rendered))

                if not ranked:
                    continue
                ranked.sort(key=lambda entry: (entry[0], entry[1], entry[2], entry[3]))
                file_allowance = min(max_per_file, max_total - total_emitted)
                chosen = [entry[3] for entry in ranked[:file_allowance]]
                if chosen:
                    per_file_results[raw] = chosen
                    total_emitted += len(chosen)

        return per_file_results

    async def _fetch_diagnostics(
        self,
        client: Any,
        uri: str,
        *,
        pull_timeout: float,
        push_timeout: float | None,
        push_retries: int = 3,
    ) -> list[dict[str, Any]]:
        caps = getattr(client, "server_capabilities", None)
        supports_pull = True if caps is None else bool(caps.get("diagnosticProvider"))
        diagnostics: list[dict[str, Any]] = []
        if supports_pull:
            params: dict[str, Any] = {"textDocument": {"uri": uri}}
            result_ids = getattr(client, "_diagnostic_result_ids", None)
            if isinstance(result_ids, dict) and uri in result_ids:
                params["previousResultId"] = result_ids[uri]
            try:
                result = await client.request(
                    "textDocument/diagnostic", params, timeout=max(pull_timeout, 0.05)
                )
                if isinstance(result, dict):
                    result_id = result.get("resultId")
                    if result_id is not None and isinstance(result_ids, dict):
                        result_ids[uri] = str(result_id)
                    pull_cache = getattr(client, "_pull_diagnostics", None)
                    if result.get("kind") == "unchanged":
                        if isinstance(pull_cache, dict):
                            diagnostics = list(pull_cache.get(uri) or [])
                    else:
                        diagnostics = list(result.get("items") or [])
                        if isinstance(pull_cache, dict):
                            pull_cache[uri] = list(diagnostics)
                diag_events = getattr(client, "_diagnostic_events", None)
                pushed_map = getattr(client, "_diagnostics", None)
                if (
                    isinstance(diag_events, dict)
                    and isinstance(pushed_map, dict)
                    and uri in diag_events
                    and diag_events[uri].is_set()
                ):
                    pushed = list(pushed_map.get(uri) or [])
                    if pushed:
                        seen = {_diagnostic_key(item) for item in diagnostics}
                        for item in pushed:
                            key = _diagnostic_key(item)
                            if key not in seen:
                                seen.add(key)
                                diagnostics.append(item)
                return diagnostics
            except (RuntimeError, TimeoutError):
                pass
        if hasattr(client, "wait_diagnostics"):
            return list(
                await client.wait_diagnostics(uri, timeout=push_timeout, retries=push_retries)
            )
        return diagnostics

    async def _locations(self, method: str, path: str, line: int, column: int) -> str:
        resolved, _language, client, uri = await self._document(path)
        result = await self._cached_request(
            client,
            method,
            resolved,
            {"textDocument": {"uri": uri}, "position": _position_for_file(resolved, line, column)},
        )
        return self._render_locations(result)

    async def _document(
        self, path: str, *, resolved: Path | None = None
    ) -> tuple[Path, str, Any, str]:
        resolved = resolved or await self._authorize_path(path)
        language = language_for_path(resolved)
        if language is None:
            raise RuntimeError(f"no LSP language mapping for {resolved.suffix or resolved.name}")
        if language in self._disabled_languages:
            raise RuntimeError(f"LSP is disabled for {language} in Noah configuration")
        project_root = detect_project_root(resolved, self._workspace.root, language)
        client = await self._get_client(language, project_root)
        uri = await client.open_document(resolved, language)
        return resolved, language, client, uri

    async def _get_client(self, language: str, project_root: Path) -> Any:
        # Preserve backwards compatibility when tests monkeypatch `tools._client` with a 1-arg mock.
        if "_client" in self.__dict__:
            return await self._client(language)
        return await self._client(language, project_root=project_root)

    async def _ensure_client_entry(
        self, client_key: tuple[Path, tuple[str, ...]], server: ResolvedServer
    ) -> _LSPClient:
        if client_key in self._clients:
            self._clients.move_to_end(client_key)
            return self._clients[client_key]
        while len(self._clients) >= self._max_clients:
            evict_key, evict_client = self._clients.popitem(last=False)
            self._client_languages.pop(evict_key, None)
            warmup = self._warmup_tasks.pop(evict_key, None)
            if warmup is not None and not warmup.done():
                warmup.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await warmup
            await evict_client.close()
        client = _LSPClient(
            server.project_root,
            server.command,
            timeout=self._timeout,
            initialization_options=server.initialization_options,
            workspace_settings=server.workspace_settings,
            source=server.source,
        )
        self._clients[client_key] = client
        return client

    async def _start_client_tracked(
        self, client_key: tuple[Path, tuple[str, ...]], client: _LSPClient
    ) -> None:
        try:
            await client.start()
        except asyncio.CancelledError:
            raise
        except Exception:
            failures = self._crash_counts.get(client_key, 0) + 1
            self._crash_counts[client_key] = failures
            if failures >= _MAX_CONSECUTIVE_START_FAILURES:
                self._broken_keys.add(client_key)
                removed = self._clients.pop(client_key, None)
                self._client_languages.pop(client_key, None)
                if removed is not None:
                    with contextlib.suppress(Exception):
                        await removed.close()
            raise
        self._crash_counts.pop(client_key, None)

    def _ensure_warmup_task(
        self, client_key: tuple[Path, tuple[str, ...]], client: _LSPClient
    ) -> asyncio.Task[None]:
        existing = self._warmup_tasks.get(client_key)
        if existing is not None and not existing.done():
            return existing

        async def _run_warmup() -> None:
            with contextlib.suppress(Exception):
                await self._start_client_tracked(client_key, client)

        task = asyncio.create_task(_run_warmup(), name="noah-lsp-warmup")
        self._warmup_tasks[client_key] = task

        def _cleanup_done(done_task: asyncio.Task[None]) -> None:
            if self._warmup_tasks.get(client_key) is done_task:
                self._warmup_tasks.pop(client_key, None)

        task.add_done_callback(_cleanup_done)
        return task

    async def _client(self, language: str, *, project_root: Path | None = None) -> _LSPClient:
        canonical = normalize_language(language)
        if canonical in self._disabled_languages:
            raise RuntimeError(f"LSP is disabled for {canonical} in Noah configuration")
        root = (project_root or self._workspace.root).resolve()
        server = self._resolve_server(canonical, root)
        if server is None:
            candidates = server_candidates_for_language(canonical, root)
            names = ", ".join(cand.command[0] for cand in candidates)
            hint = install_hint_for_language(canonical, root)
            suffix = f"; install one of: {names}" if names else ""
            if hint:
                suffix += f" ({hint})"
            raise RuntimeError(f"no {canonical} language server found{suffix}")
        client_key = (server.project_root, server.command)
        if client_key in self._broken_keys:
            raise RuntimeError(
                f"language server disabled after repeated crashes: {' '.join(server.command)}"
            )
        client = await self._ensure_client_entry(client_key, server)
        self._client_languages.setdefault(client_key, set()).add(canonical)
        await self._start_client_tracked(client_key, client)
        return client

    def _resolve_server(self, language: str, project_root: Path) -> ResolvedServer | None:
        canonical = normalize_language(language)
        if canonical in self._disabled_languages:
            return None
        root = project_root.resolve()
        # Preserve backwards compatibility when tests monkeypatch `tools._command` with a 1-arg mock.
        if "_command" in self.__dict__:
            cmd = self._command(canonical)
            if cmd is None:
                return None
            return ResolvedServer(
                language=canonical,
                command=tuple(cmd),
                project_root=root,
                source="override",
            )
        missing_key = (root, canonical)
        if missing_key in self._missing_keys:
            return None
        resolved = resolve_server_command(
            canonical,
            root,
            self._workspace.root,
            overrides=self._overrides,
            use_project_binaries=self._use_project_binaries,
        )
        if resolved is None:
            self._missing_keys.add(missing_key)
        return resolved

    def _command(self, language: str, project_root: Path | None = None) -> tuple[str, ...] | None:
        root = (project_root or self._workspace.root).resolve()
        resolved = resolve_server_command(
            language,
            root,
            self._workspace.root,
            overrides=self._overrides,
            use_project_binaries=self._use_project_binaries,
        )
        return resolved.command if resolved is not None else None

    async def _cached_request(
        self,
        client: Any,
        method: str,
        path: Path,
        params: dict[str, Any],
        *,
        extra: str = "",
    ) -> Any:
        stat = path.stat()
        stamp = (stat.st_mtime_ns, stat.st_size)
        client_id = f"{getattr(client, 'root', '')}::{' '.join(client.command)}"
        key = (
            client_id,
            method,
            self._workspace_revision,
            stamp,
            json.dumps(params, sort_keys=True) + extra,
        )
        if key in self._request_cache:
            self._request_cache.move_to_end(key)
            return self._request_cache[key]
        result = await client.request(method, params)
        self._request_cache[key] = result
        self._request_cache.move_to_end(key)
        while len(self._request_cache) > self._max_cache_entries:
            self._request_cache.popitem(last=False)
        return result

    async def _authorize_path(self, path: str) -> Path:
        resolved = self._workspace.resolve(path)
        rel = self._workspace.relpath(resolved)
        await self._approvals.require(
            self._engine.decide(PermissionCategory.READ, rel, tool="lsp")
        )
        await self._authorize_target(rel)
        return resolved

    async def _authorize_target(self, target: str) -> None:
        if not self._enabled:
            raise RuntimeError("LSP tools are disabled in Noah configuration")
        await self._approvals.require(
            self._engine.decide(PermissionCategory.LSP, target, tool="lsp")
        )

    @staticmethod
    def _position(line: int, column: int) -> dict[str, int]:
        if line < 1 or column < 1:
            raise ValueError("line and column are 1-indexed and must be positive")
        return {"line": line - 1, "character": column - 1}

    def _render_locations(self, result: Any) -> str:
        if not result:
            return "(no locations)"
        items = result if isinstance(result, list) else [result]
        visible: list[str] = []
        for item in items:
            uri = str(item.get("targetUri") or item.get("uri") or "")
            if uri and _is_secret_uri(uri, self._workspace.root):
                continue
            visible.append(_location_text(item, self._workspace.root))
            if len(visible) >= 100:
                break
        return "\n".join(visible) or "(no locations)"

    def _flatten_symbols(self, symbols: list[dict[str, Any]], path: Path) -> list[str]:
        rel = self._workspace.relpath(path)
        rows: list[str] = []

        def visit(items: list[dict[str, Any]], prefix: str = "") -> None:
            for item in items:
                location = (
                    item.get("selectionRange")
                    or item.get("range")
                    or item.get("location", {}).get("range", {})
                )
                start = location.get("start", {})
                name = str(item.get("name", "?"))
                kind = _SYMBOL_KINDS.get(int(item.get("kind", 0)), "symbol")
                detail = str(item.get("detail", "")).strip()
                suffix = f" — {detail}" if detail else ""
                rows.append(f"{rel}:{int(start.get('line', 0)) + 1}  {kind} {prefix}{name}{suffix}")
                visit(list(item.get("children") or []), prefix=f"{prefix}{name}.")

        visit(symbols)
        return rows

    def _render_text_edits(self, uri: str, edits: list[dict[str, Any]]) -> list[str]:
        try:
            path = _uri_path(uri)
            display = (
                self._workspace.relpath(path)
                if path.is_relative_to(self._workspace.root)
                else str(path)
            )
        except (ValueError, TypeError):
            display = uri
        rows = []
        for edit in edits:
            start = edit.get("range", {}).get("start", {})
            replacement = " ".join(str(edit.get("newText", "")).split())
            rows.append(
                f"{display}:{int(start.get('line', 0)) + 1}:{int(start.get('character', 0)) + 1}"
                f" -> {replacement[:120]}"
            )
        return rows

    def _changed_paths(self) -> list[Path]:
        try:
            prefix_res = subprocess.run(
                ["git", "rev-parse", "--show-prefix"],
                cwd=self._workspace.root,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=5,
                check=False,
            )
            prefix = prefix_res.stdout.decode(errors="replace").strip() if prefix_res.returncode == 0 else ""
            result = subprocess.run(
                ["git", "status", "--porcelain=v1", "-z", "--", "."],
                cwd=self._workspace.root,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=5,
                check=False,
            )
            if result.returncode != 0:
                return []
            _, entries = parse_porcelain_z(result.stdout.decode(errors="replace"))
            paths: list[Path] = []
            for entry in entries:
                name = entry.path
                if prefix:
                    if not name.startswith(prefix):
                        continue
                    name = name[len(prefix) :]
                if not name:
                    continue
                path = (self._workspace.root / name).resolve()
                if path.is_relative_to(self._workspace.root):
                    paths.append(path)
            return list(dict.fromkeys(paths))
        except (OSError, subprocess.SubprocessError):
            return []

    @hidden
    async def close(self) -> None:
        warmups = list(self._warmup_tasks.values())
        self._warmup_tasks.clear()
        for task in warmups:
            if not task.done():
                task.cancel()
        if warmups:
            await asyncio.gather(*warmups, return_exceptions=True)
        clients = list(self._clients.values())
        self._clients.clear()
        self._client_languages.clear()
        if clients:
            await asyncio.gather(*(client.close() for client in clients), return_exceptions=True)
