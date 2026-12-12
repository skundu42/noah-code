"""Google AI Account via the unmodified Antigravity agent, over ACP stdio."""

from __future__ import annotations

import asyncio
import contextlib
import json
import shutil
import subprocess
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

from acp import Client, spawn_agent_process
from acp.client import ClientSideConnection
from acp.exceptions import RequestError
from acp.schema import (
    AgentMessageChunk,
    AllowedOutcome,
    DeniedOutcome,
    Implementation,
    PermissionOption,
    RequestPermissionResponse,
    TextContentBlock,
    ToolCallProgress,
    ToolCallStart,
    ToolCallUpdate,
)

from noah_code import __version__
from noah_code.approvals import ApprovalBroker
from noah_code.model_streaming import ModelStreamEvent, StreamKind
from noah_code.permissions import PermissionEngine
from noah_code.redaction import redact_secrets, safe_error_message

ROUTE = "antigravity/auto"
SETUP = "Install or update Antigravity CLI (agy update), then run noah providers login antigravity."


def _executable() -> str:
    path = shutil.which("agy")
    if not path:
        raise RuntimeError(SETUP)
    return str(Path(path).absolute())


def login() -> None:
    """Keep the interactive OAuth exchange entirely in Google's CLI."""
    executable = _executable()
    try:
        help_result = subprocess.run(
            [executable, "acp", "--help"], capture_output=True, timeout=15, check=False
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("Timed out checking agy acp. " + SETUP) from exc
    if help_result.returncode or b"--login" not in help_result.stdout + help_result.stderr:
        raise RuntimeError(SETUP)
    if subprocess.run([executable, "acp", "--login"], check=False).returncode:
        raise RuntimeError("Google sign-in did not complete. Run agy acp --login to retry.")


class AntigravitySession:
    """One ACP conversation per active route. Never expose a raw completion API."""

    model = ROUTE

    def __init__(self) -> None:
        self._stack = contextlib.AsyncExitStack()
        self._connection: ClientSideConnection | None = None
        self._session_id = ""
        self._call_id = ""
        self._parts: list[str] = []
        self._stream: Callable[[ModelStreamEvent], None] | None = None
        self._permissions: PermissionEngine
        self._approvals: ApprovalBroker

    def get_model_info(self) -> None:
        return None

    async def aclose(self) -> None:
        self._connection = None
        self._session_id = ""
        self._stream = None
        await self._stack.aclose()

    async def _connect(self, root: Path) -> ClientSideConnection:
        if self._connection is None:
            async with asyncio.timeout(45):
                conn, _ = await self._stack.enter_async_context(
                    spawn_agent_process(
                        cast(Client, self),
                        _executable(),
                        "acp",
                        "--sandbox",
                        cwd=root,
                        transport_kwargs={"stderr": subprocess.DEVNULL, "limit": 8 * 1024 * 1024},
                    )
                )
                info = await conn.initialize(
                    protocol_version=1,
                    client_info=Implementation(name="noah-code", version=__version__),
                )
                if info.protocol_version != 1:
                    raise RuntimeError("Incompatible ACP version. " + SETUP)
                session = await conn.new_session(cwd=str(root.resolve()), mcp_servers=[])
                self._session_id = session.session_id
                self._connection = conn
        return self._connection

    def _emit(self, kind: StreamKind, text: str = "") -> None:
        if self._stream:
            self._stream(ModelStreamEvent(kind, self._call_id, ROUTE, 1, text))

    async def session_update(self, session_id: str, update: Any, **kwargs: Any) -> None:
        if not self._stream or session_id != self._session_id:
            return
        if isinstance(update, AgentMessageChunk) and isinstance(update.content, TextContentBlock):
            text = update.content.text
            self._parts.append(text)
            self._emit("text", text)
        elif isinstance(update, (ToolCallStart, ToolCallProgress)) and update.title:
            self._emit("tool_progress", redact_secrets(update.title)[:256])

    async def request_permission(
        self,
        session_id: str,
        tool_call: ToolCallUpdate,
        options: list[PermissionOption],
        **kwargs: Any,
    ) -> RequestPermissionResponse:
        denied = RequestPermissionResponse(outcome=DeniedOutcome())
        once = next((o for o in options if o.kind == "allow_once"), None)
        if not once or not self._stream or not session_id or session_id != self._session_id:
            return denied
        target = tool_call.title or tool_call.name or tool_call.kind or "Antigravity tool"
        if tool_call.raw_input is not None:
            target += " " + json.dumps(tool_call.raw_input, ensure_ascii=False)
        decision = self._permissions.decide(
            "antigravity", redact_secrets(target)[:4096], tool="antigravity"
        )
        try:
            await self._approvals.require(decision)
        except PermissionError:
            return denied
        if session_id != self._session_id or self._stream is None:
            return denied
        return RequestPermissionResponse(outcome=AllowedOutcome(option_id=once.option_id))

    async def run_antigravity_turn(
        self,
        text: str,
        root: Path,
        permissions: PermissionEngine,
        approvals: ApprovalBroker,
        stream: Callable[[ModelStreamEvent], None],
    ) -> str:
        if self._stream:
            raise RuntimeError("An Antigravity turn is already running")
        self._permissions, self._approvals = permissions, approvals
        self._stream = stream
        self._call_id = uuid.uuid4().hex
        self._parts.clear()
        self._emit("start")
        try:
            conn = await self._connect(root)
            response = await conn.prompt(self._session_id, [TextContentBlock(text=text)])
            if response.stop_reason != "end_turn":
                raise RuntimeError(f"Antigravity stopped early ({response.stop_reason})")
            self._emit("finish")
            return "".join(self._parts)
        except asyncio.CancelledError:
            self._emit("cancel")
            if self._connection:
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(self._connection.cancel(self._session_id), timeout=2)
            await self.aclose()
            raise
        except Exception as exc:
            self._emit("error")
            await self.aclose()
            if isinstance(exc, RequestError) and exc.code == -32000:
                raise RuntimeError("Sign in with noah providers login antigravity.") from exc
            if isinstance(exc, (TimeoutError, OSError, EOFError)):
                raise RuntimeError("Cannot connect to agy acp. " + SETUP) from exc
            raise RuntimeError(f"Antigravity: {safe_error_message(exc)}") from exc
        finally:
            self._stream = None
            self._parts.clear()
