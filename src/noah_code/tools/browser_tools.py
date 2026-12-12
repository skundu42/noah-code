"""Small, stable CodeAct interface to the opt-in Playwright MCP session."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from tempfile import TemporaryDirectory
from typing import Any

from nooa import Skill, hidden
from nooa.media import Image

from noah_code.permissions import PermissionEngine
from noah_code.tool_output import ToolOutputStore
from noah_code.tools.web_tools import _require_http_url


class BrowserTools(Skill):
    """Interact with the isolated browser configured by noah browser setup."""

    def __init__(self, engine: PermissionEngine, output_store: ToolOutputStore) -> None:
        super().__init__()
        self._engine = engine
        self._store = output_store
        self._connect: Callable[[], Awaitable[Any]] | None = None
        self._lock = asyncio.Lock()
        self._output_dir: TemporaryDirectory[str] | None = None

    @hidden
    def launch_args(self) -> list[str]:
        if self._output_dir is None:
            self._output_dir = TemporaryDirectory(prefix="noah-playwright-")
        return [
            "--output-dir",
            self._output_dir.name,
            "--no-webmcp",
            "--image-responses",
            "only",
            "--snapshot-mode",
            "none",
        ]

    @hidden
    def cleanup(self) -> None:
        if self._output_dir is not None:
            self._output_dir.cleanup()
            self._output_dir = None

    @hidden
    def bind(self, connect: Callable[[], Awaitable[Any]]) -> None:
        self._connect = connect

    async def _call(self, action: str, **arguments: Any) -> Any:
        async with self._lock:
            if self._engine.mode == "plan" and action != "snapshot":
                raise PermissionError("plan mode forbids browser mutations")
            if self._connect is None:
                raise RuntimeError("Browser tools require the Noah session host")
            # Resolve on each call so disconnects take effect immediately. The
            # existing MCP wrapper owns permissions, journaling and transport.
            server = await self._connect()
            result = await server._call_tool(f"browser_{action}", arguments)
            if action == "take_screenshot":
                for part in result if isinstance(result, list) else []:
                    if getattr(part, "type", "") == "image" and part.mimeType == "image/jpeg":
                        return Image(f"data:image/jpeg;base64,{part.data}", "image/jpeg")
                raise RuntimeError(
                    "Playwright returned no image. Use snapshot() to inspect the page."
                )
            if action == "navigate":
                # The navigation response alone may only link to a snapshot file.
                result = await server._call_tool("browser_snapshot", {})
            return self._store.bound(str(result), max_chars=12_000, max_lines=300).text

    async def open(self, url: str) -> str:
        """Navigate to an HTTP(S) page, including a local dev server. Returns a snapshot."""
        return await self._call("navigate", url=_require_http_url(url))

    async def snapshot(self) -> str:
        """Inspect the accessibility tree. Use current element refs for click and fill."""
        return await self._call("snapshot")

    async def screenshot(self) -> Image:
        """Inspect the viewport visually with show(await self.browse.screenshot())."""
        return await self._call("take_screenshot", type="jpeg")

    async def click(self, target: str) -> str:
        """Click a snapshot element ref such as e12 or a unique selector."""
        return await self._call("click", target=target)

    async def fill(self, target: str, text: str) -> str:
        """Fill a field without submitting. Never enter credentials or secrets."""
        return await self._call("type", target=target, text=text, submit=False)

    async def press(self, key: str) -> str:
        """Send a Playwright key such as Tab or Enter to the focused element."""
        return await self._call("press_key", key=key)

    async def wait_for(self, text: str) -> str:
        """Wait for visible text after an asynchronous page update."""
        return await self._call("wait_for", text=text)

    async def close(self) -> str:
        """Close the current browser page."""
        return await self._call("close")
