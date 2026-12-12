"""Opt-in control of the host's primary display. Never import GUI libraries at startup."""

from __future__ import annotations

import asyncio
import io
import threading
from importlib import import_module
from typing import Any

from nooa import Skill
from nooa.media import Image

from noah_code.approvals import ApprovalBroker
from noah_code.permissions import PermissionCategory, PermissionEngine

# The display is shared even across simultaneous sessions in the same process.
_DISPLAY_LOCK = threading.Lock()
_KEYS = frozenset(
    [
        "enter",
        "tab",
        "esc",
        "space",
        "backspace",
        "delete",
        "left",
        "right",
        "up",
        "down",
        "home",
        "end",
        "page_up",
        "page_down",
    ]
)


class _Desktop:
    """All OS calls happen in a worker thread, after approval."""

    def __init__(self) -> None:
        self._geometry: tuple[int, int, int, int] | None = None

    def run(self, action: str, *args: Any) -> Image | str:
        with _DISPLAY_LOCK:
            try:
                with import_module("mss").MSS() as capture:
                    monitor = capture.primary_monitor
                    left, top = monitor["left"], monitor["top"]
                    width, height = monitor["width"], monitor["height"]
                    geometry = (left, top, width, height)
                    if action == "screenshot":
                        shot = capture.grab(monitor)
                        pil = import_module("PIL.Image")
                        image = pil.frombytes("RGB", shot.size, shot.rgb)
                        # Retina capture pixels may differ from logical input coordinates.
                        if image.size != (width, height):
                            image = image.resize((width, height), pil.Resampling.LANCZOS)
                        buffer = io.BytesIO()
                        image.save(buffer, format="JPEG", quality=85)
                        self._geometry = geometry
                        return Image.from_bytes(buffer.getvalue(), media_type="image/jpeg")
                    if geometry != self._geometry:
                        raise RuntimeError("Take a new screenshot before sending desktop input")
                if action in {"click", "scroll"}:
                    x, y, value = args
                    if not (0 <= x < width and 0 <= y < height):
                        raise ValueError("Coordinates outside the primary display")
                    mouse = import_module("pynput.mouse")
                    pointer = mouse.Controller()
                    pointer.position = (left + x, top + y)
                    if action == "click":
                        pointer.click(mouse.Button.left, value)
                    else:
                        pointer.scroll(0, value)
                elif action in {"press", "type_text"}:
                    keyboard = import_module("pynput.keyboard")
                    controller = keyboard.Controller()
                    if action == "press":
                        controller.tap(getattr(keyboard.Key, args[0]))
                    else:
                        controller.type(args[0])
                else:
                    raise ValueError("Unknown desktop action")
            except ImportError as exc:
                raise RuntimeError(
                    "Install noah-code[computer] and use an accessible macOS or X11 display"
                ) from exc
        return f"Sent {action}. Check the result with a screenshot."


class ComputerTools(Skill):
    """Local display control, enabled explicitly for the main agent only."""

    def __init__(self, engine: PermissionEngine, approvals: ApprovalBroker) -> None:
        super().__init__()
        self._engine = engine
        self._approvals = approvals
        self._desktop = _Desktop()
        self._lock = asyncio.Lock()

    async def _perform(self, action: str, target: str, *args: Any) -> Any:
        async with self._lock:
            decision = self._engine.decide(
                PermissionCategory.COMPUTER, target, tool=f"computer.{action}"
            )
            await self._approvals.require(decision)
            if action in {"type_text", "press"}:
                # The approval UI may have focus. Allow time to switch windows.
                await asyncio.sleep(3)
            if self._engine.mode == "plan":
                raise PermissionError("Desktop access is disabled in plan mode")
            return await asyncio.to_thread(self._desktop.run, action, *args)

    async def screenshot(self) -> Image:
        """Capture the primary display for a vision model. Use show(await self.computer.screenshot())."""
        return await self._perform("screenshot", "Share the entire primary screen with the model")

    async def click(self, x: int, y: int, *, double: bool = False) -> str:
        """Left-click a pixel in the last screenshot, relative to its top left."""
        _check_point(x, y)
        if type(double) is not bool:
            raise ValueError("double must be a boolean")
        return await self._perform(
            "click",
            f"{'Double-click' if double else 'Click'} at ({x}, {y})",
            x,
            y,
            2 if double else 1,
        )

    async def scroll(self, x: int, y: int, steps: int) -> str:
        """Scroll at a screenshot pixel. Use 1 to 10 steps up or negative steps down."""
        _check_point(x, y)
        if type(steps) is not int or not 1 <= abs(steps) <= 10:
            raise ValueError("Use 1 to 10 positive or negative steps")
        return await self._perform("scroll", f"Scroll {steps} at ({x}, {y})", x, y, steps)

    async def press(self, key: str) -> str:
        """Press one key such as enter, tab, esc, backspace, left, right, up or down."""
        if key not in _KEYS:
            raise ValueError(f"Choose one key from {sorted(_KEYS)}")
        return await self._perform(
            "press", f"Press {key} in the focused window after 3 seconds", key
        )

    async def type_text(self, text: str) -> str:
        """Type up to 256 printable characters without submitting. Never type sensitive data."""
        if not isinstance(text, str) or not 1 <= len(text) <= 256 or not text.isprintable():
            raise ValueError("Use 1 to 256 printable characters without newlines")
        return await self._perform(
            "type_text", f"Type {text!r} in the focused window after 3 seconds", text
        )


def _check_point(x: int, y: int) -> None:
    if type(x) is not int or type(y) is not int or min(x, y) < 0:
        raise ValueError("Use non-negative integer screenshot coordinates")
