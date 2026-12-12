"""Line-oriented console renderer."""

from __future__ import annotations

import asyncio
import contextlib
import sys
from typing import TextIO

from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.text import Text

from noah_code.approvals import ApprovalChoice, ApprovalRequest
from noah_code.events import HostEvent, HostEventKind
from noah_code.themes import THEMES, ThemePalette, resolve_auto_theme_name
from noah_code.tools.question_tools import QuestionAnswer, QuestionPrompt, console_question_handler


class ConsoleUI:
    """Simple line-oriented console client for the host."""

    def __init__(self, *, markdown: bool = True, file: TextIO | None = None) -> None:
        self.console = Console(file=file or sys.stdout)
        self.markdown = markdown
        self._status_line = ""
        self._busy = False
        self._model_live: Live | None = None
        self._model_preview = ""
        self._model_call_id = ""

    def _palette(self) -> ThemePalette:
        return THEMES[resolve_auto_theme_name()]

    def set_status(self, text: str) -> None:
        self._status_line = text

    def set_busy(self, busy: bool) -> None:
        self._busy = busy
        if not busy:
            self._stop_live()

    def _stop_live(self) -> None:
        if self._model_live is not None:
            with contextlib.suppress(Exception):
                self._model_live.stop()
            self._model_live = None
        self._model_call_id = ""
        self._model_preview = ""

    def render(self, event: HostEvent) -> None:
        if event.kind == HostEventKind.MODEL_STREAM:
            if not self.console.is_terminal:
                return
            phase = event.meta.get("phase")
            if phase == "start":
                self._stop_live()
                self._model_call_id = str(event.meta.get("call_id", ""))
                self._model_preview = ""
                self._model_live = Live(Text("Generating…"), console=self.console, transient=True)
                self._model_live.start()
            elif event.meta.get("call_id") == self._model_call_id and self._model_live is not None:
                if phase == "text":
                    self._model_preview = (self._model_preview + event.text)[-1800:]
                    self._model_live.update(Text(self._model_preview))
                elif phase == "tool_progress" and event.text.strip():
                    self._model_live.update(Text(event.text.strip(), style="dim"))
                elif phase in {"finish", "error", "cancel"}:
                    self._stop_live()
            return
        self._stop_live()
        if event.kind == HostEventKind.MESSAGE:
            if self.markdown and event.meta.get("format", "markdown") == "markdown":
                from noah_code.ui.transcript import NoahMarkdown

                self.console.print(NoahMarkdown(event.text, palette=self._palette()))
            else:
                self.console.print(event.text, markup=False, highlight=False)
        elif event.kind == HostEventKind.REASONING:
            self.console.print(Text.assemble(("thinking: ", "dim"), event.text))
        elif event.kind == HostEventKind.TOOL_START:
            self.console.print(Text.assemble(("→ ", "cyan"), event.text))
        elif event.kind == HostEventKind.TOOL_FINISH:
            self.console.print(Text.assemble(("✓ ", "green"), event.text))
            edit_diff = event.meta.get("edit_diff")
            if isinstance(edit_diff, str) and edit_diff.strip():
                from noah_code.ui.transcript import render_inline_edit_diff

                self.console.print(
                    render_inline_edit_diff(
                        str(event.meta.get("diff_path") or "file"),
                        edit_diff,
                        added=int(event.meta.get("added_lines", 0) or 0),
                        removed=int(event.meta.get("removed_lines", 0) or 0),
                        max_lines=14,
                        palette=self._palette(),
                    )
                )
        elif event.kind == HostEventKind.SHELL_CHUNK:
            stream = event.meta.get("stream", "stdout")
            style = "red" if stream == "stderr" else "white"
            self.console.print(event.text, style=style, markup=False, highlight=False, end="")
        elif event.kind == HostEventKind.ERROR:
            self.console.print(Text.assemble(("error: ", "bold red"), event.text))
        elif event.kind == HostEventKind.SUMMARY:
            self.console.print(Panel(Text(event.text), title="summary", border_style="blue"))
        elif event.kind == HostEventKind.STATUS:
            self.console.print(event.text, style="dim", markup=False, highlight=False)
        elif event.kind == HostEventKind.STOP:
            if str(event.meta.get("reason", "")).upper() != "DONE":
                self.console.print(Text.assemble(("stop: ", "bold"), event.text))
        elif event.kind == HostEventKind.DIFF_REVIEW:
            self.console.print(event.text or "(no changes)", markup=False, highlight=False)
        else:
            self.console.print(event.text, markup=False, highlight=False)

    async def ask_approval(self, request: ApprovalRequest) -> ApprovalChoice:
        self._stop_live()
        d = request.decision
        self.console.print(
            Panel(
                Text.assemble(
                    (str(d.category), "yellow"),
                    f" {d.target}\n{d.reason}",
                    f"\nremember pattern: {d.remember_pattern}" if d.remember_pattern else "",
                ),
                title=f"Approval {request.id[:8]}",
                border_style="yellow",
            )
        )
        self.console.print(
            "[1] once  [2] session  [3] reject" if d.remember_pattern else "[1] once  [3] reject"
        )
        while True:
            try:
                choice = await asyncio.to_thread(input, "approve> ")
                choice = choice.strip().lower()
            except EOFError:
                return ApprovalChoice.REJECT
            except BaseException:
                self._stop_live()
                raise
            if choice in {"1", "once", "o", "y", "yes"}:
                return ApprovalChoice.ONCE
            if d.remember_pattern and choice in {"2", "session", "s"}:
                return ApprovalChoice.SESSION
            if choice in {"3", "reject", "r", "n", "no"}:
                return ApprovalChoice.REJECT
            self.console.print("Enter 1/2/3" if d.remember_pattern else "Enter 1/3")

    async def ask_questions(self, prompts: list[QuestionPrompt]) -> QuestionAnswer:
        self._stop_live()
        try:
            return await console_question_handler(
                prompts,
                printer=lambda line: self.console.print(line, markup=False, highlight=False),
            )
        except BaseException:
            self._stop_live()
            raise

    async def prompt(self, status: str) -> str | None:
        self._stop_live()
        try:
            return await asyncio.to_thread(input, f"{status}> ")
        except EOFError:
            return None
        except BaseException:
            self._stop_live()
            raise
