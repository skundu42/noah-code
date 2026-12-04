"""Console UI rendering and approval parsing tests."""

from __future__ import annotations

import io
import uuid
from typing import Any

import pytest
from rich.console import Console

from noah_code.events import HostEvent, HostEventKind
from noah_code.permissions import PermissionCategory, PermissionDecision
from noah_code.themes import THEME_NAMES
from noah_code.ui.console import ConsoleUI
from noah_code.ui.protocol import HostUI


def _make_ui(markdown: bool = True) -> tuple[ConsoleUI, io.StringIO]:
    buffer = io.StringIO()
    ui = ConsoleUI(markdown=markdown, file=buffer)
    ui.console = Console(file=buffer, width=100, color_system=None)
    return ui, buffer


def _decision(action: str = "ask") -> PermissionDecision:
    return PermissionDecision(
        category=PermissionCategory.BASH,
        target="pytest -q",
        action=action,  # type: ignore[arg-type]
        matching_rule=None,
        reason="shell requires approval",
        remember_pattern="pytest -q",
    )


def _request() -> Any:  # noqa: ANN401 - test helper keeps typing local
    from noah_code.approvals import ApprovalRequest

    return ApprovalRequest(
        id=str(uuid.uuid4()),
        decision=_decision(),
        created_at=0.0,
        future=None,  # type: ignore[arg-type]
    )



@pytest.mark.parametrize(
    ("kind", "needle"),
    [
        (HostEventKind.MESSAGE, "model answer"),
        (HostEventKind.REASONING, "weighing options"),
        (HostEventKind.TOOL_START, "Reading src/a.py"),
        (HostEventKind.TOOL_FINISH, "complete"),
        (HostEventKind.SHELL_CHUNK, "1 passed"),
        (HostEventKind.ERROR, "boom"),
        (HostEventKind.STATUS, "mode set to plan"),
        (HostEventKind.STOP, "Completed"),
        (HostEventKind.DIFF_REVIEW, "Changes · 1"),
    ],
)
def test_render_handles_every_host_event_kind(kind: HostEventKind, needle: str) -> None:
    ui, buffer = _make_ui()
    meta = {"stream": "stdout"} if kind == HostEventKind.SHELL_CHUNK else {}
    ui.render(HostEvent(kind, needle, meta=meta))
    assert needle in buffer.getvalue()


def test_render_plain_format_skips_markdown() -> None:
    ui, buffer = _make_ui(markdown=True)
    ui.render(
        HostEvent(
            HostEventKind.MESSAGE,
            "**bold** claim",
            meta={"format": "plain", "source": "command"},
        )
    )
    assert "**bold** claim" in buffer.getvalue()


def test_shell_chunk_stderr_is_styled_not_dropped() -> None:
    ui, buffer = _make_ui()
    ui.render(HostEvent(HostEventKind.SHELL_CHUNK, "traceback here\n", meta={"stream": "stderr"}))
    assert "traceback here" in buffer.getvalue()


def test_completed_stop_protocol_summary_is_hidden() -> None:
    ui, buffer = _make_ui()
    ui.render(
        HostEvent(
            HostEventKind.STOP,
            "Completed · greeted the user",
            meta={"kind": "agent_stop", "reason": "DONE"},
        )
    )
    assert buffer.getvalue() == ""


@pytest.mark.parametrize("kind", [kind for kind in HostEventKind if kind != HostEventKind.MODEL_STREAM])
def test_console_event_data_is_literal(kind: HostEventKind) -> None:
    ui, buffer = _make_ui(markdown=False)
    value = "[bold]literal[/] [/unmatched]"
    ui.render(HostEvent(kind, value))
    assert value in buffer.getvalue()


def test_model_stream_preview_does_not_pollute_piped_output() -> None:
    ui, buffer = _make_ui(markdown=False)
    for phase in ("start", "text", "finish"):
        ui.render(HostEvent(HostEventKind.MODEL_STREAM, "provisional", meta={"phase": phase, "call_id": "a"}))
    ui.render(HostEvent(HostEventKind.MESSAGE, "Final answer"))
    assert buffer.getvalue() == "Final answer\n"


def test_shell_stream_preserves_chunk_boundaries_and_blank_lines() -> None:
    ui, buffer = _make_ui()
    for chunk in ("comp", "ile\n\n", "done\n"):
        ui.render(HostEvent(HostEventKind.SHELL_CHUNK, chunk))
    assert buffer.getvalue() == "compile\n\ndone\n"


@pytest.mark.asyncio
async def test_ask_approval_parses_once_session_reject_and_invalid(monkeypatch) -> None:
    ui, buffer = _make_ui()

    answers = iter(["bogus", "y"])
    monkeypatch.setattr("builtins.input", lambda *_a, **_k: next(answers))
    choice = await ui.ask_approval(_request())
    assert choice.value == "once"
    assert "Enter 1/2/3" in buffer.getvalue()

    monkeypatch.setattr("builtins.input", lambda *_a, **_k: "s")
    assert (await ui.ask_approval(_request())).value == "session"

    monkeypatch.setattr("builtins.input", lambda *_a, **_k: "3")
    assert (await ui.ask_approval(_request())).value == "reject"


@pytest.mark.asyncio
async def test_ask_approval_rejects_on_eof(monkeypatch) -> None:
    ui, _buffer = _make_ui()

    def _raise_eof(*_a, **_k):  # noqa: ANN002, ANN003
        raise EOFError

    monkeypatch.setattr("builtins.input", _raise_eof)
    assert (await ui.ask_approval(_request())).value == "reject"


@pytest.mark.asyncio
async def test_prompt_returns_none_on_eof(monkeypatch) -> None:
    ui, _buffer = _make_ui()

    def _raise_eof(*_a, **_k):  # noqa: ANN002, ANN003
        raise EOFError

    monkeypatch.setattr("builtins.input", _raise_eof)
    assert await ui.prompt("noah> ") is None


@pytest.mark.asyncio
async def test_prompt_returns_line(monkeypatch) -> None:
    ui, _buffer = _make_ui()
    monkeypatch.setattr("builtins.input", lambda *_a, **_k: "fix the test")
    assert await ui.prompt("noah> ") == "fix the test"


def test_console_ui_satisfies_hostui_protocol() -> None:
    ui, _buffer = _make_ui()
    assert isinstance(ui, HostUI)


def test_theme_names_are_non_empty() -> None:
    assert len(THEME_NAMES) >= 4


@pytest.mark.parametrize(
    ("terminal_theme", "expected_theme_name"),
    [("light", "daylight"), ("dark", "atom-one-dark")],
)
def test_console_ui_uses_themed_noah_markdown_without_underlines(
    monkeypatch: pytest.MonkeyPatch,
    terminal_theme: str,
    expected_theme_name: str,
) -> None:
    from noah_code.themes import THEMES
    from noah_code.ui.transcript import NoahMarkdown

    monkeypatch.setenv("NOAH_TERMINAL_THEME", terminal_theme)
    captured: list[Any] = []
    ui = ConsoleUI(markdown=True, file=io.StringIO())
    ui.console = Console(file=io.StringIO(), width=90, color_system="truecolor")
    orig_print = ui.console.print

    def _capture(obj: Any, *args: Any, **kwargs: Any) -> None:
        captured.append(obj)
        orig_print(obj, *args, **kwargs)

    monkeypatch.setattr(ui.console, "print", _capture)
    ui.render(
        HostEvent(
            HostEventKind.MESSAGE,
            "# Heading\n\n## Sub\n\nUse `code()` and [docs](https://example.com).",
        )
    )
    assert len(captured) == 1
    rendered = captured[0]
    assert isinstance(rendered, NoahMarkdown)
    palette = THEMES[expected_theme_name]
    assert rendered._noah_palette.name == palette.name
    segments = list(ui.console.render(rendered, ui.console.options.update_width(90)))
    assert all(not (seg.style and seg.style.underline is True) for seg in segments)
    code_seg = next(seg for seg in segments if "code()" in seg.text)
    assert code_seg.style is not None and code_seg.style.bgcolor is not None
    assert code_seg.style.bgcolor.triplet is not None
    assert code_seg.style.bgcolor.triplet.hex.lower() == palette.raised.lower()
