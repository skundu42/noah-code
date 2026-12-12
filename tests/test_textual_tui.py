"""Headless tests for the adaptive Textual cockpit."""

from __future__ import annotations

import asyncio
import subprocess
import time
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from rich.console import Console
from textual import events
from textual.geometry import Offset
from textual.selection import SELECT_ALL, Selection
from textual.widgets import Input

from noah_code.approvals import ApprovalChoice, ApprovalRequest
from noah_code.config import NoahCodeConfig
from noah_code.custom_commands import CustomCommand
from noah_code.events import HostEvent, HostEventKind
from noah_code.permissions import PermissionDecision
from noah_code.sessions import SessionEventRecord
from noah_code.steer import SteerQueue
from noah_code.themes import THEMES
from noah_code.tools.question_tools import QuestionAnswer, QuestionPrompt
from noah_code.ui import textual_app as textual_app_module
from noah_code.ui.textual_app import (
    BUSY_REFRESH_SECONDS,
    MAX_TRANSCRIPT_LINES,
    WORKING_COMET_FRAMES,
    ActivityHistoryScreen,
    AgentDisplayState,
    ApprovalModal,
    ConfirmationModal,
    ContextVisibilityScreen,
    ConversationHistoryScreen,
    DiffReviewScreen,
    FilteredPicker,
    KeyboardHelpScreen,
    NoahCodeApp,
    NoticeDetailsScreen,
    OnboardingScreen,
    QuestionModal,
    QueueManagerScreen,
    RepositorySnapshot,
    TextPromptModal,
    TextualUI,
    WorkLedgerScreen,
    _coalesce_activity_text,
    _completed_activity_label,
    _normalize_markdown,
    _parse_git_status,
    _record_to_entries,
    _style_strip_span,
    _text_area_theme,
    read_os_clipboard,
    write_os_clipboard,
)
from noah_code.updates import UpdateStatus
from noah_code.usage import UsageSnapshot


def _fake_host(tmp_path: Path):
    host = MagicMock()
    host.config = NoahCodeConfig(model="fake-model")
    host.meta = MagicMock(
        session_id="abcd1234efgh",
        model="fake-model",
        title="t",
        worktree_name=None,
        reasoning_effort="default",
    )
    host.workspace.root = tmp_path
    host._custom_commands = {}
    host._agent = MagicMock(mode="build")
    host.agent.mode = "build"
    host.agent.todos.list_todos.return_value = []
    host.handle_line = AsyncMock(return_value="continue")
    host.cancel_active_turn = MagicMock()
    host.load_history_page = AsyncMock(return_value=[])
    host.list_session_metas.return_value = []
    host.switch_session = AsyncMock()
    host.list_skill_infos.return_value = []
    host.list_mcp_infos.return_value = []
    host.list_provider_infos.return_value = []
    host.set_provider_api_key = AsyncMock()
    host.configure_provider = AsyncMock(return_value="provider configured")
    host._mcp_attached = set()
    host.steer_queue = SteerQueue()
    host.queue_paused = False
    host._pending_attach_paths = []
    host.work_snapshot.return_value = {"agents": [], "jobs": []}
    host.context_snapshot.return_value = []
    host.usage_snapshot.return_value = UsageSnapshot(
        calls=0,
        failed_calls=0,
        prompt_tokens=0,
        cached_tokens=0,
        completion_tokens=0,
        reasoning_tokens=0,
        cost_usd=0,
        llm_seconds=0,
        tool_output_chars=0,
    )

    def take_pending_attaches():
        paths, host._pending_attach_paths = host._pending_attach_paths, []
        return paths

    def enqueue_steer(text, attach_paths=None):
        paths = list(attach_paths or []) + take_pending_attaches()
        return host.steer_queue.push(text, attach_paths=paths or None)

    host.take_pending_attaches = take_pending_attaches
    host.pending_attach_paths = lambda: tuple(host._pending_attach_paths)
    host.remove_pending_attach = lambda index: (
        host._pending_attach_paths.pop(index)
        if 0 <= index < len(host._pending_attach_paths)
        else None
    )
    host.remove_queued_steer = lambda index: host.steer_queue.remove(index) is not None
    host.move_queued_steer = lambda index, delta: host.steer_queue.move(index, delta)

    def recall_queued_steer(index=None):
        item = host.steer_queue.pop_last() if index is None else host.steer_queue.remove(index)
        if item is not None:
            host._pending_attach_paths.extend(item.attach_paths)
        return item

    host.recall_queued_steer = recall_queued_steer
    host.enqueue_steer = enqueue_steer
    return host


@pytest.fixture(autouse=True)
def _disable_live_update_checks(monkeypatch) -> None:
    monkeypatch.setattr(
        "noah_code.ui.textual_app.maybe_check_for_update",
        lambda **_kwargs: None,
    )


def _rendered_text(renderable) -> str:
    output = StringIO()
    console = Console(file=output, width=160, color_system=None)
    console.print(renderable)
    return output.getvalue()


def _working_banner_text(app: NoahCodeApp) -> str:
    loader = _rendered_text(app.query_one("#working-loader").content).rstrip("\n")
    status = _rendered_text(app.query_one("#working-status").content).rstrip("\n")
    return loader + status


def _log_text(log) -> str:
    return "\n".join(strip.text for strip in log.lines)


def _strip_text(strip) -> str:
    return "".join(segment.text for segment in strip)


def _strip_backgrounds(strip) -> list[object]:
    return [
        segment.style.bgcolor
        for segment in strip
        if segment.style is not None and segment.style.bgcolor is not None
    ]


def _first_visible_line(widget, needle: str):
    for y in range(max(widget.size.height, 1)):
        strip = widget.render_line(y)
        if needle in _strip_text(strip):
            return y, strip
    raise AssertionError(f"visible line containing {needle!r} not found")


def _strip_has_background(strip, hex_color: str) -> bool:
    needle = hex_color.lower().lstrip("#")
    return any(needle in str(color).lower() for color in _strip_backgrounds(strip))


def test_markdown_normalization_repairs_indented_model_output() -> None:
    raw = (
        "# Noah Code\n\n"
        "        **Noah Code** is a coding agent.\n\n"
        "        ### Capabilities\n\n"
        "        - **Inspect** repositories"
    )

    assert _normalize_markdown(raw) == (
        "# Noah Code\n\n"
        "**Noah Code** is a coding agent.\n\n"
        "### Capabilities\n\n"
        "- **Inspect** repositories"
    )


def test_markdown_normalization_unwraps_redundant_markdown_fence() -> None:
    assert _normalize_markdown("```markdown\n## Result\n\n**Passed**\n```") == (
        "## Result\n\n**Passed**"
    )


def test_persisted_python_activity_uses_human_label() -> None:
    record = SessionEventRecord(
        1,
        "event-1",
        "ToolCallEvent",
        {
            "name": "execute_python",
            "arguments": {"code": 'await self.ws.run("pytest -q")'},
            "result": {"result_status": "complete"},
        },
    )

    entries = _record_to_entries(record)

    assert [entry.text for entry in entries] == ["✓ Bash pytest -q"]
    assert "execute_python" not in entries[0].text


def test_git_status_parser_reports_branch_and_each_change_scope() -> None:
    snapshot = _parse_git_status(
        "## feature/ui...origin/feature/ui [ahead 1]\n"
        "M  staged.py\n"
        " M modified.py\n"
        "MM both.py\n"
        "?? new.py\n"
    )

    assert snapshot == RepositorySnapshot(
        branch="feature/ui",
        staged=2,
        modified=2,
        untracked=1,
        paths=("staged.py", "modified.py", "both.py", "new.py"),
    )


@pytest.mark.asyncio
async def test_model_stream_is_transient_and_retry_replaces_preview(tmp_path: Path) -> None:
    host = _fake_host(tmp_path)
    ui = TextualUI()
    app = NoahCodeApp(host, ui)
    async with app.run_test() as pilot:
        for phase, text in [("start", ""), ("text", "partial code "), ("text", "continues")]:
            ui.render(HostEvent(HostEventKind.MODEL_STREAM, text, meta={"phase": phase, "call_id": "a"}))
        await pilot.pause()
        preview = app.query_one("#model-stream-preview")
        assert preview.display
        assert app._model_preview == "partial code continues"
        assert "partial code" not in _log_text(app.query_one("#conversation"))
        ui.render(HostEvent(HostEventKind.MODEL_STREAM, "", meta={"phase": "start", "call_id": "b"}))
        ui.render(HostEvent(HostEventKind.MODEL_STREAM, "late", meta={"phase": "text", "call_id": "a"}))
        await pilot.pause()
        assert not preview.display
        assert app._model_preview == ""
        ui.render(HostEvent(HostEventKind.MODEL_STREAM, "answer", meta={"phase": "text", "call_id": "b"}))
        ui.render(HostEvent(HostEventKind.MODEL_STREAM, "", meta={"phase": "finish", "call_id": "b"}))
        ui.render(HostEvent(HostEventKind.MESSAGE, "Final answer"))
        await pilot.pause()
        assert not preview.display
        assert "Final answer" in _log_text(app.query_one("#conversation"))


@pytest.mark.asyncio
async def test_tui_renders_host_events_and_header(tmp_path: Path) -> None:
    host = _fake_host(tmp_path)
    ui = TextualUI()
    app = NoahCodeApp(host, ui)
    async with app.run_test() as pilot:
        ui.render(HostEvent(HostEventKind.MESSAGE, "hello from agent"))
        await pilot.pause()

        assert "hello from agent" in _log_text(app.query_one("#conversation"))
        assert "fake-model" in _rendered_text(app.query_one("#header").content)
        assert app.query_one("#conversation").max_lines == MAX_TRANSCRIPT_LINES


@pytest.mark.asyncio
async def test_transcript_selection_and_copy_shortcuts_are_useful(tmp_path: Path) -> None:
    host = _fake_host(tmp_path)
    ui = TextualUI()
    app = NoahCodeApp(host, ui)
    async with app.run_test() as pilot:
        ui.render(HostEvent(HostEventKind.MESSAGE, "select this answer"))
        await pilot.pause()

        transcript = app.query_one("#conversation")
        app.screen.selections = {transcript: SELECT_ALL}
        assert "select this answer" in (app.screen.get_selected_text() or "")

        await pilot.press("ctrl+c")
        assert "select this answer" in app.clipboard
        assert app._interrupt_count == 0

        composer = app.query_one("#composer")
        composer.focus()
        composer.text = ""
        await pilot.press("ctrl+v")
        assert "select this answer" in composer.text

        app.screen.clear_selection()
        ui.render(HostEvent(HostEventKind.MESSAGE, "latest answer"))
        await pilot.pause()
        await pilot.press("ctrl+shift+c")
        assert app.clipboard == "latest answer"


@pytest.mark.asyncio
async def test_completed_mouse_selection_copies_and_clears_without_notice(
    tmp_path: Path,
) -> None:
    host = _fake_host(tmp_path)
    ui = TextualUI()
    app = NoahCodeApp(host, ui)
    async with app.run_test() as pilot:
        ui.render(HostEvent(HostEventKind.MESSAGE, "copy on select"))
        await pilot.pause()

        transcript = app.query_one("#conversation")
        app.screen.selections = {transcript: SELECT_ALL}
        app.screen.post_message(events.TextSelected())
        await pilot.pause()

        assert "copy on select" in app.clipboard
        assert app.screen.selections == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("mouse", [False, True])
async def test_copy_preserves_source_text_not_rendered_output(tmp_path: Path, mouse: bool) -> None:
    """Copies must be byte-identical to what Noah wrote, not the rendered strips.

    Rendering mangles text: soft wraps become hard newlines, Markdown turns
    dashes into bullets and drops code fences, and padding indents every line.
    """
    host = _fake_host(tmp_path)
    ui = TextualUI()
    app = NoahCodeApp(host, ui)
    long_sentence = (
        "This is a deliberately long reply sentence that will definitely wrap "
        "across several narrow terminal rows once the renderer lays it out."
    )
    message = (
        "# Plan\n\n"
        "- first bullet stays a dash\n"
        "- second bullet stays a dash\n\n"
        "```\nkeep_code_block_verbatim\n```\n\n"
        f"{long_sentence}\n"
    )
    async with app.run_test(size=(64, 40)) as pilot:
        ui.render(HostEvent(HostEventKind.MESSAGE, message))
        await pilot.pause()

        # Sanity: the renderer really did mangle this text into wrapped,
        # bulleted visual rows before the fix.
        transcript = app.query_one("#conversation")
        rendered = "\n".join(strip.text.rstrip() for strip in transcript.lines)
        assert "•" in rendered
        assert any(
            len(line) < len(long_sentence) and long_sentence.startswith(line[:20])
            for line in rendered.splitlines()
        )

        app.screen.selections = {transcript: SELECT_ALL}
        if mouse:
            app.screen.post_message(events.TextSelected())
            await pilot.pause()
            assert app.screen.selections == {}
        else:
            await pilot.press("ctrl+shift+c")
        # Byte-identical to the canonical transcript text (the pipeline
        # rstrips trailing newlines when journaling events).
        assert app.clipboard == message.rstrip()


@pytest.mark.asyncio
async def test_partial_drag_copies_only_touched_entries(tmp_path: Path) -> None:
    host = _fake_host(tmp_path)
    ui = TextualUI()
    app = NoahCodeApp(host, ui)
    async with app.run_test() as pilot:
        ui.render(HostEvent(HostEventKind.MESSAGE, "first reply"))
        ui.render(HostEvent(HostEventKind.MESSAGE, "second reply"))
        await pilot.pause()

        transcript = app.query_one("#conversation")
        # Anchor to live rendered rows: entry labels mark each message start,
        # independent of whether writes were counted or deferred pre-layout.
        labels = [y for y, strip in enumerate(transcript.lines) if "▌ Noah" in strip.text]
        assert len(labels) == 2
        app.screen.selections = {
            transcript: Selection(
                Offset(0, labels[1]),
                Offset(0, len(transcript.lines) - 1),
            )
        }
        await pilot.press("ctrl+shift+c")
        assert app.clipboard == "second reply"


@pytest.mark.asyncio
async def test_collapsed_click_does_not_shadow_reply_fallback(tmp_path: Path) -> None:
    """A stray click without a drag must not hijack Cmd+C away from the fallback."""

    host = _fake_host(tmp_path)
    ui = TextualUI()
    app = NoahCodeApp(host, ui)
    async with app.run_test() as pilot:
        ui.render(HostEvent(HostEventKind.MESSAGE, "latest answer"))
        await pilot.pause()

        transcript = app.query_one("#conversation")
        app.screen.selections = {transcript: Selection(Offset(2, 3), Offset(2, 3))}
        await pilot.press("ctrl+shift+c")
        assert app.clipboard == "latest answer"


@pytest.mark.asyncio
async def test_composer_keyboard_selection_copies_via_app_action(tmp_path: Path) -> None:
    host = _fake_host(tmp_path)
    ui = TextualUI()
    app = NoahCodeApp(host, ui)
    async with app.run_test() as pilot:
        ui.render(HostEvent(HostEventKind.MESSAGE, "latest answer"))
        await pilot.pause()

        composer = app.query_one("#composer")
        composer.focus()
        composer.text = "keyboard selection"
        composer.selection = Selection((0, 0), (0, len("keyboard selection")))

        app.action_copy_selection()
        assert app.clipboard == "keyboard selection"

        await pilot.press("ctrl+shift+c")
        assert app.clipboard == "keyboard selection"

        await pilot.press("super+c")
        assert app.clipboard == "keyboard selection"


@pytest.mark.asyncio
async def test_transcript_drag_selection_is_highlighted(tmp_path: Path) -> None:
    host = _fake_host(tmp_path)
    ui = TextualUI()
    app = NoahCodeApp(host, ui)
    async with app.run_test(size=(100, 40)) as pilot:
        ui.render(HostEvent(HostEventKind.MESSAGE, "highlight this answer"))
        await pilot.pause()

        transcript = app.query_one("#conversation")
        y, before = _first_visible_line(transcript, "highlight this answer")
        accent = THEMES["atom-one-dark"].accent
        assert not _strip_has_background(before, accent)
        assert any(
            segment.style is not None and "offset" in segment.style.meta
            for segment in before
            if segment.style is not None
        )

        app.screen.selections = {transcript: SELECT_ALL}
        await pilot.pause()
        after = transcript.render_line(y)
        assert "highlight this answer" in _strip_text(after)
        assert _strip_has_background(after, accent)


def test_style_strip_span_replaces_background() -> None:
    from rich.segment import Segment
    from rich.style import Style
    from textual.strip import Strip

    original = Strip([Segment("hello", Style(color="#e0e0e0", bgcolor="#101012"))], 5)
    styled = _style_strip_span(
        original, 0, -1, Style(color="#101012", bgcolor="#b8a9ff", bold=True)
    )
    assert _strip_has_background(styled, "#b8a9ff")


def test_composer_selection_style_uses_accent() -> None:
    theme = THEMES["atom-one-dark"]
    area_theme = _text_area_theme(theme)
    assert area_theme.selection_style is not None
    assert theme.accent.lstrip("#").lower() in str(area_theme.selection_style.bgcolor).lower()
    assert theme.canvas.lstrip("#").lower() in str(area_theme.selection_style.color).lower()


def test_write_os_clipboard_uses_pbcopy_on_macos(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[list[str], bytes]] = []

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        calls.append((list(cmd), kwargs.get("input") or b""))
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setenv("NOAH_TEST_OS_CLIPBOARD", "1")
    monkeypatch.setattr(textual_app_module.sys, "platform", "darwin")
    monkeypatch.setattr(textual_app_module.subprocess, "run", fake_run)

    assert write_os_clipboard("hello from noah")
    assert calls == [(["pbcopy"], b"hello from noah")]


def test_write_os_clipboard_is_a_noop_during_pytest(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("tests must not invoke the real OS clipboard")

    monkeypatch.delenv("NOAH_TEST_OS_CLIPBOARD", raising=False)
    monkeypatch.setattr(textual_app_module.subprocess, "run", boom)
    assert write_os_clipboard("do not copy") is False


def test_read_os_clipboard_uses_pbpaste_on_macos(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []

    def fake_run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[bytes]:
        calls.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout=b"hello from macOS")

    monkeypatch.setenv("NOAH_TEST_OS_CLIPBOARD", "1")
    monkeypatch.setattr(textual_app_module.sys, "platform", "darwin")
    monkeypatch.setattr(textual_app_module.subprocess, "run", fake_run)

    assert read_os_clipboard() == "hello from macOS"
    assert calls == [["pbpaste"]]


def test_clipboard_commands_prefer_wsl_bridge_and_termux_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(textual_app_module.sys, "platform", "linux")
    monkeypatch.setattr(textual_app_module, "_running_in_wsl", lambda: True)
    wsl_commands = [command for command, _ in textual_app_module._clipboard_commands()]
    assert wsl_commands[0] == ["clip.exe"]
    assert any(command == ["wl-copy"] for command in wsl_commands)

    monkeypatch.setattr(textual_app_module, "_running_in_wsl", lambda: False)
    linux_commands = [command for command, _ in textual_app_module._clipboard_commands()]
    assert linux_commands[-1] == ["termux-clipboard-set"]
    assert all(encoding == "utf-8" for _, encoding in textual_app_module._clipboard_commands())

    monkeypatch.setattr(textual_app_module.sys, "platform", "win32")
    windows_commands = textual_app_module._clipboard_commands()
    assert windows_commands == [(["clip"], "utf-16")]


@pytest.mark.asyncio
async def test_copy_to_clipboard_writes_os_clipboard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorded: list[str] = []
    monkeypatch.setattr(
        textual_app_module,
        "write_os_clipboard",
        lambda text: recorded.append(text) or True,
    )
    host = _fake_host(tmp_path)
    ui = TextualUI()
    app = NoahCodeApp(host, ui)
    async with app.run_test():
        app.copy_to_clipboard("native clipboard text")
        assert app.clipboard == "native clipboard text"
        await app._native_clipboard_task
        assert recorded == ["native clipboard text"]


@pytest.mark.asyncio
async def test_ctrl_v_reads_native_clipboard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(textual_app_module, "read_os_clipboard", lambda: "external text")
    host = _fake_host(tmp_path)
    ui = TextualUI()
    app = NoahCodeApp(host, ui)
    async with app.run_test() as pilot:
        composer = app.query_one("#composer")
        composer.focus()
        await pilot.press("ctrl+v")
        await pilot.pause()
        assert composer.text == "external text"


@pytest.mark.asyncio
async def test_ctrl_copy_and_paste_work_in_single_line_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(textual_app_module, "read_os_clipboard", lambda: "native value")
    host = _fake_host(tmp_path)
    ui = TextualUI()
    app = NoahCodeApp(host, ui)
    async with app.run_test() as pilot:
        field = Input(value="copy me", id="test-clipboard-input")
        await app.screen.mount(field)
        field.focus()
        field.selection = Selection(0, len(field.value))

        await pilot.press("ctrl+c")
        assert app.clipboard == "copy me"
        assert app._interrupt_count == 0

        field.value = ""
        await pilot.press("ctrl+v")
        await pilot.pause()
        assert field.value == "native value"


@pytest.mark.asyncio
async def test_cmd_edit_shortcuts_work_in_composer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(textual_app_module, "read_os_clipboard", lambda: "pasted text")
    app = NoahCodeApp(_fake_host(tmp_path), TextualUI())
    async with app.run_test() as pilot:
        composer = app.query_one("#composer")
        composer.text = "copy me"
        composer.focus()

        await pilot.press("super+a")
        assert composer.selected_text == "copy me"

        await pilot.press("super+c")
        assert app.clipboard == "copy me"

        composer.text = ""
        await pilot.press("super+v")
        await pilot.pause()
        assert composer.text == "pasted text"


@pytest.mark.asyncio
async def test_copy_survives_slow_native_clipboard_without_blocking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A hung pbcopy must not freeze the UI; the copy still lands in App state."""

    def slow_clipboard(text: str) -> bool:
        time.sleep(0.5)
        return True

    monkeypatch.setattr(textual_app_module, "write_os_clipboard", slow_clipboard)
    host = _fake_host(tmp_path)
    ui = TextualUI()
    app = NoahCodeApp(host, ui)
    async with app.run_test() as pilot:
        started = time.perf_counter()
        app.copy_to_clipboard("slow clipboard payload")
        elapsed = time.perf_counter() - started
        assert elapsed < 0.25, "native clipboard write blocked the UI thread"
        assert app.clipboard == "slow clipboard payload"
        await pilot.pause()


@pytest.mark.asyncio
async def test_copy_uses_native_clipboard_without_duplicate_osc52(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorded: list[str] = []
    monkeypatch.setattr(
        textual_app_module,
        "write_os_clipboard",
        lambda text: recorded.append(text) or True,
    )
    emitted: list[str] = []

    def fake_emit(self: object, text: str) -> None:
        emitted.append(text)

    monkeypatch.setattr(NoahCodeApp, "_emit_osc52", fake_emit)
    host = _fake_host(tmp_path)
    ui = TextualUI()
    app = NoahCodeApp(host, ui)
    async with app.run_test():
        small_payload = "small"
        app.copy_to_clipboard(small_payload)
        assert app.clipboard == small_payload
        assert app._native_clipboard_task is not None
        await app._native_clipboard_task
        assert recorded == [small_payload]
        assert emitted == []


@pytest.mark.asyncio
async def test_copy_falls_back_to_osc52_when_native_clipboard_is_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(textual_app_module, "write_os_clipboard", lambda _text: False)
    emitted: list[str] = []
    monkeypatch.setattr(NoahCodeApp, "_emit_osc52", lambda _self, text: emitted.append(text))
    host = _fake_host(tmp_path)
    ui = TextualUI()
    app = NoahCodeApp(host, ui)
    async with app.run_test():
        app.copy_to_clipboard("fallback text")
        assert app._native_clipboard_task is not None
        await app._native_clipboard_task
        assert emitted == ["fallback text"]


@pytest.mark.asyncio
async def test_cmd_c_copies_transcript_when_composer_has_no_selection(
    tmp_path: Path,
) -> None:
    host = _fake_host(tmp_path)
    ui = TextualUI()
    app = NoahCodeApp(host, ui)
    async with app.run_test() as pilot:
        ui.render(HostEvent(HostEventKind.MESSAGE, "copy this reply"))
        await pilot.pause()
        transcript = app.query_one("#conversation")
        app.screen.selections = {transcript: SELECT_ALL}
        composer = app.query_one("#composer")
        composer.focus()
        composer.text = "draft prompt"
        composer.selection = Selection(Offset(0, 0), Offset(0, 0))

        await pilot.press("super+c")
        assert "copy this reply" in app.clipboard


@pytest.mark.asyncio
async def test_end_and_ctrl_k_keep_text_area_behavior(tmp_path: Path) -> None:
    host = _fake_host(tmp_path)
    ui = TextualUI()
    app = NoahCodeApp(host, ui)
    async with app.run_test() as pilot:
        composer = app.query_one("#composer")
        composer.focus()
        composer.text = "hello world"
        composer.cursor_location = (0, 0)

        # End moves the cursor to the end of the line instead of scrolling
        # the conversation; ctrl+] is the scroll-to-live-bottom shortcut.
        await pilot.press("end")
        await pilot.pause()
        assert composer.cursor_location == (0, len("hello world"))
        assert not isinstance(app.screen, FilteredPicker)

        # Ctrl+K deletes to the end of the line instead of opening the
        # skills palette, which moved to ctrl+g.
        composer.cursor_location = (0, len("hello"))
        await pilot.press("ctrl+k")
        await pilot.pause()
        assert composer.text == "hello"
        assert not isinstance(app.screen, FilteredPicker)


@pytest.mark.asyncio
async def test_cancel_renders_single_host_status_entry(tmp_path: Path) -> None:
    host = _fake_host(tmp_path)
    ui = TextualUI()
    app = NoahCodeApp(host, ui)
    async with app.run_test() as pilot:
        ui.render(HostEvent(HostEventKind.MESSAGE, "working on it"))
        await pilot.pause()
        ui.set_busy(True)
        app._turn_task = asyncio.current_task()

        app.action_cancel_or_quit()

        host.cancel_active_turn.assert_called_once()
        assert ui.busy is True  # Host cleanup owns the transition back to idle.
        assert app._interrupt_count == 0
        assert "cancelled" not in _log_text(app.query_one("#conversation"))

        # The host-rendered STATUS event is the only "turn cancelled" entry.
        ui.render(HostEvent(HostEventKind.STATUS, "turn cancelled"))
        await pilot.pause()
        rendered = _log_text(app.query_one("#conversation"))
        assert rendered.count("turn cancelled") == 1


@pytest.mark.asyncio
async def test_image_paste_keeps_workspace_path_and_quotes_spaces(tmp_path: Path) -> None:
    host = _fake_host(tmp_path)
    image = tmp_path / "assets" / "screen shot.png"
    image.parent.mkdir()
    image.touch()
    app = NoahCodeApp(host, TextualUI())
    async with app.run_test() as pilot:
        composer = app.query_one("#composer")
        await composer._on_paste(events.Paste(str(image)))
        assert composer.text == '@"assets/screen shot.png" '

        composer.text = ""
        await composer._on_paste(events.Paste("/outside/missing.png"))
        assert composer.text == "/outside/missing.png"
        await pilot.pause()


@pytest.mark.asyncio
async def test_diff_event_opens_change_ledger_with_validation_and_patch(tmp_path: Path) -> None:
    host = _fake_host(tmp_path)
    host.agent.lsp.document_symbols = AsyncMock(return_value="a.py:1  function changed")
    review = SimpleNamespace(
        files=[
            SimpleNamespace(
                key="unstaged:a.py",
                path="a.py",
                scope="unstaged",
                status="modified",
                additions=1,
                deletions=1,
                diagnostics="clean",
                patch="--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-old\n+new\n",
            )
        ],
        additions=1,
        deletions=1,
    )
    ui = TextualUI()
    app = NoahCodeApp(host, ui)
    async with app.run_test(size=(120, 40)) as pilot:
        ui.render(HostEvent(HostEventKind.DIFF_REVIEW, "changes", meta={"review": review}))
        await pilot.pause()

        assert isinstance(app.screen, DiffReviewScreen)
        assert "a.py" in _rendered_text(app.screen.query_one("#diff-file-header").content)
        assert "+new" in _log_text(app.screen.query_one("#diff-patch"))
        assert "clean" in _rendered_text(app.screen.query_one("#diff-validation").content)
        assert "changed" in _rendered_text(app.screen.query_one("#diff-validation").content)


@pytest.mark.asyncio
async def test_active_context_rail_shows_semantic_tool_state_not_code(tmp_path: Path) -> None:
    host = _fake_host(tmp_path)
    ui = TextualUI()
    app = NoahCodeApp(host, ui)
    async with app.run_test(size=(120, 30)) as pilot:
        ui.render(
            HostEvent(
                HostEventKind.TOOL_START,
                "Bash pytest -q",
                meta={"activity_id": "tool-1", "tool": "execute_python"},
            )
        )
        await pilot.pause()

        rail = _rendered_text(app.query_one("#context-rail-content").content)
        assert "Now\nBash pytest -q" in rail
        assert "result = await" not in rail

        ui.render(
            HostEvent(
                HostEventKind.TOOL_FINISH,
                "code cell success",
                meta={"activity_id": "tool-1", "result_status": "success"},
            )
        )
        ui.render(
            HostEvent(
                HostEventKind.STOP,
                "Completed · tests passed",
                meta={"kind": "agent_stop", "reason": "DONE"},
            )
        )
        await pilot.pause()
        assert app._agent_state == AgentDisplayState.READY
        assert "ready" not in _rendered_text(app.query_one("#header").content)
        transcript = _log_text(app.query_one("#conversation"))
        assert "Completed · tests passed" not in transcript
        assert "\n  ·\n" not in transcript


@pytest.mark.asyncio
async def test_checkpoint_status_waits_for_turn_receipt(tmp_path: Path) -> None:
    host = _fake_host(tmp_path)
    ui = TextualUI()
    app = NoahCodeApp(host, ui)
    async with app.run_test() as pilot:
        ui.render(HostEvent(HostEventKind.MESSAGE, "work complete"))
        ui.render(
            HostEvent(
                HostEventKind.STATUS,
                "◆",
                meta={
                    "kind": "checkpoint",
                    "label": "Checkpoint saved",
                    "checkpoint": {"ref": "turn-0001", "commit": "abc123"},
                },
            )
        )
        await pilot.pause()

        transcript = _log_text(app.query_one("#conversation"))
        assert "◆" not in transcript
        assert "checkpoint saved" not in transcript.lower()
        assert "turn-0001" not in transcript
        assert "abc123" not in transcript
        assert app._checkpoint_pending is True


@pytest.mark.asyncio
async def test_work_ledger_shows_agents_and_named_terminals(tmp_path: Path) -> None:
    host = _fake_host(tmp_path)
    host.work_snapshot.return_value = {
        "agents": [
            {
                "id": "agent123",
                "agent": "explore",
                "prompt": "Trace the parser failure",
                "mode": "plan",
                "readonly": True,
                "state": "running",
                "result_preview": "",
                "duration": 2.5,
            }
        ],
        "jobs": [
            {
                "id": "term1234",
                "name": "tests",
                "kind": "terminal",
                "state": "running",
                "command": "[terminal] /bin/sh",
                "elapsed": 4.0,
                "returncode": None,
                "cursor": 3,
            }
        ],
    }
    app = NoahCodeApp(host, TextualUI())
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.press("f4")
        await pilot.pause()

        assert isinstance(app.screen, WorkLedgerScreen)
        summary = _rendered_text(app.screen.query_one("#work-summary").content)
        assert "2 active" in summary
        assert "1 terminals" in summary
        detail = _log_text(app.screen.query_one("#work-detail"))
        assert "tests" in detail
        assert "terminal" in detail


@pytest.mark.asyncio
async def test_context_rail_prioritizes_changes_and_keeps_metadata_in_header(
    tmp_path: Path,
    monkeypatch,
) -> None:
    snapshot = RepositorySnapshot("feature/tui", 1, 2, 3)
    monkeypatch.setattr(
        "noah_code.ui.textual_app._read_repository_snapshot",
        lambda _root: snapshot,
    )
    host = _fake_host(tmp_path)
    host.usage_snapshot.return_value = UsageSnapshot(
        calls=3,
        failed_calls=0,
        prompt_tokens=12_000,
        cached_tokens=9_000,
        completion_tokens=800,
        reasoning_tokens=200,
        cost_usd=0.1234,
        llm_seconds=4.2,
        tool_output_chars=1_024,
    )
    app = NoahCodeApp(host, TextualUI())
    async with app.run_test(size=(120, 30)) as pilot:
        for _ in range(10):
            if app._repository_snapshot == snapshot:
                break
            await pilot.pause()

        rail = _rendered_text(app.query_one("#context-rail-content").content)
        assert "Now" in rail
        assert "Changes\n1 staged · 2 modified · 3 new" in rail
        assert "Ctrl+D review changes" in rail
        assert "SESSION" not in rail and "USAGE" not in rail
        header = _rendered_text(app.query_one("#header").content)
        assert "fake-model" in header
        footer = _rendered_text(app.query_one("#context-hint").content)
        assert "↑12,000" in footer and "$0.1234" in footer


@pytest.mark.asyncio
async def test_chrome_refresh_is_safe_without_a_screen(tmp_path: Path) -> None:
    app = NoahCodeApp(_fake_host(tmp_path), TextualUI())
    app.update_chrome(force=True)
    async with app.run_test():
        assert app.screen_stack
    assert not app.screen_stack
    app.update_chrome(force=True)


@pytest.mark.asyncio
async def test_context_rail_finishes_non_git_status_probe(tmp_path: Path) -> None:
    app = NoahCodeApp(_fake_host(tmp_path), TextualUI())
    async with app.run_test(size=(120, 30)) as pilot:
        for _ in range(10):
            if app._repository_status_loaded:
                break
            await pilot.pause()

        rail = _rendered_text(app.query_one("#context-rail-content").content)
        assert "Changes\nNot a Git worktree" in rail
        assert "Reading Git status" not in rail


def test_working_comet_moves_continuously_left_to_right() -> None:
    assert len({len(frame) for frame in WORKING_COMET_FRAMES}) == 1
    assert [frame.index("◆") for frame in WORKING_COMET_FRAMES] == sorted(
        frame.index("◆") for frame in WORKING_COMET_FRAMES
    )
    assert WORKING_COMET_FRAMES[0] == "◆      ·•◈"
    assert WORKING_COMET_FRAMES[-1] == "      ·•◈◆"
    assert all("─" not in frame for frame in WORKING_COMET_FRAMES)
    assert all(frame.strip() for frame in WORKING_COMET_FRAMES)


@pytest.mark.asyncio
async def test_busy_loader_does_not_rebuild_context_rail(tmp_path: Path) -> None:
    app = NoahCodeApp(_fake_host(tmp_path), TextualUI())
    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause()
        original = app._build_rail_text
        app._build_rail_text = MagicMock(wraps=original)
        app._rail_dirty = False

        app.ui.set_busy(True)
        await pilot.pause()
        app._build_rail_text.reset_mock()
        app._advance_working_loader()
        app._advance_working_loader()
        app._advance_working_loader()

        app._build_rail_text.assert_not_called()


@pytest.mark.asyncio
async def test_busy_loader_tolerates_widget_teardown(tmp_path: Path) -> None:
    app = NoahCodeApp(_fake_host(tmp_path), TextualUI())
    async with app.run_test(size=(120, 30)) as pilot:
        app.ui.set_busy(True)
        await pilot.pause()
        await app.query_one("#working-loader").remove()

        app._advance_working_loader()

    assert app._loader_timer is None
    assert app._status_timer is None


@pytest.mark.asyncio
async def test_busy_refresh_is_throttled_and_stays_out_of_full_chrome(tmp_path: Path) -> None:
    app = NoahCodeApp(_fake_host(tmp_path), TextualUI())
    async with app.run_test(size=(120, 30)) as pilot:
        assert app._loader_timer is not None
        assert BUSY_REFRESH_SECONDS == 0.08
        app.ui.set_busy(True)
        await pilot.pause()

        app.update_chrome = MagicMock()
        original = app._update_working_loader
        app._update_working_loader = MagicMock(wraps=original)
        app._advance_working_loader()

        app._update_working_loader.assert_called_once_with()
        app.update_chrome.assert_not_called()


@pytest.mark.asyncio
async def test_unchanged_busy_banner_does_not_repaint(tmp_path: Path) -> None:
    app = NoahCodeApp(_fake_host(tmp_path), TextualUI())
    async with app.run_test(size=(120, 30)) as pilot:
        app.ui.set_busy(True)
        await pilot.pause()
        loader = app.query_one("#working-loader")
        status = app.query_one("#working-status")
        loader.update = MagicMock(wraps=loader.update)
        status.update = MagicMock(wraps=status.update)

        app._update_working_banner()
        app._update_working_banner()

        loader.update.assert_not_called()
        status.update.assert_not_called()


@pytest.mark.asyncio
async def test_busy_animation_tick_repaints_only_loader(tmp_path: Path) -> None:
    app = NoahCodeApp(_fake_host(tmp_path), TextualUI())
    async with app.run_test(size=(120, 30)) as pilot:
        app.ui.set_busy(True)
        await pilot.pause()
        loader = app.query_one("#working-loader")
        status = app.query_one("#working-status")
        loader.update = MagicMock(wraps=loader.update)
        status.update = MagicMock(wraps=status.update)

        app._advance_working_loader()

        loader.update.assert_called_once()
        status.update.assert_not_called()


@pytest.mark.asyncio
async def test_semantic_state_distinguishes_thinking_and_input_needed(tmp_path: Path) -> None:
    ui = TextualUI()
    app = NoahCodeApp(_fake_host(tmp_path), ui)
    async with app.run_test(size=(120, 30)) as pilot:
        ui.set_busy(True)
        ui.render(HostEvent(HostEventKind.STATUS, "model started", meta={"kind": "llm_start"}))
        await pilot.pause()
        assert app._agent_state == AgentDisplayState.THINKING

        ui.render(
            HostEvent(
                HostEventKind.STOP,
                "Choose the target package",
                meta={"reason": "NEED_INPUT"},
            )
        )
        ui.set_busy(False)
        await pilot.pause()

        assert app._agent_state == AgentDisplayState.WAITING_INPUT
        assert "input needed" in _rendered_text(app.query_one("#header").content)
        assert app.query_one("#working-banner").styles.display == "block"
        assert "Choose the target package" in _working_banner_text(app)


@pytest.mark.asyncio
async def test_elapsed_clock_refreshes_status_without_repainting_loader(tmp_path: Path) -> None:
    ui = TextualUI()
    app = NoahCodeApp(_fake_host(tmp_path), ui)
    async with app.run_test(size=(120, 30)) as pilot:
        ui.set_busy(True)
        ui.render(
            HostEvent(
                HostEventKind.TOOL_START,
                "Running tests",
                meta={"activity_id": "test-1", "tool": "shell"},
            )
        )
        await pilot.pause()
        app._activities["test-1"].started_at = time.monotonic() - 3
        loader = app.query_one("#working-loader")
        status = app.query_one("#working-status")
        loader.update = MagicMock(wraps=loader.update)
        status.update = MagicMock(wraps=status.update)

        app._refresh_working_status()

        status.update.assert_called_once()
        loader.update.assert_not_called()
        assert "3s" in _rendered_text(status.content)


@pytest.mark.asyncio
async def test_reduced_motion_uses_static_loader(tmp_path: Path) -> None:
    host = _fake_host(tmp_path)
    host.config.ui.animations = False
    ui = TextualUI()
    app = NoahCodeApp(host, ui)
    async with app.run_test(size=(120, 30)) as pilot:
        ui.set_busy(True)
        await pilot.pause()
        loader = app.query_one("#working-loader")
        assert "*" in _rendered_text(loader.content)
        loader.update = MagicMock(wraps=loader.update)

        app._advance_working_loader()

        loader.update.assert_not_called()


@pytest.mark.asyncio
async def test_live_output_pauses_following_and_reports_new_lines(tmp_path: Path) -> None:
    ui = TextualUI()
    app = NoahCodeApp(_fake_host(tmp_path), ui)
    async with app.run_test(size=(100, 24)) as pilot:
        ui.set_busy(True)
        ui.render(
            HostEvent(
                HostEventKind.TOOL_START,
                "Running command",
                meta={"activity_id": "shell-1", "tool": "shell"},
            )
        )
        ui.render(
            HostEvent(
                HostEventKind.SHELL_CHUNK,
                "\n".join(f"line {index}" for index in range(80)) + "\n",
                meta={"activity_id": "shell-1", "stream": "stdout"},
            )
        )
        log = app.query_one("#activity-output")
        for _ in range(20):
            await pilot.pause()
            app._flush_stream()
            if len(log.lines) >= 80:
                break
        assert len(log.lines) >= 80
        for _ in range(20):
            await pilot.pause()
            if log.max_scroll_y > 0:
                break
        assert log.max_scroll_y > 0
        log.scroll_home(animate=False, force=True, immediate=True)
        for _ in range(10):
            await pilot.pause()
            if not log.is_vertical_scroll_end:
                break
        assert not log.is_vertical_scroll_end
        await pilot.press("ctrl+t", "ctrl+t")
        await pilot.pause()
        assert log.scroll_y == 0

        ui.render(
            HostEvent(
                HostEventKind.SHELL_CHUNK,
                "new one\nnew two\n",
                meta={"activity_id": "shell-1", "stream": "stdout"},
            )
        )
        for _ in range(20):
            await pilot.pause()
            app._flush_stream()
            if app._activity_unread_lines == 2:
                break

        assert app._activity_unread_lines == 2
        assert "2 new" in _rendered_text(app.query_one("#activity-title").content)
        app.action_scroll_live()
        assert app._activity_unread_lines == 0


@pytest.mark.asyncio
async def test_long_error_has_expandable_details(tmp_path: Path) -> None:
    app = NoahCodeApp(_fake_host(tmp_path), TextualUI())
    detail = "Build failed\n" + "compiler diagnostic " * 20
    async with app.run_test(size=(80, 24)) as pilot:
        app._show_notice(detail, kind="error")
        banner = _rendered_text(app.query_one("#notice-banner").content)
        assert "F6 details" in banner

        app.action_notice_details()
        await pilot.pause()

        assert isinstance(app.screen, NoticeDetailsScreen)
        assert "compiler diagnostic" in _log_text(app.screen.query_one("#notice-detail-body"))


@pytest.mark.asyncio
async def test_compact_layout_keeps_contextual_hint_visible(tmp_path: Path) -> None:
    app = NoahCodeApp(_fake_host(tmp_path), TextualUI())
    async with app.run_test(size=(80, 20)):
        hint = app.query_one("#context-hint")
        assert app.screen.has_class("compact")
        assert hint.styles.display == "block"
        assert "Enter send" in _rendered_text(hint.content)


@pytest.mark.asyncio
async def test_composer_footer_shows_session_usage_when_space_allows(tmp_path: Path) -> None:
    host = _fake_host(tmp_path)
    host.usage_snapshot.return_value = UsageSnapshot(
        calls=3,
        failed_calls=0,
        prompt_tokens=12_000,
        cached_tokens=9_000,
        completion_tokens=800,
        reasoning_tokens=200,
        cost_usd=0.1234,
        llm_seconds=4.2,
        tool_output_chars=1_024,
    )
    app = NoahCodeApp(host, TextualUI())
    async with app.run_test(size=(100, 20)):
        children = list(app.screen.children)
        composer = app.query_one("#composer")
        footer = app.query_one("#context-hint")
        assert children.index(composer) < children.index(footer)

        text = _rendered_text(footer.content)
        assert "Enter send" in text
        assert "↑12,000" in text
        assert "↓800" in text
        assert "75% cache" in text
        assert "$0.1234" in text


@pytest.mark.asyncio
async def test_input_context_and_queue_manager_remove_pending_items(tmp_path: Path) -> None:
    host = _fake_host(tmp_path)
    host._pending_attach_paths.append(tmp_path / "screen.png")
    host.steer_queue.push("also update the docs")
    app = NoahCodeApp(host, TextualUI())
    async with app.run_test(size=(120, 30)) as pilot:
        app.update_chrome(force=True)
        context = _rendered_text(app.query_one("#input-context").content)
        assert "screen.png" in context
        assert "also update the docs" in context

        app.action_queue_manager()
        await pilot.pause()
        assert isinstance(app.screen, QueueManagerScreen)
        await pilot.press("d")

        assert host._pending_attach_paths == []


@pytest.mark.asyncio
async def test_undo_requires_confirmation_and_previews_scope(tmp_path: Path) -> None:
    host = _fake_host(tmp_path)
    mutation = SimpleNamespace(path=str(tmp_path / "app.py"))
    host.agent.journal.latest_turn.return_value = SimpleNamespace(
        turn_id="12345678-abcd",
        mutations=[mutation],
        shell_may_bypass=False,
    )
    host.undo_last_turn_async = AsyncMock(return_value="undid turn 12345678 (1 files)")
    app = NoahCodeApp(host, TextualUI())
    async with app.run_test(size=(120, 30)) as pilot:
        composer = app.query_one("#composer")
        composer.text = "/undo"
        app.action_submit()
        await pilot.pause()

        assert isinstance(app.screen, ConfirmationModal)
        assert "app.py" in _rendered_text(app.screen.query_one("#confirmation-body").content)
        host.undo_last_turn_async.assert_not_awaited()

        await pilot.press("y")
        await pilot.pause()
        host.undo_last_turn_async.assert_awaited_once()


@pytest.mark.asyncio
async def test_agent_turn_ends_with_compact_receipt(tmp_path: Path) -> None:
    host = _fake_host(tmp_path)
    ui = TextualUI()

    async def handle_line(_text: str) -> str:
        ui.render(HostEvent(HostEventKind.STATUS, "◆", meta={"kind": "checkpoint"}))
        return "continue"

    host.handle_line.side_effect = handle_line
    mutation = SimpleNamespace(path=str(tmp_path / "app.py"))
    host.agent.journal.latest_turn.side_effect = [
        None,
        SimpleNamespace(turn_id="new-turn", mutations=[mutation], shell_may_bypass=False),
    ]
    host.usage_snapshot.return_value = SimpleNamespace(cost_usd=0.02)
    app = NoahCodeApp(host, ui)
    async with app.run_test(size=(120, 30)) as pilot:
        composer = app.query_one("#composer")
        composer.text = "Fix the parser"
        app.action_submit()
        for _ in range(20):
            await pilot.pause()
            if any(
                entry.role == "RECEIPT" and entry.text.startswith("◆ ")
                for entry in app._transcript_entries
            ):
                break

        receipt = next(entry.text for entry in app._transcript_entries if entry.role == "RECEIPT")
        assert receipt.startswith("◆ ")
        assert "1 file changed" in receipt
        assert "/diff" in receipt
        assert "/undo" in receipt
        assert not any(
            entry.role == "ACTIVITY" and entry.text == "◆" for entry in app._transcript_entries
        )


@pytest.mark.asyncio
async def test_activity_drawer_complements_banner_without_repeating_status(
    tmp_path: Path,
) -> None:
    host = _fake_host(tmp_path)
    ui = TextualUI()
    app = NoahCodeApp(host, ui)
    async with app.run_test(size=(120, 30)) as pilot:
        ui.set_busy(True)
        ui.render(
            HostEvent(
                HostEventKind.TOOL_START,
                "Inspecting repository",
                meta={"activity_id": "tool-1", "tool": "execute_python"},
            )
        )
        await pilot.pause()

        banner = app.query_one("#working-banner")
        assert banner.styles.display == "block"
        assert "Inspecting repository" in _working_banner_text(app)
        assert "Enter queue" in _rendered_text(app.query_one("#context-hint").content)
        assert "Ctrl+C stop" in _rendered_text(app.query_one("#context-hint").content)
        live = app.query_one("#live-activity")
        assert live.styles.display == "none"

        ui.render(
            HostEvent(
                HostEventKind.SHELL_CHUNK,
                "matched 2 files\n",
                meta={"activity_id": "tool-1", "stream": "stdout"},
            )
        )
        await pilot.pause()
        assert live.styles.display == "block"
        title = _rendered_text(app.query_one("#activity-title").content)
        assert "Inspecting repository" in _working_banner_text(app)
        assert "Inspecting repository" not in title
        assert "Ctrl+T expand" in title
        assert not any(frame in title for frame in WORKING_COMET_FRAMES)

        ui.render(
            HostEvent(
                HostEventKind.TOOL_FINISH,
                "complete",
                meta={"activity_id": "tool-1", "result_status": "complete"},
            )
        )
        transcript = ""
        for _ in range(10):
            await pilot.pause()
            transcript = _log_text(app.query_one("#conversation"))
            if "✓ Inspect" in transcript:
                break
        assert "✓ Inspect" in transcript
        assert "execute_python" not in transcript
        assert "Activity" not in transcript
        assert banner.styles.display == "block"
        assert "Thinking" in _working_banner_text(app)

        ui.set_busy(False)
        await pilot.pause()
        assert banner.styles.display == "none"
        assert "Enter send" in _rendered_text(app.query_one("#context-hint").content)


@pytest.mark.asyncio
async def test_internal_working_label_does_not_open_second_loader(tmp_path: Path) -> None:
    host = _fake_host(tmp_path)
    ui = TextualUI()
    app = NoahCodeApp(host, ui)
    async with app.run_test(size=(120, 30)) as pilot:
        ui.set_busy(True)
        ui.render(
            HostEvent(
                HostEventKind.TOOL_START,
                "Working",
                meta={"activity_id": "prefill-1", "tool": "execute_python"},
            )
        )
        await pilot.pause()

        banner = app.query_one("#working-banner")
        assert banner.styles.display == "block"
        banner_text = _working_banner_text(app)
        assert "Working" in banner_text
        assert any(frame in banner_text for frame in WORKING_COMET_FRAMES)
        assert app.query_one("#live-activity").styles.display == "none"


@pytest.mark.asyncio
async def test_command_output_preserves_lines_spacing_and_literal_brackets(tmp_path: Path) -> None:
    ui = TextualUI()
    app = NoahCodeApp(_fake_host(tmp_path), ui)
    output = (
        "Available Skills (activate with self.skills.activate(['name'])):\n"
        "  nemo.context    Dict-like context API\n"
        "  nemo.events     Query past events"
    )
    async with app.run_test(size=(120, 30)) as pilot:
        ui.render(
            HostEvent(
                HostEventKind.MESSAGE,
                output,
                meta={"format": "plain", "source": "command"},
            )
        )
        await pilot.pause()

        rendered = _log_text(app.query_one("#conversation"))
        assert "Command output" in rendered
        assert "self.skills.activate(['name'])" in rendered
        assert "nemo.context    Dict-like context API" in rendered
        assert "nemo.events     Query past events" in rendered


@pytest.mark.asyncio
async def test_tui_submit_calls_host(tmp_path: Path) -> None:
    host = _fake_host(tmp_path)
    ui = TextualUI()
    app = NoahCodeApp(host, ui)
    async with app.run_test() as pilot:
        composer = app.query_one("#composer")
        composer.text = "Explain the repo"
        await pilot.press("enter")
        for _ in range(40):
            if host.handle_line.await_count:
                break
            await pilot.pause()
        host.handle_line.assert_awaited()
        assert "Explain the repo" in host.handle_line.await_args.args[0]


@pytest.mark.asyncio
async def test_tui_paints_before_host_start_and_queues_first_prompt(tmp_path: Path) -> None:
    host = _fake_host(tmp_path)
    host._agent = None
    host.meta = None
    start_gate = asyncio.Event()

    async def _start():
        await start_gate.wait()
        host._agent = MagicMock(mode="build")
        host.agent.mode = "build"
        host.meta = MagicMock(session_id="abcd1234efgh", model="fake-model", title="t")
        return host.meta

    host.start = AsyncMock(side_effect=_start)
    app = NoahCodeApp(host, TextualUI())

    async with app.run_test() as pilot:
        await pilot.pause()
        welcome = _rendered_text(app.query_one("#welcome").content)
        assert "NOAH" in welcome
        assert "Resume work" in welcome and "Review changes" in welcome
        assert "Starting agent" not in welcome
        assert "Starting" in _rendered_text(app.query_one("#context-rail-content").content)
        host.start.assert_awaited_once()

        composer = app.query_one("#composer")
        composer.text = "Run after startup"
        await pilot.press("enter")
        assert app._pending_submit == "Run after startup"
        host.handle_line.assert_not_awaited()
        app._retry_startup_after_setup()
        await pilot.pause()
        host.start.assert_awaited_once()

        start_gate.set()
        for _ in range(40):
            if host.handle_line.await_count:
                break
            await pilot.pause()
        host.handle_line.assert_awaited_once_with("Run after startup")


@pytest.mark.asyncio
@pytest.mark.parametrize("queue_prompt", [False, True])
async def test_first_run_opens_model_setup_before_starting_agent(
    tmp_path: Path, queue_prompt: bool, monkeypatch
) -> None:
    from noah_code.provider_discovery import ModelDiscoveryResult, ModelInfo

    monkeypatch.setattr(
        "noah_code.provider_discovery.discover_models",
        AsyncMock(return_value=ModelDiscoveryResult(
            (ModelInfo("listed-model", "Bundled catalog"),), "catalog", "Account access not checked"
        )),
    )
    host = _fake_host(tmp_path)
    host._agent = None
    host.meta = None
    host.set_provider_api_key.return_value = SimpleNamespace(message="credential saved")

    async def _start():
        host._agent = MagicMock(mode="build")
        host.agent.mode = "build"
        host.meta = MagicMock(
            session_id="abcd1234efgh",
            model="openai/example-model",
            title="untitled",
        )
        return host.meta

    host.start = AsyncMock(side_effect=_start)
    host.list_provider_infos.return_value = [
        SimpleNamespace(
            key="openai",
            label="OpenAI",
            description="OpenAI API models",
            model_hint="openai/MODEL_NAME",
            credential_hint="OPENAI_API_KEY",
            configured=False,
            active=False,
        )
    ]
    app = NoahCodeApp(host, TextualUI(), onboarding_required=True)

    async with app.run_test(size=(120, 30)) as pilot:
        from noah_code.ui.model_picker import QuickModelPickerModal

        for _ in range(20):
            if isinstance(app.screen, QuickModelPickerModal):
                break
            await pilot.pause()

        assert isinstance(app.screen, QuickModelPickerModal)
        assert not isinstance(app.screen, OnboardingScreen)
        assert "CHOOSE A MODEL" in app.screen.query_one("#model-picker-title").render().plain
        host.start.assert_not_awaited()
        if not queue_prompt:
            assert app.query_one("#welcome").styles.display == "block"
        rail = _rendered_text(app.query_one("#context-rail-content").content)
        if not queue_prompt:
            assert "Choose a model" in rail

        if queue_prompt:
            await pilot.press("escape")
            await pilot.pause()
            composer = app.query_one("#composer")
            composer.text = "Run after setup"
            await pilot.press("enter")
            assert app._pending_submit == "Run after setup"
            composer.text = "Preserve the first queued prompt"
            await pilot.press("enter")
            assert app._pending_submit == "Run after setup"
            assert composer.text == "Preserve the first queued prompt"
            composer.text = "/model"
            await pilot.pause()
            app.close_suggestions()
            await pilot.press("enter")
            for _ in range(20):
                if isinstance(app.screen, QuickModelPickerModal):
                    break
                await pilot.pause()
            assert isinstance(app.screen, QuickModelPickerModal)

        # Pick an OpenAI model in 1 step -> masked API key prompt -> starts with reasoning_effort="default".
        app.screen.query_one("#model-picker-filter", Input).value = "openai gpt-5.3-codex"
        await pilot.pause()
        await pilot.press("enter")
        for _ in range(20):
            if isinstance(app.screen, TextPromptModal):
                break
            await pilot.pause()
        assert isinstance(app.screen, TextPromptModal)
        app.screen.query_one("#prompt-input").value = "first-run-key"
        await pilot.press("enter")

        for _ in range(40):
            if app._agent_ready and (not queue_prompt or host.handle_line.await_count):
                break
            await pilot.pause()
        assert app._agent_ready is True
        host.set_provider_api_key.assert_awaited_once_with("openai", "first-run-key")
        host.configure_provider.assert_awaited_once_with(
            "openai",
            "gpt-5.3-codex",
            reasoning_effort="default",
        )
        host.start.assert_awaited_once()
        app._retry_startup_after_setup()
        await pilot.pause()
        host.start.assert_awaited_once()
        assert app._pending_submit is None
        if queue_prompt:
            host.handle_line.assert_awaited_once_with("Run after setup")
        else:
            assert app.query_one("#welcome").styles.display == "block"


@pytest.mark.asyncio
async def test_available_update_uses_temporary_banner_and_persistent_details(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setattr(
        "noah_code.ui.textual_app.maybe_check_for_update",
        lambda **_kwargs: UpdateStatus(current="0.2.1", latest="0.3.0"),
    )
    app = NoahCodeApp(_fake_host(tmp_path), TextualUI())

    async with app.run_test(size=(120, 30)) as pilot:
        for _ in range(20):
            if app._available_update is not None:
                break
            await pilot.pause()

        banner = app.query_one("#notice-banner")
        assert banner.styles.display == "block"
        assert "0.2.1 → 0.3.0" in _rendered_text(banner.content)
        assert "noah update" in _rendered_text(banner.content)
        app._hide_notice()
        assert "0.3.0" in app._last_notice_detail
        assert "noah update" in app._last_notice_detail


@pytest.mark.asyncio
async def test_theme_picker_applies_and_persists_theme(
    tmp_path: Path,
    monkeypatch,
) -> None:
    config_path = tmp_path / "config.toml"
    monkeypatch.setattr("noah_code.config._user_config_path", lambda: config_path)
    app = NoahCodeApp(_fake_host(tmp_path), TextualUI())

    async with app.run_test() as pilot:
        from noah_code.ui.theme_picker import ThemePickerModal

        composer = app.query_one("#composer")
        composer.text = "/theme"
        await pilot.pause()
        app.close_suggestions()
        await pilot.press("enter")
        await pilot.pause()
        assert isinstance(app.screen, ThemePickerModal)

        app.screen.query_one("#theme-picker-filter", Input).value = "noah-ocean"
        await pilot.pause()
        await pilot.press("enter")
        for _ in range(20):
            if app._theme_name == "noah-ocean":
                break
            await pilot.pause()

        assert app._theme_name == "noah-ocean"
        assert composer.theme == "noah-ocean"
        assert app.get_css_variables()["nc-canvas"] == "#07151d"
        assert 'theme = "noah-ocean"' in config_path.read_text()


@pytest.mark.asyncio
async def test_shift_enter_inserts_newline_without_submitting(tmp_path: Path) -> None:
    host = _fake_host(tmp_path)
    ui = TextualUI()
    app = NoahCodeApp(host, ui)
    async with app.run_test() as pilot:
        composer = app.query_one("#composer")
        composer.text = "first line"
        composer.cursor_location = (0, len("first line"))
        await pilot.press("shift+enter")
        await pilot.pause()
        assert composer.text == "first line\n"
        host.handle_line.assert_not_awaited()


@pytest.mark.asyncio
async def test_ctrl_b_toggles_between_build_and_plan_modes(tmp_path: Path) -> None:
    host = _fake_host(tmp_path)

    async def _handle(line: str) -> str:
        host.agent.mode = line.removeprefix("/mode ")
        return "handled"

    host.handle_line = AsyncMock(side_effect=_handle)
    app = NoahCodeApp(host, TextualUI())
    async with app.run_test() as pilot:
        composer = app.query_one("#composer")
        composer.text = "Keep this draft"

        await pilot.press("ctrl+b")
        for _ in range(40):
            if host.handle_line.await_count:
                break
            await pilot.pause()
        host.handle_line.assert_awaited_once_with("/mode plan")
        assert host.agent.mode == "plan"
        assert composer.text == "Keep this draft"

        host.handle_line.reset_mock()
        await pilot.press("ctrl+b")
        for _ in range(40):
            if host.handle_line.await_count:
                break
            await pilot.pause()
        host.handle_line.assert_awaited_once_with("/mode build")
        assert host.agent.mode == "build"


@pytest.mark.asyncio
@pytest.mark.parametrize("prefix", ["Fix", "/review"])
async def test_at_mention_suggestions_complete_in_place(tmp_path: Path, prefix: str) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "parser.py").write_text("x = 1\n")
    host = _fake_host(tmp_path)
    ui = TextualUI()
    app = NoahCodeApp(host, ui)
    async with app.run_test() as pilot:
        composer = app.query_one("#composer")
        composer.text = f"{prefix} @src/par"
        await pilot.pause()
        rendered = _rendered_text(app.query_one("#command-suggestions").content)
        assert "@src/parser.py" in rendered
        assert "Enter insert" in app.query_one("#context-hint").content.plain
        await pilot.press("enter")
        assert composer.text == f"{prefix} @src/parser.py "
        host.handle_line.assert_not_awaited()


@pytest.mark.asyncio
async def test_slash_suggestions_filter_navigate_and_complete(tmp_path: Path) -> None:
    host = _fake_host(tmp_path)
    ui = TextualUI()
    app = NoahCodeApp(host, ui)
    async with app.run_test() as pilot:
        composer = app.query_one("#composer")
        suggestions = app.query_one("#command-suggestions")

        composer.text = "/mo"
        await pilot.pause()
        rendered = _rendered_text(suggestions.content)
        assert suggestions.styles.display == "block"
        assert "/mode" in rendered
        assert "/model" in rendered
        assert "/help" not in rendered

        await pilot.press("down", "tab")
        assert composer.text == "/model "
        assert suggestions.styles.display == "none"

        composer.text = "/mode "
        await pilot.pause()
        rendered = _rendered_text(suggestions.content)
        assert "/mode build" in rendered
        assert "/mode plan" in rendered

        await pilot.press("enter")
        assert suggestions.styles.display == "none"
        for _ in range(40):
            if host.handle_line.await_count:
                break
            await pilot.pause()
        host.handle_line.assert_awaited_once_with("/mode build")
        assert composer.text == ""

        composer.text = "/config ui."
        await pilot.pause()
        rendered = _rendered_text(suggestions.content)
        assert "/config ui.theme" in rendered
        assert "atom-one-dark" in rendered

        await pilot.press("escape")
        assert suggestions.styles.display == "none"

        composer.text = "/"
        await pilot.pause()
        await pilot.press("up")
        rendered = _rendered_text(suggestions.content)
        assert "/exit" in rendered
        assert app._suggestion_index == len(app._suggestion_matches) - 1


@pytest.mark.asyncio
async def test_slash_suggestion_selection_remains_visible_after_first_page(
    tmp_path: Path,
) -> None:
    host = _fake_host(tmp_path)
    app = NoahCodeApp(host, TextualUI())

    async with app.run_test(size=(160, 50)) as pilot:
        composer = app.query_one("#composer")
        suggestions = app.query_one("#command-suggestions")
        composer.text = "/"
        await pilot.pause()

        rendered = _rendered_text(suggestions.content)
        assert f"1–5 of {len(app._suggestion_matches)}" in rendered
        assert "› /help" in rendered
        assert "GENERAL" not in rendered

        await pilot.press("down", "down", "down", "down", "down")
        rendered = _rendered_text(suggestions.content)

        assert f"2–6 of {len(app._suggestion_matches)}" in rendered
        assert "› /model" in rendered
        assert "MODEL     /model" not in rendered
        assert "/help" not in rendered


@pytest.mark.asyncio
async def test_enter_on_selected_model_opens_setup_immediately(tmp_path: Path) -> None:
    host = _fake_host(tmp_path)
    app = NoahCodeApp(host, TextualUI())
    async with app.run_test() as pilot:
        from noah_code.ui.model_picker import QuickModelPickerModal

        composer = app.query_one("#composer")
        composer.text = "/mo"
        await pilot.pause()
        await pilot.press("down", "enter")
        await pilot.pause()

        assert isinstance(app.screen, QuickModelPickerModal)
        assert "SWITCH MODEL" in app.screen.query_one("#model-picker-title").render().plain
        assert composer.text == ""
        host.handle_line.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("query", "key", "insertion"),
    [
        ("/hel", "tab", "/help"),
        ("/attach", "enter", "/attach "),
        ("/memory save", "enter", "/memory save "),
    ],
)
async def test_slash_completion_keeps_unsubmitted_text_editable(
    tmp_path: Path,
    query: str,
    key: str,
    insertion: str,
) -> None:
    host = _fake_host(tmp_path)
    app = NoahCodeApp(host, TextualUI())
    async with app.run_test() as pilot:
        composer = app.query_one("#composer")
        composer.text = query
        await pilot.pause()
        await pilot.press(key)
        await pilot.pause()

        assert composer.text == insertion
        assert composer.cursor_location == composer.document.end
        assert composer.has_focus
        assert not app.suggestions_open
        host.handle_line.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("size", "query", "moves", "invocation", "description"),
    [
        ((160, 50), "/hel", 0, "/help", False),
        ((160, 50), "/mode ", 0, "/mode plan", True),
        ((160, 50), "/", 5, "/model", False),
        ((80, 24), "/", 5, "/model", True),
    ],
)
async def test_slash_suggestion_single_click_activates_visible_row(
    tmp_path: Path,
    size: tuple[int, int],
    query: str,
    moves: int,
    invocation: str,
    description: bool,
) -> None:
    host = _fake_host(tmp_path)
    app = NoahCodeApp(host, TextualUI())
    async with app.run_test(size=size) as pilot:
        composer = app.query_one("#composer")
        suggestions = app.query_one("#command-suggestions")
        composer.text = query
        await pilot.pause()
        if moves:
            await pilot.press(*(["down"] * moves))
        lines = _rendered_text(suggestions.content).splitlines()
        row = next(index for index, line in enumerate(lines) if invocation in line)
        item = next(
            item
            for item in app._suggestion_matches
            if item.invocation.split(" [", 1)[0] == invocation
        )
        column = len(item.invocation) + 4 if description else 3
        offset = suggestions.content_region.offset - suggestions.region.offset
        assert await pilot.click(suggestions, offset=(offset.x + column, offset.y + row))
        await pilot.pause()

        if invocation == "/model":
            from noah_code.ui.model_picker import QuickModelPickerModal

            assert isinstance(app.screen, QuickModelPickerModal)
            assert "SWITCH MODEL" in app.screen.query_one("#model-picker-title").render().plain
            host.handle_line.assert_not_awaited()
        else:
            host.handle_line.assert_awaited_once_with(invocation)
        assert composer.text == ""
        assert not app.suggestions_open


@pytest.mark.asyncio
@pytest.mark.parametrize("selection", ["enter", "click"])
async def test_command_palette_runs_once_and_preserves_prior_draft(
    tmp_path: Path,
    selection: str,
) -> None:
    host = _fake_host(tmp_path)
    app = NoahCodeApp(host, TextualUI())
    async with app.run_test() as pilot:
        from noah_code.ui.palette import CommandPaletteModal

        composer = app.query_one("#composer")
        composer.text = "Keep this draft"
        await pilot.press("ctrl+p")
        await pilot.pause()
        assert isinstance(app.screen, CommandPaletteModal)
        app.screen.query_one("#palette-filter", Input).value = "/help"
        await pilot.pause()
        if selection == "click":
            options = app.screen.query_one("#palette-list")
            offset = options.content_region.offset - options.region.offset
            # Row 0 is the disabled section header; row 1 is the matched selectable item.
            assert await pilot.click(options, offset=(offset.x + 3, offset.y + 1))
        else:
            await pilot.press("enter")
        await pilot.pause()

        host.handle_line.assert_awaited_once_with("/help")
        assert composer.text == ""
        await pilot.press("alt+z")
        assert composer.text == "Keep this draft"
        host.handle_line.assert_awaited_once_with("/help")


@pytest.mark.asyncio
async def test_skills_have_dedicated_search_and_insert_selected_skill(tmp_path: Path) -> None:
    host = _fake_host(tmp_path)
    host.list_skill_infos.return_value = [
        SimpleNamespace(
            registry_name="cmd.portable-review",
            name="portable-review",
            description="Review changes with a shared rubric",
            source=str(tmp_path / ".agents" / "skills" / "portable-review"),
            active=False,
            document_skill=True,
        ),
        SimpleNamespace(
            registry_name="cmd.release-notes",
            name="release-notes",
            description="Prepare release notes",
            source=str(tmp_path / ".claude" / "skills" / "release-notes"),
            active=False,
            document_skill=True,
        ),
    ]
    app = NoahCodeApp(host, TextualUI())

    async with app.run_test() as pilot:
        await pilot.press("ctrl+g")
        await pilot.pause()
        assert isinstance(app.screen, FilteredPicker)
        picker = app.screen
        search = picker.query_one("#picker-filter")
        search.value = "review"
        await pilot.pause()

        assert [row[1] for row in picker._filtered] == ["$portable-review"]
        await pilot.press("enter")
        await pilot.pause()

        assert app.query_one("#composer").text == "$portable-review "


@pytest.mark.asyncio
async def test_exact_skills_command_opens_picker_instead_of_printing_chat(tmp_path: Path) -> None:
    host = _fake_host(tmp_path)
    app = NoahCodeApp(host, TextualUI())

    async with app.run_test() as pilot:
        composer = app.query_one("#composer")
        composer.text = "/skills"
        await pilot.pause()
        app.close_suggestions()
        await pilot.press("enter")
        await pilot.pause()

        assert isinstance(app.screen, FilteredPicker)
        host.handle_line.assert_not_awaited()


@pytest.mark.asyncio
async def test_mcp_has_dedicated_searchable_connection_picker(tmp_path: Path) -> None:
    host = _fake_host(tmp_path)
    host.list_mcp_infos.return_value = [
        SimpleNamespace(
            name="github",
            transport="streamable-http",
            target="https://example.com/mcp",
            source=str(tmp_path / ".mcp.json"),
        )
    ]
    app = NoahCodeApp(host, TextualUI())

    async with app.run_test() as pilot:
        app.action_mcp()
        await pilot.pause()
        assert isinstance(app.screen, FilteredPicker)
        picker = app.screen
        search = picker.query_one("#picker-filter")
        search.value = "github"
        await pilot.pause()

        assert [row[1] for row in picker._filtered] == ["github"]


@pytest.mark.asyncio
async def test_providers_have_searchable_secret_free_setup(tmp_path: Path, monkeypatch) -> None:
    from noah_code.provider_discovery import ModelDiscoveryResult, ModelInfo

    discovery = AsyncMock(return_value=ModelDiscoveryResult(
        (ModelInfo("example-model", "Reported by endpoint"),), "endpoint", "Live model list"
    ))
    monkeypatch.setattr("noah_code.provider_discovery.discover_models", discovery)
    host = _fake_host(tmp_path)
    host.list_provider_infos.return_value = [
        SimpleNamespace(
            key="openai",
            label="OpenAI",
            description="OpenAI API models",
            model_hint="openai/MODEL_NAME",
            credential_hint="OPENAI_API_KEY",
            configured=True,
            active=False,
        ),
        SimpleNamespace(
            key="anthropic",
            label="Anthropic Claude",
            description="Claude API models",
            model_hint="anthropic/MODEL_NAME",
            credential_hint="ANTHROPIC_API_KEY",
            configured=False,
            active=False,
        ),
    ]
    app = NoahCodeApp(host, TextualUI())

    async with app.run_test() as pilot:
        app.action_providers()
        await pilot.pause()
        assert isinstance(app.screen, FilteredPicker)
        picker = app.screen
        picker.query_one("#picker-filter").value = "openai"
        await pilot.pause()
        assert [row[1] for row in picker._filtered][:2] == [
            "OpenAI",
            "+ Custom OpenAI-compatible",
        ]

        await pilot.press("enter")
        await pilot.pause()
        assert isinstance(app.screen, FilteredPicker)
        app.screen.query_one("#picker-filter").value = "example-model"
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        assert isinstance(app.screen, FilteredPicker)
        await pilot.press("enter")
        for _ in range(20):
            if host.configure_provider.await_count:
                break
            await pilot.pause()

        host.configure_provider.assert_awaited_once_with(
            "openai", "example-model", reasoning_effort="default"
        )
        discovery.assert_awaited_once_with("openai", base_url=None, api_key_env=None)


@pytest.mark.asyncio
async def test_exact_model_command_runs_masked_provider_key_model_setup(tmp_path: Path, monkeypatch) -> None:
    from noah_code.provider_discovery import ModelDiscoveryResult, ModelInfo

    monkeypatch.setattr("noah_code.provider_discovery.discover_models", AsyncMock(
        return_value=ModelDiscoveryResult(
            (ModelInfo("listed-model", "Bundled catalog"),), "catalog", "Account access not checked"
        )
    ))
    host = _fake_host(tmp_path)
    host.list_provider_infos.return_value = [
        SimpleNamespace(
            key="openai",
            label="OpenAI",
            description="OpenAI API models",
            model_hint="openai/MODEL_NAME",
            credential_hint="OPENAI_API_KEY",
            configured=False,
            active=False,
        )
    ]
    host.set_provider_api_key.return_value = SimpleNamespace(
        message="OPENAI_API_KEY saved in ~/.local/share/noah-code/auth.json"
    )
    app = NoahCodeApp(host, TextualUI())

    async with app.run_test() as pilot:
        from noah_code.ui.model_picker import QuickModelPickerModal

        composer = app.query_one("#composer")
        composer.text = "/model"
        await pilot.pause()
        app.close_suggestions()
        await pilot.press("enter")
        await pilot.pause()

        # /model opens the streamlined quick picker; jump into the on-demand provider wizard.
        assert isinstance(app.screen, QuickModelPickerModal)
        app.screen.query_one("#model-picker-filter", Input).value = "Configure provider"
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()

        assert isinstance(app.screen, FilteredPicker)
        assert "1 OF 4" in app.screen.query_one("#picker-title").render().plain
        await pilot.press("enter")
        await pilot.pause()

        key_input = app.screen.query_one("#prompt-input")
        assert key_input.password is True
        key_input.value = "never-render-this-key"
        await pilot.press("enter")
        for _ in range(20):
            if host.set_provider_api_key.await_count:
                break
            await pilot.pause()

        assert isinstance(app.screen, FilteredPicker)
        app.screen.query_one("#picker-filter").value = "manually"
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        model_input = app.screen.query_one("#prompt-input")
        assert model_input.password is False
        model_input.value = "example-model"
        await pilot.press("enter")
        await pilot.pause()
        assert isinstance(app.screen, FilteredPicker)
        assert "REASONING" in app.screen.query_one("#picker-title").render().plain
        for _ in range(5):
            await pilot.press("down")
        await pilot.press("enter")
        for _ in range(20):
            if host.configure_provider.await_count:
                break
            await pilot.pause()

        host.set_provider_api_key.assert_awaited_once_with("openai", "never-render-this-key")
        host.configure_provider.assert_awaited_once_with(
            "openai", "example-model", reasoning_effort="high"
        )
        assert "never-render-this-key" not in _log_text(app.query_one("#conversation"))


@pytest.mark.asyncio
async def test_exact_reasoning_command_opens_picker_and_switches_effort(tmp_path: Path) -> None:
    host = _fake_host(tmp_path)
    app = NoahCodeApp(host, TextualUI())

    async with app.run_test() as pilot:
        composer = app.query_one("#composer")
        composer.text = "/reasoning"
        await pilot.pause()
        app.close_suggestions()
        await pilot.press("enter")
        await pilot.pause()

        assert isinstance(app.screen, FilteredPicker)
        for _ in range(3):
            await pilot.press("down")
        await pilot.press("enter")
        for _ in range(20):
            if host.handle_line.await_count:
                break
            await pilot.pause()

        host.handle_line.assert_awaited_once_with("/reasoning low")


@pytest.mark.asyncio
async def test_model_and_reasoning_shortcuts_preserve_composer_draft(tmp_path: Path) -> None:
    app = NoahCodeApp(_fake_host(tmp_path), TextualUI())
    async with app.run_test() as pilot:
        from noah_code.ui.model_picker import QuickModelPickerModal

        composer = app.query_one("#composer")
        composer.text = "Keep this draft"

        await pilot.press("ctrl+l")
        await pilot.pause()
        assert isinstance(app.screen, QuickModelPickerModal)
        assert "SWITCH MODEL" in app.screen.query_one("#model-picker-title").render().plain
        model_picker = app.screen
        await pilot.press("ctrl+l")
        assert app.screen is model_picker
        await pilot.press("escape")
        await pilot.pause()
        assert composer.text == "Keep this draft"

        await pilot.press("alt+e")
        await pilot.pause()
        assert isinstance(app.screen, FilteredPicker)
        assert "REASONING EFFORT" in app.screen.query_one("#picker-title").render().plain
        await pilot.press("escape")
        await pilot.pause()
        assert composer.text == "Keep this draft"


@pytest.mark.asyncio
async def test_setup_shortcuts_explain_unavailable_states(tmp_path: Path) -> None:
    ui = TextualUI()
    app = NoahCodeApp(_fake_host(tmp_path), ui)
    async with app.run_test() as pilot:
        ui.set_busy(True)
        await pilot.press("ctrl+l")
        await pilot.pause()

        assert not isinstance(app.screen, FilteredPicker)
        notice = _rendered_text(app.query_one("#notice-banner").content)
        assert "Finish or cancel the active turn" in notice

        await pilot.press("alt+e")
        await pilot.pause()
        assert "before changing reasoning effort" in app._last_notice_detail

        ui.set_busy(False)
        app._agent_ready = False
        await pilot.press("alt+e")
        await pilot.pause()
        notice = _rendered_text(app.query_one("#notice-banner").content)
        assert "Choose a model" in notice


@pytest.mark.asyncio
async def test_model_setup_recovers_a_missing_credential_startup_failure(
    tmp_path: Path, monkeypatch
) -> None:
    from noah_code.provider_discovery import ModelDiscoveryResult

    monkeypatch.setattr(
        "noah_code.provider_discovery.discover_models",
        AsyncMock(return_value=ModelDiscoveryResult((), "unavailable", "Enter a model manually")),
    )
    host = _fake_host(tmp_path)
    host._agent = None
    host.list_provider_infos.return_value = [
        SimpleNamespace(
            key="openai",
            label="OpenAI",
            description="OpenAI API models",
            model_hint="openai/MODEL_NAME",
            credential_hint="OPENAI_API_KEY",
            configured=False,
            active=False,
        )
    ]
    host.set_provider_api_key.return_value = SimpleNamespace(message="credential saved")
    attempts = 0

    async def _start():
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise ValueError("OPENAI_API_KEY is missing")
        host._agent = MagicMock(mode="build")
        host.agent.mode = "build"
        return host.meta

    host.start = AsyncMock(side_effect=_start)
    app = NoahCodeApp(host, TextualUI())

    async with app.run_test() as pilot:
        from noah_code.ui.model_picker import QuickModelPickerModal

        for _ in range(20):
            if app._agent_state == AgentDisplayState.ERROR:
                break
            await pilot.pause()
        banner = app.query_one("#notice-banner")
        assert banner.styles.display == "block"
        assert "open /model" in _rendered_text(banner.content).lower()
        assert app.query_one("#welcome").styles.display == "block"

        composer = app.query_one("#composer")
        composer.text = "/model"
        await pilot.pause()
        app.close_suggestions()
        await pilot.press("enter")
        for _ in range(20):
            if isinstance(app.screen, QuickModelPickerModal):
                break
            await pilot.pause()
        assert isinstance(app.screen, QuickModelPickerModal)

        app.screen.query_one("#model-picker-filter", Input).value = "openai gpt-5.3-codex"
        await pilot.pause()
        await pilot.press("enter")
        for _ in range(20):
            if isinstance(app.screen, TextPromptModal):
                break
            await pilot.pause()
        assert isinstance(app.screen, TextPromptModal)
        app.screen.query_one("#prompt-input").value = "replacement-key"
        await pilot.press("enter")

        for _ in range(40):
            if app._agent_ready:
                break
            await pilot.pause()
        assert app._agent_ready is True
        host.set_provider_api_key.assert_awaited_once_with("openai", "replacement-key")
        host.configure_provider.assert_awaited_once_with(
            "openai",
            "gpt-5.3-codex",
            reasoning_effort="default",
        )
        assert host.start.await_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("size", "wide", "compact"),
    [
        ((80, 24), False, True),
        ((109, 30), False, False),
        ((110, 30), False, False),
        ((128, 30), True, False),
        ((140, 40), True, False),
    ],
)
async def test_adaptive_layout_breakpoints(
    tmp_path: Path,
    size: tuple[int, int],
    wide: bool,
    compact: bool,
) -> None:
    app = NoahCodeApp(_fake_host(tmp_path), TextualUI())
    async with app.run_test(size=size) as pilot:
        assert not app.query_one("#context-rail").display
        app._append_entry(textual_app_module.TranscriptEntry("YOU", "Review this change"))
        await pilot.pause()
        assert app.screen.has_class("wide") is wide
        assert app.screen.has_class("compact") is compact
        expected = "block" if wide else "none"
        assert app.query_one("#context-rail").styles.display == expected


@pytest.mark.asyncio
async def test_context_rail_is_keyboard_scrollable(tmp_path: Path) -> None:
    host = _fake_host(tmp_path)
    host.agent.todos.list_todos.return_value = [
        SimpleNamespace(status="open", title=f"Task {index}") for index in range(8)
    ]
    host.work_snapshot.return_value = {
        "agents": [{"state": "running", "agent": "reviewer"}],
        "jobs": [{"state": "running", "name": "tests"}],
    }
    app = NoahCodeApp(host, TextualUI())
    async with app.run_test(size=(140, 24)) as pilot:
        rail = app.query_one("#context-rail")
        assert rail.max_scroll_y > 0

        await pilot.press("shift+f7")
        assert app.focused is rail
        await pilot.press("end")
        await pilot.pause()
        assert rail.is_vertical_scroll_end

        await pilot.press("shift+f7")
        assert app.focused is app.query_one("#composer")


def test_completed_activity_label_keeps_file_paths() -> None:
    assert _completed_activity_label("Read src/parser.py", failed=False) == "✓ Read src/parser.py"
    assert (
        _completed_activity_label("Reading src/parser.py", failed=False) == "✓ Read src/parser.py"
    )
    assert _completed_activity_label("Write src/parser.py", failed=False) == "✓ Write src/parser.py"
    assert (
        _completed_activity_label("Reading src/a.py · Writing src/b.py", failed=False)
        == "✓ Read src/a.py · Write src/b.py"
    )
    assert _completed_activity_label("Inspecting repository", failed=False) == "✓ Inspect"
    assert _completed_activity_label("Bash pytest -q", failed=False) == "✓ Bash pytest -q"
    assert _completed_activity_label("Think", failed=False) is None
    assert _completed_activity_label("Preparing", failed=False) is None
    assert _completed_activity_label("Read src/parser.py", failed=True) == (
        "✗ Read src/parser.py · failed · F2 details"
    )


def test_consecutive_file_activity_compacts_into_one_line() -> None:
    assert (
        _coalesce_activity_text("✓ Read src/a.py", "✓ Read src/b.py") == "✓ Read src/a.py, src/b.py"
    )
    assert (
        _coalesce_activity_text("✓ Read src/a.py, src/b.py", "✓ Read src/c.py")
        == "✓ Read src/a.py, src/b.py +1"
    )
    assert _coalesce_activity_text("✓ Read src/a.py", "✓ Write src/b.py") is None
    assert (
        _coalesce_activity_text("✓ Wrote src/a.py", "✓ Write src/b.py")
        == "✓ Write src/a.py, src/b.py"
    )


@pytest.mark.asyncio
async def test_activity_streams_live_then_compacts(tmp_path: Path) -> None:
    host = _fake_host(tmp_path)
    ui = TextualUI()
    app = NoahCodeApp(host, ui)
    async with app.run_test() as pilot:
        ui.render(
            HostEvent(
                HostEventKind.TOOL_START,
                "Bash pytest -q",
                meta={"activity_id": "tool-1", "tool": "execute_python"},
            )
        )
        ui.render(
            HostEvent(
                HostEventKind.SHELL_CHUNK,
                "one\ntwo\n",
                meta={"activity_id": "tool-1", "stream": "stdout"},
            )
        )
        ui.render(
            HostEvent(
                HostEventKind.TOOL_FINISH,
                "code cell complete",
                meta={"activity_id": "tool-1", "result_status": "complete"},
            )
        )
        await pilot.pause(0.08)

        assert app.query_one("#live-activity").styles.display == "none"
        assert len(app._activity_history) == 1
        assert app._activity_history[0].output == "one\ntwo\n"
        assert app._timeline_history[0].tool == "validation"
        transcript = _log_text(app.query_one("#conversation"))
        assert "✓ Bash pytest -q" in transcript
        assert "execute_python" not in transcript
        assert "2 lines" not in transcript

        await pilot.press("f2")
        await pilot.pause()
        assert isinstance(app.screen, ActivityHistoryScreen)
        assert "one" in _log_text(app.screen.query_one("#activity-detail"))


@pytest.mark.asyncio
async def test_file_activity_is_visible_live_then_compacts_together(tmp_path: Path) -> None:
    host = _fake_host(tmp_path)
    ui = TextualUI()
    app = NoahCodeApp(host, ui)
    async with app.run_test() as pilot:
        ui.render(
            HostEvent(
                HostEventKind.TOOL_START,
                "Reading src/a.py",
                meta={"activity_id": "read-1", "tool": "execute_python"},
            )
        )
        await pilot.pause()
        live = app.query_one("#live-activity")
        assert live.styles.display == "none"
        assert app.query_one("#working-banner").styles.display == "block"
        assert "src/a.py" in _rendered_text(app.query_one("#working-status").content)

        ui.render(
            HostEvent(
                HostEventKind.TOOL_FINISH,
                "complete",
                meta={"activity_id": "read-1", "result_status": "complete"},
            )
        )
        ui.render(
            HostEvent(
                HostEventKind.TOOL_START,
                "Reading src/b.py",
                meta={"activity_id": "read-2", "tool": "execute_python"},
            )
        )
        ui.render(
            HostEvent(
                HostEventKind.TOOL_FINISH,
                "complete",
                meta={"activity_id": "read-2", "result_status": "complete"},
            )
        )
        await pilot.pause()

        transcript = _log_text(app.query_one("#conversation"))
        assert "✓ Read src/a.py, src/b.py" in transcript
        assert transcript.count("✓ Read") == 1
        assert live.styles.display == "none"


@pytest.mark.asyncio
async def test_live_tool_output_stays_compact_until_expanded(tmp_path: Path) -> None:
    ui = TextualUI()
    app = NoahCodeApp(_fake_host(tmp_path), ui)
    async with app.run_test(size=(120, 30)) as pilot:
        ui.render(
            HostEvent(
                HostEventKind.TOOL_START,
                "Bash pytest -q",
                meta={"activity_id": "tool-1", "tool": "execute_python"},
            )
        )
        ui.render(
            HostEvent(
                HostEventKind.SHELL_CHUNK,
                "one\ntwo\nthree\nfour\nfive\n",
                meta={"activity_id": "tool-1", "stream": "stdout"},
            )
        )
        # Stream output flushes on a separate timer after host events drain.
        output = app.query_one("#activity-output")
        async with asyncio.timeout(5):
            while "five" not in _log_text(output):
                await pilot.pause()

        assert output.size.height == 2
        assert "Ctrl+T expand" in _rendered_text(app.query_one("#activity-title").content)

        await pilot.press("ctrl+t")
        await pilot.pause()

        assert output.size.height == 5
        assert "Ctrl+T collapse" in _rendered_text(app.query_one("#activity-title").content)

        title = app.query_one("#activity-title")
        offset = title.content_region.offset - title.region.offset
        await pilot.click(title, offset=(offset.x + title.content.plain.index("Ctrl+T"), offset.y))
        await pilot.pause()
        assert output.size.height == 2
        assert output.is_vertical_scroll_end


@pytest.mark.asyncio
async def test_event_burst_uses_one_drain_and_bounded_writes(tmp_path: Path, monkeypatch) -> None:
    host = _fake_host(tmp_path)
    ui = TextualUI()
    app = NoahCodeApp(host, ui)
    async with app.run_test() as pilot:
        output = app.query_one("#activity-output")
        wrapped_write = MagicMock(wraps=output.write)
        monkeypatch.setattr(output, "write", wrapped_write)

        for index in range(2_000):
            ui.render(
                HostEvent(
                    HostEventKind.SHELL_CHUNK,
                    f"chunk {index}\n",
                    meta={"stream": "stdout"},
                )
            )
        assert ui._event_pending is True
        assert len(ui._events) == 2_000

        await pilot.pause(0.1)

        assert ui._event_pending is False
        assert not ui._events
        assert wrapped_write.call_count <= 2


@pytest.mark.asyncio
async def test_transcript_treats_rich_markup_as_text(tmp_path: Path) -> None:
    host = _fake_host(tmp_path)
    ui = TextualUI()
    app = NoahCodeApp(host, ui)
    async with app.run_test() as pilot:
        composer = app.query_one("#composer")
        composer.text = "[bold red]not markup[/]"
        await pilot.press("enter")
        await pilot.pause()
        assert "[bold red]not markup[/]" in _log_text(app.query_one("#conversation"))


@pytest.mark.asyncio
async def test_scrolled_transcript_counts_new_output_until_end(tmp_path: Path) -> None:
    host = _fake_host(tmp_path)
    ui = TextualUI()
    app = NoahCodeApp(host, ui)
    async with app.run_test(size=(80, 20)) as pilot:
        for index in range(60):
            ui.render(HostEvent(HostEventKind.MESSAGE, f"message {index}"))
        await pilot.pause()
        log = app.query_one("#conversation")
        assert app._unread_count == 0

        log.scroll_home(animate=False)
        await pilot.pause()
        ui.render(HostEvent(HostEventKind.MESSAGE, "new while reading"))
        await pilot.pause()

        assert app._unread_count == 1
        assert log.is_vertical_scroll_end is False
        await pilot.press("ctrl+]")
        await pilot.pause()
        assert app._unread_count == 0
        assert log.is_vertical_scroll_end is True


@pytest.mark.asyncio
async def test_coalesced_activity_preserves_transcript_scroll_position(tmp_path: Path) -> None:
    host = _fake_host(tmp_path)
    app = NoahCodeApp(host, TextualUI())
    async with app.run_test(size=(80, 20)) as pilot:
        for index in range(40):
            app.ui.render(HostEvent(HostEventKind.MESSAGE, f"message {index}"))
        await pilot.pause()
        app._append_entry(textual_app_module.TranscriptEntry("ACTIVITY", "✓ Read a.py"))
        await pilot.pause()
        log = app.query_one("#conversation")
        log.scroll_home(animate=False)
        await pilot.pause()
        app._append_entry(textual_app_module.TranscriptEntry("ACTIVITY", "✓ Read b.py"))
        await pilot.pause()
        assert not log.is_vertical_scroll_end
        assert log.scroll_y == 0
        assert app._unread_count == 1
        assert app._transcript_entries[-1].text == "✓ Read a.py, b.py"


@pytest.mark.asyncio
async def test_session_switch_clears_previous_activity_and_error_state(tmp_path: Path) -> None:
    host = _fake_host(tmp_path)
    app = NoahCodeApp(host, TextualUI())
    async with app.run_test() as pilot:
        app._process_host_event(HostEvent(HostEventKind.TOOL_START, "Run old task"))
        app._queue_activity_output(HostEvent(HostEventKind.SHELL_CHUNK, "old output"))
        app._unread_count = 5
        app._checkpoint_pending = True
        app._set_agent_state(AgentDisplayState.ERROR, "old failure")
        host.meta.session_id = "another-session"
        app._session_changed()
        await pilot.pause()
        assert app._agent_state == AgentDisplayState.READY
        assert not app._activities
        assert not app._activity_history
        assert not app._timeline_history
        assert not app._stream_fragments
        assert app._active_activity_id is None
        assert app._unread_count == 0
        assert not app._checkpoint_pending
        assert app.query_one("#live-activity").styles.display == "none"
        assert not _log_text(app.query_one("#activity-output"))


@pytest.mark.asyncio
async def test_conversation_history_loads_persisted_events(tmp_path: Path) -> None:
    host = _fake_host(tmp_path)
    host.load_history_page.return_value = [
        SessionEventRecord(1, "event-1", "Task", {"prompt": "prior question"}),
        SessionEventRecord(2, "event-2", "Message", {"content": "prior answer"}),
    ]
    app = NoahCodeApp(host, TextualUI())
    async with app.run_test() as pilot:
        await pilot.pause()
        transcript = _log_text(app.query_one("#conversation"))
        assert "prior question" in transcript
        assert "prior answer" in transcript

        await pilot.press("f3")
        await pilot.pause()
        assert isinstance(app.screen, ConversationHistoryScreen)


@pytest.mark.asyncio
async def test_prompt_history_search_recalls_text_without_losing_draft_on_cancel(
    tmp_path: Path,
) -> None:
    host = _fake_host(tmp_path)
    prompt = (
        "Plan the database migration with compatibility checks, staged rollout, "
        "monitoring, and a searchable needle\nInclude rollback steps"
    )
    host.load_history_page.return_value = [
        SessionEventRecord(1, "event-1", "Task", {"prompt": "Older prompt"}),
        SessionEventRecord(2, "event-2", "Task", {"prompt": prompt}),
    ]
    app = NoahCodeApp(host, TextualUI())
    async with app.run_test() as pilot:
        await pilot.pause()
        composer = app.query_one("#composer")
        composer.text = "Current unfinished draft"

        await pilot.press("ctrl+r")
        await pilot.pause()
        assert isinstance(app.screen, FilteredPicker)
        assert "PROMPT HISTORY" in app.screen.query_one("#picker-title").render().plain
        await pilot.press("escape")
        await pilot.pause()
        assert composer.text == "Current unfinished draft"

        await pilot.press("ctrl+r")
        await pilot.pause()
        app.screen.query_one("#picker-filter", Input).value = "searchable needle"
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()

        assert composer.text == prompt
        assert composer.cursor_location == composer.document.end
        host.handle_line.assert_not_awaited()


@pytest.mark.asyncio
async def test_approval_modal_reject_is_safe_default(tmp_path: Path) -> None:
    decision = PermissionDecision(
        category="edit",
        target="[bold]a.py[/bold]",
        action="ask",
        matching_rule=None,
        reason="needs approval",
        remember_pattern="*.py",
    )
    request = ApprovalRequest(id="req-1", decision=decision, created_at=0.0, future=MagicMock())
    host = _fake_host(tmp_path)
    ui = TextualUI()
    app = NoahCodeApp(host, ui)
    result_box: list[ApprovalChoice] = []

    async with app.run_test() as pilot:

        async def _ask() -> None:
            result_box.append(await app.push_screen_wait(ApprovalModal(request)))

        app.run_worker(_ask)
        await pilot.pause()
        assert app.screen.focused is app.screen.query_one("#reject")
        body = _rendered_text(app.screen.query_one("#approval-body").content)
        assert "[bold]a.py[/bold]" in body
        await pilot.press("1")
        for _ in range(40):
            if result_box:
                break
            await pilot.pause()
        assert result_box == [ApprovalChoice.ONCE]


@pytest.mark.asyncio
async def test_question_modal_other_collects_free_text_answer(tmp_path: Path) -> None:
    host = _fake_host(tmp_path)
    ui = TextualUI()
    app = NoahCodeApp(host, ui)
    prompt = QuestionPrompt(
        header="Approach",
        prompt="Which approach should fix [bold]literal[/]?",
        options=("safe", "fast"),
    )
    result_box: list[QuestionAnswer] = []

    async with app.run_test() as pilot:

        async def _ask() -> None:
            result_box.append(await app.request_questions([prompt]))

        app.run_worker(_ask)
        await pilot.pause()
        assert isinstance(app.screen, QuestionModal)
        assert app.screen.styles.align_horizontal == "center"
        assert app.screen.styles.align_vertical == "middle"
        assert "[bold]literal[/]" in _rendered_text(
            app.screen.query_one("#approval-body").content
        )

        # "Other" chains a free-text prompt instead of submitting "other".
        await pilot.press("0")
        await pilot.pause()
        assert isinstance(app.screen, TextPromptModal)

        app.screen.query_one("#prompt-input", Input).value = "custom plan"
        await pilot.press("enter")
        for _ in range(40):
            if result_box:
                break
            await pilot.pause()
        assert result_box == [QuestionAnswer(selections=[], custom="custom plan")]


@pytest.mark.asyncio
async def test_question_modal_other_escape_returns_to_choices(tmp_path: Path) -> None:
    host = _fake_host(tmp_path)
    ui = TextualUI()
    app = NoahCodeApp(host, ui)
    prompt = QuestionPrompt(
        header="Approach",
        prompt="Which approach should the fix take?",
        options=("safe", "fast"),
    )
    result_box: list[QuestionAnswer] = []

    async with app.run_test() as pilot:

        async def _ask() -> None:
            result_box.append(await app.request_questions([prompt]))

        app.run_worker(_ask)
        await pilot.pause()
        await pilot.press("0")
        await pilot.pause()
        assert isinstance(app.screen, TextPromptModal)

        # Cancelling the free-text prompt goes back to the option list.
        await pilot.press("escape")
        await pilot.pause()
        assert isinstance(app.screen, QuestionModal)

        await pilot.press("down", "enter")
        for _ in range(40):
            if result_box:
                break
            await pilot.pause()
        assert result_box == [QuestionAnswer(selections=["fast"], custom="")]


@pytest.mark.asyncio
async def test_reasoning_attaches_to_activity_title_without_duplicate_banner(
    tmp_path: Path,
) -> None:
    host = _fake_host(tmp_path)
    host.config.ui.show_reasoning = False
    ui = TextualUI()
    app = NoahCodeApp(host, ui)
    async with app.run_test() as pilot:
        ui.set_busy(True)
        ui.render(
            HostEvent(
                HostEventKind.TOOL_START,
                "Reading src/a.py",
                meta={"activity_id": "read-1", "tool": "execute_python"},
            )
        )
        await pilot.pause()
        ui.render(HostEvent(HostEventKind.REASONING, "Check the export path first"))
        await pilot.pause()

        record = app._activities["read-1"]
        assert "export path" in record.thought
        assert app._last_thought == "Check the export path first"
        assert app.query_one("#working-banner").styles.display == "block"
        status_text = _rendered_text(app.query_one("#working-status").content)
        assert "↳ Check the export path first" in status_text
        assert app.query_one("#live-activity").styles.display == "none"
        # The status stays in one place as output arrives.
        ui.render(
            HostEvent(
                HostEventKind.SHELL_CHUNK,
                "output line\n",
                meta={"activity_id": "read-1", "stream": "stdout"},
            )
        )
        await pilot.pause()
        title = _rendered_text(app.query_one("#activity-title").content)
        assert "↳ Check the export path first" in _working_banner_text(app)
        assert "Check the export path first" not in title
        # Reasoning stays out of the transcript when show_reasoning is off.
        transcript = _log_text(app.query_one("#conversation"))
        assert "Thinking:" not in transcript


@pytest.mark.asyncio
async def test_activity_inspector_expands_thought_and_action_sections(tmp_path: Path) -> None:
    host = _fake_host(tmp_path)
    ui = TextualUI()
    app = NoahCodeApp(host, ui)
    async with app.run_test() as pilot:
        ui.render(
            HostEvent(
                HostEventKind.TOOL_START,
                "Reading src/a.py",
                meta={
                    "activity_id": "read-1",
                    "tool": "execute_python",
                    "detail": "text = await self.ws.read('src/a.py')",
                },
            )
        )
        ui.render(
            HostEvent(
                HostEventKind.REASONING,
                "Confirm the module exports before editing",
            )
        )
        ui.render(
            HostEvent(
                HostEventKind.TOOL_FINISH,
                "complete",
                meta={"activity_id": "read-1", "result_status": "complete"},
            )
        )
        await pilot.pause(0.08)

        await pilot.press("f2")
        await pilot.pause()
        inspector = app.screen
        detail_text = _log_text(inspector.query_one("#activity-detail"))
        # Thought and action start collapsed with previews; output starts open.
        assert "▶ THOUGHT" in detail_text
        assert "▶ ACTION" in detail_text
        assert "▼ OUTPUT" in detail_text

        await pilot.press("t")
        await pilot.pause()
        expanded = _log_text(inspector.query_one("#activity-detail"))
        assert "▼ THOUGHT" in expanded
        assert "Confirm the module exports" in expanded

        await pilot.press("a")
        await pilot.pause()
        expanded = _log_text(inspector.query_one("#activity-detail"))
        assert "▼ ACTION" in expanded
        assert "ws.read('src/a.py')" in expanded

        await pilot.press("escape")
        await pilot.pause()


@pytest.mark.asyncio
async def test_session_actions_are_refused_while_turn_is_busy(tmp_path: Path) -> None:
    from unittest.mock import AsyncMock

    host = _fake_host(tmp_path)
    host.start_new_session = AsyncMock(side_effect=AssertionError("must not switch"))
    ui = TextualUI()
    app = NoahCodeApp(host, ui)
    async with app.run_test() as pilot:
        ui.set_busy(True)
        await pilot.pause()
        await pilot.press("ctrl+n")
        await pilot.pause()
        host.start_new_session.assert_not_called()
        assert "cancel it" in _log_text(app.query_one("#conversation"))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("query", "invocation"),
    [("/help", "/help"), ("/hel", "/help"), ("/mode p", "/mode plan")],
)
async def test_enter_on_command_submits_selected_match_once(
    tmp_path: Path,
    query: str,
    invocation: str,
) -> None:
    host = _fake_host(tmp_path)
    ui = TextualUI()
    app = NoahCodeApp(host, ui)
    async with app.run_test() as pilot:
        composer = app.query_one("#composer")

        composer.text = query
        await pilot.pause()
        assert app.suggestions_open
        await pilot.press("enter")
        for _ in range(40):
            if host.handle_line.await_count:
                break
            await pilot.pause()
        host.handle_line.assert_awaited_once_with(invocation)
        assert not app.suggestions_open
        assert composer.text == ""


@pytest.mark.asyncio
async def test_enter_on_fully_typed_option_submits_without_second_press(tmp_path: Path) -> None:
    host = _fake_host(tmp_path)
    ui = TextualUI()
    app = NoahCodeApp(host, ui)
    async with app.run_test() as pilot:
        composer = app.query_one("#composer")
        composer.text = "/mode plan"
        await pilot.pause()
        assert app._suggestion_matches[app._suggestion_index].invocation == "/mode plan"

        await pilot.press("enter")
        for _ in range(40):
            if host.handle_line.await_count:
                break
            await pilot.pause()
        host.handle_line.assert_awaited_once_with("/mode plan")


@pytest.mark.asyncio
@pytest.mark.parametrize("command", ["/config model", "/deploy Prod"])
async def test_enter_with_args_beyond_placeholder_submits(tmp_path: Path, command: str) -> None:
    host = _fake_host(tmp_path)
    host._custom_commands = {
        "deploy": CustomCommand(
            "deploy", "Use /deploy prod to deploy production", "Deploy to $ARGUMENTS"
        ),
    }
    ui = TextualUI()
    app = NoahCodeApp(host, ui)
    async with app.run_test() as pilot:
        composer = app.query_one("#composer")
        composer.text = command
        await pilot.pause()
        assert app.suggestions_open
        await pilot.press("enter")
        for _ in range(40):
            if host.handle_line.await_count:
                break
            await pilot.pause()
        host.handle_line.assert_awaited_once_with(command)


@pytest.mark.asyncio
async def test_busy_enter_queues_follow_up_without_starting_a_turn(tmp_path: Path) -> None:
    host = _fake_host(tmp_path)
    ui = TextualUI()
    app = NoahCodeApp(host, ui)
    async with app.run_test() as pilot:
        ui.set_busy(True)
        composer = app.query_one("#composer")
        composer.text = "also run pytest"
        await pilot.press("enter")
        await pilot.pause()

        host.handle_line.assert_not_awaited()
        assert host.steer_queue.snapshot()["count"] == 1
        assert "queued · 1" in _rendered_text(app.query_one("#header").content)
        item = host.steer_queue.pop()
        assert item is not None and item.text == "also run pytest"
        assert "also run pytest" in _log_text(app.query_one("#conversation"))


@pytest.mark.asyncio
async def test_alt_up_recalls_newest_queued_prompt_with_attachments(tmp_path: Path) -> None:
    host = _fake_host(tmp_path)
    host.steer_queue.push("keep queued")
    host.steer_queue.push("edit this prompt", attach_paths=[tmp_path / "screen.png"])
    app = NoahCodeApp(host, TextualUI())
    async with app.run_test() as pilot:
        await pilot.press("alt+up")
        await pilot.pause()

        composer = app.query_one("#composer")
        assert composer.text == "edit this prompt"
        assert composer.cursor_location == composer.document.end
        assert [item.text for item in host.steer_queue.items()] == ["keep queued"]
        assert host.pending_attach_paths() == (tmp_path / "screen.png",)
        context = _rendered_text(app.query_one("#input-context").content)
        assert "screen.png" in context
        assert "keep queued" in context

        await pilot.press("alt+up")
        await pilot.pause()

        assert composer.text == "keep queued"
        assert not host.steer_queue.items()
        notice = _rendered_text(app.query_one("#notice-banner").content)
        assert "Draft saved" in notice
        await pilot.press("alt+z")
        assert composer.text == "edit this prompt"


@pytest.mark.asyncio
async def test_chrome_shows_queued_count(tmp_path: Path) -> None:
    host = _fake_host(tmp_path)
    ui = TextualUI()
    app = NoahCodeApp(host, ui)
    async with app.run_test(size=(120, 30)) as pilot:
        host.steer_queue.push("one")
        host.steer_queue.push("two")
        app.update_chrome(force=True)
        await pilot.pause()
        header = _rendered_text(app.query_one("#header").content)
        rail = _rendered_text(app.query_one("#context-rail-content").content)
        assert "queued · 2" in header
        assert "queued · 2" in rail


@pytest.mark.asyncio
async def test_approval_modal_does_not_queue_composer_text(tmp_path: Path) -> None:
    request = ApprovalRequest(
        id="req-1",
        decision=PermissionDecision(
            category="edit",
            target="a.py",
            action="ask",
            matching_rule=None,
            reason="needs approval",
            remember_pattern="a.py",
        ),
        created_at=0.0,
        future=MagicMock(),
    )
    host = _fake_host(tmp_path)
    ui = TextualUI()
    app = NoahCodeApp(host, ui)
    async with app.run_test() as pilot:
        ui.set_busy(True)
        app.run_worker(app.push_screen_wait(ApprovalModal(request)))
        await pilot.pause()
        composer = app.query_one("#composer")
        composer.text = "do not queue this"
        app.action_submit()
        await pilot.pause()
        assert len(host.steer_queue) == 0
        assert composer.text == "do not queue this"
        host.handle_line.assert_not_awaited()


@pytest.mark.asyncio
async def test_tokens_slash_runs_while_busy(tmp_path: Path) -> None:
    host = _fake_host(tmp_path)
    ui = TextualUI()
    app = NoahCodeApp(host, ui)
    async with app.run_test() as pilot:
        ui.set_busy(True)
        composer = app.query_one("#composer")
        composer.text = "/tokens"
        await pilot.press("enter")
        for _ in range(40):
            if host.handle_line.await_count:
                break
            await pilot.pause()
        host.handle_line.assert_awaited_once_with("/tokens")
        assert len(host.steer_queue) == 0


@pytest.mark.asyncio
async def test_undo_slash_is_blocked_while_busy(tmp_path: Path) -> None:
    host = _fake_host(tmp_path)
    ui = TextualUI()
    app = NoahCodeApp(host, ui)
    async with app.run_test() as pilot:
        ui.set_busy(True)
        composer = app.query_one("#composer")
        composer.text = "/undo"
        await pilot.press("enter")
        await pilot.pause()
        host.handle_line.assert_not_awaited()
        assert "blocked" in _log_text(app.query_one("#conversation"))
        assert len(host.steer_queue) == 0


@pytest.mark.asyncio
async def test_keyboard_help_is_searchable_and_contextual(tmp_path: Path) -> None:
    app = NoahCodeApp(_fake_host(tmp_path), TextualUI())
    async with app.run_test() as pilot:
        app.action_show_help()
        await pilot.pause()
        assert isinstance(app.screen, KeyboardHelpScreen)
        assert "COMPOSER" in app.screen.query_one("#picker-title").render().plain
        filter_input = app.screen.query_one("#picker-filter", Input)
        filter_input.value = "timeline"
        await pilot.pause()
        option_list = app.screen.query_one("#picker-list")
        assert "F2" in _rendered_text(option_list.get_option_at_index(0).prompt)


@pytest.mark.asyncio
async def test_tool_progress_shows_tool_aware_result_count(tmp_path: Path) -> None:
    ui = TextualUI()
    app = NoahCodeApp(_fake_host(tmp_path), ui)
    async with app.run_test() as pilot:
        ui.render(
            HostEvent(
                HostEventKind.TOOL_START,
                "Searching Python files",
                meta={"activity_id": "search-1", "tool": "grep"},
            )
        )
        ui.render(
            HostEvent(
                HostEventKind.SHELL_CHUNK,
                "a.py\nb.py\nc.py\n",
                meta={"activity_id": "search-1", "stream": "stdout"},
            )
        )
        await pilot.pause(0.08)
        assert "3 results" not in _rendered_text(app.query_one("#activity-title").content)
        assert "3 results" in _working_banner_text(app)


@pytest.mark.asyncio
async def test_timeline_records_retries_without_transcript_clutter(tmp_path: Path) -> None:
    ui = TextualUI()
    app = NoahCodeApp(_fake_host(tmp_path), ui)
    async with app.run_test() as pilot:
        ui.render(HostEvent(HostEventKind.STATUS, "provider retry 2 of 5"))
        await pilot.pause()
        assert "provider retry" not in _log_text(app.query_one("#conversation"))
        await pilot.press("f2")
        await pilot.pause()
        assert isinstance(app.screen, ActivityHistoryScreen)
        option_list = app.screen.query_one("#activity-list")
        assert "provider retry 2 of 5" in _rendered_text(
            option_list.get_option_at_index(0).prompt
        )


@pytest.mark.asyncio
async def test_context_visibility_lists_influencing_sources(tmp_path: Path) -> None:
    host = _fake_host(tmp_path)
    host.context_snapshot.return_value = [
        {
            "kind": "instruction",
            "label": "AGENTS.md",
            "detail": f"Repository instructions · {tmp_path / 'AGENTS.md'}",
        },
        {
            "kind": "attachment",
            "label": "trace.log",
            "detail": f"Attached in this session · {tmp_path / 'trace.log'}",
        },
    ]
    app = NoahCodeApp(host, TextualUI())
    async with app.run_test(size=(120, 30)) as pilot:
        app.action_context_visibility()
        await pilot.pause()
        assert isinstance(app.screen, ContextVisibilityScreen)
        option_list = app.screen.query_one("#context-list")
        listing = "\n".join(
            _rendered_text(option_list.get_option_at_index(index).prompt)
            for index in range(len(option_list.options))
        )
        assert "AGENTS.md" in listing
        assert "trace.log" in listing
        assert "Repository instructions" in _log_text(
            app.screen.query_one("#context-detail")
        )


@pytest.mark.asyncio
async def test_continue_opens_latest_ten_workspace_sessions(tmp_path: Path) -> None:
    host = _fake_host(tmp_path)
    now = time.time()
    host.list_session_metas.return_value = [
        SimpleNamespace(
            session_id=f"{index:012x}",
            title=f"Session {index}",
            mode="build",
            model="openai/test",
            worktree_name="",
            updated_at=now - index * 60,
        )
        for index in range(12)
    ]
    host.meta.session_id = host.list_session_metas.return_value[0].session_id
    app = NoahCodeApp(host, TextualUI())
    async with app.run_test() as pilot:
        composer = app.query_one("#composer")
        composer.text = "/continue"
        await pilot.press("enter")
        for _ in range(20):
            if isinstance(app.screen, FilteredPicker):
                break
            await pilot.pause()
        assert isinstance(app.screen, FilteredPicker)
        assert len(app.screen.query_one("#picker-list").options) == 10
        await pilot.press("down", "enter")
        for _ in range(20):
            if host.switch_session.await_count:
                break
            await pilot.pause()
        host.switch_session.assert_awaited_once_with(
            host.list_session_metas.return_value[1].session_id
        )


@pytest.mark.asyncio
async def test_daylight_theme_applies_cleanly(tmp_path: Path) -> None:
    assert "daylight" in THEMES
    assert NoahCodeConfig().ui.theme == "atom-one-dark"
    host = _fake_host(tmp_path)
    app = NoahCodeApp(host, TextualUI())
    async with app.run_test() as pilot:
        app.apply_theme("daylight")
        await pilot.pause()
        assert app.theme_palette.name == "daylight"
        assert app.query_one("#composer").theme == "daylight"


@pytest.mark.asyncio
async def test_markup_like_brackets_do_not_crash_banners_or_modals(tmp_path: Path) -> None:
    host = _fake_host(tmp_path)
    app = NoahCodeApp(host, TextualUI())
    async with app.run_test() as pilot:
        app._show_notice("Error in routes/[id]/page.tsx [/bad] [a=b]", kind="error")
        host.steer_queue.push("Fix regex [/bad] [a=b]")
        app._update_input_context()
        await pilot.pause()
        assert "[/bad]" in str(app.query_one("#notice-banner").render())

        modal = QuestionModal(QuestionPrompt("Header [/bad]", "Body [a=b]", ("opt",)))
        await app.push_screen(modal)
        await pilot.pause()
        assert "HEADER [/BAD]" in str(modal.query_one("#approval-title").render())
        modal.dismiss(None)
        await pilot.pause()

        confirm = ConfirmationModal("Title", "routes/[slug=1].tsx [/bad]", "Undo [now]")
        await app.push_screen(confirm)
        await pilot.pause()
        assert "[/bad]" in str(confirm.query_one("#confirmation-body").render())
        assert "[Esc]" in str(confirm.query_one("#confirmation-cancel").label)
        assert "[Y]" in str(confirm.query_one("#confirmation-accept").label)


@pytest.mark.asyncio
async def test_rapid_timeline_and_orphan_activities_keep_unique_ids_and_clean_up(
    tmp_path: Path,
) -> None:
    host = _fake_host(tmp_path)
    ui = TextualUI()
    app = NoahCodeApp(host, ui)
    async with app.run_test() as pilot:
        app._timeline_begin("One", "llm")
        app._timeline_begin("Two", "llm")
        ui.render(HostEvent(HostEventKind.TOOL_START, "first tool", meta={"tool": "execute_python"}))
        ui.render(HostEvent(HostEventKind.TOOL_START, "second tool", meta={"tool": "bash"}))
        await pilot.pause()
        ids = [record.activity_id for record in app._timeline_history]
        assert len(ids) == len(set(ids))

        await app.push_screen(ActivityHistoryScreen(list(app._timeline_history)))
        await pilot.pause()
        assert isinstance(app.screen, ActivityHistoryScreen)
        app.screen.dismiss(None)
        await pilot.pause()

        app._reset_transient_turn_widgets(state="error")
        await pilot.pause()
        assert app.query_one("#live-activity").styles.display == "none"
        assert app.query_one("#model-stream-preview").display is False


@pytest.mark.asyncio
async def test_ctrl_c_after_mouse_text_selected_copies_without_cancelling_turn(
    tmp_path: Path,
) -> None:
    host = _fake_host(tmp_path)
    ui = TextualUI()
    app = NoahCodeApp(host, ui)
    async with app.run_test() as pilot:
        ui.render(HostEvent(HostEventKind.MESSAGE, "important output"))
        await pilot.pause()
        ui.set_busy(True)
        app._turn_task = asyncio.current_task()

        transcript = app.query_one("#conversation")
        app.screen.selections = {transcript: SELECT_ALL}
        app.screen.post_message(events.TextSelected())
        await pilot.pause()
        assert app.screen.selections == {}

        await pilot.press("ctrl+c")
        await pilot.pause()
        host.cancel_active_turn.assert_not_called()
        assert "important output" in app.clipboard


@pytest.mark.asyncio
async def test_80x24_onboarding_and_question_modals_keep_controls_visible(tmp_path: Path) -> None:
    host = _fake_host(tmp_path)
    app = NoahCodeApp(host, TextualUI())
    async with app.run_test(size=(80, 24)) as pilot:
        onboarding = OnboardingScreen("openai/gpt-test", "Missing key")
        await app.push_screen(onboarding)
        await pilot.pause()
        buttons = onboarding.query_one("#onboarding-buttons")
        assert buttons.region.height > 0
        assert buttons.region.bottom <= 24
        onboarding.dismiss(False)
        await pilot.pause()

        long_prompt = "\n".join(f"Line {idx}: context detail" for idx in range(12))
        qmodal = QuestionModal(QuestionPrompt("Pick", long_prompt, ("Alpha", "Beta", "Gamma")))
        await app.push_screen(qmodal)
        await pilot.pause()
        qlist = qmodal.query_one("#question-list")
        assert qlist.region.height >= 3
        assert qlist.region.bottom <= 24


@pytest.mark.asyncio
async def test_trailing_space_closes_mention_suggestions_and_fuzzy_picker_and_copy_patch(
    tmp_path: Path,
) -> None:
    from noah_code.tools.git_tools import DiffFile, DiffReview

    (tmp_path / "app.py").write_text("x = 1\n")
    host = _fake_host(tmp_path)
    host.agent.lsp.document_symbols = AsyncMock(return_value="")
    host.diff_diagnostics = AsyncMock()
    app = NoahCodeApp(host, TextualUI())
    async with app.run_test() as pilot:
        composer = app.query_one("#composer")
        composer.text = "Explain @app "
        await pilot.pause()
        assert not app.suggestions_open
        await pilot.press("enter")
        await pilot.pause()
        host.handle_line.assert_awaited_once_with("Explain @app")

        picker = FilteredPicker(
            "Commands",
            [("/mcp", "MCP Servers", "Inspect configured MCP servers"), ("/help", "Help", "Show help")],
            "Enter run · Esc close",
        )
        await app.push_screen(picker)
        await pilot.pause()
        picker.query_one("#picker-filter", Input).value = "mcp srv"
        await pilot.pause()
        assert [row[0] for row in picker._filtered] == ["/mcp"]
        picker.dismiss(None)
        await pilot.pause()

        patch_text = "@@ -1 +1 @@\n-old\n+new\n"
        item = DiffFile("app.py", "unstaged", "modified", patch=patch_text, loaded=True)
        await app.push_screen(DiffReviewScreen(host, DiffReview([item])))
        await pilot.pause()
        await pilot.press("c")
        await pilot.pause()
        assert app.clipboard == patch_text
        assert "Copied patch for app.py" in str(app.screen.query_one("#diff-status").render())


def test_read_os_clipboard_image_macos_linux_and_pytest_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from noah_code.ui import clipboard as clipboard_mod

    png_payload = (
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
        b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x00IEND\xaeB`\x82"
    )

    monkeypatch.delenv("NOAH_TEST_OS_CLIPBOARD", raising=False)
    assert textual_app_module.read_os_clipboard_image(tmp_path) is None

    monkeypatch.setenv("NOAH_TEST_OS_CLIPBOARD", "1")
    monkeypatch.setattr(textual_app_module.sys, "platform", "darwin")

    # 1. macOS pngpaste fast path + 0600 mode + PNG header check.
    monkeypatch.setattr(
        textual_app_module.subprocess,
        "run",
        lambda cmd, **_kw: subprocess.CompletedProcess(cmd, 0, stdout=png_payload),
    )
    saved = textual_app_module.read_os_clipboard_image(tmp_path)
    assert saved is not None and saved.is_file()
    assert saved.name.startswith("noah-clipboard-") and saved.suffix == ".png"
    assert saved.read_bytes() == png_payload
    assert (saved.stat().st_mode & 0o777) == 0o600

    # 2. macOS osascript fallback when pngpaste is absent; rejects non-PNG data.
    def fake_osascript(cmd: list[str], **_kw: object) -> subprocess.CompletedProcess[bytes]:
        if cmd[0] == "pngpaste":
            raise FileNotFoundError("pngpaste")
        Path(cmd[-1]).write_bytes(png_payload)
        return subprocess.CompletedProcess(cmd, 0, stdout=b"")

    monkeypatch.setattr(textual_app_module.subprocess, "run", fake_osascript)
    saved_osa = textual_app_module.read_os_clipboard_image(tmp_path)
    assert saved_osa is not None and saved_osa.read_bytes() == png_payload

    def fake_bad_osascript(cmd: list[str], **_kw: object) -> subprocess.CompletedProcess[bytes]:
        if cmd[0] == "pngpaste":
            raise FileNotFoundError("pngpaste")
        Path(cmd[-1]).write_bytes(b"NOT-A-PNG")
        return subprocess.CompletedProcess(cmd, 0, stdout=b"")

    monkeypatch.setattr(textual_app_module.subprocess, "run", fake_bad_osascript)
    assert textual_app_module.read_os_clipboard_image(tmp_path) is None

    # 3. Linux wl-paste fallback to xclip with PNG magic verification.
    monkeypatch.setattr(textual_app_module.sys, "platform", "linux")
    monkeypatch.setattr(textual_app_module, "_running_in_wsl", lambda: False)
    seen_cmds: list[list[str]] = []

    def fake_linux(cmd: list[str], **_kw: object) -> subprocess.CompletedProcess[bytes]:
        seen_cmds.append(list(cmd))
        if cmd[0] == "wl-paste":
            return subprocess.CompletedProcess(cmd, 1, stdout=b"")
        return subprocess.CompletedProcess(cmd, 0, stdout=png_payload)

    monkeypatch.setattr(textual_app_module.subprocess, "run", fake_linux)
    saved_linux = textual_app_module.read_os_clipboard_image(tmp_path)
    assert saved_linux is not None and saved_linux.read_bytes() == png_payload
    assert seen_cmds[0][0] == "wl-paste" and seen_cmds[1][0] == "xclip"

    # 4. WSL prepends powershell.exe image export.
    wsl_cmds = clipboard_mod._clipboard_image_read_commands(running_in_wsl=lambda: True)
    assert wsl_cmds[0][0] == "powershell.exe"


@pytest.mark.asyncio
async def test_ctrl_v_attaches_binary_clipboard_image_when_text_clipboard_is_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clip_png = tmp_path / "noah-clipboard-demo.png"
    clip_png.write_bytes(b"\x89PNG\r\n\x1a\n")
    monkeypatch.setattr(textual_app_module, "read_os_clipboard", lambda: "")
    monkeypatch.setattr(textual_app_module, "read_os_clipboard_image", lambda: clip_png)

    host = _fake_host(tmp_path)
    app = NoahCodeApp(host, TextualUI())
    async with app.run_test() as pilot:
        composer = app.query_one("#composer")
        composer.focus()
        await pilot.press("ctrl+v")
        await pilot.pause()
        host.attach_context_path.assert_called_once_with(str(clip_png))
        notice = _rendered_text(app.query_one("#notice-banner").content)
        assert "Attached clipboard image" in notice


@pytest.mark.asyncio
async def test_recount_transcript_rows_uses_lru_cache_and_debounces_resize(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    host = _fake_host(tmp_path)
    ui = TextualUI()
    app = NoahCodeApp(host, ui)
    async with app.run_test(size=(100, 32)) as pilot:
        for idx in range(6):
            app._append_entry(
                textual_app_module.TranscriptEntry("NOAH", f"### Heading {idx}\nBody line {idx}", True)
            )
        await pilot.pause()

        # First recount populates the LRU cache after initial deferred layout.
        assert app._recount_transcript_rows() is True
        assert len(app._row_count_cache) == 6

        # Live post-layout append also populates the cache directly.
        app._append_entry(
            textual_app_module.TranscriptEntry("NOAH", "### Heading 6\nBody line 6", True)
        )
        await pilot.pause()
        assert len(app._row_count_cache) == 7

        render_calls = 0
        real_render = textual_app_module._role_renderable

        def counting_render(*args: object, **kwargs: object):
            nonlocal render_calls
            render_calls += 1
            return real_render(*args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(textual_app_module, "_role_renderable", counting_render)
        app._transcript_line_counts.clear()
        assert app._recount_transcript_rows() is True
        assert render_calls == 0  # O(1) cache hit for every unchanged entry!

        # Rapid resize bursts coalesce via _transcript_resize_timer instead of synchronous rerender per event.
        rerenders = 0
        real_rerender = app._rerender_transcript

        def counting_rerender() -> None:
            nonlocal rerenders
            rerenders += 1
            real_rerender()

        monkeypatch.setattr(app, "_rerender_transcript", counting_rerender)
        app._apply_layout(104, 32)
        app._apply_layout(108, 32)
        app._apply_layout(112, 32)
        assert app._transcript_resize_timer is not None
        assert rerenders == 0


def test_extracted_ui_modules_reexport_cleanly() -> None:
    from noah_code.ui import clipboard, diff_screen, modals

    assert textual_app_module.ApprovalModal is modals.ApprovalModal
    assert textual_app_module.FilteredPicker is modals.FilteredPicker
    assert textual_app_module.DiffReviewScreen is diff_screen.DiffReviewScreen
    assert callable(clipboard.read_os_clipboard_image)


@pytest.mark.asyncio
@pytest.mark.parametrize("stdout", ["", "prior output\n"])
async def test_activity_history_keeps_traceback_with_or_without_stdout(tmp_path: Path, stdout: str) -> None:
    ui = TextualUI()
    app = NoahCodeApp(_fake_host(tmp_path), ui)
    meta = {"activity_id": "inspect", "tool": "execute_python"}
    async with app.run_test(size=(120, 36)) as pilot:
        ui.render(HostEvent(HostEventKind.TOOL_START, "Inspect", meta=meta))
        if stdout:
            ui.render(HostEvent(HostEventKind.SHELL_CHUNK, stdout, meta=meta))
        ui.render(HostEvent(
            HostEventKind.TOOL_FINISH, "error · TypeError",
            meta={**meta, "result_status": "error", "error_detail": "Traceback\nTypeError: unexpected keyword 'pat'"},
        ))
        await pilot.pause()
        await pilot.press("f2")
        await pilot.pause()
        detail = _log_text(app.screen.query_one("#activity-detail"))
        assert "0 lines" not in detail
        assert ("3 lines" if stdout else "2 lines") in detail
        assert stdout.strip() in detail
        assert "TypeError: unexpected keyword 'pat'" in detail
