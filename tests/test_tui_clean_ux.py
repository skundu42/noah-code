"""Regression and contract tests for Clean UX TUI redesign (Wave 1 Track 4)."""

from __future__ import annotations

import importlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock

import pytest
from rich.console import Console
from rich.padding import Padding
from rich.panel import Panel
from rich.segment import Segment
from rich.style import Style
from rich.text import Text
from textual.containers import Horizontal, Vertical
from textual.widgets import Static

from noah_code.config import NoahCodeConfig
from noah_code.event_bridge import (
    _describe_code_activity,
    install_event_bridge,
)
from noah_code.events import HostEvent, HostEventKind
from noah_code.host import AgentHost
from noah_code.remote_host import RemoteAgentHost
from noah_code.snapshots import SnapshotJournal
from noah_code.themes import THEMES, get_theme
from noah_code.ui import textual_app as tui
from noah_code.ui.modals import (
    ActionStatic,
    SelectableRichLog,
    TranscriptEntry,
    _role_renderable,
)
from noah_code.ui.textual_app import (
    MODEL_STREAM_FLUSH_SECONDS,
    WORKING_COMET_FRAMES,
    ComposerTextArea,
    NoahCodeApp,
    RepositorySnapshot,
    TextualUI,
    _coalesce_activity_text,
    _humanize_tool_progress,
    _recorded_checks_text,
)
from noah_code.ui.transcript import render_inline_edit_diff
from noah_code.verification import CheckLedger
from noah_code.workspace import Workspace

_tui_helpers: Any = importlib.import_module("test_textual_tui")
_fake_host: Any = _tui_helpers._fake_host
_log_text: Any = _tui_helpers._log_text
_rendered_text: Any = _tui_helpers._rendered_text


@pytest.fixture(autouse=True)
def _disable_live_update_checks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "noah_code.ui.textual_app.maybe_check_for_update",
        lambda **_kwargs: None,
    )


def _rendered_widget_segments(widget: Any) -> list[Segment]:
    segments: list[Segment] = []
    if isinstance(widget, SelectableRichLog):
        for strip in widget.lines:
            segments.extend(strip)
    height = max(int(getattr(widget.size, "height", 0) or 0), 0)
    for row in range(height):
        segments.extend(widget.render_line(row))
    return segments


def _underlined_segments(widget: Any) -> list[Segment]:
    return [
        seg
        for seg in _rendered_widget_segments(widget)
        if seg.text and seg.style is not None and seg.style.underline is True
    ]


class _FakeEventManager:
    def __init__(self) -> None:
        self.handlers: dict[str, Any] = {}

    def on(self, event_type: str, handler: Any) -> Any:
        self.handlers[event_type] = handler
        return lambda: None


# ---------------------------------------------------------------------------
# 1. Concrete Live Action Labels (event_bridge.py) & Live Todo Sync
# ---------------------------------------------------------------------------


def test_event_bridge_concrete_labels_for_kwargs_unified_diff_lsp_process_and_todos() -> None:
    # Keyword args on ws.* file & shell calls
    assert _describe_code_activity('await self.ws.read(path="src/auth.py")') == "Read src/auth.py"
    assert (
        _describe_code_activity('await self.ws.read(file_path="src/session.py")')
        == "Read src/session.py"
    )
    assert (
        _describe_code_activity('await self.ws.search(pattern="refreshToken")')
        == "Grep refreshToken"
    )
    assert (
        _describe_code_activity('await self.ws.search(query="SessionStore")')
        == "Grep SessionStore"
    )
    assert _describe_code_activity('await self.ws.run(command="pytest -q")') == "Bash pytest -q"
    assert _describe_code_activity('await self.ws.run(cmd="ruff check src")') == "Bash ruff check src"
    assert (
        _describe_code_activity('await self.ws.run(timeout=30, command="mypy src")')
        == "Bash mypy src"
    )

    # apply_unified_diff -> Edit <path>
    assert (
        _describe_code_activity('await self.ws.apply_unified_diff(path="src/api.py", diff=d)')
        == "Edit src/api.py"
    )
    assert (
        _describe_code_activity(
            'await self.ws.apply_unified_diff("""--- a/src/a.py\n+++ b/src/a.py\n@@ -1 +1 @@\n-x\n+y\n""")'
        )
        == "Edit src/a.py"
    )

    # Concrete LSP <verb> <target> — NEVER bare "LSP"!
    assert _describe_code_activity('await self.lsp.diagnostics("src/a.ts")') == "LSP diagnostics src/a.ts"
    assert (
        _describe_code_activity('await self.lsp.diagnostics(path="src/b.ts")')
        == "LSP diagnostics src/b.ts"
    )
    assert (
        _describe_code_activity('await self.lsp.references("src/a.ts", 12, 4)')
        == "LSP references src/a.ts"
    )
    assert (
        _describe_code_activity('await self.lsp.definition("src/a.ts", 10, 2)')
        == "LSP definition src/a.ts"
    )
    assert (
        _describe_code_activity('await self.lsp.document_symbols("src/a.ts")')
        == "LSP symbols src/a.ts"
    )
    assert (
        _describe_code_activity('await self.lsp.workspace_symbols("SessionManager")')
        == "LSP symbols SessionManager"
    )
    assert (
        _describe_code_activity('await self.lsp.rename_preview("src/a.ts", 10, 2, "newName")')
        == "LSP rename src/a.ts"
    )
    assert _describe_code_activity("await self.lsp.changed_symbols()") == "LSP symbols"
    assert _describe_code_activity("await self.lsp.diagnostics(target_var)") == "LSP diagnostics"
    assert _describe_code_activity('await self.lsp.type_definition("src/a.ts", 4, 2)') == (
        "LSP type definition src/a.ts"
    )

    # Process & Todos concrete labels
    assert (
        _describe_code_activity('await self.processes.start("uvicorn app:app", name="api")')
        == "Process start api"
    )
    assert _describe_code_activity('await self.processes.logs("api")') == "Process logs api"
    assert _describe_code_activity('self.todos.add("Add refresh tests")') == (
        "Update todos · Add refresh tests"
    )
    assert _describe_code_activity('self.todos.done("t1")') == "Update todos"
    assert _describe_code_activity("self.todos.list_todos()") == "Check todos"


def test_event_bridge_and_host_emit_live_todos_only_on_change() -> None:
    todos_list: list[Any] = []

    class _FakeTodos:
        def __init__(self) -> None:
            self._active: Any = None

        def list_todos(self) -> list[Any]:
            return list(todos_list)

        def active(self) -> Any:
            return self._active

    fake_todos = _FakeTodos()
    manager = _FakeEventManager()
    emitted: list[HostEvent] = []
    agent = SimpleNamespace(event_manager=manager, todos=fake_todos)

    # 1. Standalone event bridge emits STATUS(kind="todos") on change, skips when unchanged.
    install_event_bridge(agent, emitted.append)
    manager.handlers["PythonOutput"](
        SimpleNamespace(
            id="e1",
            tool_call_id="c1",
            execution_status=SimpleNamespace(value="complete"),
            error="",
            stdout="",
            stderr="",
        )
    )
    assert [ev.kind for ev in emitted] == [HostEventKind.TOOL_FINISH]

    item = SimpleNamespace(id="t1", title="Fix auth refresh", status="open", notes="", priority="")
    todos_list.append(item)
    fake_todos._active = item
    emitted.clear()
    manager.handlers["PythonOutput"](
        SimpleNamespace(
            id="e2",
            tool_call_id="c2",
            execution_status=SimpleNamespace(value="complete"),
            error="",
            stdout="",
            stderr="",
        )
    )
    todo_events = [
        ev for ev in emitted if ev.kind == HostEventKind.STATUS and ev.meta.get("kind") == "todos"
    ]
    assert len(todo_events) == 1
    assert todo_events[0].meta["todos"][0]["title"] == "Fix auth refresh"
    assert todo_events[0].meta["todos"][0]["status"] == "in_progress"

    # Unchanged second tool finish emits zero duplicate todo events.
    emitted.clear()
    manager.handlers["PythonOutput"](
        SimpleNamespace(
            id="e3",
            tool_call_id="c3",
            execution_status=SimpleNamespace(value="complete"),
            error="",
            stdout="",
            stderr="",
        )
    )
    assert not any(ev.meta.get("kind") == "todos" for ev in emitted)

    # 2. AgentHost._emit_with_hooks deduplicates event_bridge + host checks (emits once).
    host = AgentHost.__new__(AgentHost)
    host._runtime = None
    host._hooks = None
    host._agent = agent
    host._last_todos_digest = ()
    rendered: list[HostEvent] = []
    host.ui = SimpleNamespace(render=rendered.append)

    host._emit_with_hooks(HostEvent(HostEventKind.TOOL_FINISH, "complete", meta={"tool": "execute_python"}))
    host._emit_with_hooks(
        HostEvent(
            HostEventKind.STATUS,
            "",
            meta={"kind": "todos", "todos": todo_events[0].meta["todos"]},
        )
    )
    host_todo_events = [
        ev for ev in rendered if ev.kind == HostEventKind.STATUS and ev.meta.get("kind") == "todos"
    ]
    assert len(host_todo_events) == 1


def test_remote_host_updates_cached_todos_on_status_todos_event(tmp_path: Path) -> None:
    rendered: list[HostEvent] = []
    remote = RemoteAgentHost(
        Workspace(tmp_path),
        NoahCodeConfig(),
        client=MagicMock(),
        ui=SimpleNamespace(
            render=rendered.append,
            set_busy=lambda _b: None,
            set_status=lambda _s: None,
        ),
    )
    remote._handle_sse_event(
        {
            "kind": "status",
            "text": "",
            "meta": {
                "kind": "todos",
                "todos": [
                    {"id": "1", "title": "Inspect routes", "status": "done"},
                    {"id": "2", "title": "Patch middleware", "status": "in_progress"},
                ],
            },
        }
    )
    assert len(remote._cached_todos) == 2
    assert remote._cached_todos[0].status == "done"
    assert remote._cached_todos[1].title == "Patch middleware"
    assert remote._cached_todos[1].status == "in_progress"
    assert len(rendered) == 1
    assert rendered[0].kind == HostEventKind.STATUS
    assert rendered[0].meta["kind"] == "todos"


# ---------------------------------------------------------------------------
# 2. Unified Always-Visible Live Turn Bar, Lazy Drawer & Humanized Progress
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(80, 24), (120, 36)])
async def test_unified_working_banner_stays_visible_with_todos_and_zero_layout_jump(
    tmp_path: Path,
    size: tuple[int, int],
) -> None:
    host = _fake_host(tmp_path)
    todos = [
        SimpleNamespace(id="1", title="Read auth module", status="done"),
        SimpleNamespace(id="2", title="Fix token refresh race", status="in_progress"),
        SimpleNamespace(id="3", title="Run pytest suite", status="open"),
    ]
    host.agent.todos.list_todos.return_value = todos
    ui = TextualUI()
    app = NoahCodeApp(host, ui)

    async with app.run_test(size=size) as pilot:
        ui.set_busy(True)
        await pilot.pause()

        banner = app.query_one("#working-banner", Horizontal)
        live = app.query_one("#live-activity", Vertical)
        loader_text = _rendered_text(app.query_one("#working-loader", Static).content)
        assert banner.styles.display == "block"
        assert "NOAH" not in loader_text
        assert any(frame in loader_text for frame in WORKING_COMET_FRAMES)

        # Silent tool (Read / LSP / Edit) stays in #working-banner, NEVER opens empty #live-activity!
        ui.render(
            HostEvent(
                HostEventKind.TOOL_START,
                "LSP diagnostics src/auth/session.ts",
                meta={"activity_id": "act-lsp", "tool": "execute_python"},
            )
        )
        await pilot.pause()
        assert banner.styles.display == "block"
        assert live.styles.display == "none"

        status_widget = app.query_one("#working-status", Static)
        status_obj = cast(Text, status_widget.content)
        assert status_obj.no_wrap is True
        assert status_obj.overflow == "ellipsis"
        assert status_widget.styles.text_wrap == "nowrap"
        assert status_widget.styles.text_overflow == "ellipsis"
        for single_line_id in ("#header", "#activity-title"):
            single_line_widget = app.query_one(single_line_id, Static)
            assert single_line_widget.styles.text_wrap == "nowrap"
            assert single_line_widget.styles.text_overflow == "ellipsis"
        status_plain = status_obj.plain
        assert "LSP diagnostics" in status_plain
        assert "▸ 1/3" in status_plain
        assert "Fix token" in status_plain
        if size == (80, 24) and len(status_plain) > status_widget.content_size.width:
            rendered_line = status_widget.render_line(0).text.rstrip()
            assert rendered_line.endswith("…"), repr(rendered_line)

        # Overflowing thought + todo text at 80x24 MUST truncate with trailing ellipsis on line 0.
        if size == (80, 24):
            ui.render(
                HostEvent(
                    HostEventKind.REASONING,
                    "All 12 auth tests passed; checking remaining edge cases in token refresh",
                )
            )
            await pilot.pause()
            overflow_line = status_widget.render_line(0).text.rstrip()
            assert overflow_line.endswith("…"), repr(overflow_line)

        # Live todo update mid-turn refreshes #working-status without polluting transcript.
        todos[1] = SimpleNamespace(id="2", title="Fix token refresh race", status="done")
        todos[2] = SimpleNamespace(id="3", title="Run pytest suite", status="in_progress")
        ui.render(
            HostEvent(
                HostEventKind.STATUS,
                "",
                meta={"kind": "todos", "todos": []},
            )
        )
        await pilot.pause()
        updated_plain = cast(Text, status_widget.content).plain
        assert "▸ 2/3" in updated_plain
        assert "Run pytest" in updated_plain
        assert not any(entry.role == "STATUS" and entry.text == "" for entry in app._transcript_entries)

        # Ctrl+T opens #live-activity on demand, and SHELL_CHUNK keeps #working-banner visible too!
        await pilot.press("ctrl+t")
        await pilot.pause()
        assert live.styles.display == "block"
        assert banner.styles.display == "block"

        ui.render(
            HostEvent(
                HostEventKind.TOOL_FINISH,
                "complete",
                meta={"activity_id": "act-lsp", "result_status": "complete"},
            )
        )
        await pilot.pause()
        assert live.styles.display == "none"
        assert banner.styles.display == "block"


@pytest.mark.asyncio
async def test_tool_progress_is_humanized_never_leaks_execute_python_or_opens_empty_preview(
    tmp_path: Path,
) -> None:
    assert _humanize_tool_progress("Streaming execute_python (420 chars)…") == "Preparing next step…"
    assert "execute_python" not in _humanize_tool_progress("Calling execute_python…")

    host = _fake_host(tmp_path)
    ui = TextualUI()
    app = NoahCodeApp(host, ui)

    async with app.run_test(size=(140, 36)) as pilot:
        ui.set_busy(True)
        ui.render(HostEvent(HostEventKind.MODEL_STREAM, "", meta={"phase": "start", "call_id": "c1"}))
        ui.render(
            HostEvent(
                HostEventKind.MODEL_STREAM,
                "Streaming execute_python (1,240 chars)…",
                meta={"phase": "tool_progress", "call_id": "c1"},
            )
        )
        await pilot.pause(MODEL_STREAM_FLUSH_SECONDS + 0.05)

        preview = app.query_one("#model-stream-preview", Static)
        assert preview.display is False
        banner = app.query_one("#working-banner", Horizontal)
        assert banner.styles.display == "block"
        status_plain = _rendered_text(app.query_one("#working-status", Static).content)
        rail_plain = _rendered_text(app.query_one("#context-rail-content", Static).content)
        assert "Preparing next step…" in status_plain
        assert "execute_python" not in status_plain
        assert "execute_python" not in rail_plain


# ---------------------------------------------------------------------------
# 3. Calm Signal-Only Chrome (Split Header, Welcome, Composer, Footer, Rail)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_split_header_welcome_composer_footer_and_rail_polish(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    snap = RepositorySnapshot(
        branch="feat/auth-refresh", staged=1, modified=2, untracked=0, paths=("src/a.py",)
    )
    monkeypatch.setattr(tui, "_read_repository_snapshot", lambda _root: snap)
    host = _fake_host(tmp_path)
    host.config.model = "anthropic/claude-sonnet-4-5"
    host.meta.model = "anthropic/claude-sonnet-4-5"
    host.meta.reasoning_effort = "medium"
    host.agent.todos.list_todos.return_value = [
        SimpleNamespace(id="1", title="Active task", status="in_progress"),
        SimpleNamespace(id="2", title="Blocked task", status="blocked"),
        SimpleNamespace(id="3", title="Open task", status="open"),
    ]
    ui = TextualUI()
    app = NoahCodeApp(host, ui)

    async with app.run_test(size=(140, 36)) as pilot:
        app._repository_snapshot = snap
        app._repository_status_loaded = True
        app._rail_dirty = True
        app.update_chrome(force=True)
        await pilot.pause()

        # Header is ActionStatic, split left/right, omits idle "ready", keeps full model >= 105 cols.
        header_widget = app.query_one("#header", Static)
        assert isinstance(header_widget, ActionStatic)
        header_text = cast(Text, header_widget.content)
        assert "◆ NOAH" in header_text.plain
        assert "feat/auth-refresh" in header_text.plain
        assert "●3" in header_text.plain
        assert "anthropic/claude-sonnet-4-5" in header_text.plain
        assert "medium" in header_text.plain
        assert "BUILD" in header_text.plain
        assert "ready" not in header_text.plain
        header_clicks = {
            str(span.style.meta.get("@click"))
            for span in header_text.spans
            if isinstance(span.style, Style) and span.style.meta and span.style.meta.get("@click")
        }
        assert {"app.toggle_mode", "app.model_setup", "app.reasoning_setup"} <= header_clicks

        # Welcome drops "NOAH  /  C  O  D  E", adds workspace+model context & horizontal pills.
        welcome_plain = _rendered_text(app.query_one("#welcome", Static).content)
        assert "C  O  D  E" not in welcome_plain
        assert "feat/auth-refresh" in welcome_plain
        assert "anthropic/claude-sonnet-4-5" in welcome_plain
        pill_line = next(line for line in welcome_plain.splitlines() if "Resume work" in line)
        assert "Ctrl+O" in pill_line and "Ctrl+D" in pill_line and "F9" in pill_line

        # Composer starts at height 3 with idle placeholder; switches placeholder while busy.
        composer = app.query_one("#composer", ComposerTextArea)
        assert app._composer_rows == 3
        assert "Ask Noah anything" in composer.placeholder

        # Idle footer at >= 135 cols includes Ctrl+B mode (no F9 team noise).
        idle_footer = _rendered_text(app.query_one("#context-hint", Static).content)
        assert "Enter send · / commands · Ctrl+D review · F1 help" in idle_footer
        assert "Ctrl+B mode" in idle_footer
        assert "F9 team" not in idle_footer

        # Busy footer & composer placeholder switch cleanly (no repeated "queue").
        ui.set_busy(True)
        await pilot.pause()
        assert "Queue a follow-up" in composer.placeholder
        busy_footer = _rendered_text(app.query_one("#context-hint", Static).content)
        assert "Enter queue · Ctrl+C stop · F5 manage · F1 help" in busy_footer
        assert "F5 queue" not in busy_footer
        ui.set_busy(False)
        await pilot.pause()

        # Context rail has ▸ for in_progress, ! for blocked, ○ for open, and width 32.
        rail_content = cast(Text, app.query_one("#context-rail-content", Static).content)
        assert "▸ Active task" in rail_content.plain
        assert "! Blocked task" in rail_content.plain
        assert "○ Open task" in rail_content.plain
        assert app.query_one("#context-rail").styles.width is not None
        assert app.query_one("#context-rail").styles.width.value == 32

        # Resize to compact 80x24 -> provider prefix stripped in header & compact 2-line welcome!
        await pilot.resize_terminal(80, 24)
        await pilot.pause()
        narrow_header = _rendered_text(app.query_one("#header", Static).content)
        assert "claude-sonnet-4-5" in narrow_header
        assert "anthropic/claude-sonnet-4-5" not in narrow_header
        compact_welcome = _rendered_text(app.query_one("#welcome", Static).content)
        assert "◆ NOAH" in compact_welcome
        assert "agent at work" in compact_welcome
        assert "███" not in compact_welcome


# ---------------------------------------------------------------------------
# 4. Scannable Transcript, Cross-Verb Coalescing, Edit Card & Muted Receipt
# ---------------------------------------------------------------------------


def test_cross_verb_readonly_exploration_coalescing_never_merges_mutations() -> None:
    # Same-verb file coalescing preserved
    assert _coalesce_activity_text("✓ Read a.py", "✓ Read b.py") == "✓ Read a.py, b.py"
    step = _coalesce_activity_text("✓ Read a.py, b.py", "✓ Read c.py")
    assert step == "✓ Read a.py, b.py +1"

    # Cross-verb read-only discovery coalescing
    explored = _coalesce_activity_text(step, "✓ Grep refreshToken")
    assert explored == "✓ Explored · Read 3 files · Grep refreshToken"
    explored2 = _coalesce_activity_text(explored, "✓ LSP diagnostics src/auth.ts")
    assert explored2 == "✓ Explored · Read 3 files · Grep refreshToken · LSP diagnostics"
    explored3 = _coalesce_activity_text(explored2, "✓ Read d.py")
    assert explored3 == "✓ Explored · Read 4 files · Grep refreshToken · LSP diagnostics"
    explored4 = _coalesce_activity_text(explored3, "✓ Git status")
    assert explored4 == "✓ Explored · Read 4 files · Grep refreshToken · LSP diagnostics · Git status"

    # NEVER coalesce mutating tools or failures
    assert _coalesce_activity_text(explored4, "✓ Edit src/auth.ts") is None
    assert _coalesce_activity_text(explored4, "✓ Write src/new.ts") is None
    assert _coalesce_activity_text(explored4, "✓ Bash pytest -q") is None
    assert _coalesce_activity_text(explored4, "✓ LSP rename src/auth.ts") is None
    assert _coalesce_activity_text(explored4, "✓ Git revert src/auth.ts") is None
    assert _coalesce_activity_text("✓ Read a.py", "✗ Grep foo · failed · F2 details") is None


def test_transcript_spacing_deduplicated_edit_card_and_muted_receipt_renderables() -> None:
    palette = THEMES["tokyo-night"]

    # Tight spacing on ACTIVITY / STATUS; top breathing room on YOU / NOAH / RECEIPT
    act_group = _role_renderable(TranscriptEntry("ACTIVITY", "✓ Read src/a.py"), palette)
    act_pad = cast(Padding, act_group.renderables[0])
    assert (act_pad.top, act_pad.right, act_pad.bottom, act_pad.left) == (0, 0, 0, 2)

    you_group = _role_renderable(TranscriptEntry("YOU", "Hello"), palette)
    you_label_pad = cast(Padding, you_group.renderables[0])
    assert (you_label_pad.top, you_label_pad.right, you_label_pad.bottom, you_label_pad.left) == (
        1,
        0,
        0,
        0,
    )

    # Deduplicated inline edit diff header: no redundant line above panel, no ✎ glyph, @click preserved
    edit_entry = TranscriptEntry(
        "ACTIVITY",
        "✓ Edit src/auth/session.ts",
        activity_id="edit-42",
        diff_path="src/auth/session.ts",
        edit_diff="@@ -1,2 +1,2 @@\n-old = 1\n+new = 2\n\n",
        added_lines=1,
        removed_lines=1,
    )
    edit_group = _role_renderable(edit_entry, palette)
    assert len(edit_group.renderables) == 1  # No duplicate header line above panel!
    edit_panel = cast(Panel, cast(Padding, edit_group.renderables[0]).renderable)
    console = Console(width=100, color_system="truecolor", record=True)
    segs = list(console.render(edit_panel))
    rendered_card = "".join(seg.text for seg in segs)
    assert "✓ Edit src/auth/session.ts" in rendered_card
    assert "+1 -1" in rendered_card
    assert "✎" not in rendered_card
    clicks = [
        str(seg.style.meta.get("@click"))
        for seg in segs
        if seg.style and seg.style.meta and seg.style.meta.get("@click")
    ]
    assert "app.activity_history('edit-42')" in clicks
    assert any(click.startswith("app.open_file_id(") for click in clicks)

    # render_inline_edit_diff strips trailing empty line inside panel
    direct_panel = render_inline_edit_diff(
        "src/app.py",
        "@@ -1 +1 @@\n-old\n+new\n\n\n",
        palette=palette,
    )
    c2 = Console(width=80, color_system="truecolor", record=True)
    c2.print(direct_panel)
    card_lines = [line.rstrip() for line in c2.export_text().splitlines() if line.strip()]
    assert "✎" not in "\n".join(card_lines)
    # Penultimate line (just above bottom border ╰──╯) must contain real diff content, not blank!
    assert "+new" in card_lines[-2]

    # RECEIPT is muted by default, error-colored on failure
    ok_receipt = _role_renderable(TranscriptEntry("RECEIPT", "◆ 1.4s · 1 file changed · /diff · /undo"), palette)
    ok_pad = cast(Padding, ok_receipt.renderables[0])
    assert (ok_pad.top, ok_pad.right, ok_pad.bottom, ok_pad.left) == (1, 0, 0, 2)
    assert cast(Text, ok_pad.renderable).style == palette.muted

    fail_receipt = _role_renderable(TranscriptEntry("RECEIPT", "1.4s · ruff failed (exit 1)"), palette)
    fail_pad = cast(Padding, fail_receipt.renderables[0])
    assert cast(Text, fail_pad.renderable).style == palette.error


@pytest.mark.asyncio
async def test_compact_receipt_omits_no_checks_on_readonly_qa_turn(tmp_path: Path) -> None:
    assert _recorded_checks_text([], compact=True) == ""
    assert (
        _recorded_checks_text(
            [{"source": "main", "command": "pytest -q", "label": "pytest", "state": "passed", "returncode": 0}],
            compact=True,
        )
        == "pytest passed"
    )
    # Default contract remains unchanged for unit tests.
    assert _recorded_checks_text([]) == "checks: no results recorded"

    host = _fake_host(tmp_path)
    host.agent.journal = SnapshotJournal()
    host.agent.ws._verification = CheckLedger(tmp_path)
    host.agent.git.change_fingerprints = AsyncMock(return_value={})
    host.handle_line = AsyncMock(return_value="continue")

    app = NoahCodeApp(host, TextualUI())
    async with app.run_test(size=(120, 30)) as pilot:
        await app._run_turn("Explain the architecture").wait()
        await pilot.pause()
        receipt = next(entry.text for entry in app._transcript_entries if entry.role == "RECEIPT")
        assert "checks: no results recorded" not in receipt
        assert "recorded check commands:" not in receipt
        assert "Turn complete" not in receipt
        assert receipt.endswith("s")


# ---------------------------------------------------------------------------
# 5. Zero-Underline Invariant Across Dark & Light Themes (incl. Split Header)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("theme_name", ["tokyo-night", "daylight"])
@pytest.mark.parametrize("size", [(120, 36), (80, 24)])
async def test_clean_ux_zero_underlines_dark_and_light(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    theme_name: str,
    size: tuple[int, int],
) -> None:
    snap = RepositorySnapshot(branch="feat/clean-ux", staged=1, modified=1, paths=("src/a.py",))
    monkeypatch.setattr(tui, "_read_repository_snapshot", lambda _root: snap)
    host = _fake_host(tmp_path)
    host.config.ui.theme = theme_name
    host.config.model = "anthropic/claude-sonnet-4-5"
    host.meta.model = "anthropic/claude-sonnet-4-5"
    host.meta.reasoning_effort = "high"
    host.steer_queue.push("follow-up")
    ui = TextualUI()
    app = NoahCodeApp(host, ui)

    async with app.run_test(size=size) as pilot:
        palette = get_theme(theme_name)
        assert app.theme == ("textual-light" if palette.is_light else "textual-dark")
        app._repository_snapshot = snap
        app._repository_status_loaded = True
        app.update_chrome(force=True)
        await pilot.pause()

        app._append_entry(TranscriptEntry("YOU", "Check clean UX"))
        app._append_entry(
            TranscriptEntry(
                "ACTIVITY",
                "✓ Edit src/a.py",
                activity_id="a1",
                diff_path="src/a.py",
                edit_diff="@@ -1 +1 @@\n-old\n+new\n",
                added_lines=1,
                removed_lines=1,
            )
        )
        app._append_entry(TranscriptEntry("RECEIPT", "◆ 1.2s · 1 file changed · /diff · /undo"))
        await pilot.pause()

        for widget_id in ("#header", "#welcome", "#context-hint", "#context-rail-content"):
            widget = app.query_one(widget_id, Static)
            assert _underlined_segments(widget) == [], (
                f"Underlined segment(s) in {widget_id} ({theme_name} {size})"
            )
        conv = app.query_one("#conversation", SelectableRichLog)
        assert _underlined_segments(conv) == [], (
            f"Underlined segment(s) in #conversation ({theme_name} {size})"
        )


@pytest.mark.asyncio
async def test_flush_stream_after_unmount_is_safe_and_clears_fragments(tmp_path: Path) -> None:
    host = _fake_host(tmp_path)
    ui = TextualUI()
    app = NoahCodeApp(host, ui)
    async with app.run_test(size=(100, 30)) as pilot:
        ui.set_busy(True)
        ui.render(
            HostEvent(
                HostEventKind.TOOL_START,
                "Run pytest -q",
                meta={"activity_id": "act-shell", "tool": "run"},
            )
        )
        ui.render(
            HostEvent(
                HostEventKind.SHELL_CHUNK,
                "collecting...\n",
                meta={"activity_id": "act-shell", "stream": "stdout"},
            )
        )
        await pilot.pause()

    # Simulate a timer callback arriving right after unmount/teardown.
    app._stream_fragments.append(("stdout", "late chunk\n"))
    app._flush_stream()
    assert app._stream_fragments == []
    assert app._stream_timer is None
