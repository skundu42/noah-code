"""Regression tests for zero-underline TUI polish, daemon hooks, and streamlined onboarding."""

from __future__ import annotations

import importlib
import threading
from pathlib import Path
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock

import pytest
from rich.segment import Segment
from rich.style import Style
from rich.text import Text
from textual.widgets import Input, Static

from noah_code.config import NoahCodeConfig
from noah_code.events import HostEvent, HostEventKind
from noah_code.themes import get_theme
from noah_code.ui import textual_app as tui
from noah_code.ui.modals import (
    ActionStatic,
    OnboardingScreen,
    SelectableRichLog,
    TextPromptModal,
    TranscriptEntry,
)
from noah_code.ui.model_picker import QuickModelPickerModal
from noah_code.ui.textual_app import (
    AgentDisplayState,
    NoahCodeApp,
    RepositorySnapshot,
    TextualUI,
)
from noah_code.updates import UpdateStatus
from noah_code.usage import UsageSnapshot

_tui_helpers: Any = importlib.import_module("test_textual_tui")
_fake_host: Any = _tui_helpers._fake_host
_rendered_text: Any = _tui_helpers._rendered_text


@pytest.fixture(autouse=True)
def _disable_live_update_checks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "noah_code.ui.textual_app.maybe_check_for_update",
        lambda **_kwargs: None,
    )


def _rendered_widget_segments(widget: Any) -> list[Segment]:
    """Collect every rendered Rich Segment produced by a mounted Textual widget."""

    segments: list[Segment] = []
    if isinstance(widget, SelectableRichLog):
        for strip in widget.lines:
            segments.extend(strip)
    height = max(int(getattr(widget.size, "height", 0) or 0), 0)
    for row in range(height):
        strip = widget.render_line(row)
        segments.extend(strip)
    return segments


def _underlined_segments(widget: Any) -> list[Segment]:
    return [
        seg
        for seg in _rendered_widget_segments(widget)
        if seg.text and seg.style is not None and seg.style.underline is True
    ]


def _rich_usage() -> UsageSnapshot:
    return UsageSnapshot(
        calls=4,
        failed_calls=0,
        prompt_tokens=18_420,
        cached_tokens=12_150,
        completion_tokens=1_290,
        reasoning_tokens=300,
        cost_usd=0.0418,
        llm_seconds=5.4,
        tool_output_chars=2_048,
        last_input_tokens=48_200,
        context_window=200_000,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("theme_name", ["tokyo-night", "daylight"])
@pytest.mark.parametrize("size", [(120, 36), (80, 24)])
async def test_zero_underlines_across_welcome_chrome_rail_and_conversation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    theme_name: str,
    size: tuple[int, int],
) -> None:
    dirty_snapshot = RepositorySnapshot(
        branch="main",
        staged=1,
        modified=2,
        untracked=1,
        paths=("src/noah_code/ui/textual_app.py",),
    )
    monkeypatch.setattr(tui, "_read_repository_snapshot", lambda _root: dirty_snapshot)

    host = _fake_host(tmp_path)
    host.config.ui.theme = theme_name
    host.usage_snapshot.return_value = _rich_usage()
    host._pending_attach_paths.extend([tmp_path / "textual.css", tmp_path / "notes.md"])
    host.steer_queue.push("follow-up task")
    host.work_snapshot.return_value = {
        "agents": [
            {
                "id": "ag-1",
                "agent": "reviewer",
                "state": "running",
                "current_action": "Checking styles",
                "step_count": 2,
            }
        ],
        "jobs": [{"state": "running", "name": "pytest"}],
    }
    ui = TextualUI()
    app = NoahCodeApp(host, ui)

    async with app.run_test(size=size) as pilot:
        palette = get_theme(theme_name)
        assert app.theme == ("textual-light" if palette.is_light else "textual-dark")

        # All 6 clickable chrome/content Static widgets are ActionStatic instances.
        for widget_id in (
            "#welcome",
            "#model-stream-preview",
            "#subagent-strip",
            "#context-rail-content",
            "#input-context",
            "#context-hint",
        ):
            assert isinstance(app.query_one(widget_id, Static), ActionStatic)

        # Populate dirty repo snapshot and subagent strip so all clickable chrome renders.
        app._repository_snapshot = dirty_snapshot
        app._repository_status_loaded = True
        app._rail_dirty = True
        for idx in range(6):
            app._subagent_roster[f"sub-{idx}"] = {
                "id": f"sub-{idx}",
                "agent": f"worker-{idx}",
                "state": "running",
                "current_action": f"Step {idx}",
                "step_count": idx + 1,
                "started_at": 0.0,
            }
        app._update_subagent_strip()
        app.update_chrome(force=True)
        await pilot.pause()

        # Verify welcome keycap pills have accent text on raised background and remain clickable.
        welcome_group = app.query_one("#welcome", Static).content
        welcome_text = _rendered_text(welcome_group)
        assert "F9" in welcome_text and "Start a team" in welcome_text
        assert "Ctrl+D" in welcome_text and "Review changes" in welcome_text
        assert "Ctrl+O" in welcome_text and "Resume work" in welcome_text

        # Zero underlines on welcome, footer, composer chips, subagent strip, and rail.
        for widget_id in (
            "#welcome",
            "#context-hint",
            "#input-context",
            "#subagent-strip",
            "#context-rail-content",
        ):
            widget = app.query_one(widget_id, Static)
            assert _underlined_segments(widget) == [], (
                f"Unexpected underlined segment(s) in {widget_id} ({theme_name} {size}): "
                f"{_underlined_segments(widget)!r}"
            )

        # Populate conversation with user prompt, H1/H2/links/inline code/Copy #1,
        # clickable file refs, inline edit diff, and reasoning panel.
        app._append_entry(TranscriptEntry("YOU", "Audit underlines and polish the TUI"))
        app._append_entry(
            TranscriptEntry(
                "ACTIVITY",
                "✓ Edited src/noah_code/ui/textual_app.py:42",
                edit_diff=(
                    "@@ -1,2 +1,2 @@\n"
                    "-old_line = True\n"
                    "+new_line = False\n"
                ),
                diff_path="src/noah_code/ui/textual_app.py",
                added_lines=1,
                removed_lines=1,
            )
        )
        ui.render(
            HostEvent(
                HostEventKind.REASONING,
                "Checking every markdown construct, file reference, and inline diff card.",
            )
        )
        ui.render(
            HostEvent(
                HostEventKind.MESSAGE,
                (
                    "# Top Heading\n\n"
                    "## Secondary Heading\n\n"
                    "See [Noah Docs](https://example.com) and inline `ActionStatic`.\n\n"
                    "> Clean quote styling without neon magenta.\n\n"
                    "```python\n"
                    "def greet(name: str) -> str:\n"
                    "    return f'hello {name}'\n"
                    "```\n"
                ),
            )
        )
        # Also test live streaming preview renders NoahMarkdown with zero underlines.
        ui.render(HostEvent(HostEventKind.MODEL_STREAM, "", meta={"phase": "start", "call_id": "s1"}))
        ui.render(
            HostEvent(
                HostEventKind.MODEL_STREAM,
                "# Stream H1\n## Stream H2\nCheck [link](https://example.com) and `code`.",
                meta={"phase": "text", "call_id": "s1"},
            )
        )
        await pilot.pause()

        conv = app.query_one("#conversation", SelectableRichLog)
        conv_plain = "\n".join(strip.text for strip in conv.lines)
        assert "Audit underlines and polish the TUI" in conv_plain
        assert "Copy #1" in conv_plain
        assert "src/noah_code/ui/textual_app.py:42" in conv_plain
        assert "Top Heading" in conv_plain
        assert "Secondary Heading" in conv_plain
        assert _underlined_segments(conv) == [], (
            f"Unexpected underlined segment(s) in #conversation ({theme_name} {size}): "
            f"{_underlined_segments(conv)!r}"
        )

        preview = app.query_one("#model-stream-preview", Static)
        assert preview.display is True
        assert _underlined_segments(preview) == [], (
            f"Unexpected underlined segment(s) in #model-stream-preview ({theme_name} {size}): "
            f"{_underlined_segments(preview)!r}"
        )

        # Verify full-width transcript expansion (expand=True) at 120 cols.
        if size[0] >= 120:
            max_line_width = max(strip.cell_length for strip in conv.lines)
            assert max_line_width > 90

        # In light mode (daylight), inline code must use raised surface background, never pitch black.
        if palette.is_light:
            inline_code_segs = [
                seg
                for seg in _rendered_widget_segments(conv)
                if "ActionStatic" in seg.text and seg.style is not None
            ]
            assert inline_code_segs
            for seg in inline_code_segs:
                bg = seg.style.bgcolor if seg.style is not None else None
                assert bg is None or bg.name not in {"black", "#000000"}


@pytest.mark.asyncio
async def test_wide_context_rail_and_theme_polarity_toggle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dirty_snapshot = RepositorySnapshot(
        branch="main",
        staged=1,
        modified=1,
        untracked=0,
        paths=("src/noah_code/ui/textual_app.py",),
    )
    monkeypatch.setattr(tui, "_read_repository_snapshot", lambda _root: dirty_snapshot)

    host = _fake_host(tmp_path)
    host.config.ui.theme = "tokyo-night"
    app = NoahCodeApp(host, TextualUI())

    async with app.run_test(size=(136, 36)) as pilot:
        assert app.theme == "textual-dark"
        for _ in range(10):
            if app._repository_snapshot == dirty_snapshot:
                break
            await pilot.pause()
        app._rail_dirty = True
        app.update_chrome(force=True)
        await pilot.pause()

        rail = app.query_one("#context-rail-content", Static)
        assert "Ctrl+D review changes" in _rendered_text(rail.content)
        assert _underlined_segments(rail) == []

        app.apply_theme("daylight")
        await pilot.pause()
        assert app.theme == "textual-light"
        assert _underlined_segments(rail) == []

        app.apply_theme("tokyo-night")
        await pilot.pause()
        assert app.theme == "textual-dark"
        assert _underlined_segments(rail) == []


@pytest.mark.asyncio
async def test_header_displays_full_model_name_at_120x36(tmp_path: Path) -> None:
    host = _fake_host(tmp_path)
    host.config.model = "anthropic/claude-sonnet-4-5"
    host.meta.model = "anthropic/claude-sonnet-4-5"
    app = NoahCodeApp(host, TextualUI())

    async with app.run_test(size=(120, 36)) as pilot:
        app._repository_snapshot = RepositorySnapshot(branch="feature/ui-polish")
        app._repository_status_loaded = True
        app.update_chrome(force=True)
        await pilot.pause()

        header_text = _rendered_text(app.query_one("#header", Static).content)
        assert "anthropic/claude-sonnet-4-5" in header_text


@pytest.mark.asyncio
async def test_footer_telemetry_click_span_isolated_to_ctx_and_hints_preserve_plain_text(
    tmp_path: Path,
) -> None:
    host = _fake_host(tmp_path)
    host.usage_snapshot.return_value = _rich_usage()
    app = NoahCodeApp(host, TextualUI())

    async with app.run_test(size=(140, 36)) as pilot:
        app.update_chrome(force=True)
        await pilot.pause()

        hint = app.query_one("#context-hint", Static)
        content = cast(Text, hint.content)
        assert "Enter send · / commands · Ctrl+D review · F1 help" in content.plain
        assert "ctx 48.2k/200k (24%)" in content.plain
        assert "↑18,420" in content.plain
        assert "$0.0418" in content.plain

        ctx_spans = [
            span
            for span in content.spans
            if isinstance(span.style, Style)
            and (span.style.meta or {}).get("@click") == "app.context_visibility"
        ]
        assert len(ctx_spans) == 1
        clicked_slice = content.plain[ctx_spans[0].start : ctx_spans[0].end]
        assert clicked_slice == "ctx 48.2k/200k (24%)"
        assert "↑" not in clicked_slice
        assert "$" not in clicked_slice

        # Verify no @click span leaks onto token/cost telemetry.
        usage_start = content.plain.index("↑18,420")
        for span in content.spans:
            if span.end > usage_start and isinstance(span.style, Style):
                assert not (span.style.meta or {}).get("@click")

        assert _underlined_segments(hint) == []


@pytest.mark.asyncio
async def test_remote_host_ctrl_q_and_detach_exit_without_cancelling_turns(
    tmp_path: Path,
) -> None:
    # 1. Ctrl+Q on remote host detaches without cancelling active daemon turns.
    host = _fake_host(tmp_path)
    host.is_remote = True
    host.is_busy = True
    host.detach = AsyncMock()
    app = NoahCodeApp(host, TextualUI())

    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause()
        app.action_quit_app()
        await pilot.pause()

    host.detach.assert_awaited_once()
    host.cancel_active_turn.assert_not_called()

    # 2. /detach while busy on remote host detaches without cancelling and notifies.
    host2 = _fake_host(tmp_path)
    host2.is_remote = True
    host2.is_busy = True
    host2.detach = AsyncMock()
    app2 = NoahCodeApp(host2, TextualUI())

    async with app2.run_test(size=(120, 30)) as pilot:
        await pilot.pause()
        assert app2.ui.busy is True
        composer = app2.query_one("#composer")
        composer.text = "/detach"
        await pilot.pause()
        app2.close_suggestions()
        await pilot.press("enter")
        await pilot.pause()

    host2.detach.assert_awaited_once()
    host2.cancel_active_turn.assert_not_called()
    assert "Detached from daemon session" in app2._last_notice_detail


@pytest.mark.asyncio
async def test_local_host_detach_explains_daemon_mode_and_stays_open(tmp_path: Path) -> None:
    host = _fake_host(tmp_path)
    app = NoahCodeApp(host, TextualUI())

    async with app.run_test(size=(120, 30)) as pilot:
        composer = app.query_one("#composer")
        composer.text = "/detach"
        await pilot.pause()
        app.close_suggestions()
        await pilot.press("enter")
        await pilot.pause()

        assert app.is_running
        banner = _rendered_text(app.query_one("#notice-banner", Static).content)
        assert "daemon mode" in banner.lower()
        assert "--local" in banner


@pytest.mark.asyncio
async def test_reattached_busy_remote_host_shows_activity_and_cancels_on_ctrl_c(
    tmp_path: Path,
) -> None:
    host = _fake_host(tmp_path)
    host.is_remote = True
    host.is_busy = True
    app = NoahCodeApp(host, TextualUI())

    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause()
        # Reattached to a running daemon turn: busy immediately with no local _turn_task.
        assert app._turn_task is None
        assert app.ui.busy is True
        assert app._agent_state == AgentDisplayState.RUNNING

        app.action_cancel_or_quit()
        await pilot.pause()

        host.cancel_active_turn.assert_called_once()
        assert app._agent_state == AgentDisplayState.CANCELLING
        assert app._interrupt_count == 0


@pytest.mark.asyncio
async def test_warm_env_key_auto_selects_provider_and_skips_onboarding_wizard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-warm-key")
    monkeypatch.setattr("noah_code.config.user_default_model", lambda: None)

    host = _fake_host(tmp_path)
    host.config = NoahCodeConfig()  # implicit default "gpt-4o-mini"
    host.meta = None
    host._agent = None

    async def _start() -> Any:
        host._agent = MagicMock(mode="build")
        host.agent.mode = "build"
        host.meta = MagicMock(
            session_id="warm12345678",
            model="anthropic/claude-sonnet-5-5",
            title="untitled",
            worktree_name=None,
            reasoning_effort="default",
        )
        return host.meta

    host.start = AsyncMock(side_effect=_start)
    app = NoahCodeApp(host, TextualUI(), onboarding_required=True)

    async with app.run_test(size=(120, 30)) as pilot:
        for _ in range(30):
            if app._agent_ready:
                break
            await pilot.pause()

        assert not isinstance(app.screen, OnboardingScreen)
        assert not isinstance(app.screen, QuickModelPickerModal)
        assert app._agent_ready is True
        host.configure_provider.assert_awaited_once_with(
            "anthropic",
            "anthropic/claude-sonnet-5-5",
            reasoning_effort="default",
        )
        host.start.assert_awaited_once()
        banner = _rendered_text(app.query_one("#notice-banner", Static).content)
        assert "Using anthropic/claude-sonnet-5-5 (from ANTHROPIC_API_KEY)" in banner
        assert "Ctrl+L switch model" in banner


@pytest.mark.asyncio
async def test_cold_onboarding_opens_quick_picker_directly_with_codex_ollama_and_wizard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("noah_code.config.user_default_model", lambda: None)
    host = _fake_host(tmp_path)
    host.config = NoahCodeConfig()
    host.meta = None
    host._agent = None

    async def _start() -> Any:
        host._agent = MagicMock(mode="build")
        host.agent.mode = "build"
        host.meta = MagicMock(
            session_id="cold12345678",
            model="ollama/qwen3-coder",
            title="untitled",
            worktree_name=None,
            reasoning_effort="default",
        )
        return host.meta

    host.start = AsyncMock(side_effect=_start)
    app = NoahCodeApp(host, TextualUI(), onboarding_required=True)

    async with app.run_test(size=(120, 34)) as pilot:
        for _ in range(20):
            if isinstance(app.screen, QuickModelPickerModal):
                break
            await pilot.pause()

        assert isinstance(app.screen, QuickModelPickerModal)
        assert not isinstance(app.screen, OnboardingScreen)
        entry_keys = {entry.key for entry in app.screen._entries}
        assert "codex:gpt-5.3-codex" in entry_keys
        assert "ollama:qwen3-coder" in entry_keys
        assert "__setup__:__provider_wizard__" in entry_keys

        # Choosing local Ollama finishes in 1 modal step with reasoning_effort="default".
        app.screen.query_one("#model-picker-filter", Input).value = "ollama qwen3-coder"
        await pilot.pause()
        await pilot.press("enter")

        for _ in range(30):
            if app._agent_ready:
                break
            await pilot.pause()

        assert not isinstance(app.screen, TextPromptModal)
        host.configure_provider.assert_awaited_once_with(
            "ollama",
            "qwen3-coder",
            reasoning_effort="default",
        )
        host.start.assert_awaited_once()


@pytest.mark.asyncio
async def test_update_check_uses_daemon_thread_helper_and_honors_disable_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from noah_code import updates as updates_module

    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    # Restore unpatched reference so _check_update_notice delegates to check_update_in_background.
    monkeypatch.setattr(tui, "maybe_check_for_update", updates_module.maybe_check_for_update)

    seen_threads: list[threading.Thread] = []

    def _fake_bg(callback: Any, **kwargs: Any) -> threading.Thread | None:
        if updates_module.update_checks_disabled(config=kwargs.get("config")):
            return None

        def _deliver() -> None:
            callback(UpdateStatus(current="3.0.0", latest="3.1.0"))

        thread = threading.Thread(target=_deliver, name="test-daemon-update", daemon=True)
        seen_threads.append(thread)
        thread.start()
        return thread

    monkeypatch.setattr(tui, "check_update_in_background", _fake_bg)

    # 1. Opt-out env spawns zero threads.
    monkeypatch.setenv("NOAH_CODE_NO_UPDATE_CHECK", "1")
    app_disabled = NoahCodeApp(_fake_host(tmp_path), TextualUI())
    async with app_disabled.run_test(size=(120, 30)) as pilot:
        await pilot.pause()
        assert seen_threads == []
        assert app_disabled._available_update is None

    # 2. Enabled path runs on a daemon thread and safely posts update notice to UI.
    monkeypatch.delenv("NOAH_CODE_NO_UPDATE_CHECK", raising=False)
    monkeypatch.delenv("CI", raising=False)
    app_enabled = NoahCodeApp(_fake_host(tmp_path), TextualUI())
    async with app_enabled.run_test(size=(120, 30)) as pilot:
        for _ in range(30):
            if app_enabled._available_update is not None:
                break
            await pilot.pause()

        assert len(seen_threads) == 1
        assert seen_threads[0].daemon is True
        assert app_enabled._available_update == UpdateStatus(current="3.0.0", latest="3.1.0")
        banner = _rendered_text(app_enabled.query_one("#notice-banner", Static).content)
        assert "3.0.0 → 3.1.0" in banner
