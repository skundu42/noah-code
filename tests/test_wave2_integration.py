"""Wave 2 end-to-end integration & headless Textual Pilot tests."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from rich.console import Console
from textual.events import Paste
from textual.widgets import Input, Static

from noah_code.agent import _effective_context_window, _is_small_or_local_model
from noah_code.approvals import ApprovalRequest
from noah_code.checkpoints import CheckpointManager
from noah_code.composer import clear_workspace_index_cache
from noah_code.config import NoahCodeConfig, RetryConfig
from noah_code.events import HostEvent, HostEventKind
from noah_code.host import AgentHost
from noah_code.llm import ResilientLLM
from noah_code.model_catalog import ModelCapabilities
from noah_code.permissions import PermissionDecision
from noah_code.sessions import SessionMeta, SessionStore
from noah_code.themes import get_theme
from noah_code.ui import modals as modals_module
from noah_code.ui.composer_stash import PromptStashStore
from noah_code.ui.modals import (
    ActivityHistoryScreen,
    ActivityRecord,
    ApprovalModal,
    ContextVisibilityScreen,
    SelectableRichLog,
    _role_renderable,
)
from noah_code.ui.model_picker import QuickModelPickerModal
from noah_code.ui.palette import CommandPaletteModal
from noah_code.ui.textual_app import (
    MODEL_STREAM_FLUSH_SECONDS,
    ComposerTextArea,
    NoahCodeApp,
    RepositorySnapshot,
    TextualUI,
)
from noah_code.ui.theme_picker import ThemePickerModal
from noah_code.ui.timeline_screen import TimelineEntry, TimelineScreen
from noah_code.usage import UsageSnapshot
from noah_code.workspace import Workspace
from test_textual_tui import _disable_live_update_checks as _disable_live_update_checks
from test_textual_tui import _fake_host, _log_text, _rendered_text


def _init_git_repo(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q"], cwd=path, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=path, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=path, check=True)
    (path / "app.py").write_text("value = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "app.py"], cwd=path, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=path, check=True)
    return path


# ---------------------------------------------------------------------------
# 1. Model-adapter <-> agent-efficiency capabilities glue
# ---------------------------------------------------------------------------


def test_resilient_llm_exposes_model_capabilities_directly_to_agent() -> None:
    caps = ModelCapabilities(
        context_window=16_384,
        model_tier="local",
    )

    class FakeClient:
        model = "ollama/qwen2.5-coder:7b"
        context_window = None

        def __init__(self) -> None:
            self._model_capabilities = caps

        def count_tokens(self, text: str) -> int:
            return len(text)

    resilient = ResilientLLM(FakeClient(), RetryConfig())
    assert resilient.capabilities is caps
    assert resilient.model_capabilities is caps

    cfg = NoahCodeConfig(model="custom/opaque-model")
    assert _effective_context_window(cfg, resilient) == 16_384
    assert _is_small_or_local_model(cfg, resilient) is True


# ---------------------------------------------------------------------------
# 2. Themes + Live Preview (including auto and custom JSON themes)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_theme_picker_live_preview_esc_revert_and_auto_persist(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.toml"
    monkeypatch.setattr("noah_code.config._user_config_path", lambda: config_path)
    monkeypatch.setenv("NOAH_TERMINAL_THEME", "light")

    host = _fake_host(tmp_path)
    app = NoahCodeApp(host, TextualUI())
    async with app.run_test(size=(120, 36)) as pilot:
        assert app._theme_name == "atom-one-dark"

        # Ctrl+X t opens ThemePickerModal
        await pilot.press("ctrl+x", "t")
        await pilot.pause()
        assert isinstance(app.screen, ThemePickerModal)

        # Filtering & highlighting tokyo-night live-previews immediately
        filter_input = app.screen.query_one("#theme-picker-filter", Input)
        filter_input.value = "tokyo"
        await pilot.pause()
        assert app._theme_name == "tokyo-night"
        assert app.theme_palette.name == "tokyo-night"

        # Pressing Esc reverts to atom-one-dark without writing config.toml
        await pilot.press("escape")
        await pilot.pause()
        assert app._theme_name == "atom-one-dark"
        assert not config_path.exists()

        # Re-open via /theme and commit "auto" -> persists "auto" and applies daylight
        composer = app.query_one("#composer", ComposerTextArea)
        composer.text = "/theme"
        await pilot.pause()
        app.close_suggestions()
        await pilot.press("enter")
        await pilot.pause()
        assert isinstance(app.screen, ThemePickerModal)

        app.screen.query_one("#theme-picker-filter", Input).value = "auto"
        await pilot.pause()
        await pilot.press("enter")
        for _ in range(20):
            if app._theme_name == "auto" and config_path.exists():
                break
            await pilot.pause()

        assert app._theme_name == "auto"
        assert app.theme_palette.name == "daylight"
        assert 'theme = "auto"' in config_path.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 3. Zero-Freeze Async Fuzzy @ Completion + @agent + @sym:
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_async_fuzzy_at_completion_zero_os_walk_agents_and_symbols(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "src" / "noah_code" / "ui").mkdir(parents=True)
    (tmp_path / "src" / "noah_code" / "ui" / "textual_app.py").write_text(
        "class NoahCodeApp:\n    pass\n", encoding="utf-8"
    )
    clear_workspace_index_cache(tmp_path)

    def forbid_os_walk(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("synchronous os.walk must never run on the UI thread")

    monkeypatch.setattr(os, "walk", forbid_os_walk)

    host = _fake_host(tmp_path)
    app = NoahCodeApp(host, TextualUI())
    async with app.run_test(size=(120, 36)) as pilot:
        # Allow mount-triggered background workspace index refresh to complete.
        for _ in range(30):
            if app._matching_command_suggestions("@tapp"):
                break
            await pilot.pause(0.05)

        composer = app.query_one("#composer", ComposerTextArea)
        composer.text = "inspect @tapp"
        composer.cursor_location = (0, len(composer.text))
        await pilot.pause()
        assert app.suggestions_open
        invocations = [m.invocation for m in app._suggestion_matches]
        assert "@src/noah_code/ui/textual_app.py" in invocations
        menu_text = _rendered_text(app.query_one("#command-suggestions", Static).content)
        assert "file" in menu_text

        # @agent suggestion
        composer.text = "delegate @expl"
        composer.cursor_location = (0, len(composer.text))
        await pilot.pause()
        assert any(m.invocation == "@explore" for m in app._suggestion_matches)
        assert "agent" in _rendered_text(app.query_one("#command-suggestions", Static).content)

        # @sym: workspace symbol hook
        composer.text = "check @sym:Noah"
        composer.cursor_location = (0, len(composer.text))
        for _ in range(30):
            if any("NoahCodeApp" in m.invocation for m in app._suggestion_matches):
                break
            await pilot.pause(0.05)
        assert any(m.invocation == "@sym:NoahCodeApp" for m in app._suggestion_matches)
        assert "symbol" in _rendered_text(app.query_one("#command-suggestions", Static).content)


# ---------------------------------------------------------------------------
# 4. Unified Categorized Command Palette (Ctrl+P / Ctrl+K / Ctrl+X k)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_unified_command_palette_categories_dedup_and_quick_jump(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.toml"
    monkeypatch.setattr("noah_code.config._user_config_path", lambda: config_path)

    host = _fake_host(tmp_path)
    host.list_session_metas.return_value = [
        SimpleNamespace(
            session_id="sess9999aaaa",
            title="Refactor auth",
            mode="build",
            model="openai/gpt-5",
            worktree_name="",
            updated_at=time.time(),
        )
    ]
    app = NoahCodeApp(host, TextualUI())
    async with app.run_test(size=(120, 36)) as pilot:
        # Ctrl+X k opens CommandPaletteModal
        await pilot.press("ctrl+x", "k")
        await pilot.pause()
        assert isinstance(app.screen, CommandPaletteModal)

        # Verify deduplication: no duplicate "/diff" command alongside __ui_action__:review_changes
        ids = [item.id for item in app.screen._items]
        assert "__ui_action__:review_changes" in ids
        assert "/diff" not in ids
        # Verify domain jump sections are present
        categories = {item.category for item in app.screen._items}
        assert {"Actions", "Sessions", "Models", "Themes", "Agents"} <= categories

        # Quick-jump directly to a theme via palette
        app.screen.query_one("#palette-filter", Input).value = "Dracula"
        await pilot.pause()
        await pilot.press("enter")
        for _ in range(20):
            if app._theme_name == "dracula":
                break
            await pilot.pause()
        assert app._theme_name == "dracula"

        # Empty composer + Ctrl+K also opens CommandPaletteModal
        composer = app.query_one("#composer", ComposerTextArea)
        composer.text = ""
        composer.focus()
        await pilot.press("ctrl+k")
        await pilot.pause()
        assert isinstance(app.screen, CommandPaletteModal)
        await pilot.press("escape")


# ---------------------------------------------------------------------------
# 5. 1-Step Flat Model Picker & 1-Key Reasoning Variant Cycle
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_quick_model_picker_favorites_1step_switch_and_1key_reasoning_cycle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.toml"
    monkeypatch.setattr("noah_code.config._user_config_path", lambda: config_path)

    host = _fake_host(tmp_path)
    host.meta.model = "openai/gpt-5.3-codex"
    host.meta.reasoning_effort = "default"
    host.list_provider_infos.return_value = [
        SimpleNamespace(
            key="openrouter",
            label="OpenRouter",
            description="Unified API",
            model_hint="openrouter/PROVIDER/MODEL",
            credential_hint="OPENROUTER_API_KEY",
            configured=True,
            active=False,
        ),
        SimpleNamespace(
            key="openai",
            label="OpenAI",
            description="OpenAI API",
            model_hint="openai/MODEL",
            credential_hint="OPENAI_API_KEY",
            configured=True,
            active=True,
        ),
    ]
    app = NoahCodeApp(host, TextualUI())
    async with app.run_test(size=(120, 36)) as pilot:
        # Ctrl+L opens 1-step QuickModelPickerModal
        await pilot.press("ctrl+l")
        await pilot.pause()
        assert isinstance(app.screen, QuickModelPickerModal)

        # Filter and toggle favorite via Ctrl+F
        app.screen.query_one("#model-picker-filter", Input).value = "openrouter claude-sonnet-5.5"
        await pilot.pause()
        await pilot.press("ctrl+f")
        await pilot.pause(0.1)
        assert "openrouter:anthropic/claude-sonnet-5.5" in host.config.ui.favorite_models
        assert "favorite_models" in config_path.read_text(encoding="utf-8")

        # 1-step Enter switches directly without opening a second reasoning modal
        await pilot.press("enter")
        for _ in range(20):
            if host.configure_provider.await_count:
                break
            await pilot.pause()
        host.configure_provider.assert_awaited_once_with(
            "openrouter",
            "anthropic/claude-sonnet-5.5",
            reasoning_effort="default",
        )
        assert not isinstance(app.screen, QuickModelPickerModal)

        # 1-key reasoning effort cycle via Ctrl+X v (no modal, instant toast!)
        await pilot.press("ctrl+x", "v")
        await pilot.pause(0.1)
        assert host.handle_line.await_count >= 1
        called_cmd = host.handle_line.await_args.args[0]
        assert called_cmd.startswith("/reasoning ")
        notice = _rendered_text(app.query_one("#notice-banner", Static).content)
        assert "Reasoning effort:" in notice


# ---------------------------------------------------------------------------
# 6. Leader Keybinds + Config Overrides
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_leader_keybinds_pending_hint_cancel_and_config_override(tmp_path: Path) -> None:
    host = _fake_host(tmp_path)
    host.config.keybinds = {"themes": "z"}
    app = NoahCodeApp(host, TextualUI())
    async with app.run_test(size=(120, 36)) as pilot:
        composer = app.query_one("#composer", ComposerTextArea)
        composer.focus()

        # Arm leader chord with Ctrl+X -> shows pending hint
        await pilot.press("ctrl+x")
        await pilot.pause()
        assert app._leader_keys.is_pending is True
        hint_text = _rendered_text(app.query_one("#context-hint", Static).content)
        assert "Ctrl+X …" in hint_text

        # Escape cancels pending chord cleanly
        await pilot.press("escape")
        await pilot.pause()
        assert app._leader_keys.is_pending is False

        # Custom override Ctrl+X z opens ThemePickerModal
        await pilot.press("ctrl+x", "z")
        await pilot.pause()
        assert isinstance(app.screen, ThemePickerModal)
        await pilot.press("escape")


# ---------------------------------------------------------------------------
# 7. Rich Transcript: Inline Diffs, Approval Diff, Separated Reasoning,
#    Per-Block Code Headers (6 blocks), Ctrl+F Highlight, Activity Targeting
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_rich_transcript_inline_diffs_reasoning_code_headers_find_and_activity_click(
    tmp_path: Path,
) -> None:
    host = _fake_host(tmp_path)
    host.config.ui.show_reasoning = True
    ui = TextualUI()
    app = NoahCodeApp(host, ui)

    sample_diff = "@@ -1,2 +1,2 @@\n-old_val = 1\n+new_val = 2\n"
    six_blocks_md = "\n\n".join(
        f"Block {i}:\n```python\nval_{i} = {i}\n```" for i in range(1, 7)
    )

    async with app.run_test(size=(120, 36)) as pilot:
        # 1. Streaming reasoning separated from answer + tool_progress heartbeat
        ui.render(HostEvent(HostEventKind.MODEL_STREAM, "", meta={"phase": "start", "call_id": "s1"}))
        ui.render(
            HostEvent(
                HostEventKind.MODEL_STREAM,
                "Inspecting architecture first.",
                meta={"phase": "reasoning", "call_id": "s1"},
            )
        )
        ui.render(
            HostEvent(
                HostEventKind.MODEL_STREAM,
                "Final answer text.",
                meta={"phase": "text", "call_id": "s1"},
            )
        )
        ui.render(
            HostEvent(
                HostEventKind.MODEL_STREAM,
                "Streaming execute_python (2,048 chars)…",
                meta={"phase": "tool_progress", "call_id": "s1"},
            )
        )
        await pilot.pause(MODEL_STREAM_FLUSH_SECONDS + 0.05)
        assert "Inspecting architecture first." not in app._model_preview
        assert "Final answer text." in app._model_preview
        preview_rendered = _rendered_text(app.query_one("#model-stream-preview", Static).content)
        assert "Thinking" in preview_rendered
        assert "Final answer text." in preview_rendered
        assert "execute_python" not in preview_rendered
        status_rendered = _rendered_text(app.query_one("#working-status", Static).content)
        assert "Preparing next step" in status_rendered
        assert "execute_python" not in status_rendered
        ui.render(HostEvent(HostEventKind.MODEL_STREAM, "", meta={"phase": "finish", "call_id": "s1"}))
        await pilot.pause()

        # 2. Inline edit diff card on TOOL_FINISH + activity click targeting
        ui.render(HostEvent(HostEventKind.TOOL_START, "Reading a.py", meta={"activity_id": "act-1", "tool": "read"}))
        ui.render(HostEvent(HostEventKind.TOOL_FINISH, "done", meta={"activity_id": "act-1", "tool": "read"}))
        ui.render(HostEvent(HostEventKind.TOOL_START, "Editing app.py", meta={"activity_id": "act-2", "tool": "edit"}))
        ui.render(
            HostEvent(
                HostEventKind.TOOL_FINISH,
                "edited",
                meta={
                    "activity_id": "act-2",
                    "tool": "edit",
                    "diff_path": "src/app.py",
                    "edit_diff": sample_diff,
                    "added_lines": 1,
                    "removed_lines": 1,
                },
            )
        )
        await pilot.pause()
        conv = app.query_one("#conversation", SelectableRichLog)
        transcript_text = _log_text(conv)
        assert "src/app.py" in transcript_text
        assert "+1 -1" in transcript_text
        assert "new_val = 2" in transcript_text

        # Multi-file edit_diffs using event_bridge's "path" key preserves each file label & recent files
        ui.render(HostEvent(HostEventKind.TOOL_START, "Patching 2 files", meta={"activity_id": "act-3", "tool": "apply_patch"}))
        ui.render(
            HostEvent(
                HostEventKind.TOOL_FINISH,
                "patched 2 files",
                meta={
                    "activity_id": "act-3",
                    "tool": "apply_patch",
                    "diff_path": "src/first.py",
                    "edit_diff": "@@ -1 +1 @@\n-a\n+b\n",
                    "added_lines": 2,
                    "removed_lines": 2,
                    "edit_diffs": [
                        {
                            "path": "src/first.py",
                            "edit_diff": "@@ -1 +1 @@\n-first_old = 1\n+first_new = 2\n",
                            "added_lines": 1,
                            "removed_lines": 1,
                        },
                        {
                            "path": "src/second.py",
                            "edit_diff": "@@ -1 +1 @@\n-second_old = 3\n+second_new = 4\n",
                            "added_lines": 1,
                            "removed_lines": 1,
                        },
                    ],
                },
            )
        )
        await pilot.pause()
        multi_text = _log_text(conv)
        assert "src/first.py" in multi_text
        assert "src/second.py" in multi_text
        assert "second_new = 4" in multi_text
        assert "src/first.py" in app._recent_touched_files
        assert "src/second.py" in app._recent_touched_files

        # Verify ACTIVITY entry carries click target with activity_id
        act_entry = next(e for e in app._transcript_entries if e.activity_id == "act-2")
        act_group = _role_renderable(act_entry, app.theme_palette)
        console = Console(width=120, force_terminal=True)
        clicks = [
            str(seg.style.meta.get("@click"))
            for seg in console.render(act_group)
            if seg.style and seg.style.meta and seg.style.meta.get("@click")
        ]
        assert "app.activity_history('act-2')" in clicks

        # Calling action_activity_history('act-1') selects act-1 instead of index 0 (act-2)
        app.action_activity_history("act-1")
        await pilot.pause()
        assert isinstance(app.screen, ActivityHistoryScreen)
        assert app.screen._selected is not None
        assert app.screen._selected.activity_id == "act-1"
        await pilot.press("escape")
        await pilot.pause()

        # 3. 6 fenced code blocks all render per-block headers (no 4-block cap!)
        ui.render(HostEvent(HostEventKind.MESSAGE, six_blocks_md))
        await pilot.pause()
        conv_text = _log_text(conv)
        for idx in range(1, 7):
            assert f"Copy #{idx}" in conv_text

        # 4. Ctrl+F visibly highlights matches & active match in SelectableRichLog
        await pilot.press("ctrl+f")
        await pilot.pause()
        find_input = app.query_one("#transcript-find-input", Input)
        find_input.value = "val_5"
        await pilot.pause()
        assert app._find_matches
        active_row = app._find_matches[app._find_index]
        assert conv._search_query == "val_5"
        assert conv._search_active_row == active_row
        # Rendered strip at active match row carries the accent highlight bgcolor
        y_in_view = active_row - int(conv.scroll_offset.y)
        strip = conv.render_line(y_in_view)
        accent_bg = app.theme_palette.accent.lower()
        assert any(
            seg.style is not None
            and seg.style.bgcolor is not None
            and seg.style.bgcolor.name.lower() == accent_bg
            for seg in strip
            if "val_5" in seg.text or seg.text.strip()
        )
        # Verify Ctrl+F also finds text inside inline edit diff cards
        find_input.value = "new_val = 2"
        await pilot.pause()
        assert app._find_matches
        await pilot.press("escape")
        await pilot.pause()
        assert conv._search_query == ""

        # 5. ApprovalModal renders inline edit diff preview when metadata provided
        decision = PermissionDecision(
            category="edit",
            target="src/app.py",
            action="ask",
            matching_rule=None,
            reason="confirm edit",
            remember_pattern="src/app.py",
        )
        req = ApprovalRequest(
            id="req-diff",
            decision=decision,
            created_at=time.time(),
            future=asyncio.get_running_loop().create_future(),
        )
        req.edit_diff = sample_diff  # type: ignore[attr-defined]
        req.diff_path = "src/app.py"  # type: ignore[attr-defined]
        await app.push_screen(ApprovalModal(req))
        await pilot.pause()
        assert isinstance(app.screen, ApprovalModal)
        diff_widget = app.screen.query_one("#approval-diff-preview", Static)
        diff_rendered = _rendered_text(diff_widget.content)
        assert "src/app.py" in diff_rendered
        assert "new_val = 2" in diff_rendered
        await pilot.press("escape")


# ---------------------------------------------------------------------------
# 8. Composer Paste Chips & Persistent /stash
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_composer_paste_chips_expand_on_submit_and_persistent_stash(
    tmp_path: Path,
) -> None:
    host = _fake_host(tmp_path)
    app = NoahCodeApp(host, TextualUI())
    large_paste = "\n".join(f"line_{i} = {i}" for i in range(1, 10))

    async with app.run_test(size=(120, 36)) as pilot:
        composer = app.query_one("#composer", ComposerTextArea)
        composer.focus()

        # Paste >= 6 lines collapses into a chip token and shows chip bar
        await composer._on_paste(Paste(large_paste))
        await pilot.pause()
        assert "[Pasted text #1 · 9 lines]" in composer.text
        assert "PASTED" in _rendered_text(app.query_one("#input-context", Static).content)

        # Triggering action_submit while ApprovalModal is active must NOT wipe paste chips!
        modal_req = ApprovalRequest(
            id="req-keep-chips",
            decision=PermissionDecision(
                category="shell",
                target="pytest",
                action="ask",
                matching_rule=None,
                reason="confirm",
                remember_pattern="pytest",
            ),
            created_at=time.time(),
            future=asyncio.get_running_loop().create_future(),
        )
        await app.push_screen(ApprovalModal(modal_req))
        await pilot.pause()
        app.action_submit()
        await pilot.pause()
        assert len(app._paste_chips) == 1
        assert host.handle_line.await_count == 0
        await pilot.press("escape")
        await pilot.pause()

        # Submitting expands the paste chip losslessly
        composer.insert("Explain:\n")
        app.action_submit()
        for _ in range(20):
            if host.handle_line.await_count:
                break
            await pilot.pause()
        submitted = host.handle_line.await_args.args[0]
        assert large_paste in submitted
        assert "[Pasted text #" not in submitted

        # Persistent /stash push / list / apply / pop / drop
        composer.text = "/stash push My saved refactoring draft"
        app.close_suggestions()
        app.action_submit()
        await pilot.pause()
        store = PromptStashStore(tmp_path)
        assert len(store.list()) == 1
        assert store.list()[0].text == "My saved refactoring draft"

        composer.text = "/stash apply"
        app.close_suggestions()
        app.action_submit()
        await pilot.pause()
        assert composer.text == "My saved refactoring draft"
        assert len(store.list()) == 1

        composer.text = "/stash pop"
        app.close_suggestions()
        app.action_submit()
        await pilot.pause()
        assert composer.text == "My saved refactoring draft"
        assert store.list() == []


# ---------------------------------------------------------------------------
# 9. TimelineScreen, /fork, /export, /checkpoints restore, /undo --conversation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_timeline_screen_wiring_and_host_fork_export_checkpoints_undo_conversation(
    tmp_path: Path,
) -> None:
    from nooa.events import Message, Task
    from nooa.runtime import EventManager

    repo = _init_git_repo(tmp_path / "repo")
    store = SessionStore(tmp_path / "sessions")
    ws = Workspace(root=repo)
    meta = store.create(ws, mode="build", model="openai/gpt-5")
    meta = store.rename(meta.session_id, "Main chat")
    storage = store.open_storage(meta.session_id)
    manager = EventManager(storage.event_backend)
    try:
        manager.add(Task(prompt="First prompt"))
        manager.add(Message(content="First reply"))
        manager.add(Task(prompt="Second prompt"))
        manager.add(Message(content="Second reply"))
    finally:
        storage.close()

    cp_mgr = CheckpointManager(repo, meta.session_id)
    cp1 = cp_mgr.capture("turn 1")
    assert cp1 is not None
    (repo / "app.py").write_text("value = 2\n", encoding="utf-8")
    cp2 = cp_mgr.capture("turn 2")
    assert cp2 is not None
    (repo / "app.py").write_text("value = 3\n", encoding="utf-8")

    # Build a lightweight host with real store + real checkpoint manager
    events_seen: list[HostEvent] = []
    ui = SimpleNamespace(
        render=events_seen.append,
        set_status=lambda _s: None,
        set_busy=lambda _b: None,
    )
    host = AgentHost(ws, NoahCodeConfig(session_dir=tmp_path / "sessions"), ui=ui)
    host.meta = meta
    host._checkpoints = cp_mgr
    host._agent = MagicMock(mode="build")
    host._agent.journal.latest_turn.return_value = None
    host._agent.journal.undo.side_effect = RuntimeError("nothing to undo")
    host._persist_async = AsyncMock()
    switched_to: list[str] = []

    async def fake_switch(sid: str) -> SessionMeta:
        switched_to.append(sid)
        loaded = store.load_meta(sid)
        host.meta = loaded
        return loaded

    host.switch_session = fake_switch  # type: ignore[method-assign]

    # /export md to workspace file
    await host.handle_line("/export md exports/chat.md")
    exported_md = repo / "exports" / "chat.md"
    assert exported_md.is_file()
    md_text = exported_md.read_text(encoding="utf-8")
    assert "First prompt" in md_text and "Second reply" in md_text

    # /export json to workspace file
    await host.handle_line("/export json exports/chat.json")
    exported_json = json.loads((repo / "exports" / "chat.json").read_text(encoding="utf-8"))
    assert exported_json["session"]["session_id"] == meta.session_id

    # /checkpoints restore 1 restores value = 1
    await host.handle_line("/checkpoints restore 1")
    assert (repo / "app.py").read_text(encoding="utf-8") == "value = 1\n"

    # /fork 1 forks session keeping only turn 1
    await host.handle_line("/fork 1")
    assert switched_to
    forked_events = store.load_all_events(switched_to[-1])
    prompts = [e.payload.get("prompt") for e in forked_events if e.event_type == "Task"]
    assert prompts == ["First prompt"]

    # Switch back to original session and run /undo --checkpoint --conversation
    host.meta = meta
    (repo / "app.py").write_text("value = 99\n", encoding="utf-8")
    await host.handle_line("/undo --checkpoint --conversation")
    assert (repo / "app.py").read_text(encoding="utf-8") == "value = 1\n"
    rewound_events = store.load_all_events(host.meta.session_id)
    rewound_prompts = [e.payload.get("prompt") for e in rewound_events if e.event_type == "Task"]
    assert rewound_prompts == ["First prompt"]

    # TUI /timeline opens TimelineScreen and handles restore_prompt
    tui_host = _fake_host(repo)
    tui_host.store = store
    tui_host.meta = meta
    tui_host._checkpoints = cp_mgr
    app = NoahCodeApp(tui_host, TextualUI())
    async with app.run_test(size=(120, 36)) as pilot:
        composer = app.query_one("#composer", ComposerTextArea)
        composer.text = "/timeline"
        app.close_suggestions()
        app.action_submit()
        await pilot.pause(0.1)
        assert isinstance(app.screen, TimelineScreen)
        for _ in range(20):
            if app.screen._entries:
                break
            await pilot.pause(0.05)
        assert len(app.screen._entries) == 2
        # Press 'r' to restore prompt into composer
        await pilot.press("r")
        await pilot.pause()
        assert composer.text == "First prompt"


# ---------------------------------------------------------------------------
# 10. Audit Bug Fixes & Multi-Viewport Dark/Light Matrix
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_audit_fixes_editor_goto_notice_queue_and_narrow_telemetry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "src" / "demo.py"
    target.parent.mkdir(parents=True)
    target.write_text("x = 1\n", encoding="utf-8")

    host = _fake_host(tmp_path)
    host.usage_snapshot.return_value = UsageSnapshot(
        calls=2,
        failed_calls=0,
        prompt_tokens=12_000,
        cached_tokens=6_000,
        completion_tokens=1_200,
        reasoning_tokens=0,
        cost_usd=0.0425,
        llm_seconds=1.5,
        tool_output_chars=0,
        last_input_tokens=40_000,
        context_window=200_000,
    )
    app = NoahCodeApp(host, TextualUI())

    recorded_cmds: list[list[str]] = []

    def fake_run(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        if cmd and cmd[0] == "git":
            return subprocess.CompletedProcess(cmd, 1, stdout=b"")
        recorded_cmds.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr("noah_code.ui.textual_app.subprocess.run", fake_run)
    monkeypatch.setattr(
        modals_module,
        "get_registered_file_ref",
        lambda rid: ("src/demo.py", 42) if rid == "ref-42" else None,
        raising=False,
    )

    async with app.run_test(size=(80, 24)) as pilot:
        app._repository_snapshot = RepositorySnapshot("main", paths=())

        # VS Code uses --goto path:line
        monkeypatch.setenv("VISUAL", "")
        monkeypatch.setenv("EDITOR", "code")
        app.action_open_file_id("ref-42")
        await pilot.pause()
        assert recorded_cmds[-1] == ["code", "--goto", f"{target.resolve()}:42"]

        # Zed uses path:line
        monkeypatch.setenv("EDITOR", "zed")
        app.action_open_file_id("ref-42")
        await pilot.pause()
        assert recorded_cmds[-1] == ["zed", f"{target.resolve()}:42"]

        # Narrow 80-col telemetry compacts left hint so ctx % and $cost remain visible!
        app.update_chrome(force=True)
        await pilot.pause()
        hint_plain = _rendered_text(app.query_one("#context-hint", Static).content)
        assert "ctx 20%" in hint_plain or "20%" in hint_plain
        assert "$0.0425" in hint_plain

        # Concurrent notices preserve displaced notifications in queue & advance cleanly
        app._show_notice("First temporary notice", temporary=True)
        app._show_notice("Second temporary notice", temporary=True)
        banner_1 = _rendered_text(app.query_one("#notice-banner", Static).content)
        assert "Second temporary notice" in banner_1
        assert "(+1)" in banner_1
        app._advance_notice()
        banner_2 = _rendered_text(app.query_one("#notice-banner", Static).content)
        assert "First temporary notice" in banner_2


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(80, 24), (120, 36), (150, 42)])
@pytest.mark.parametrize("theme_name", ["atom-one-dark", "tokyo-night", "daylight", "one-light"])
async def test_viewport_and_theme_matrix_modals_and_transcript(
    tmp_path: Path,
    size: tuple[int, int],
    theme_name: str,
) -> None:
    host = _fake_host(tmp_path)
    host.config.ui.theme = theme_name
    ui = TextualUI()
    app = NoahCodeApp(host, ui)
    is_narrow = size[0] < 100

    async with app.run_test(size=size) as pilot:
        assert app.theme_palette.name == theme_name
        assert app.theme_palette == get_theme(theme_name)

        # Transcript renders cleanly with code headers and inline edit diff
        ui.render(HostEvent(HostEventKind.MESSAGE, "Hello\n\n```py\nx = 1\n```"))
        ui.render(
            HostEvent(
                HostEventKind.TOOL_FINISH,
                "Edit a.py",
                meta={
                    "activity_id": "a1",
                    "diff_path": "a.py",
                    "edit_diff": "@@ -1 +1 @@\n-old\n+new\n",
                    "added_lines": 1,
                    "removed_lines": 1,
                },
            )
        )
        await pilot.pause()
        assert "Copy #1" in _log_text(app.query_one("#conversation", SelectableRichLog))

        # Responsive narrow class on ContextVisibilityScreen, ActivityHistoryScreen, TimelineScreen
        for screen_obj in (
            ContextVisibilityScreen(host),
            ActivityHistoryScreen([ActivityRecord(activity_id="a1", label="Edit a.py")]),
            TimelineScreen(
                entries=[
                    TimelineEntry(
                        turn_index=1,
                        insertion_order=1,
                        event_id="e1",
                        prompt="Ship it",
                    )
                ]
            ),
        ):
            await app.push_screen(screen_obj)
            await pilot.pause()
            assert screen_obj.has_class("narrow") is is_narrow
            await pilot.press("escape")
            await pilot.pause()


@pytest.mark.asyncio
@pytest.mark.parametrize("theme_name", ["tokyo-night", "daylight"])
async def test_wave1_modals_use_nc_theme_tokens_and_live_preview_retints_rows(
    tmp_path: Path,
    theme_name: str,
) -> None:
    from rich.text import Text as RichText
    from textual.widgets import OptionList

    from noah_code.tools.git_tools import DiffFile, DiffReview
    from noah_code.ui.diff_screen import DiffReviewScreen

    host = _fake_host(tmp_path)
    host.config.ui.theme = theme_name
    host.list_provider_infos.return_value = [
        SimpleNamespace(
            key="openai",
            label="OpenAI",
            description="OpenAI API",
            model_hint="openai/MODEL",
            credential_hint="OPENAI_API_KEY",
            configured=True,
            active=True,
        )
    ]
    pal = get_theme(theme_name)
    app = NoahCodeApp(host, TextualUI())

    async with app.run_test(size=(120, 36)) as pilot:
        # 1. CommandPaletteModal resolves $nc-* tokens (not stock Textual $surface/$primary/$background)
        await pilot.press("ctrl+p")
        await pilot.pause()
        assert isinstance(app.screen, CommandPaletteModal)
        assert app.screen.query_one("#palette-dialog").styles.background.hex.lower() == pal.surface.lower()
        assert app.screen.query_one("#palette-title").styles.color.hex.lower() == pal.accent.lower()
        assert app.screen.query_one("#palette-list").styles.background.hex.lower() == pal.canvas.lower()
        assert app.screen.query_one("#palette-filter").styles.background.hex.lower() == pal.canvas.lower()
        assert app.screen.query_one("#palette-hint").styles.color.hex.lower() == pal.muted.lower()
        await pilot.press("escape")
        await pilot.pause()

        # 2. QuickModelPickerModal resolves $nc-* tokens
        await pilot.press("ctrl+l")
        await pilot.pause()
        assert isinstance(app.screen, QuickModelPickerModal)
        assert app.screen.query_one("#model-picker-dialog").styles.background.hex.lower() == pal.surface.lower()
        assert app.screen.query_one("#model-picker-title").styles.color.hex.lower() == pal.accent.lower()
        assert app.screen.query_one("#model-picker-list").styles.background.hex.lower() == pal.canvas.lower()
        assert app.screen.query_one("#model-picker-filter").styles.background.hex.lower() == pal.canvas.lower()
        assert app.screen.query_one("#model-picker-hint").styles.color.hex.lower() == pal.muted.lower()
        await pilot.press("escape")
        await pilot.pause()

        # 3. ThemePickerModal resolves $nc-* tokens & live-preview re-tints rows in-place across dark <-> light
        await pilot.press("ctrl+x", "t")
        await pilot.pause()
        assert isinstance(app.screen, ThemePickerModal)
        assert app.screen.query_one("#theme-picker-dialog").styles.background.hex.lower() == pal.surface.lower()
        assert app.screen.query_one("#theme-picker-list").styles.background.hex.lower() == pal.canvas.lower()

        target_theme = "daylight" if not pal.is_light else "tokyo-night"
        target_pal = get_theme(target_theme)
        opt_list = app.screen.query_one("#theme-picker-list", OptionList)
        target_idx = next(
            idx for idx, (row, _) in enumerate(app.screen._filtered) if row.name == target_theme
        )
        opt_list.highlighted = target_idx
        await pilot.pause()

        assert app._theme_name == target_theme
        assert opt_list.highlighted == target_idx
        assert app.screen.query_one("#theme-picker-dialog").styles.background.hex.lower() == target_pal.surface.lower()
        assert app.screen.query_one("#theme-picker-list").styles.background.hex.lower() == target_pal.canvas.lower()
        prompt = opt_list.get_option_at_index(target_idx).prompt
        assert isinstance(prompt, RichText)
        assert any(
            target_pal.text.lower() in str(span.style).lower()
            for span in prompt.spans
        )
        assert not any(
            pal.text.lower() in str(span.style).lower()
            for span in prompt.spans
        )
        await pilot.press("escape")
        await pilot.pause()
        assert app._theme_name == theme_name

        # 4. DiffReviewScreen #diff-hint fits cleanly without clipping U undo · Esc at 120 cols
        review = DiffReview(
            [
                DiffFile(
                    "app.py",
                    "unstaged",
                    "modified",
                    additions=1,
                    deletions=1,
                    patch="--- a/app.py\n+++ b/app.py\n@@ -1 +1 @@\n-old\n+new\n",
                    loaded=True,
                )
            ]
        )
        diff_screen = DiffReviewScreen(host, review)
        await app.push_screen(diff_screen)
        await pilot.pause()
        diff_hint = diff_screen.query_one("#diff-hint", Static)
        hint_plain = _rendered_text(diff_hint.content)
        assert "U undo · Esc" in hint_plain
        assert len(hint_plain) <= diff_hint.content_size.width
        await pilot.press("escape")
        await pilot.pause()


@pytest.mark.asyncio
async def test_google_account_picker_uses_agent_instead_of_key_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("noah_code.config._user_config_path", lambda: tmp_path / "config.toml")
    host = _fake_host(tmp_path)
    host.meta.reasoning_effort = "default"
    host.list_provider_infos.return_value = [
        SimpleNamespace(key="antigravity", label="Google AI Account", configured=True),
    ]
    app = NoahCodeApp(host, TextualUI())
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.press("ctrl+l")
        await pilot.pause()
        assert isinstance(app.screen, QuickModelPickerModal)
        app.screen.query_one("#model-picker-filter", Input).value = "antigravity"
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        assert isinstance(app.screen, modals_module.ConfirmationModal)
        host.configure_provider.assert_not_awaited()
        await pilot.press("y")
        await pilot.pause()
        host.configure_provider.assert_awaited_once_with(
            "antigravity", "auto", reasoning_effort="default"
        )
