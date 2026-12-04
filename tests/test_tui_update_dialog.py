"""Comprehensive tests for the startup UpdateAvailableModal, /update command, and zero-underline theming."""

from __future__ import annotations

import importlib
import json
import threading
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from rich.segment import Segment
from textual.widgets import Button, Input, Label, Static

from noah_code import updates
from noah_code.config import NoahCodeConfig
from noah_code.themes import get_theme
from noah_code.ui import textual_app as tui
from noah_code.ui.modals import NoticeDetailsScreen, TextPromptModal, UpdateAvailableModal
from noah_code.ui.model_picker import QuickModelPickerModal
from noah_code.ui.palette import CommandPaletteModal
from noah_code.ui.textual_app import NoahCodeApp, TextualUI
from noah_code.updates import UpdateError, UpdateStatus, UpgradePlan

_tui_helpers: Any = importlib.import_module("test_textual_tui")
_fake_host: Any = _tui_helpers._fake_host
_rendered_text: Any = _tui_helpers._rendered_text


@pytest.fixture(autouse=True)
def _isolate_update_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep every test isolated from user XDG state and live PyPI requests."""

    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.delenv("NOAH_CODE_NO_UPDATE_CHECK", raising=False)
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.setattr(tui, "maybe_check_for_update", lambda **_kwargs: None)


def _rendered_widget_segments(widget: Any) -> list[Segment]:
    segments: list[Segment] = []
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


async def _wait_for_screen(app: NoahCodeApp, pilot: Any, screen_cls: type[Any], steps: int = 40) -> Any:
    for _ in range(steps):
        if isinstance(app.screen, screen_cls) and app.screen.is_mounted:
            await pilot.pause()
            return app.screen
        await pilot.pause()
    raise AssertionError(f"Expected {screen_cls.__name__}, got {type(app.screen).__name__}")


@pytest.mark.asyncio
async def test_startup_auto_pushes_update_modal_and_skips_when_dismissed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    status = UpdateStatus(current="3.0.0", latest="3.1.0")
    uv_plan = UpgradePlan(
        method="uv tool",
        can_self_upgrade=True,
        command="uv tool upgrade --no-build noah-code",
    )
    monkeypatch.setattr(tui, "maybe_check_for_update", lambda **_kwargs: status)
    monkeypatch.setattr(updates, "describe_upgrade_plan", lambda: uv_plan)

    # 1. First open: update is available and not dismissed -> modal opens automatically.
    app = NoahCodeApp(_fake_host(tmp_path), TextualUI())
    async with app.run_test(size=(120, 36)) as pilot:
        modal = await _wait_for_screen(app, pilot, UpdateAvailableModal)
        assert modal.status == status
        assert modal.plan == uv_plan
        assert "UPDATE AVAILABLE" in _rendered_text(modal.query_one("#update-title", Label).content)
        assert "Noah Code v3.0.0 → v3.1.0" in _rendered_text(
            modal.query_one("#update-version", Static).content
        )
        assert uv_plan.command in _rendered_text(modal.query_one("#update-command", Static).content)
        # Notice banner still preserved alongside modal.
        banner = app.query_one("#notice-banner", Static)
        assert banner.styles.display == "block"
        assert "3.0.0 → 3.1.0" in _rendered_text(banner.content)

    # 2. Persist dismissal -> next open does NOT push UpdateAvailableModal for v3.1.0.
    updates.dismiss_update_version("3.1.0")
    app_dismissed = NoahCodeApp(_fake_host(tmp_path), TextualUI())
    async with app_dismissed.run_test(size=(120, 36)) as pilot:
        for _ in range(25):
            if app_dismissed._available_update is not None:
                break
            await pilot.pause()
        await pilot.pause()
        assert app_dismissed._available_update == status
        assert not isinstance(app_dismissed.screen, UpdateAvailableModal)


@pytest.mark.asyncio
async def test_later_reprompts_next_open_while_skip_persists_until_newer_version(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    v31 = UpdateStatus(current="3.0.0", latest="3.1.0")
    v32 = UpdateStatus(current="3.0.0", latest="3.2.0")
    uv_plan = UpgradePlan(
        method="uv tool",
        can_self_upgrade=True,
        command="uv tool upgrade --no-build noah-code",
    )
    monkeypatch.setattr(updates, "describe_upgrade_plan", lambda: uv_plan)
    monkeypatch.setattr(tui, "maybe_check_for_update", lambda **_kwargs: v31)

    # 1. Press Later (l) -> closes cleanly without persisting dismissal.
    app1 = NoahCodeApp(_fake_host(tmp_path), TextualUI())
    async with app1.run_test(size=(120, 36)) as pilot:
        await _wait_for_screen(app1, pilot, UpdateAvailableModal)
        await pilot.press("l")
        await pilot.pause()
        assert not isinstance(app1.screen, UpdateAvailableModal)
        assert updates.is_update_dismissed("3.1.0") is False
        assert app1.query_one("#notice-banner", Static).styles.display == "block"

    # 2. Next open shows v3.1.0 again; press Skip (s) -> persists dismissal & updates notice.
    app2 = NoahCodeApp(_fake_host(tmp_path), TextualUI())
    async with app2.run_test(size=(120, 36)) as pilot:
        await _wait_for_screen(app2, pilot, UpdateAvailableModal)
        await pilot.press("s")
        await pilot.pause()
        assert not isinstance(app2.screen, UpdateAvailableModal)
        assert updates.is_update_dismissed("3.1.0") is True
        banner_text = _rendered_text(app2.query_one("#notice-banner", Static).content)
        assert "Skipped v3.1.0" in banner_text
        assert "/update" in banner_text

    # 3. Third open with same v3.1.0 does NOT pop the modal.
    app3 = NoahCodeApp(_fake_host(tmp_path), TextualUI())
    async with app3.run_test(size=(120, 36)) as pilot:
        for _ in range(25):
            if app3._available_update is not None:
                break
            await pilot.pause()
        await pilot.pause()
        assert not isinstance(app3.screen, UpdateAvailableModal)

    # 4. Newer version v3.2.0 DOES pop the modal!
    monkeypatch.setattr(tui, "maybe_check_for_update", lambda **_kwargs: v32)
    app4 = NoahCodeApp(_fake_host(tmp_path), TextualUI())
    async with app4.run_test(size=(120, 36)) as pilot:
        modal = await _wait_for_screen(app4, pilot, UpdateAvailableModal)
        assert modal.status == v32


@pytest.mark.asyncio
async def test_upgrade_now_success_switches_to_restart_and_sets_restart_flags(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    status = UpdateStatus(current="3.0.0", latest="3.1.0")
    uv_plan = UpgradePlan(
        method="uv tool",
        can_self_upgrade=True,
        command="uv tool upgrade --no-build noah-code",
    )
    started = threading.Event()
    release = threading.Event()
    calls: list[str] = []

    def slow_upgrade() -> str:
        calls.append("upgrade")
        started.set()
        release.wait(timeout=5.0)
        return "Updated noah-code v3.0.0 -> v3.1.0"

    monkeypatch.setattr(tui, "maybe_check_for_update", lambda **_kwargs: status)
    monkeypatch.setattr(updates, "describe_upgrade_plan", lambda: uv_plan)
    monkeypatch.setattr(updates, "upgrade", slow_upgrade)

    host = _fake_host(tmp_path)
    app = NoahCodeApp(host, TextualUI())

    async with app.run_test(size=(120, 36)) as pilot:
        modal = await _wait_for_screen(app, pilot, UpdateAvailableModal)
        upgrade_btn = modal.query_one("#update-upgrade", Button)
        assert modal.focused is upgrade_btn

        # Trigger upgrade with Enter on focused primary button.
        await pilot.press("enter")
        for _ in range(30):
            if started.is_set():
                break
            await pilot.pause()
        assert started.is_set()
        assert modal._upgrading is True
        assert modal.query_one("#update-upgrade", Button).disabled is True
        assert modal.query_one("#update-later", Button).disabled is True
        assert modal.query_one("#update-skip", Button).disabled is True

        # Escape mid-upgrade must NOT close the dialog and warns the user.
        await pilot.press("escape")
        await pilot.pause()
        assert isinstance(app.screen, UpdateAvailableModal)
        assert "in progress" in _rendered_text(modal.query_one("#update-status", Static).content).lower()

        # Let background upgrade finish.
        release.set()
        for _ in range(40):
            if modal._state == "upgraded":
                break
            await pilot.pause()

        assert calls == ["upgrade"]
        assert modal._state == "upgraded"
        status_text = _rendered_text(modal.query_one("#update-status", Static).content)
        assert "Upgraded to v3.1.0" in status_text
        assert "Restart Noah Code" in status_text

        restart_btn = modal.query_one("#update-restart", Button)
        keep_btn = modal.query_one("#update-keep-working", Button)
        assert restart_btn.display is True
        assert keep_btn.display is True
        assert modal.focused is restart_btn
        assert modal.query_one("#update-upgrade", Button).display is False

        # Press 'r' (Restart now) -> sets flags and exits cleanly with return_code 0.
        await pilot.press("r")
        await pilot.pause()

    assert app.restart_requested is True
    assert getattr(host, "_restart_after_exit", False) is True
    assert app.return_code == 0


@pytest.mark.asyncio
async def test_upgrade_now_keep_working_clears_available_update_and_notifies(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    status = UpdateStatus(current="3.0.0", latest="3.1.0")
    uv_plan = UpgradePlan(
        method="uv tool",
        can_self_upgrade=True,
        command="uv tool upgrade --no-build noah-code",
    )
    monkeypatch.setattr(tui, "maybe_check_for_update", lambda **_kwargs: status)
    monkeypatch.setattr(updates, "describe_upgrade_plan", lambda: uv_plan)
    monkeypatch.setattr(updates, "upgrade", lambda: "upgraded")

    host = _fake_host(tmp_path)
    app = NoahCodeApp(host, TextualUI())
    async with app.run_test(size=(120, 36)) as pilot:
        modal = await _wait_for_screen(app, pilot, UpdateAvailableModal)
        await pilot.press("u")
        for _ in range(40):
            if modal._state == "upgraded":
                break
            await pilot.pause()
        assert modal._state == "upgraded"

        # Esc chooses Keep working -> dismisses with "upgraded", app stays open.
        await pilot.press("escape")
        await pilot.pause()
        assert app.is_running
        assert not isinstance(app.screen, UpdateAvailableModal)
        assert app.restart_requested is False
        assert app._available_update is None
        banner_text = _rendered_text(app.query_one("#notice-banner", Static).content)
        assert "Upgraded to v3.1.0" in banner_text


@pytest.mark.asyncio
async def test_upgrade_now_remote_host_restart_detaches_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    status = UpdateStatus(current="3.0.0", latest="3.1.0")
    uv_plan = UpgradePlan(
        method="uv tool",
        can_self_upgrade=True,
        command="uv tool upgrade --no-build noah-code",
    )
    monkeypatch.setattr(tui, "maybe_check_for_update", lambda **_kwargs: status)
    monkeypatch.setattr(updates, "describe_upgrade_plan", lambda: uv_plan)
    monkeypatch.setattr(updates, "upgrade", lambda: "upgraded")

    host = _fake_host(tmp_path)
    host.is_remote = True
    host.detach = AsyncMock()
    app = NoahCodeApp(host, TextualUI())

    async with app.run_test(size=(120, 36)) as pilot:
        modal = await _wait_for_screen(app, pilot, UpdateAvailableModal)
        await pilot.press("u")
        for _ in range(40):
            if modal._state == "upgraded":
                break
            await pilot.pause()
        await pilot.press("r")
        await pilot.pause()

    assert app.restart_requested is True
    assert getattr(host, "_restart_after_exit", False) is True
    host.detach.assert_awaited_once()
    host.cancel_active_turn.assert_not_called()


@pytest.mark.asyncio
async def test_upgrade_now_failure_shows_error_fallback_and_copy_command(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    status = UpdateStatus(current="3.0.0", latest="3.1.0")
    uv_plan = UpgradePlan(
        method="uv tool",
        can_self_upgrade=True,
        command="uv tool upgrade --no-build noah-code",
    )
    copied: list[str] = []

    def boom() -> str:
        raise UpdateError("\x1b[31mnetwork timeout contacting PyPI\x1b[0m")

    monkeypatch.setattr(tui, "maybe_check_for_update", lambda **_kwargs: status)
    monkeypatch.setattr(updates, "describe_upgrade_plan", lambda: uv_plan)

    app = NoahCodeApp(_fake_host(tmp_path), TextualUI())
    async with app.run_test(size=(120, 36)) as pilot:
        modal = UpdateAvailableModal(
            status,
            uv_plan,
            upgrade_runner=boom,
            copy_command=lambda text: copied.append(text) or True,
        )
        results: list[str | None] = []
        app.push_screen(modal, callback=results.append)
        await pilot.pause()

        await pilot.press("u")
        for _ in range(40):
            if modal._state == "failed":
                break
            await pilot.pause()

        assert modal._state == "failed"
        status_text = _rendered_text(modal.query_one("#update-status", Static).content)
        assert "Upgrade failed:" in status_text
        assert "network timeout contacting PyPI" in status_text
        assert "\x1b" not in status_text
        assert uv_plan.command in status_text

        copy_btn = modal.query_one("#update-copy", Button)
        close_btn = modal.query_one("#update-close", Button)
        assert copy_btn.display is True
        assert close_btn.display is True
        assert modal.focused is copy_btn

        await pilot.press("c")
        await pilot.pause()
        assert copied == [uv_plan.command]
        assert f"Copied to clipboard: {uv_plan.command}" in _rendered_text(
            modal.query_one("#update-status", Static).content
        )

        await pilot.press("escape")
        await pilot.pause()
        assert results == ["later"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "command"),
    [
        ("pip", "pip install -U noah-code"),
        ("pipx", "pipx upgrade noah-code"),
        ("editable", "git pull && uv sync"),
    ],
)
async def test_non_uv_install_shows_copy_command_and_copies_exact_command(
    tmp_path: Path,
    method: Any,
    command: str,
) -> None:
    status = UpdateStatus(current="3.0.0", latest="3.1.0")
    plan = UpgradePlan(method=method, can_self_upgrade=False, command=command)
    copied: list[str] = []

    app = NoahCodeApp(_fake_host(tmp_path), TextualUI())
    async with app.run_test(size=(120, 36)) as pilot:
        modal = UpdateAvailableModal(
            status,
            plan,
            copy_command=lambda cmd: copied.append(cmd) or True,
        )
        app.push_screen(modal)
        await pilot.pause()

        assert modal.query_one("#update-upgrade", Button).display is False
        copy_btn = modal.query_one("#update-copy", Button)
        assert copy_btn.display is True
        assert modal.focused is copy_btn
        assert command in _rendered_text(modal.query_one("#update-command", Static).content)

        await pilot.press("c")
        await pilot.pause()
        assert copied == [command]
        assert f"Copied to clipboard: {command}" in _rendered_text(
            modal.query_one("#update-status", Static).content
        )


@pytest.mark.asyncio
async def test_update_modal_defers_during_cold_onboarding_and_opens_afterward(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    status = UpdateStatus(current="3.0.0", latest="3.1.0")
    uv_plan = UpgradePlan(
        method="uv tool",
        can_self_upgrade=True,
        command="uv tool upgrade --no-build noah-code",
    )
    monkeypatch.setattr("noah_code.config.user_default_model", lambda: None)
    monkeypatch.setattr(tui, "maybe_check_for_update", lambda **_kwargs: status)
    monkeypatch.setattr(updates, "describe_upgrade_plan", lambda: uv_plan)

    host = _fake_host(tmp_path)
    host.config = NoahCodeConfig()
    host.meta = None
    host._agent = None

    async def _start() -> Any:
        host._agent = MagicMock(mode="build")
        host.agent.mode = "build"
        host.meta = MagicMock(
            session_id="cold-upd-1234",
            model="ollama/qwen3-coder",
            title="untitled",
            worktree_name=None,
            reasoning_effort="default",
        )
        return host.meta

    host.start = AsyncMock(side_effect=_start)
    app = NoahCodeApp(host, TextualUI(), onboarding_required=True)

    async with app.run_test(size=(120, 36)) as pilot:
        # Onboarding QuickModelPickerModal opens cleanly; UpdateAvailableModal must NOT stack on top!
        await _wait_for_screen(app, pilot, QuickModelPickerModal)
        for _ in range(25):
            if app._available_update is not None:
                break
            await pilot.pause()
        await pilot.pause()

        assert isinstance(app.screen, QuickModelPickerModal)
        assert app._pending_update_modal == status
        assert app._update_dialog_shown is False

        # Complete onboarding by picking local Ollama.
        app.screen.query_one("#model-picker-filter", Input).value = "ollama qwen3-coder"
        await pilot.pause()
        await pilot.press("enter")

        # Once onboarding finishes and agent starts, pending UpdateAvailableModal opens cleanly!
        modal = await _wait_for_screen(app, pilot, UpdateAvailableModal, steps=60)
        assert not isinstance(app.screen, TextPromptModal)
        assert modal.status == status
        assert app._agent_ready is True


@pytest.mark.asyncio
async def test_update_modal_defers_while_busy_and_flushes_when_idle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    status = UpdateStatus(current="3.0.0", latest="3.1.0")
    uv_plan = UpgradePlan(
        method="uv tool",
        can_self_upgrade=True,
        command="uv tool upgrade --no-build noah-code",
    )
    monkeypatch.setattr(updates, "describe_upgrade_plan", lambda: uv_plan)

    ui = TextualUI()
    app = NoahCodeApp(_fake_host(tmp_path), ui)
    async with app.run_test(size=(120, 36)) as pilot:
        ui.set_busy(True)
        await pilot.pause()

        app._apply_update_status(status)
        await pilot.pause()
        assert not isinstance(app.screen, UpdateAvailableModal)
        assert app._pending_update_modal == status

        ui.set_busy(False)
        modal = await _wait_for_screen(app, pilot, UpdateAvailableModal)
        assert modal.status == status


@pytest.mark.asyncio
async def test_update_modal_defers_while_another_modal_open_and_opens_on_dismiss(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    status = UpdateStatus(current="3.0.0", latest="3.1.0")
    uv_plan = UpgradePlan(
        method="uv tool",
        can_self_upgrade=True,
        command="uv tool upgrade --no-build noah-code",
    )
    monkeypatch.setattr(updates, "describe_upgrade_plan", lambda: uv_plan)

    app = NoahCodeApp(_fake_host(tmp_path), TextualUI())
    async with app.run_test(size=(120, 36)) as pilot:
        app.push_screen(NoticeDetailsScreen("Details", "Reading details"))
        await pilot.pause()
        assert isinstance(app.screen, NoticeDetailsScreen)

        app._apply_update_status(status)
        await pilot.pause()
        # Must NOT stack on top of active modal!
        assert isinstance(app.screen, NoticeDetailsScreen)
        assert app._pending_update_modal == status

        await pilot.press("escape")
        modal = await _wait_for_screen(app, pilot, UpdateAvailableModal)
        assert modal.status == status


@pytest.mark.asyncio
async def test_slash_update_upgrade_and_command_palette_open_modal_on_demand(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    status = UpdateStatus(current="3.0.0", latest="3.1.0")
    uv_plan = UpgradePlan(
        method="uv tool",
        can_self_upgrade=True,
        command="uv tool upgrade --no-build noah-code",
    )
    monkeypatch.setattr(updates, "describe_upgrade_plan", lambda: uv_plan)
    monkeypatch.setattr(updates, "check_for_update", lambda **_kwargs: status)

    app = NoahCodeApp(_fake_host(tmp_path), TextualUI())
    async with app.run_test(size=(120, 36)) as pilot:
        # 1. /update when not cached queries check_for_update off-thread and opens modal.
        composer = app.query_one("#composer")
        composer.text = "/update"
        await pilot.pause()
        app.close_suggestions()
        await pilot.press("enter")

        modal = await _wait_for_screen(app, pilot, UpdateAvailableModal)
        assert modal.status == status
        # Skip v3.1.0
        await pilot.press("s")
        await pilot.pause()
        assert updates.is_update_dismissed("3.1.0") is True

        # 2. /upgrade alias still opens UpdateAvailableModal on demand even after skipping!
        composer.text = "/upgrade"
        await pilot.pause()
        app.close_suggestions()
        await pilot.press("enter")
        modal2 = await _wait_for_screen(app, pilot, UpdateAvailableModal)
        assert modal2.status == status
        await pilot.press("escape")
        await pilot.pause()

        # 3. Command Palette includes "Update Noah Code" and triggers action_update_noah.
        app.action_palette()
        palette = await _wait_for_screen(app, pilot, CommandPaletteModal)
        palette.query_one("#palette-filter", Input).value = "Update Noah Code"
        await pilot.pause()
        await pilot.press("enter")
        modal3 = await _wait_for_screen(app, pilot, UpdateAvailableModal)
        assert modal3.status == status
        await pilot.press("escape")
        await pilot.pause()

        # 4. When already up to date, /update shows up-to-date notice without pushing modal.
        app._available_update = None
        monkeypatch.setattr(
            updates,
            "check_for_update",
            lambda **_kwargs: UpdateStatus(current="3.1.0", latest="3.1.0"),
        )
        composer.text = "/update"
        await pilot.pause()
        app.close_suggestions()
        await pilot.press("enter")
        for _ in range(30):
            banner_text = _rendered_text(app.query_one("#notice-banner", Static).content)
            if "is up to date" in banner_text:
                break
            await pilot.pause()
        assert not isinstance(app.screen, UpdateAvailableModal)
        assert "Noah Code v3.1.0 is up to date" in _rendered_text(
            app.query_one("#notice-banner", Static).content
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("theme_name", ["tokyo-night", "daylight"])
@pytest.mark.parametrize("size", [(120, 36), (80, 24)])
async def test_update_modal_zero_underlines_and_no_dark_bleed_in_light_mode(
    tmp_path: Path,
    theme_name: str,
    size: tuple[int, int],
) -> None:
    status = UpdateStatus(current="3.0.0", latest="3.1.0")
    plan = UpgradePlan(
        method="uv tool",
        can_self_upgrade=True,
        command="uv tool upgrade --no-build noah-code",
    )
    host = _fake_host(tmp_path)
    host.config.ui.theme = theme_name
    app = NoahCodeApp(host, TextualUI())

    async with app.run_test(size=size) as pilot:
        palette = get_theme(theme_name)
        assert app.theme == ("textual-light" if palette.is_light else "textual-dark")

        modal = UpdateAvailableModal(
            status,
            plan,
            upgrade_runner=lambda: "ok",
            copy_command=lambda _cmd: True,
        )
        app.push_screen(modal)
        await pilot.pause()

        dialog = modal.query_one("#update-dialog")
        assert dialog.region.right <= size[0]
        assert dialog.region.bottom <= size[1]

        # Check every widget inside the modal for ZERO underlined segments.
        for widget in modal.query("*"):
            underlined = _underlined_segments(widget)
            assert underlined == [], (
                f"Unexpected underlined segment(s) in {widget!r} ({theme_name} {size}): {underlined!r}"
            )

        # Verify focusing secondary buttons also produces zero underlines.
        for btn_id in ("#update-later", "#update-skip", "#update-upgrade"):
            btn = modal.query_one(btn_id, Button)
            btn.focus()
            await pilot.pause()
            assert _underlined_segments(btn) == []

        # In light mode (daylight), command pill & dialog surfaces must NOT bleed dark/black backgrounds.
        if palette.is_light:
            cmd_widget = modal.query_one("#update-command", Static)
            for seg in _rendered_widget_segments(cmd_widget):
                if seg.style is not None and seg.style.bgcolor is not None:
                    bg_name = seg.style.bgcolor.name.lower()
                    assert bg_name not in {"black", "#000000", "#101012", "#1a1b26", "#1f2335"}
            assert modal.query_one("#update-dialog").styles.background.hex.lower() == palette.surface.lower()
            assert cmd_widget.styles.background.hex.lower() == palette.raised.lower()

        # Also verify zero underlines in upgraded and failed states.
        await pilot.press("u")
        for _ in range(40):
            if modal._state == "upgraded":
                break
            await pilot.pause()
        assert modal._state == "upgraded"
        for widget in modal.query("*"):
            assert _underlined_segments(widget) == []

        await pilot.press("escape")
        await pilot.pause()

        failed_modal = UpdateAvailableModal(
            status,
            plan,
            upgrade_runner=lambda: (_ for _ in ()).throw(UpdateError("network failure")),
            copy_command=lambda _cmd: True,
        )
        app.push_screen(failed_modal)
        await pilot.pause()
        await pilot.press("u")
        for _ in range(40):
            if failed_modal._state == "failed":
                break
            await pilot.pause()
        assert failed_modal._state == "failed"
        for widget in failed_modal.query("*"):
            assert _underlined_segments(widget) == []


@pytest.mark.asyncio
async def test_update_state_file_json_written_atomically_on_skip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_file = tmp_path / "state" / "noah-code" / "update.json"
    state_file.parent.mkdir(parents=True, exist_ok=True)
    state_file.write_text(json.dumps({"checked_at": 12345.0, "latest": "3.1.0"}) + "\n")

    status = UpdateStatus(current="3.0.0", latest="3.1.0")
    plan = UpgradePlan(
        method="pip",
        can_self_upgrade=False,
        command="pip install -U noah-code",
    )
    monkeypatch.setattr(tui, "maybe_check_for_update", lambda **_kwargs: status)
    monkeypatch.setattr(updates, "describe_upgrade_plan", lambda: plan)

    app = NoahCodeApp(_fake_host(tmp_path), TextualUI())
    async with app.run_test(size=(120, 36)) as pilot:
        await _wait_for_screen(app, pilot, UpdateAvailableModal)
        await pilot.press("s")
        await pilot.pause()

    persisted = json.loads(state_file.read_text())
    assert persisted["dismissed_version"] == "3.1.0"
    assert persisted["checked_at"] == 12345.0
    assert persisted["latest"] == "3.1.0"


@pytest.mark.asyncio
async def test_default_auto_startup_update_modal_restart_now_relaunches_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end cross-track check: default auto mode -> startup UpdateAvailableModal -> Restart now -> cli._relaunch_current_process()."""
    from noah_code.cli import _interactive

    status = UpdateStatus(current="3.0.0", latest="3.1.0")
    uv_plan = UpgradePlan(
        method="uv tool",
        can_self_upgrade=True,
        command="uv tool upgrade --no-build noah-code",
    )
    events: list[str] = []
    captured: dict[str, Any] = {}

    class _InteractiveTuiHost:
        def __init__(self, workspace: Any, config: NoahCodeConfig, **_kwargs: Any) -> None:
            self._delegate = _fake_host(workspace.root)
            self._delegate.config = config
            captured["config"] = config

        def __getattr__(self, name: str) -> Any:
            return getattr(self._delegate, name)

        async def run_tui(
            self,
            *,
            onboarding_required: bool = False,
            permission_setup_required: bool = False,
        ) -> int:
            captured["onboarding_required"] = onboarding_required
            captured["permission_setup_required"] = permission_setup_required
            events.append("run_tui")
            app = NoahCodeApp(
                self,  # type: ignore[arg-type]
                TextualUI(),
                onboarding_required=onboarding_required,
                permission_setup_required=permission_setup_required,
            )
            async with app.run_test(size=(120, 36)) as pilot:
                modal = await _wait_for_screen(app, pilot, UpdateAvailableModal)
                await pilot.press("u")
                for _ in range(40):
                    if modal._state == "upgraded":
                        break
                    await pilot.pause()
                assert modal._state == "upgraded"
                await pilot.press("r")
                await pilot.pause()
            captured["restart_requested"] = app.restart_requested
            return int(app.return_code or 0)

        async def close(self) -> None:
            events.append("close")

    monkeypatch.setenv("NOAH_LOCAL", "1")
    monkeypatch.setenv("NOAH_CODE_SESSION_DIR", str(tmp_path / "sessions"))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-cross-track")
    monkeypatch.delenv("NOAH_CODE_AUTO", raising=False)
    monkeypatch.setattr("noah_code.config._user_config_path", lambda: tmp_path / "missing.toml")
    monkeypatch.setattr("noah_code.cli.user_default_model", lambda: "openai/gpt")
    monkeypatch.setattr("noah_code.cli.AgentHost", _InteractiveTuiHost)
    monkeypatch.setattr("noah_code.cli._relaunch_current_process", lambda: events.append("relaunch"))
    monkeypatch.setattr(tui, "maybe_check_for_update", lambda **_kwargs: status)
    monkeypatch.setattr(updates, "describe_upgrade_plan", lambda: uv_plan)
    monkeypatch.setattr(updates, "upgrade", lambda: "upgraded to 3.1.0")

    exit_code = await _interactive(
        path=str(tmp_path),
        model=None,
        reasoning_effort=None,
        auto=False,
        yolo=False,
        mode=None,
        max_iterations=None,
        continue_session=False,
        session_id=None,
        unsafe_inprocess_code_execution=False,
        use_console=False,
    )

    assert exit_code == 0
    assert captured["config"].auto_approve is True
    assert captured["config"].yolo is False
    assert captured["permission_setup_required"] is False
    assert captured["onboarding_required"] is False
    assert captured["restart_requested"] is True
    assert events == ["run_tui", "close", "relaunch"]

