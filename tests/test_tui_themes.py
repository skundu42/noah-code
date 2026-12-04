"""Tests for expanded theme catalog, auto polarity, custom JSON themes, and ThemePickerModal."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pygments.styles import get_style_by_name
from textual.app import App, ComposeResult
from textual.widgets import Input, OptionList, Static

from noah_code.themes import (
    DEFAULT_DARK_THEME,
    DEFAULT_LIGHT_THEME,
    THEME_NAMES,
    THEMES,
    ThemePalette,
    available_themes,
    detect_terminal_polarity,
    get_theme,
    load_custom_themes,
    resolve_auto_theme_name,
)
from noah_code.ui.theme_picker import ThemePickerModal

ORIGINAL_THEMES = (
    "atom-one-dark",
    "noah-ocean",
    "graphite",
    "high-contrast",
    "daylight",
)

NEW_OPENCODE_THEMES = (
    "tokyo-night",
    "catppuccin-mocha",
    "catppuccin-latte",
    "dracula",
    "nord",
    "gruvbox-dark",
    "rose-pine",
    "one-light",
)


def test_expanded_theme_catalog_preserves_original_and_adds_opencode_favorites() -> None:
    for name in (*ORIGINAL_THEMES, *NEW_OPENCODE_THEMES):
        assert name in THEMES
        assert name in THEME_NAMES
        palette = THEMES[name]
        assert palette.name == name
        assert get_style_by_name(palette.code_theme) is not None
        variables = palette.css_variables()
        assert len(variables) == 10
        assert all(val.startswith("#") and len(val) == 7 for val in variables.values())

    # Exact preservation of original tokens
    assert THEMES["atom-one-dark"].canvas == "#101012"
    assert THEMES["atom-one-dark"].accent == "#b8a9ff"
    assert THEMES["atom-one-dark"].is_light is False
    assert THEMES["daylight"].canvas == "#f7f7f9"
    assert THEMES["daylight"].is_light is True
    assert THEMES["catppuccin-latte"].is_light is True
    assert THEMES["one-light"].is_light is True
    assert THEMES["tokyo-night"].is_light is False
    assert THEMES["catppuccin-mocha"].is_light is False
    assert THEMES["dracula"].is_light is False
    assert THEMES["nord"].is_light is False
    assert THEMES["gruvbox-dark"].is_light is False
    assert THEMES["rose-pine"].is_light is False


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({}, "dark"),
        ({"COLORFGBG": "15;0"}, "dark"),
        ({"COLORFGBG": "7;0"}, "dark"),
        ({"COLORFGBG": "0;15"}, "light"),
        ({"COLORFGBG": "0;default;7"}, "light"),
        ({"COLORFGBG": "0;255"}, "light"),
        ({"COLORFGBG": "15;232"}, "dark"),
        ({"COLORFGBG": "garbage;notanint"}, "dark"),
        ({"NOAH_TERMINAL_THEME": "light"}, "light"),
        ({"NOAH_TERMINAL_THEME": "dark"}, "dark"),
        ({"VSCODE_THEME_KIND": "vscode-light"}, "light"),
        ({"APPLE_INTERFACE_STYLE": "Light"}, "light"),
    ],
)
def test_auto_terminal_polarity_detection(env: dict[str, str], expected: str) -> None:
    assert detect_terminal_polarity(env) == expected
    resolved_name = resolve_auto_theme_name(env)
    assert resolved_name == (DEFAULT_LIGHT_THEME if expected == "light" else DEFAULT_DARK_THEME)
    palette = get_theme("auto", env=env)
    assert palette.name == resolved_name


def test_custom_json_themes_load_cleanly_and_skip_malformed_files(tmp_path: Path) -> None:
    themes_dir = tmp_path / "themes"
    themes_dir.mkdir()

    # 1. Valid standalone flat custom theme
    (themes_dir / "cyber-mint.json").write_text(
        json.dumps(
            {
                "name": "cyber-mint",
                "label": "Cyber Mint",
                "description": "Custom mint neon",
                "canvas": "#0a1210",
                "surface": "#101c18",
                "raised": "#182923",
                "border": "#264238",
                "text": "#e4fff7",
                "muted": "#7fa89b",
                "accent": "#34f5c5",
                "success": "#4ade80",
                "warning": "#facc15",
                "error": "#fb7185",
                "code_theme": "nord",
                "is_light": False,
            }
        ),
        encoding="utf-8",
    )

    # 2. Valid theme extending a built-in theme with nested colors & bad code_theme fallback
    (themes_dir / "warm-paper.json").write_text(
        json.dumps(
            {
                "extends": "daylight",
                "label": "Warm Paper",
                "colors": {"canvas": "#fdf6e3", "accent": "#b58900"},
                "code_theme": "nonexistent-pygments-style",
                "is_light": True,
            }
        ),
        encoding="utf-8",
    )

    # 3. Malformed JSON, missing required fields, bad hex, reserved "auto", non-dict
    (themes_dir / "broken.json").write_text("{not valid json", encoding="utf-8")
    (themes_dir / "list.json").write_text("[1, 2, 3]", encoding="utf-8")
    (themes_dir / "incomplete.json").write_text(
        json.dumps({"name": "incomplete", "canvas": "#111111"}),
        encoding="utf-8",
    )
    (themes_dir / "bad-hex.json").write_text(
        json.dumps({"extends": "nord", "accent": "not-a-color"}),
        encoding="utf-8",
    )
    (themes_dir / "auto.json").write_text(
        json.dumps({"name": "auto", "extends": "nord"}),
        encoding="utf-8",
    )

    loaded = load_custom_themes(themes_dir=themes_dir)
    assert set(loaded) == {"cyber-mint", "warm-paper"}
    assert loaded["cyber-mint"].accent == "#34f5c5"
    assert loaded["cyber-mint"].code_theme == "nord"
    assert loaded["warm-paper"].canvas == "#fdf6e3"
    assert loaded["warm-paper"].surface == THEMES["daylight"].surface
    assert loaded["warm-paper"].code_theme == "friendly"
    assert loaded["warm-paper"].is_light is True

    # get_theme and available_themes expose custom themes seamlessly
    assert get_theme("cyber-mint", themes_dir=themes_dir).label == "Cyber Mint"
    merged = available_themes(themes_dir=themes_dir)
    assert "cyber-mint" in merged
    assert "tokyo-night" in merged

    # Nonexistent directory returns empty without error
    assert load_custom_themes(themes_dir=tmp_path / "does-not-exist") == {}

    # Unknown theme raises helpful ValueError
    with pytest.raises(ValueError, match="unknown theme"):
        get_theme("no-such-theme", themes_dir=themes_dir)


class _ThemeHarnessApp(App[None]):
    ENABLE_COMMAND_PALETTE = False

    def __init__(self, initial_theme: str = "atom-one-dark") -> None:
        super().__init__()
        self.active_theme = initial_theme
        self.preview_history: list[str] = []
        self.modal_result: str | None = "__unset__"

    @property
    def theme_palette(self) -> ThemePalette:
        return get_theme(self.active_theme)

    def compose(self) -> ComposeResult:
        yield Static("Harness", id="harness-root")

    def on_theme_preview(self, theme_name: str) -> None:
        self.preview_history.append(theme_name)
        self.active_theme = theme_name


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(120, 36), (80, 24)])
async def test_theme_picker_live_preview_and_esc_revert(size: tuple[int, int]) -> None:
    app = _ThemeHarnessApp(initial_theme="atom-one-dark")
    async with app.run_test(size=size) as pilot:
        modal = ThemePickerModal(
            current_theme="atom-one-dark",
            on_preview=app.on_theme_preview,
            env={"COLORFGBG": "0;15"},
        )
        app.push_screen(modal, callback=lambda res: setattr(app, "modal_result", res))
        await pilot.pause()

        dialog = modal.query_one("#theme-picker-dialog")
        assert dialog.region.right <= size[0]
        assert dialog.region.bottom <= size[1]

        # Dark/light/auto badges appear on rows.
        option_list = modal.query_one("#theme-picker-list", OptionList)
        rendered_rows = [
            str(option_list.get_option_at_index(i).prompt)
            for i in range(option_list.option_count)
        ]
        assert any("[DARK]" in row for row in rendered_rows)
        assert any("[LIGHT]" in row for row in rendered_rows)
        assert any("[AUTO · LIGHT]" in row for row in rendered_rows)

        # Opening on current theme does not spuriously emit a preview.
        assert app.preview_history == []

        # Moving down triggers live preview immediately; ctrl+j/ctrl+k/ctrl+n/ctrl+p work too.
        await pilot.press("down")
        await pilot.pause()
        assert len(app.preview_history) == 1
        first_preview = app.preview_history[-1]
        assert first_preview != "atom-one-dark"
        assert app.active_theme == first_preview

        await pilot.press("ctrl+n")
        await pilot.pause()
        second_preview = app.preview_history[-1]
        assert second_preview != first_preview

        await pilot.press("ctrl+p")
        await pilot.pause()
        assert app.active_theme == first_preview

        # Fuzzy filter narrows to Tokyo Night and previews it live.
        modal.query_one("#theme-picker-filter", Input).value = "tkyn"
        await pilot.pause()
        assert app.active_theme == "tokyo-night"
        assert app.preview_history[-1] == "tokyo-night"

        # Pressing Esc reverts automatically to the original theme and dismisses None.
        await pilot.press("escape")
        await pilot.pause()
        assert app.modal_result is None
        assert app.active_theme == "atom-one-dark"
        assert app.preview_history[-1] == "atom-one-dark"


@pytest.mark.asyncio
async def test_theme_picker_enter_commits_without_reverting() -> None:
    app = _ThemeHarnessApp(initial_theme="atom-one-dark")
    async with app.run_test(size=(120, 36)) as pilot:
        modal = ThemePickerModal(
            current_theme="atom-one-dark",
            on_preview=app.on_theme_preview,
        )
        app.push_screen(modal, callback=lambda res: setattr(app, "modal_result", res))
        await pilot.pause()

        modal.query_one("#theme-picker-filter", Input).value = "drac"
        await pilot.pause()
        assert app.active_theme == "dracula"

        await pilot.press("enter")
        await pilot.pause()
        assert app.modal_result == "dracula"
        assert app.active_theme == "dracula"
        assert app.preview_history[-1] == "dracula"


@pytest.mark.asyncio
@pytest.mark.parametrize("theme_name", ["daylight", "tokyo-night"])
async def test_theme_picker_uses_app_palette_tokens_inside_noah_app(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    theme_name: str,
) -> None:
    import importlib

    from noah_code.ui.textual_app import NoahCodeApp, TextualUI

    monkeypatch.setattr(
        "noah_code.ui.textual_app.maybe_check_for_update",
        lambda **_kwargs: None,
    )
    helpers = importlib.import_module("test_textual_tui")
    host = helpers._fake_host(tmp_path)
    host.config.ui.theme = theme_name
    palette = THEMES[theme_name]

    app = NoahCodeApp(host, TextualUI())
    async with app.run_test(size=(120, 36)) as pilot:
        modal = ThemePickerModal(current_theme=theme_name)
        await app.push_screen(modal)
        await pilot.pause()
        dialog = modal.query_one("#theme-picker-dialog")
        filt = modal.query_one("#theme-picker-filter", Input)
        assert dialog.styles.background.hex.lower() == palette.surface.lower()
        assert filt.styles.background.hex.lower() == palette.canvas.lower()
        assert filt.styles.color.hex.lower() == palette.text.lower()
