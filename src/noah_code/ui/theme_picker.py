"""Searchable theme picker modal with live preview and automatic Esc revert."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from rich.style import Style
from rich.text import Text
from textual import events, on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widgets import Input, Label, OptionList, Static
from textual.widgets.option_list import Option

from noah_code.composer import fuzzy_match
from noah_code.themes import (
    AUTO_THEME_NAME,
    THEMES,
    ThemePalette,
    available_themes,
    detect_terminal_polarity,
    get_theme,
)


@dataclass(frozen=True)
class _ThemeRow:
    name: str
    label: str
    description: str
    palette: ThemePalette
    is_auto: bool = False
    auto_polarity: str = ""


class _ThemeFilterInput(Input):
    """Filter input that delegates list-navigation keys to the parent modal."""

    async def _on_key(self, event: events.Key) -> None:
        if event.key in {"down", "up", "ctrl+n", "ctrl+p", "ctrl+j", "ctrl+k", "pagedown", "pageup"}:
            screen = self.screen
            if isinstance(screen, ThemePickerModal):
                screen._handle_nav_key(event.key)
                event.prevent_default()
                event.stop()
                return
        await super()._on_key(event)


def _highlight_label(
    text: str,
    matched_indices: tuple[int, ...],
    *,
    base_style: str | Style,
    match_style: str | Style,
) -> Text:
    out = Text(no_wrap=True)
    if not matched_indices:
        out.append(text, style=base_style)
        return out
    matched_set = set(matched_indices)
    for idx, ch in enumerate(text):
        out.append(ch, style=match_style if idx in matched_set else base_style)
    return out


class ThemePickerModal(ModalScreen[str | None]):
    """Keyboard-first theme selector with live preview on highlight and Esc revert."""

    BINDINGS = [
        Binding("escape", "cancel", "Cancel", show=True, priority=True),
        Binding("ctrl+n", "nav_down", "Next", show=False, priority=True),
        Binding("ctrl+j", "nav_down", "Next", show=False, priority=True),
        Binding("ctrl+p", "nav_up", "Previous", show=False, priority=True),
        Binding("ctrl+k", "nav_up", "Previous", show=False, priority=True),
    ]

    DEFAULT_CSS = """
    ThemePickerModal {
        align: center middle;
    }

    ThemePickerModal #theme-picker-dialog {
        width: 80;
        max-width: 94%;
        height: 24;
        max-height: 92%;
        padding: 1 2;
        background: $surface;
        color: $foreground;
        border: round $panel;
    }

    ThemePickerModal #theme-picker-title {
        height: 1;
        margin-bottom: 1;
        color: $accent;
        text-style: bold;
    }

    ThemePickerModal #theme-picker-filter {
        margin: 0 0 1 0;
        background: $background;
        color: $foreground;
        border: round $panel;
    }

    ThemePickerModal #theme-picker-preview {
        height: 1;
        margin: 0 0 1 0;
        color: $text-muted;
    }

    ThemePickerModal #theme-picker-list {
        height: 1fr;
        background: $background;
        color: $foreground;
        border: none;
    }

    ThemePickerModal #theme-picker-hint {
        height: 1;
        margin-top: 1;
        color: $text-muted;
    }
    """

    def __init__(
        self,
        *,
        current_theme: str = "atom-one-dark",
        themes: Sequence[ThemePalette] | Mapping[str, ThemePalette] | None = None,
        on_preview: Callable[[str], None] | None = None,
        include_auto: bool = True,
        env: Mapping[str, str] | None = None,
        themes_dir: Path | None = None,
    ) -> None:
        super().__init__()
        self._original_theme = current_theme.strip().lower() or "atom-one-dark"
        self._last_previewed = self._original_theme
        self._on_preview = on_preview
        self._committed = False
        self._env = env
        self._rows = self._build_rows(
            themes=themes,
            include_auto=include_auto,
            env=env,
            themes_dir=themes_dir,
        )
        self._filtered: list[tuple[_ThemeRow, tuple[int, ...]]] = [
            (row, ()) for row in self._rows
        ]

    def _build_rows(
        self,
        *,
        themes: Sequence[ThemePalette] | Mapping[str, ThemePalette] | None,
        include_auto: bool,
        env: Mapping[str, str] | None,
        themes_dir: Path | None,
    ) -> list[_ThemeRow]:
        if themes is None:
            catalog = list(available_themes(themes_dir=themes_dir).values())
        elif isinstance(themes, Mapping):
            catalog = list(themes.values())
        else:
            catalog = list(themes)

        rows: list[_ThemeRow] = []
        if include_auto:
            polarity = detect_terminal_polarity(env)
            resolved_palette = get_theme(AUTO_THEME_NAME, themes_dir=themes_dir, env=env)
            rows.append(
                _ThemeRow(
                    name=AUTO_THEME_NAME,
                    label="Auto (Terminal)",
                    description=f"Follow terminal polarity ({polarity} -> {resolved_palette.label})",
                    palette=resolved_palette,
                    is_auto=True,
                    auto_polarity=polarity,
                )
            )

        for palette in catalog:
            rows.append(
                _ThemeRow(
                    name=palette.name,
                    label=palette.label,
                    description=palette.description,
                    palette=palette,
                )
            )

        # Keep the currently active theme at the top for immediate orientation.
        rows.sort(key=lambda row: (row.name != self._original_theme,))
        return rows

    def compose(self) -> ComposeResult:
        with Vertical(id="theme-picker-dialog"):
            yield Label("INTERFACE THEME", id="theme-picker-title")
            yield _ThemeFilterInput(
                placeholder="Filter themes (e.g. tokyo, catppuccin, light, dracula)…",
                id="theme-picker-filter",
            )
            yield Static("", id="theme-picker-preview")
            yield OptionList(id="theme-picker-list", compact=True)
            yield Static(
                "↑/↓ or Ctrl+J/K preview live · Enter apply · Esc revert",
                id="theme-picker-hint",
            )

    def on_mount(self) -> None:
        self._refresh_options(emit_preview=False)
        self._update_preview_strip(self._current_highlighted_row())
        self.query_one("#theme-picker-filter", Input).focus()

    def on_unmount(self) -> None:
        self._revert_if_needed()

    def _active_palette(self) -> ThemePalette:
        palette = getattr(self.app, "theme_palette", None)
        if isinstance(palette, ThemePalette):
            return palette
        highlighted = self._current_highlighted_row()
        if highlighted is not None:
            return highlighted.palette
        return THEMES["atom-one-dark"]

    def _current_highlighted_row(self) -> _ThemeRow | None:
        if not self._filtered:
            return None
        try:
            option_list = self.query_one("#theme-picker-list", OptionList)
        except Exception:  # noqa: BLE001
            return self._filtered[0][0]
        idx = option_list.highlighted
        if idx is None or idx < 0 or idx >= len(self._filtered):
            return self._filtered[0][0]
        return self._filtered[idx][0]

    def _format_row_prompt(
        self,
        row: _ThemeRow,
        matched_indices: tuple[int, ...],
        ui_palette: ThemePalette,
    ) -> Text:
        prompt = Text(no_wrap=True, overflow="ellipsis")
        marker = "● " if row.name == self._original_theme else "  "
        prompt.append(marker, style=f"bold {ui_palette.success}")

        # Compact inline color swatch preview for the theme row itself.
        prompt.append("■", style=row.palette.canvas)
        prompt.append("■", style=row.palette.accent)
        prompt.append("■ ", style=row.palette.success)

        label_text = _highlight_label(
            row.label,
            matched_indices,
            base_style=f"bold {ui_palette.text}",
            match_style=f"bold {ui_palette.accent}",
        )
        prompt.append_text(label_text)
        prompt.append("  ")

        if row.is_auto:
            badge_text = f"AUTO · {row.auto_polarity.upper()}"
            badge_style = Style(color=ui_palette.accent, bold=True)
        elif row.palette.is_light:
            badge_text = "LIGHT"
            badge_style = Style(color=ui_palette.warning, bold=True)
        else:
            badge_text = "DARK"
            badge_style = Style(color=ui_palette.muted, bold=True)
        prompt.append(f"[{badge_text}]", style=badge_style)

        if row.description:
            prompt.append(f"  {row.description}", style=ui_palette.muted)
        return prompt

    def _update_preview_strip(self, row: _ThemeRow | None) -> None:
        try:
            strip = self.query_one("#theme-picker-preview", Static)
        except Exception:  # noqa: BLE001
            return
        if row is None:
            strip.update(Text("No matching themes", style=self._active_palette().muted))
            return
        pal = row.palette
        preview = Text(no_wrap=True, overflow="ellipsis")
        preview.append("Preview: ", style=f"bold {pal.muted}")
        for color in (
            pal.canvas,
            pal.surface,
            pal.raised,
            pal.accent,
            pal.success,
            pal.warning,
            pal.error,
        ):
            preview.append("██", style=color)
        mode = "Light" if pal.is_light else "Dark"
        preview.append(f"  {row.label}", style=f"bold {pal.accent}")
        preview.append(f" · {mode} · code:{pal.code_theme}", style=pal.muted)
        strip.update(preview)

    def _restyle_visible_options(self, ui_palette: ThemePalette) -> None:
        """Re-tint visible theme rows in-place after live preview switches the active theme."""

        if not self._filtered:
            return
        try:
            option_list = self.query_one("#theme-picker-list", OptionList)
        except Exception:  # noqa: BLE001
            return
        if option_list.option_count != len(self._filtered):
            return
        for idx, (item_row, indices) in enumerate(self._filtered):
            option_list.replace_option_prompt_at_index(
                idx,
                self._format_row_prompt(item_row, indices, ui_palette),
            )

    def _preview_theme(self, row: _ThemeRow | None) -> None:
        self._update_preview_strip(row)
        if row is None:
            return
        if row.name == self._last_previewed:
            return
        self._last_previewed = row.name
        if self._on_preview is not None:
            self._on_preview(row.name)
            app_palette = getattr(self.app, "theme_palette", None)
            ui_palette = app_palette if isinstance(app_palette, ThemePalette) else row.palette
            self._restyle_visible_options(ui_palette)

    def _revert_if_needed(self) -> None:
        if self._committed:
            return
        if self._last_previewed != self._original_theme:
            self._last_previewed = self._original_theme
            if self._on_preview is not None:
                self._on_preview(self._original_theme)

    def _refresh_options(self, *, emit_preview: bool = True) -> None:
        ui_palette = self._active_palette()
        option_list = self.query_one("#theme-picker-list", OptionList)
        option_list.clear_options()

        if self._filtered:
            options = [
                Option(
                    self._format_row_prompt(row, indices, ui_palette),
                    id=row.name,
                )
                for row, indices in self._filtered
            ]
            option_list.add_options(options)
            option_list.highlighted = 0
            if emit_preview:
                self._preview_theme(self._filtered[0][0])
            else:
                self._update_preview_strip(self._filtered[0][0])
        else:
            option_list.add_option(
                Option(Text("No matching themes", style=ui_palette.muted), disabled=True)
            )
            self._update_preview_strip(None)

    def _handle_nav_key(self, key: str) -> None:
        option_list = self.query_one("#theme-picker-list", OptionList)
        if not self._filtered:
            return
        if key in {"down", "ctrl+n", "ctrl+j"}:
            option_list.action_cursor_down()
        elif key in {"up", "ctrl+p", "ctrl+k"}:
            option_list.action_cursor_up()
        elif key == "pagedown":
            option_list.action_page_down()
        elif key == "pageup":
            option_list.action_page_up()
        self._preview_theme(self._current_highlighted_row())

    def on_key(self, event: events.Key) -> None:
        if event.key in {"down", "up", "ctrl+n", "ctrl+p", "ctrl+j", "ctrl+k", "pagedown", "pageup"}:
            self._handle_nav_key(event.key)
            event.prevent_default()
            event.stop()

    @on(Input.Changed, "#theme-picker-filter")
    def _on_filter_changed(self, event: Input.Changed) -> None:
        query = event.value.strip()
        if not query:
            self._filtered = [(row, ()) for row in self._rows]
        else:
            scored: list[tuple[tuple[float, int], _ThemeRow, tuple[int, ...]]] = []
            for idx, row in enumerate(self._rows):
                label_match = fuzzy_match(query, row.label)
                name_match = fuzzy_match(query, row.name)
                polarity_word = (
                    f"auto {row.auto_polarity}"
                    if row.is_auto
                    else ("light" if row.palette.is_light else "dark")
                )
                haystack = f"{row.name} {row.label} {polarity_word} {row.description}"
                hay_match = fuzzy_match(query, haystack)
                if label_match is None and name_match is None and hay_match is None:
                    continue
                best_score = max(
                    label_match.score + 15.0 if label_match is not None else float("-inf"),
                    name_match.score + 10.0 if name_match is not None else float("-inf"),
                    hay_match.score if hay_match is not None else float("-inf"),
                )
                indices = label_match.indices if label_match is not None else ()
                scored.append(((-best_score, idx), row, indices))
            scored.sort(key=lambda item: item[0])
            self._filtered = [(row, indices) for _, row, indices in scored]
        self._refresh_options(emit_preview=True)

    @on(OptionList.OptionHighlighted, "#theme-picker-list")
    def _on_option_highlighted(self, event: OptionList.OptionHighlighted) -> None:
        if not event.option.id:
            return
        for row, _indices in self._filtered:
            if row.name == event.option.id:
                self._preview_theme(row)
                return

    def _commit_selected(self, theme_name: str | None) -> None:
        if not theme_name:
            return
        self._committed = True
        self.dismiss(theme_name)

    @on(Input.Submitted, "#theme-picker-filter")
    def _on_filter_submitted(self) -> None:
        row = self._current_highlighted_row()
        if row is not None:
            self._commit_selected(row.name)

    @on(OptionList.OptionSelected, "#theme-picker-list")
    def _on_option_selected(self, event: OptionList.OptionSelected) -> None:
        if event.option.id and not event.option.disabled:
            self._commit_selected(event.option.id)

    def action_nav_down(self) -> None:
        self._handle_nav_key("down")

    def action_nav_up(self) -> None:
        self._handle_nav_key("up")

    def action_cancel(self) -> None:
        self._revert_if_needed()
        self.dismiss(None)
