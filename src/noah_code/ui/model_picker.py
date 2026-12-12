"""One-step flat model picker and 1-key reasoning effort cycling helpers."""

from __future__ import annotations

from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, replace
from typing import Literal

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
from noah_code.themes import THEMES, ThemePalette

ModelSection = Literal["Favorites", "Recent", "Popular Coding", "Configured/Local"]

MODEL_SECTIONS: tuple[ModelSection, ...] = (
    "Favorites",
    "Recent",
    "Popular Coding",
    "Configured/Local",
)

_SECTION_ORDER: dict[str, int] = {section: idx for idx, section in enumerate(MODEL_SECTIONS)}

DEFAULT_REASONING_CYCLE: tuple[str, ...] = (
    "default",
    "low",
    "medium",
    "high",
    "xhigh",
)

_REASONING_LABELS: dict[str, str] = {
    "default": "Default",
    "none": "Off",
    "minimal": "Minimal",
    "low": "Low",
    "medium": "Medium",
    "high": "High",
    "xhigh": "Extra High",
}


@dataclass(frozen=True)
class ReasoningCycleResult:
    """Result of advancing the reasoning effort variant by one step."""

    effort: str
    previous: str
    label: str
    toast: str
    index: int
    total: int


def reasoning_effort_label(effort: str) -> str:
    """Return a clean human-readable label for a reasoning effort identifier."""

    normalized = effort.strip().lower() or "default"
    return _REASONING_LABELS.get(
        normalized,
        normalized.replace("_", " ").replace("-", " ").title(),
    )


def cycle_reasoning_effort(
    current: str | None,
    supported_efforts: Sequence[str] | None = None,
    *,
    reverse: bool = False,
) -> ReasoningCycleResult:
    """Advance reasoning effort by one step with a human-readable toast label."""

    raw_list = DEFAULT_REASONING_CYCLE if supported_efforts is None else supported_efforts
    deduped: list[str] = []
    seen: set[str] = set()
    for item in raw_list:
        norm = str(item).strip().lower()
        if norm and norm not in seen:
            seen.add(norm)
            deduped.append(norm)
    efforts = tuple(deduped) if deduped else ("default",)

    previous = (current or "").strip().lower() or "default"
    if previous in efforts:
        prev_idx = efforts.index(previous)
        next_idx = (prev_idx + (-1 if reverse else 1)) % len(efforts)
    else:
        next_idx = len(efforts) - 1 if reverse else 0

    next_effort = efforts[next_idx]
    label = reasoning_effort_label(next_effort)
    toast = f"Reasoning effort: {label} ({next_idx + 1}/{len(efforts)})"
    return ReasoningCycleResult(
        effort=next_effort,
        previous=previous,
        label=label,
        toast=toast,
        index=next_idx,
        total=len(efforts),
    )


def format_context_tokens(context_tokens: int | None) -> str:
    """Format a token window into a compact inline badge like ``200k`` or ``1M``."""

    if context_tokens is None or context_tokens <= 0:
        return ""
    if context_tokens >= 1_000_000:
        millions = context_tokens / 1_000_000
        # Treat 1_048_576 (1 MiB) and 1_050_000 cleanly as "1M".
        if abs(millions - round(millions)) < 0.08:
            return f"{round(millions)}M"
        return f"{millions:.1f}M"
    if context_tokens >= 1_000:
        return f"{round(context_tokens / 1_000)}k"
    return str(context_tokens)


@dataclass(frozen=True)
class ModelPickerEntry:
    """One selectable model entry in ``QuickModelPickerModal``."""

    model_id: str
    provider: str
    provider_label: str = ""
    display_name: str = ""
    context_tokens: int | None = None
    reasoning_effort: str | None = None
    supports_reasoning: bool = False
    tag: str = ""
    configured: bool = True
    active: bool = False
    favorite: bool = False
    recent: bool = False
    section: str = "Popular Coding"
    local: bool = False

    @property
    def key(self) -> str:
        return f"{self.provider}:{self.model_id}"

    @property
    def label(self) -> str:
        return self.display_name or self.model_id


def build_quick_model_entries(
    *,
    favorite_keys: Collection[str] = (),
    recent_keys: Sequence[str] = (),
    configured_providers: Collection[str] | None = None,
    active_model: str = "",
    local_models: Sequence[ModelPickerEntry] = (),
) -> list[ModelPickerEntry]:
    """Build flat model entries from Noah's curated coding catalog + local models."""

    from noah_code.model_catalog import quick_pick_coding_models
    from noah_code.providers import provider_preset

    favorites = {item.strip() for item in favorite_keys if item.strip()}
    recent_set = {item.strip() for item in recent_keys if item.strip()}
    configured = (
        {p.strip().lower() for p in configured_providers}
        if configured_providers is not None
        else None
    )
    active_norm = active_model.strip()

    entries: list[ModelPickerEntry] = []
    seen_keys: set[str] = set()

    for spec in quick_pick_coding_models():
        key = f"{spec.provider}:{spec.model_id}"
        if key in seen_keys:
            continue
        seen_keys.add(key)
        try:
            preset = provider_preset(spec.provider)
            provider_label = preset.label
            full_route = f"{preset.prefix}/{spec.model_id}"
        except Exception:  # noqa: BLE001
            provider_label = spec.provider
            full_route = f"{spec.provider}/{spec.model_id}"

        is_fav = key in favorites or spec.model_id in favorites or full_route in favorites
        is_recent = key in recent_set or spec.model_id in recent_set or full_route in recent_set
        is_active = active_norm in {full_route, key} or (
            "/" not in active_norm and active_norm == spec.model_id
        )
        is_configured = (
            spec.provider.lower() in configured if configured is not None else True
        )
        entries.append(
            ModelPickerEntry(
                model_id=spec.model_id,
                provider=spec.provider,
                provider_label=provider_label,
                context_tokens=spec.context_tokens,
                supports_reasoning=True,
                tag=spec.tag,
                configured=is_configured,
                active=is_active,
                favorite=is_fav,
                recent=is_recent,
                section="Popular Coding",
            )
        )

    for local_entry in local_models:
        if local_entry.key in seen_keys:
            continue
        seen_keys.add(local_entry.key)
        is_fav = local_entry.favorite or local_entry.key in favorites
        is_recent = local_entry.recent or local_entry.key in recent_set
        entries.append(
            replace(
                local_entry,
                favorite=is_fav,
                recent=is_recent,
                section="Configured/Local",
                local=True,
            )
        )

    return entries


class _ModelFilterInput(Input):
    """Filter input that delegates navigation and Ctrl+F favorite toggle to the modal."""

    async def _on_key(self, event: events.Key) -> None:
        screen = self.screen
        if isinstance(screen, QuickModelPickerModal):
            if event.key in {
                "down",
                "up",
                "ctrl+n",
                "ctrl+p",
                "ctrl+j",
                "ctrl+k",
                "pagedown",
                "pageup",
            }:
                screen._handle_nav_key(event.key)
                event.prevent_default()
                event.stop()
                return
            if event.key == "ctrl+f":
                screen.action_toggle_favorite()
                event.prevent_default()
                event.stop()
                return
        await super()._on_key(event)


def _highlight_model_label(
    text: str,
    matched_indices: tuple[int, ...],
    *,
    base_style: Style,
    match_style: Style,
) -> Text:
    out = Text(no_wrap=True)
    if not matched_indices:
        out.append(text, style=base_style)
        return out
    matched_set = set(matched_indices)
    for idx, ch in enumerate(text):
        out.append(ch, style=match_style if idx in matched_set else base_style)
    return out


class QuickModelPickerModal(ModalScreen[ModelPickerEntry | None]):
    """Flat 1-step fuzzy model selector with sections, inline badges, and favorites."""

    BINDINGS = [
        Binding("escape", "cancel", "Close", show=True, priority=True),
        Binding("ctrl+f", "toggle_favorite", "Favorite", show=True, priority=True),
        Binding("ctrl+n", "nav_down", "Next", show=False, priority=True),
        Binding("ctrl+j", "nav_down", "Next", show=False, priority=True),
        Binding("ctrl+p", "nav_up", "Previous", show=False, priority=True),
        Binding("ctrl+k", "nav_up", "Previous", show=False, priority=True),
    ]

    DEFAULT_CSS = """
    QuickModelPickerModal {
        align: center middle;
    }

    QuickModelPickerModal #model-picker-dialog {
        width: 90;
        max-width: 94%;
        height: 28;
        max-height: 92%;
        padding: 1 2;
        background: $surface;
        color: $foreground;
        border: round $panel;
    }

    QuickModelPickerModal #model-picker-title {
        height: 1;
        margin-bottom: 1;
        color: $accent;
        text-style: bold;
    }

    QuickModelPickerModal #model-picker-filter {
        margin: 0 0 1 0;
        background: $background;
        color: $foreground;
        border: round $panel;
    }

    QuickModelPickerModal #model-picker-list {
        height: 1fr;
        background: $background;
        color: $foreground;
        border: none;
    }

    QuickModelPickerModal #model-picker-hint {
        height: 1;
        margin-top: 1;
        color: $text-muted;
    }
    """

    def __init__(
        self,
        entries: Sequence[ModelPickerEntry],
        *,
        title: str = "Switch Model",
        on_toggle_favorite: Callable[[ModelPickerEntry, bool], None] | None = None,
        focus_list: bool = False,
    ) -> None:
        super().__init__()
        self._title = title
        self._on_toggle_favorite = on_toggle_favorite
        self._focus_list = focus_list
        self._entries: list[ModelPickerEntry] = list(entries)
        self._favorites: set[str] = {entry.key for entry in self._entries if entry.favorite}
        self._query = ""
        self._filtered: list[tuple[ModelPickerEntry, tuple[int, ...]]] = []
        self._selectable_indices: list[int] = []
        self._option_index_to_entry: dict[int, ModelPickerEntry] = {}

    def compose(self) -> ComposeResult:
        with Vertical(id="model-picker-dialog"):
            yield Label(self._title.upper(), id="model-picker-title")
            yield _ModelFilterInput(
                placeholder="Search models, providers, local, reasoning (e.g. claude, codex, ollama)…",
                id="model-picker-filter",
            )
            yield OptionList(id="model-picker-list", compact=True)
            yield Static(
                "Enter select (1-step) · Ctrl+F / f favorite · ↑/↓ navigate · Esc close",
                id="model-picker-hint",
            )

    def on_mount(self) -> None:
        self._recompute_filtered()
        self._refresh_options()
        if self._focus_list:
            self.query_one("#model-picker-list", OptionList).focus()
        else:
            self.query_one("#model-picker-filter", Input).focus()

    def on_resize(self, _event: events.Resize) -> None:
        if self.is_mounted:
            current = self._highlighted_entry()
            self._refresh_options(preserve_key=current.key if current is not None else None)

    def _palette(self) -> ThemePalette:
        palette = getattr(self.app, "theme_palette", None)
        return palette if isinstance(palette, ThemePalette) else THEMES["atom-one-dark"]

    def _row_width(self) -> int:
        try:
            option_list = self.query_one("#model-picker-list", OptionList)
            if option_list.content_size.width > 0:
                return max(36, option_list.content_size.width - 2)
        except Exception:  # noqa: BLE001
            pass
        screen_width = self.size.width if self.size.width > 0 else 90
        return max(36, min(screen_width - 8, 82))

    def _with_live_favorite(self, entry: ModelPickerEntry) -> ModelPickerEntry:
        is_fav = entry.key in self._favorites
        if entry.favorite == is_fav:
            return entry
        return replace(entry, favorite=is_fav)

    def _effective_section(self, entry: ModelPickerEntry) -> str:
        if entry.key in self._favorites:
            return "Favorites"
        if entry.recent:
            return "Recent"
        if entry.local or entry.section == "Configured/Local":
            return "Configured/Local"
        return entry.section or "Popular Coding"

    def _recompute_filtered(self) -> None:
        query = self._query.strip()
        live_entries = [self._with_live_favorite(entry) for entry in self._entries]
        if not query:
            self._filtered = [(entry, ()) for entry in live_entries]
            return

        tokens = [tok for tok in query.split() if tok]
        scored: list[tuple[tuple[float, int], ModelPickerEntry, tuple[int, ...]]] = []
        for idx, entry in enumerate(live_entries):
            label_match = fuzzy_match(query, entry.label)
            provider_text = entry.provider_label or entry.provider
            ctx_badge = format_context_tokens(entry.context_tokens)
            reasoning_word = (
                f"reasoning {entry.reasoning_effort or ''}"
                if entry.supports_reasoning or entry.reasoning_effort
                else ""
            )
            section_name = self._effective_section(entry)
            fav_word = "favorite star" if entry.favorite else ""
            haystack = (
                f"{entry.provider}/{entry.model_id} {provider_text} {entry.label} "
                f"{entry.model_id} {entry.provider} "
                f"{ctx_badge} {reasoning_word} {entry.tag} {section_name} {fav_word}"
            )
            hay_match = fuzzy_match(query, haystack)
            token_score = float("-inf")
            token_indices: list[int] = []
            if len(tokens) > 1:
                all_ok = True
                total_score = 0.0
                for tok in tokens:
                    lm = fuzzy_match(tok, entry.label)
                    hm = fuzzy_match(tok, haystack)
                    if lm is None and hm is None:
                        all_ok = False
                        break
                    if lm is not None:
                        total_score += lm.score + 12.0
                        token_indices.extend(lm.indices)
                    elif hm is not None:
                        total_score += hm.score
                if all_ok:
                    token_score = total_score
            if label_match is None and hay_match is None and token_score == float("-inf"):
                continue
            best_score = max(
                label_match.score + 20.0 if label_match is not None else float("-inf"),
                hay_match.score if hay_match is not None else float("-inf"),
                token_score,
            )
            if entry.favorite:
                best_score += 8.0
            if entry.recent:
                best_score += 4.0
            indices = (
                label_match.indices
                if label_match is not None
                else tuple(sorted(set(token_indices)))
            )
            scored.append(((-best_score, idx), entry, indices))

        scored.sort(key=lambda item: item[0])
        self._filtered = [(entry, indices) for _, entry, indices in scored]

    def _format_section_header(
        self, section: str, count: int, width: int, pal: ThemePalette
    ) -> Text:
        header = Text(no_wrap=True)
        if section == "Favorites":
            header.append(" ★ ", style=Style(color=pal.warning, bold=True))
            header.append(section.upper(), style=Style(color=pal.muted, bold=True))
        else:
            header.append(f" {section.upper()}", style=Style(color=pal.muted, bold=True))
        header.append(f"  {count}", style=Style(color=pal.muted, dim=True))
        header.truncate(width, overflow="crop")
        return header

    def _format_entry_prompt(
        self,
        entry: ModelPickerEntry,
        matched_indices: tuple[int, ...],
        width: int,
        pal: ThemePalette,
    ) -> Text:
        line = Text(no_wrap=True, overflow="ellipsis")
        if entry.favorite:
            line.append("★ ", style=Style(color=pal.warning, bold=True))
        else:
            line.append("  ")

        if entry.active:
            line.append("● ", style=Style(color=pal.success, bold=True))

        label_text = _highlight_model_label(
            entry.label,
            matched_indices,
            base_style=Style(color=pal.text, bold=True),
            match_style=Style(color=pal.accent, bold=True),
        )

        badges = Text(no_wrap=True)
        provider_name = entry.provider_label or entry.provider
        if provider_name:
            badges.append(
                f" {provider_name} ",
                style=Style(color=pal.accent, bgcolor=pal.raised, bold=True),
            )
        ctx_str = format_context_tokens(entry.context_tokens)
        if ctx_str:
            badges.append(" ")
            badges.append(
                f"{ctx_str} ctx",
                style=Style(color=pal.muted, bold=False),
            )
        if entry.reasoning_effort and entry.reasoning_effort != "default":
            badges.append(" ")
            badges.append(
                f"reasoning:{entry.reasoning_effort}",
                style=Style(color=pal.success, bold=True),
            )
        elif entry.supports_reasoning:
            badges.append(" ")
            badges.append("reasoning", style=Style(color=pal.success, bold=False))
        if not entry.configured:
            badges.append(" ")
            missing = {"antigravity": "agy needed", "codex": "sign in", "ollama": "offline"}
            badges.append(missing.get(entry.provider, "key needed"), style=Style(color=pal.warning, bold=False))

        badges_len = badges.cell_len
        label_budget = max(14, width - line.cell_len - (badges_len + 2 if badges_len else 0))
        if label_text.cell_len > label_budget:
            label_text.truncate(label_budget, overflow="ellipsis")
        line.append_text(label_text)

        if badges_len:
            pad = max(1, width - line.cell_len - badges_len)
            line.append(" " * pad)
            line.append_text(badges)

        line.truncate(width, overflow="ellipsis")
        return line

    def _refresh_options(self, *, preserve_key: str | None = None) -> None:
        pal = self._palette()
        width = self._row_width()
        option_list = self.query_one("#model-picker-list", OptionList)
        option_list.clear_options()
        self._selectable_indices = []
        self._option_index_to_entry = {}

        title_widget = self.query_one("#model-picker-title", Label)
        count = len(self._filtered)
        title_widget.update(
            f"{self._title.upper()}  ({count} model{'s' if count != 1 else ''})"
        )

        if not self._filtered:
            option_list.add_option(
                Option(Text("No matching models", style=pal.muted), disabled=True)
            )
            return

        grouped: dict[str, list[tuple[ModelPickerEntry, tuple[int, ...]]]] = {}
        for entry, indices in self._filtered:
            section = self._effective_section(entry)
            grouped.setdefault(section, []).append((entry, indices))

        if self._query.strip():
            ordered_sections = list(grouped.keys())
        else:
            ordered_sections = sorted(
                grouped,
                key=lambda sec: (_SECTION_ORDER.get(sec, len(MODEL_SECTIONS)), sec.lower()),
            )

        options: list[Option] = []
        opt_idx = 0
        restored_highlight: int | None = None

        for section in ordered_sections:
            rows = grouped[section]
            options.append(
                Option(
                    self._format_section_header(section, len(rows), width, pal),
                    disabled=True,
                )
            )
            opt_idx += 1
            for entry, indices in rows:
                prompt = self._format_entry_prompt(entry, indices, width, pal)
                options.append(Option(prompt, id=entry.key))
                self._selectable_indices.append(opt_idx)
                self._option_index_to_entry[opt_idx] = entry
                if preserve_key is not None and entry.key == preserve_key:
                    restored_highlight = opt_idx
                opt_idx += 1

        option_list.add_options(options)
        if self._selectable_indices:
            option_list.highlighted = (
                restored_highlight
                if restored_highlight is not None
                else self._selectable_indices[0]
            )

    def _highlighted_entry(self) -> ModelPickerEntry | None:
        try:
            option_list = self.query_one("#model-picker-list", OptionList)
        except Exception:  # noqa: BLE001
            return None
        highlighted = option_list.highlighted
        if highlighted is None:
            return None
        return self._option_index_to_entry.get(highlighted)

    def _move_selection(self, step: int) -> None:
        if not self._selectable_indices:
            return
        option_list = self.query_one("#model-picker-list", OptionList)
        current = option_list.highlighted
        if current not in self._option_index_to_entry:
            option_list.highlighted = self._selectable_indices[0]
            return
        pos = self._selectable_indices.index(current)
        next_pos = (pos + step) % len(self._selectable_indices)
        option_list.highlighted = self._selectable_indices[next_pos]

    def _page_selection(self, direction: int) -> None:
        if not self._selectable_indices:
            return
        option_list = self.query_one("#model-picker-list", OptionList)
        current = option_list.highlighted
        pos = (
            self._selectable_indices.index(current)
            if current in self._option_index_to_entry
            else 0
        )
        next_pos = max(0, min(len(self._selectable_indices) - 1, pos + direction * 6))
        option_list.highlighted = self._selectable_indices[next_pos]

    def _handle_nav_key(self, key: str) -> None:
        if key in {"down", "ctrl+n", "ctrl+j"}:
            self._move_selection(1)
        elif key in {"up", "ctrl+p", "ctrl+k"}:
            self._move_selection(-1)
        elif key == "pagedown":
            self._page_selection(1)
        elif key == "pageup":
            self._page_selection(-1)

    def action_toggle_favorite(self) -> None:
        """Toggle favorite status on the currently highlighted model."""

        entry = self._highlighted_entry()
        if entry is None:
            return
        if entry.key in self._favorites:
            self._favorites.remove(entry.key)
            new_state = False
        else:
            self._favorites.add(entry.key)
            new_state = True
        updated = replace(entry, favorite=new_state)
        if self._on_toggle_favorite is not None:
            self._on_toggle_favorite(updated, new_state)
        self._recompute_filtered()
        self._refresh_options(preserve_key=updated.key)

    def on_key(self, event: events.Key) -> None:
        if event.key in {"down", "up", "ctrl+n", "ctrl+p", "ctrl+j", "ctrl+k", "pagedown", "pageup"}:
            self._handle_nav_key(event.key)
            event.prevent_default()
            event.stop()
            return
        if event.key == "ctrl+f":
            self.action_toggle_favorite()
            event.prevent_default()
            event.stop()
            return
        if event.key == "f":
            filter_input = self.query_one("#model-picker-filter", Input)
            if not filter_input.has_focus:
                self.action_toggle_favorite()
                event.prevent_default()
                event.stop()

    @on(Input.Changed, "#model-picker-filter")
    def _on_filter_changed(self, event: Input.Changed) -> None:
        self._query = event.value
        self._recompute_filtered()
        self._refresh_options()

    @on(Input.Submitted, "#model-picker-filter")
    def _on_filter_submitted(self) -> None:
        entry = self._highlighted_entry()
        if entry is not None:
            self.dismiss(self._with_live_favorite(entry))

    @on(OptionList.OptionSelected, "#model-picker-list")
    def _on_option_selected(self, event: OptionList.OptionSelected) -> None:
        if event.option.disabled:
            return
        selected = self._option_index_to_entry.get(event.option_index)
        if selected is not None:
            self.dismiss(self._with_live_favorite(selected))

    def action_nav_down(self) -> None:
        self._move_selection(1)

    def action_nav_up(self) -> None:
        self._move_selection(-1)

    def action_cancel(self) -> None:
        self.dismiss(None)
