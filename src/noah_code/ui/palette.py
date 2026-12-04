"""Unified categorized command palette with fuzzy search and deduplication."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal

from rich.style import Style
from rich.text import Text
from textual import events, on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widgets import Input, Label, OptionList, Static
from textual.widgets.option_list import Option

from noah_code.commands import CommandSuggestion
from noah_code.composer import fuzzy_match
from noah_code.themes import THEMES, ThemePalette
from noah_code.ui.keybinds import LeaderKeyController

PaletteCategory = Literal["Actions", "Sessions", "Models", "Themes", "Agents", "Tools"]

PALETTE_CATEGORIES: tuple[PaletteCategory, ...] = (
    "Actions",
    "Sessions",
    "Models",
    "Themes",
    "Agents",
    "Tools",
)

_CATEGORY_ORDER: dict[str, int] = {
    category: idx for idx, category in enumerate(PALETTE_CATEGORIES)
}

_UI_ACTION_TO_COMMAND: dict[str, str] = {
    "review_changes": "diff",
    "diff": "diff",
    "work_ledger": "work",
    "work": "work",
    "activity_history": "timeline",
    "timeline": "timeline",
    "context_visibility": "context",
    "context": "context",
    "sessions": "sessions",
    "resume_session": "resume",
    "resume": "resume",
    "toggle_mode": "mode",
    "mode": "mode",
    "model_setup": "model",
    "coding_models": "model",
    "models": "model",
    "model": "model",
    "reasoning_setup": "reasoning",
    "reasoning": "reasoning",
    "theme_setup": "theme",
    "themes": "theme",
    "theme": "theme",
    "mcp": "mcp",
    "skills": "skills",
    "queue_manager": "queue",
    "queue": "queue",
    "team_setup": "team",
    "team": "team",
    "new_session": "new",
    "new": "new",
    "undo": "undo",
    "export": "export",
    "update_noah": "update",
    "update": "update",
    "upgrade": "update",
}

_COMMAND_TO_LEADER_ACTION: dict[str, str] = {
    "model": "models",
    "theme": "themes",
    "diff": "diff",
    "sessions": "sessions",
    "timeline": "timeline",
    "fork": "fork",
    "undo": "undo",
    "export": "export",
    "new": "new_session",
    "reasoning": "cycle_reasoning",
    "work": "work_ledger",
    "queue": "queue",
    "help": "help",
}

_COMMAND_TO_CATEGORY: dict[str, PaletteCategory] = {
    "session": "Sessions",
    "sessions": "Sessions",
    "new": "Sessions",
    "resume": "Sessions",
    "continue": "Sessions",
    "compact": "Sessions",
    "fork": "Sessions",
    "export": "Sessions",
    "model": "Models",
    "models": "Models",
    "reasoning": "Models",
    "providers": "Models",
    "efficiency": "Models",
    "theme": "Themes",
    "themes": "Themes",
    "mode": "Agents",
    "agents": "Agents",
    "team": "Agents",
    "mcp": "Tools",
    "skills": "Tools",
    "terminals": "Tools",
    "attach": "Tools",
    "context": "Tools",
    "health": "Tools",
    "trace": "Tools",
}


@dataclass(frozen=True)
class PaletteItem:
    """One actionable row in the unified command palette."""

    id: str
    label: str
    category: str = "Actions"
    detail: str = ""
    shortcut: str = ""
    keywords: tuple[str, ...] = ()
    action_kind: str = "command"
    payload: Any = None


def _normalize_category(raw: str, *, fallback: PaletteCategory = "Actions") -> PaletteCategory:
    key = raw.strip().lower()
    mapping: dict[str, PaletteCategory] = {
        "action": "Actions",
        "actions": "Actions",
        "general": "Actions",
        "git": "Actions",
        "project": "Actions",
        "work": "Actions",
        "settings": "Actions",
        "custom": "Actions",
        "session": "Sessions",
        "sessions": "Sessions",
        "model": "Models",
        "models": "Models",
        "theme": "Themes",
        "themes": "Themes",
        "appearance": "Themes",
        "agent": "Agents",
        "agents": "Agents",
        "tool": "Tools",
        "tools": "Tools",
        "extensions": "Tools",
        "runtime": "Tools",
    }
    return mapping.get(key, fallback)


def _command_name(invocation: str) -> str:
    stripped = invocation.strip().lstrip("/")
    return stripped.split(maxsplit=1)[0].lower() if stripped else ""


def _canonical_action_key(item: PaletteItem) -> str | None:
    raw_id = item.id.strip()
    if raw_id.startswith("__ui_action__:"):
        action_name = raw_id.removeprefix("__ui_action__:").strip().lower()
        return _UI_ACTION_TO_COMMAND.get(action_name, action_name)
    if raw_id.startswith("/"):
        cmd = _command_name(raw_id)
        return cmd or None
    lowered = raw_id.lower()
    if lowered in _UI_ACTION_TO_COMMAND:
        return _UI_ACTION_TO_COMMAND[lowered]
    for kw in item.keywords:
        if kw.startswith("/"):
            cmd = _command_name(kw)
            if cmd:
                return cmd
    return None


def build_unified_palette_items(
    *,
    commands: Sequence[CommandSuggestion] = (),
    ui_actions: Sequence[PaletteItem] = (),
    sessions: Sequence[PaletteItem] = (),
    models: Sequence[PaletteItem] = (),
    themes: Sequence[PaletteItem] = (),
    agents: Sequence[PaletteItem] = (),
    tools: Sequence[PaletteItem] = (),
    recent_ids: Sequence[str] = (),
    leader: LeaderKeyController | None = None,
    include_default_shortcuts: bool = True,
) -> list[PaletteItem]:
    """Merge and deduplicate slash commands, UI actions, sessions, models, themes, agents, and tools.

    UI actions take precedence over overlapping slash commands (e.g. ``review_changes``
    replaces raw ``/diff`` while keeping ``/diff`` searchable via keywords).
    """

    controller = leader if leader is not None else (
        LeaderKeyController() if include_default_shortcuts else None
    )

    items: list[PaletteItem] = []
    seen_ids: set[str] = set()
    claimed_commands: set[str] = set()

    def _default_shortcut(cmd_name: str, existing: str) -> str:
        if existing or controller is None:
            return existing
        leader_action = _COMMAND_TO_LEADER_ACTION.get(cmd_name)
        if leader_action is None:
            return ""
        return controller.shortcut_for(leader_action)

    # 1. UI actions first (richer labels + shortcut badges beat raw slash commands).
    for action in ui_actions:
        if action.id in seen_ids:
            continue
        canonical = _canonical_action_key(action)
        if canonical and canonical in claimed_commands:
            continue
        category = (
            _COMMAND_TO_CATEGORY[canonical]
            if canonical in _COMMAND_TO_CATEGORY and action.category == "Actions"
            else _normalize_category(action.category)
        )
        keywords = list(action.keywords)
        if canonical:
            claimed_commands.add(canonical)
            slash_kw = f"/{canonical}"
            if slash_kw not in keywords:
                keywords.append(slash_kw)
            if canonical not in keywords:
                keywords.append(canonical)
        shortcut = _default_shortcut(canonical or "", action.shortcut)
        seen_ids.add(action.id)
        items.append(
            replace(
                action,
                category=category,
                shortcut=shortcut,
                keywords=tuple(keywords),
            )
        )

    # 2. Remaining non-overlapping slash commands.
    for command in commands:
        cmd_name = _command_name(command.invocation)
        if not cmd_name or cmd_name in claimed_commands:
            continue
        item_id = command.invocation.strip()
        if item_id in seen_ids:
            continue
        claimed_commands.add(cmd_name)
        seen_ids.add(item_id)
        category = _COMMAND_TO_CATEGORY.get(
            cmd_name, _normalize_category(command.category, fallback="Actions")
        )
        shortcut = _default_shortcut(cmd_name, "")
        items.append(
            PaletteItem(
                id=item_id,
                label=command.invocation,
                category=category,
                detail=command.description,
                shortcut=shortcut,
                keywords=(cmd_name, f"/{cmd_name}"),
                action_kind="command",
            )
        )

    # 3. Domain jump targets by category.
    section_groups: tuple[tuple[PaletteCategory, Sequence[PaletteItem]], ...] = (
        ("Sessions", sessions),
        ("Models", models),
        ("Themes", themes),
        ("Agents", agents),
        ("Tools", tools),
    )
    for default_category, group in section_groups:
        for entry in group:
            if entry.id in seen_ids:
                continue
            seen_ids.add(entry.id)
            items.append(replace(entry, category=default_category))

    recency_rank = {item_id: idx for idx, item_id in enumerate(recent_ids)}

    indexed = list(enumerate(items))
    indexed.sort(
        key=lambda pair: (
            _CATEGORY_ORDER.get(pair[1].category, len(PALETTE_CATEGORIES)),
            pair[1].id not in recency_rank,
            recency_rank.get(pair[1].id, 999_999),
            pair[0],
        )
    )
    return [item for _, item in indexed]


class _PaletteFilterInput(Input):
    """Filter input that delegates navigation keys to ``CommandPaletteModal``."""

    async def _on_key(self, event: events.Key) -> None:
        if event.key in {"down", "up", "ctrl+n", "ctrl+p", "ctrl+j", "ctrl+k", "pagedown", "pageup"}:
            screen = self.screen
            if isinstance(screen, CommandPaletteModal):
                screen._handle_nav_key(event.key)
                event.prevent_default()
                event.stop()
                return
        await super()._on_key(event)


def _highlight_text(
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


class CommandPaletteModal(ModalScreen[PaletteItem | None]):
    """Categorized fuzzy command palette with section headers and shortcut badges."""

    BINDINGS = [
        Binding("escape", "cancel", "Close", show=True, priority=True),
        Binding("ctrl+n", "nav_down", "Next", show=False, priority=True),
        Binding("ctrl+j", "nav_down", "Next", show=False, priority=True),
        Binding("ctrl+p", "nav_up", "Previous", show=False, priority=True),
        Binding("ctrl+k", "nav_up", "Previous", show=False, priority=True),
    ]

    DEFAULT_CSS = """
    CommandPaletteModal {
        align: center middle;
    }

    CommandPaletteModal #palette-dialog {
        width: 86;
        max-width: 94%;
        height: 28;
        max-height: 92%;
        padding: 1 2;
        background: $surface;
        color: $foreground;
        border: round $panel;
    }

    CommandPaletteModal #palette-title {
        height: 1;
        margin-bottom: 1;
        color: $accent;
        text-style: bold;
    }

    CommandPaletteModal #palette-filter {
        margin: 0 0 1 0;
        background: $background;
        color: $foreground;
        border: round $panel;
    }

    CommandPaletteModal #palette-list {
        height: 1fr;
        background: $background;
        color: $foreground;
        border: none;
    }

    CommandPaletteModal #palette-hint {
        height: 1;
        margin-top: 1;
        color: $text-muted;
    }
    """

    def __init__(
        self,
        items: Sequence[PaletteItem],
        *,
        title: str = "Command Palette",
        placeholder: str = "Search actions, sessions, models, themes, agents, tools…",
    ) -> None:
        super().__init__()
        self._title = title
        self._placeholder = placeholder
        self._items = list(items)
        self._query = ""
        self._filtered: list[tuple[PaletteItem, tuple[int, ...]]] = [
            (item, ()) for item in self._items
        ]
        self._selectable_indices: list[int] = []
        self._option_index_to_item: dict[int, PaletteItem] = {}

    def compose(self) -> ComposeResult:
        with Vertical(id="palette-dialog"):
            yield Label(self._title.upper(), id="palette-title")
            yield _PaletteFilterInput(placeholder=self._placeholder, id="palette-filter")
            yield OptionList(id="palette-list", compact=True)
            yield Static(
                "↑/↓ or Ctrl+N/P/J/K navigate · Enter run · Esc close",
                id="palette-hint",
            )

    def on_mount(self) -> None:
        self._refresh_options()
        self.query_one("#palette-filter", Input).focus()

    def on_resize(self, _event: events.Resize) -> None:
        if self.is_mounted:
            self._refresh_options(preserve_selected_id=self._current_selected_id())

    def _palette(self) -> ThemePalette:
        palette = getattr(self.app, "theme_palette", None)
        return palette if isinstance(palette, ThemePalette) else THEMES["atom-one-dark"]

    def _row_width(self) -> int:
        try:
            option_list = self.query_one("#palette-list", OptionList)
            if option_list.content_size.width > 0:
                return max(32, option_list.content_size.width - 2)
        except Exception:  # noqa: BLE001
            pass
        screen_width = self.size.width if self.size.width > 0 else 86
        return max(32, min(screen_width - 8, 78))

    def _current_selected_id(self) -> str | None:
        item = self._highlighted_item()
        return item.id if item is not None else None

    def _highlighted_item(self) -> PaletteItem | None:
        try:
            option_list = self.query_one("#palette-list", OptionList)
        except Exception:  # noqa: BLE001
            return None
        highlighted = option_list.highlighted
        if highlighted is None:
            return None
        return self._option_index_to_item.get(highlighted)

    def _format_header(self, category: str, count: int, width: int, pal: ThemePalette) -> Text:
        header = Text(no_wrap=True)
        header.append(f" {category.upper()}", style=Style(color=pal.muted, bold=True))
        header.append(f"  {count}", style=Style(color=pal.muted, dim=True))
        header.truncate(width, overflow="crop")
        return header

    def _format_item_prompt(
        self,
        item: PaletteItem,
        matched_indices: tuple[int, ...],
        width: int,
        pal: ThemePalette,
    ) -> Text:
        label = _highlight_text(
            item.label,
            matched_indices,
            base_style=Style(color=pal.text, bold=True),
            match_style=Style(color=pal.accent, bold=True),
        )
        badge = (
            Text(f" {item.shortcut} ", style=Style(color=pal.accent, bgcolor=pal.raised, bold=True))
            if item.shortcut
            else Text("")
        )

        badge_len = badge.cell_len
        line = Text(no_wrap=True, overflow="ellipsis")
        max_left = max(12, width - (badge_len + 2 if badge_len else 0))

        if label.cell_len > max_left:
            label.truncate(max_left, overflow="ellipsis")
        line.append_text(label)

        remaining_for_detail = max_left - line.cell_len
        if item.detail and remaining_for_detail > 4:
            detail = Text(f"  {item.detail}", style=Style(color=pal.muted), no_wrap=True)
            if detail.cell_len > remaining_for_detail:
                detail.truncate(remaining_for_detail, overflow="ellipsis")
            line.append_text(detail)

        if badge_len:
            pad = max(1, width - line.cell_len - badge_len)
            line.append(" " * pad)
            line.append_text(badge)
        line.truncate(width, overflow="ellipsis")
        return line

    def _refresh_options(self, *, preserve_selected_id: str | None = None) -> None:
        pal = self._palette()
        width = self._row_width()
        option_list = self.query_one("#palette-list", OptionList)
        option_list.clear_options()
        self._selectable_indices = []
        self._option_index_to_item = {}

        title_widget = self.query_one("#palette-title", Label)
        count = len(self._filtered)
        title_widget.update(
            f"{self._title.upper()}  ({count} item{'s' if count != 1 else ''})"
        )

        if not self._filtered:
            option_list.add_option(
                Option(Text("No matching items", style=pal.muted), disabled=True)
            )
            return

        # Group filtered rows by category: canonical order when browsing, best-match-first when searching.
        grouped: dict[str, list[tuple[PaletteItem, tuple[int, ...]]]] = {}
        for item, indices in self._filtered:
            grouped.setdefault(item.category, []).append((item, indices))

        if self._query.strip():
            ordered_categories = list(grouped.keys())
        else:
            ordered_categories = sorted(
                grouped,
                key=lambda cat: (_CATEGORY_ORDER.get(cat, len(PALETTE_CATEGORIES)), cat.lower()),
            )

        options: list[Option] = []
        opt_idx = 0
        restored_highlight: int | None = None

        for category in ordered_categories:
            group_rows = grouped[category]
            options.append(
                Option(
                    self._format_header(category, len(group_rows), width, pal),
                    disabled=True,
                )
            )
            opt_idx += 1
            for item, indices in group_rows:
                prompt = self._format_item_prompt(item, indices, width, pal)
                options.append(Option(prompt, id=item.id))
                self._selectable_indices.append(opt_idx)
                self._option_index_to_item[opt_idx] = item
                if preserve_selected_id is not None and item.id == preserve_selected_id:
                    restored_highlight = opt_idx
                opt_idx += 1

        option_list.add_options(options)
        if self._selectable_indices:
            option_list.highlighted = (
                restored_highlight
                if restored_highlight is not None
                else self._selectable_indices[0]
            )

    def _move_selection(self, step: int) -> None:
        if not self._selectable_indices:
            return
        option_list = self.query_one("#palette-list", OptionList)
        current = option_list.highlighted
        if current not in self._option_index_to_item:
            option_list.highlighted = self._selectable_indices[0]
            return
        pos = self._selectable_indices.index(current)
        next_pos = (pos + step) % len(self._selectable_indices)
        option_list.highlighted = self._selectable_indices[next_pos]

    def _page_selection(self, direction: int) -> None:
        if not self._selectable_indices:
            return
        option_list = self.query_one("#palette-list", OptionList)
        current = option_list.highlighted
        pos = (
            self._selectable_indices.index(current)
            if current in self._option_index_to_item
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

    def on_key(self, event: events.Key) -> None:
        if event.key in {"down", "up", "ctrl+n", "ctrl+p", "ctrl+j", "ctrl+k", "pagedown", "pageup"}:
            self._handle_nav_key(event.key)
            event.prevent_default()
            event.stop()

    @on(Input.Changed, "#palette-filter")
    def _on_filter_changed(self, event: Input.Changed) -> None:
        query = event.value.strip()
        self._query = query
        if not query:
            self._filtered = [(item, ()) for item in self._items]
        else:
            tokens = [tok for tok in query.split() if tok]
            scored: list[tuple[tuple[float, int], PaletteItem, tuple[int, ...]]] = []
            for idx, item in enumerate(self._items):
                label_match = fuzzy_match(query, item.label)
                keyword_text = " ".join(item.keywords)
                haystack = f"{item.label} {item.category} {item.detail} {item.shortcut} {keyword_text}"
                hay_match = fuzzy_match(query, haystack)
                token_score = float("-inf")
                token_indices: list[int] = []
                if len(tokens) > 1:
                    all_ok = True
                    total_score = 0.0
                    for tok in tokens:
                        lm = fuzzy_match(tok, item.label)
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
                indices = (
                    label_match.indices
                    if label_match is not None
                    else tuple(sorted(set(token_indices)))
                )
                scored.append(((-best_score, idx), item, indices))
            scored.sort(key=lambda entry: entry[0])
            self._filtered = [(item, indices) for _, item, indices in scored]
        self._refresh_options()

    def _submit_highlighted(self) -> None:
        item = self._highlighted_item()
        if item is not None:
            self.dismiss(item)

    @on(Input.Submitted, "#palette-filter")
    def _on_filter_submitted(self) -> None:
        self._submit_highlighted()

    @on(OptionList.OptionSelected, "#palette-list")
    def _on_option_selected(self, event: OptionList.OptionSelected) -> None:
        if event.option.disabled:
            return
        selected = self._option_index_to_item.get(event.option_index)
        if selected is not None:
            self.dismiss(selected)

    def action_nav_down(self) -> None:
        self._move_selection(1)

    def action_nav_up(self) -> None:
        self._move_selection(-1)

    def action_cancel(self) -> None:
        self.dismiss(None)
