"""Compact command and mention completion rows with literal, cell-aligned text."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from rich.console import Group
from rich.style import Style
from rich.text import Text
from textual import events
from textual.message import Message
from textual.widgets import Static

from noah_code.commands import CommandSuggestion
from noah_code.composer import MentionSuggestion, fuzzy_match
from noah_code.themes import ThemePalette

MenuKind = Literal["file", "agent", "symbol", "cmd", "skill"]


@dataclass(frozen=True)
class MenuItem:
    """Rich completion row with category pill, right-aligned hint, and match spans."""

    invocation: str
    description: str
    kind: MenuKind = "cmd"
    hint: str = ""
    matched_indices: tuple[int, ...] = ()
    category: str = ""


def menu_items_from_mentions(mentions: Sequence[MentionSuggestion]) -> list[MenuItem]:
    """Convert structured ``MentionSuggestion`` entries into ``MenuItem`` rows."""

    return [
        MenuItem(
            invocation=item.insertion,
            description=item.description,
            kind=item.kind,
            hint=item.hint,
            matched_indices=item.matched_indices,
            category=item.kind,
        )
        for item in mentions
    ]


class CommandSuggestions(Static):
    """Keep native click actions without Textual's hyperlink color overrides."""

    class WidthChanged(Message):
        pass

    @property
    def link_style(self) -> Style:
        return Style(underline=False)

    @property
    def link_style_hover(self) -> Style:
        return Style(underline=False, bold=True)

    def on_resize(self, event: events.Resize) -> None:
        if event.size.width != getattr(self, "_last_width", None):
            self._last_width = event.size.width
            self.post_message(self.WidthChanged())


def _infer_kind(item: CommandSuggestion) -> MenuKind:
    inv = item.invocation
    if inv.startswith(("@sym:", "@symbol:")):
        return "symbol"
    if inv.startswith("@"):
        if item.category.strip().lower() == "agent":
            return "agent"
        return "file"
    if inv.startswith("$"):
        return "skill"
    return "cmd"


def _normalize_row(
    item: CommandSuggestion | MenuItem | MentionSuggestion,
    *,
    query: str,
) -> MenuItem:
    if isinstance(item, MenuItem):
        row = item
    elif isinstance(item, MentionSuggestion):
        row = MenuItem(
            invocation=item.insertion,
            description=item.description,
            kind=item.kind,
            hint=item.hint,
            matched_indices=item.matched_indices,
            category=item.kind,
        )
    else:
        row = MenuItem(
            invocation=item.invocation,
            description=item.description,
            kind=_infer_kind(item),
            category=item.category,
        )

    if query and not row.matched_indices:
        clean_query = query.strip()
        if clean_query.startswith(("/", "@", "$")):
            clean_query = clean_query[1:]
        if clean_query.lower().startswith(("sym:", "symbol:")):
            clean_query = clean_query.split(":", 1)[1]
        if clean_query:
            name_part = row.invocation.partition(" ")[0]
            offset = 0
            target = name_part
            if name_part.startswith(("@sym:", "@symbol:")):
                offset = name_part.find(":") + 1
                target = name_part[offset:]
            elif name_part.startswith(("/", "@", "$")):
                offset = 1
                if name_part.startswith('@"'):
                    offset = 2
                target = name_part[offset:]
            match = fuzzy_match(clean_query, target)
            if match is not None and match.indices:
                row = MenuItem(
                    invocation=row.invocation,
                    description=row.description,
                    kind=row.kind,
                    hint=row.hint,
                    matched_indices=tuple(idx + offset for idx in match.indices),
                    category=row.category,
                )
    return row


def _menu_title(rows: Sequence[MenuItem]) -> str:
    if not rows:
        return "Commands"
    kinds = {row.kind for row in rows}
    if kinds == {"file"}:
        return "Files"
    if kinds == {"agent"}:
        return "Agents"
    if kinds == {"symbol"}:
        return "Symbols"
    if kinds == {"skill"}:
        return "Skills"
    if kinds <= {"file", "agent", "symbol"}:
        return "Mentions"
    return "Commands"


def _pill_style(kind: MenuKind, *, active: bool, palette: ThemePalette) -> Style:
    color_map: dict[MenuKind, str] = {
        "file": palette.accent,
        "agent": palette.success,
        "symbol": palette.warning,
        "skill": palette.accent,
        "cmd": palette.muted,
    }
    pill_bg = palette.surface if active else palette.raised
    return Style(color=color_map[kind], bgcolor=pill_bg, bold=True)


def _render_invocation(
    row: MenuItem,
    *,
    active: bool,
    command_width: int,
    palette: ThemePalette,
) -> Text:
    name, space, arguments = row.invocation.partition(" ")
    if row.matched_indices:
        matched_set = set(row.matched_indices)
        base_style = Style(color=palette.text, bold=False)
        match_style = Style(color=palette.accent, bold=True)
        command = Text(no_wrap=True)
        for idx, ch in enumerate(name):
            command.append(ch, style=match_style if idx in matched_set else base_style)
    else:
        command = Text(
            name,
            style=Style(color=palette.accent if active else palette.text, bold=True),
            no_wrap=True,
        )
    if space:
        command.append(f" {arguments}", style=Style(color=palette.muted, bold=False))
    command.truncate(command_width, overflow="ellipsis", pad=True)
    return command


def _build_right_cluster(
    row: MenuItem,
    *,
    active: bool,
    palette: ThemePalette,
    show_category_pills: bool,
    compact_pill: bool,
) -> Text:
    tail = Text(no_wrap=True)
    if row.hint:
        tail.append(row.hint, style=Style(color=palette.muted, bold=False))
    if show_category_pills:
        if tail.cell_len:
            tail.append(" ")
        pill_label = row.kind if compact_pill else f" {row.kind} "
        tail.append(pill_label, style=_pill_style(row.kind, active=active, palette=palette))
    return tail


def command_menu_renderable(
    matches: Sequence[CommandSuggestion | MenuItem | MentionSuggestion],
    selected: int,
    *,
    width: int,
    window_size: int,
    palette: ThemePalette,
    query: str = "",
    show_category_pills: bool = True,
) -> Group:
    """Render a cell-aligned completion window with pills, hints, and match highlights."""

    normalized = [_normalize_row(item, query=query) for item in matches]
    total = len(normalized)
    start = min(max(selected - window_size + 1, 0), max(total - window_size, 0))
    visible = normalized[start : start + window_size]
    end = start + len(visible)
    count = (
        f"{start + 1}–{end} of {total}"
        if total > window_size
        else f"{total} match{'es' if total != 1 else ''}"
    )
    title = _menu_title(normalized)
    width = max(8, width)

    header = Text(title, style=f"bold {palette.muted}", no_wrap=True)
    header.append(" " * max(2, width - header.cell_len - Text(count).cell_len))
    header.append(count, style=Style(color=palette.muted, bold=False))
    header.truncate(width, overflow="ellipsis")
    lines = [header]

    longest = max((Text(item.invocation).cell_len for item in normalized), default=0)
    command_width = min(longest, min(32, max(12, (width - 4) // 2)))
    right_budget = max(0, width - (2 + command_width + 2))
    compact_pill = width < 60

    for offset, item in enumerate(visible):
        index = start + offset
        active = index == selected
        row_bg = palette.raised if active else palette.surface
        line = Text(
            style=Style(bgcolor=row_bg),
            no_wrap=True,
            overflow="ellipsis",
        )
        line.append("› " if active else "  ", style=f"bold {palette.accent}")
        line.append_text(
            _render_invocation(
                item,
                active=active,
                command_width=command_width,
                palette=palette,
            )
        )
        line.append("  ")

        desc_style = Style(color=palette.text if active else palette.muted, bold=False)
        desc = Text(item.description, style=desc_style, no_wrap=True)
        tail = _build_right_cluster(
            item,
            active=active,
            palette=palette,
            show_category_pills=show_category_pills,
            compact_pill=compact_pill,
        )

        # Fit description + right-aligned hint/pill within right_budget without clipping short descriptions.
        if tail.cell_len and right_budget >= tail.cell_len + 5:
            min_desc_room = min(desc.cell_len, 12)
            if right_budget - tail.cell_len - 1 < min_desc_room and item.hint and show_category_pills:
                # Drop hint first on tight terminals so the category pill and description stay legible.
                tail = _build_right_cluster(
                    MenuItem(
                        invocation=item.invocation,
                        description=item.description,
                        kind=item.kind,
                        hint="",
                        matched_indices=item.matched_indices,
                        category=item.category,
                    ),
                    active=active,
                    palette=palette,
                    show_category_pills=True,
                    compact_pill=True,
                )

            desc_limit = max(0, right_budget - tail.cell_len - 1)
            if desc.cell_len > desc_limit:
                desc.truncate(desc_limit, overflow="ellipsis")
            gap = max(1, right_budget - desc.cell_len - tail.cell_len)
            line.append_text(desc)
            line.append(" " * gap)
            line.append_text(tail)
        else:
            line.append_text(desc)

        line.truncate(width, overflow="ellipsis", pad=True)
        line.stylize(Style(meta={"@click": f"app.select_suggestion({index})"}))
        lines.append(line)

    return Group(*lines)
