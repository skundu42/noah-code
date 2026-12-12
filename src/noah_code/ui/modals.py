"""Self-contained modal dialogs, pickers, and shared transcript widgets for the TUI."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import inspect
import re
import sys
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rich.cells import cell_len, set_cell_size
from rich.console import Group
from rich.markup import escape as escape_markup
from rich.padding import Padding
from rich.segment import Segment
from rich.style import Style
from rich.text import Text
from textual import events, on, work
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.geometry import Offset, Size
from textual.screen import ModalScreen
from textual.selection import Selection
from textual.strip import Strip
from textual.widgets import Button, Input, Label, Link, OptionList, RichLog, Static
from textual.widgets.option_list import Option

from noah_code import updates
from noah_code.approvals import ApprovalChoice, ApprovalRequest
from noah_code.event_bridge import _describe_code_activity
from noah_code.permission_modes import PERMISSION_MODES
from noah_code.sessions import SessionEventRecord
from noah_code.themes import THEMES, ThemePalette
from noah_code.tools.question_tools import QuestionAnswer, QuestionPrompt
from noah_code.updates import UpdateError, UpdateStatus, UpgradePlan

if TYPE_CHECKING:
    from noah_code.host import AgentHost

HISTORY_PAGE_SIZE = 50
PickerItem = tuple[str, str, str]


def _effective_history_page_size() -> int:
    app_module = sys.modules.get("noah_code.ui.textual_app")
    if app_module is not None:
        size = getattr(app_module, "HISTORY_PAGE_SIZE", None)
        if isinstance(size, int) and size > 0:
            return size
    return HISTORY_PAGE_SIZE


def _overlay_style(existing: Style | None, overlay: Style) -> Style:
    """Layer *overlay* colors onto *existing* without losing selection meta."""

    base = existing or Style()
    return Style(
        color=overlay.color if overlay.color is not None else base.color,
        bgcolor=overlay.bgcolor if overlay.bgcolor is not None else base.bgcolor,
        bold=True if overlay.bold else base.bold,
        italic=base.italic,
        dim=base.dim,
        underline=base.underline,
        strike=base.strike,
        reverse=True if overlay.reverse else base.reverse,
        meta=base.meta,
    )


def _style_strip_span(strip: Strip, start: int, end: int, style: Style) -> Strip:
    """Apply *style* to a cell range of *strip*, replacing color and background."""

    length = strip.cell_length
    if length <= 0:
        return strip
    if end < 0:
        end = length
    start = max(0, min(start, length))
    end = max(start, min(end, length))
    if end <= start:
        return strip
    chunks: list[Strip] = []
    if start:
        chunks.append(strip.crop(0, start))
    middle = strip.crop(start, end)
    chunks.append(
        Strip(
            [
                Segment(text, _overlay_style(segment_style, style), control)
                for text, segment_style, control in middle
            ],
            middle.cell_length,
        )
    )
    if end < length:
        chunks.append(strip.crop(end, length))
    if len(chunks) == 1:
        return chunks[0]
    segments = [segment for chunk in chunks for segment in chunk]
    return Strip(segments, length)


def _widget_theme_palette(widget: Any) -> ThemePalette | None:
    try:
        palette = getattr(widget.app, "theme_palette", None)
    except Exception:  # noqa: BLE001
        return None
    return palette if isinstance(palette, ThemePalette) else None


class ActionStatic(Static):
    """Clickable Static that preserves Rich span colors with zero link underlines."""

    @property
    def link_style(self) -> Style:
        return Style(underline=False)

    @property
    def link_style_hover(self) -> Style:
        palette = _widget_theme_palette(self)
        if palette is not None:
            return Style(underline=False, bgcolor=palette.raised, bold=True)
        return Style(underline=False, bold=True)


class SelectableRichLog(RichLog):
    """A RichLog whose rendered lines participate in Textual text selection and search highlights."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._search_query = ""
        self._search_active_row = -1

    @property
    def link_style(self) -> Style:
        return Style(underline=False)

    @property
    def link_style_hover(self) -> Style:
        palette = _widget_theme_palette(self)
        if palette is not None:
            return Style(underline=False, bgcolor=palette.raised)
        return Style(underline=False, bold=True)

    def set_search_highlight(self, query: str, *, active_row: int = -1) -> None:
        """Apply live search highlighting across rendered rows without rewriting transcript lines."""

        cleaned = (query or "").strip()
        if cleaned == self._search_query and active_row == self._search_active_row:
            return
        self._search_query = cleaned
        self._search_active_row = active_row
        self.refresh()

    def clear_search_highlight(self) -> None:
        """Remove active Ctrl+F search highlights."""

        if not self._search_query and self._search_active_row < 0:
            return
        self._search_query = ""
        self._search_active_row = -1
        self.refresh()

    def get_selection(self, selection: Selection) -> tuple[str, str]:
        if not self.lines:
            return "", "\n"
        last_row = len(self.lines) - 1

        def clamped(point: Offset | None) -> Offset | None:
            if point is None:
                return None
            return Offset(max(point.x, 0), min(max(point.y, 0), last_row))

        start = clamped(selection.start)
        end = clamped(selection.end)
        if start is None and end is None:
            min_y, max_y = 0, last_row
        elif start is None:
            assert end is not None
            min_y, max_y = 0, end.y
        elif end is None:
            min_y, max_y = start.y, last_row
        else:
            min_y = min(start.y, end.y)
            max_y = max(start.y, end.y)

        sliced_lines = self.lines[min_y : max_y + 1]
        shifted = Selection(
            None if start is None else Offset(start.x, start.y - min_y),
            None if end is None else Offset(end.x, end.y - min_y),
        )
        text = "\n".join(re.sub(r"[\r\v\f]", " ", line.text) for line in sliced_lines)
        extracted = shifted.extract(text)
        cleaned = "\n".join(part.rstrip() for part in extracted.split("\n"))
        return cleaned, "\n"

    def replace_tail_lines(
        self,
        old_row_count: int,
        renderable: Any,
        *,
        scroll_end: bool = False,
    ) -> int:
        """Replace the last *old_row_count* rendered lines in-place in O(1)."""

        if (
            old_row_count <= 0
            or not getattr(self, "_size_known", False)
            or len(self.lines) < old_row_count
        ):
            return -1
        del self.lines[-old_row_count:]
        self._line_cache.clear()
        if not self.lines:
            self._widest_line_width = 0
        self.virtual_size = Size(self._widest_line_width, len(self.lines))
        before = len(self.lines) + getattr(self, "_start_line", 0)
        self.write(renderable, expand=True, scroll_end=scroll_end)
        after = len(self.lines) + getattr(self, "_start_line", 0)
        self.refresh()
        return max(after - before, 0)

    def watch_scroll_y(self, old_value: float, new_value: float) -> None:
        super().watch_scroll_y(old_value, new_value)
        if self.is_attached and self.is_vertical_scroll_end:
            handler = getattr(self.app, "_on_log_scrolled", None)
            if callable(handler):
                handler(self)

    def render_line(self, y: int) -> Strip:
        strip = super().render_line(y)
        scroll_x, scroll_y = self.scroll_offset
        line_y = scroll_y + y
        strip = strip.apply_offsets(scroll_x, line_y)
        palette = getattr(self.app, "theme_palette", None)
        if self._search_query:
            from noah_code.ui.transcript import highlight_strip_matches

            strip = highlight_strip_matches(
                strip,
                self._search_query,
                is_active=(line_y == self._search_active_row),
                palette=palette if isinstance(palette, ThemePalette) else None,
            )
        selection = self.text_selection
        if selection is None:
            return strip
        span = selection.get_span(line_y)
        if span is None:
            return strip
        start, end = span
        canvas = getattr(palette, "canvas", "#101012")
        accent = getattr(palette, "accent", "#b8a9ff")
        highlight = Style(color=canvas, bgcolor=accent, bold=True)
        return _style_strip_span(
            strip,
            start - scroll_x,
            end if end < 0 else end - scroll_x,
            highlight,
        )


@dataclass(frozen=True)
class TranscriptEntry:
    role: str
    text: str
    markdown: bool = False
    event_id: str | None = None
    activity_id: str | None = None
    diff_path: str = ""
    edit_diff: str = ""
    added_lines: int = 0
    removed_lines: int = 0
    edit_diffs: tuple[tuple[str, str, int, int], ...] = ()
    reasoning_collapsed: bool = False

    @property
    def meta_key(self) -> tuple[object, ...]:
        return (
            self.markdown,
            self.event_id,
            self.activity_id,
            self.diff_path,
            self.edit_diff,
            self.added_lines,
            self.removed_lines,
            self.edit_diffs,
            self.reasoning_collapsed,
        )


@dataclass
class ActivityRecord:
    activity_id: str
    label: str
    tool: str = "tool"
    state: str = "running"
    result: str = ""
    thought: str = ""
    detail: str = ""
    media_count: int = 0
    media_summary: str = ""
    mcp_error_kind: str = ""
    partial_output: bool = False
    started_at: float = field(default_factory=time.monotonic)
    finished_at: float | None = None
    line_count: int = 0
    total_chars: int = 0
    _head: str = ""
    _tail: str = ""
    _truncated: bool = False

    def append(self, text: str, limit: int) -> None:
        if not text:
            return
        self.line_count += text.count("\n") + (0 if text.endswith("\n") else 1)
        self.total_chars += len(text)
        half = max(limit // 2, 1)
        if not self._truncated and len(self._head) + len(text) <= limit:
            self._head += text
            return
        if not self._truncated:
            combined = self._head + text
            self._head = combined[:half]
            self._tail = combined[-half:]
            self._truncated = True
            return
        self._tail = (self._tail + text)[-half:]

    @property
    def output(self) -> str:
        if not self._truncated:
            return self._head
        return f"{self._head}\n… output truncated …\n{self._tail}"

    @property
    def duration(self) -> float:
        return max(0.0, (self.finished_at or time.monotonic()) - self.started_at)


def _normalize_markdown(text: str) -> str:
    """Repair model-authored indentation and redundant outer Markdown fences."""

    cleaned = inspect.cleandoc(text)
    lines = cleaned.splitlines()
    if (
        len(lines) >= 2
        and lines[0].strip().lower() in {"```markdown", "```md"}
        and lines[-1].strip() == "```"
    ):
        cleaned = inspect.cleandoc("\n".join(lines[1:-1]))
    return cleaned


_REGISTRY_MAX = 512
_CODE_BLOCK_REGISTRY: OrderedDict[str, str] = OrderedDict()
_FILE_REF_REGISTRY: OrderedDict[str, tuple[str, int | None]] = OrderedDict()

_FENCE_OPEN_RE = re.compile(r"^\s*(`{3,}|~{3,})(.*)$")
_FILE_REF_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_:/~.-])"
    r"(?P<path>"
    r"(?:\./)?(?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+\.[A-Za-z][A-Za-z0-9]{0,9}"
    r"|(?:\./)?[A-Za-z0-9_.-]+\.[A-Za-z][A-Za-z0-9]{0,9}(?=:\d+)"
    r")"
    r"(?::(?P<line>\d+)(?::\d+)?)?"
)


def extract_fenced_code_blocks(text: str) -> list[str]:
    """Extract fenced Markdown code block bodies cleanly without fence lines."""

    blocks: list[str] = []
    fence_char = ""
    fence_len = 0
    body_lines: list[str] = []
    for line in text.splitlines():
        if not fence_char:
            match = _FENCE_OPEN_RE.match(line)
            if match is None:
                continue
            marker, info = match.group(1), match.group(2)
            if marker[0] == "`" and "`" in info:
                continue
            fence_char = marker[0]
            fence_len = len(marker)
            body_lines = []
        else:
            stripped = line.strip()
            if (
                len(stripped) >= fence_len
                and stripped == fence_char * len(stripped)
            ):
                block = "\n".join(body_lines)
                if block:
                    blocks.append(block)
                fence_char = ""
                fence_len = 0
                body_lines = []
            else:
                body_lines.append(line)
    return blocks


def register_code_block(code: str) -> str:
    """Register a code snippet in the bounded @click registry and return its 12-hex ID."""

    block_id = hashlib.sha256(code.encode("utf-8", errors="surrogatepass")).hexdigest()[:12]
    _CODE_BLOCK_REGISTRY[block_id] = code
    _CODE_BLOCK_REGISTRY.move_to_end(block_id)
    while len(_CODE_BLOCK_REGISTRY) > _REGISTRY_MAX:
        _CODE_BLOCK_REGISTRY.popitem(last=False)
    return block_id


def get_registered_code_block(block_id: str) -> str | None:
    """Look up a registered code snippet by its 12-hex ID."""

    value = _CODE_BLOCK_REGISTRY.get(block_id)
    if value is not None:
        _CODE_BLOCK_REGISTRY.move_to_end(block_id)
    return value


def register_file_ref(path: str, line: int | None = None) -> str:
    """Register a workspace file/line target and return its 12-hex ID."""

    normalized_line = int(line) if line is not None and int(line) > 0 else None
    raw_key = f"{path}:{normalized_line or ''}"
    ref_id = hashlib.sha256(raw_key.encode("utf-8", errors="surrogatepass")).hexdigest()[:12]
    _FILE_REF_REGISTRY[ref_id] = (path, normalized_line)
    _FILE_REF_REGISTRY.move_to_end(ref_id)
    while len(_FILE_REF_REGISTRY) > _REGISTRY_MAX:
        _FILE_REF_REGISTRY.popitem(last=False)
    return ref_id


def get_registered_file_ref(ref_id: str) -> tuple[str, int | None] | None:
    """Look up a registered (path, line) tuple by its 12-hex ID."""

    value = _FILE_REF_REGISTRY.get(ref_id)
    if value is not None:
        _FILE_REF_REGISTRY.move_to_end(ref_id)
    return value


def _stylize_file_refs(text: Text, palette: ThemePalette | None = None) -> None:
    resolved = palette or THEMES["atom-one-dark"]
    plain = text.plain
    for match in _FILE_REF_PATTERN.finditer(plain):
        path = match.group("path")
        raw_line = match.group("line")
        line_no = int(raw_line) if raw_line is not None else None
        ref_id = register_file_ref(path, line_no)
        text.stylize(
            Style(
                color=resolved.accent,
                underline=False,
                meta={"@click": f"app.open_file_id('{ref_id}')"},
            ),
            match.start(),
            match.end(),
        )


def _role_renderable(entry: TranscriptEntry, palette: ThemePalette | None = None) -> Group:
    palette = palette or THEMES["atom-one-dark"]
    colors = {
        "YOU": palette.accent,
        "NOAH": palette.success,
        "COMMAND": palette.text,
        "ACTIVITY": (
            palette.error
            if entry.text.startswith("✗")
            else palette.warning
            if entry.text.startswith("⊘")
            else palette.muted
        ),
        "REASONING": palette.muted,
        "ERROR": palette.error,
        "SUMMARY": palette.accent,
        "STATUS": palette.muted,
        "RECEIPT": palette.error if "failed" in entry.text.lower() else palette.muted,
    }
    labels = {
        "YOU": "▌ You",
        "NOAH": "▌ Noah",
        "COMMAND": "▌ Command output",
        "ACTIVITY": "  Activity",
        "REASONING": "  Thinking",
        "ERROR": "▌ Error",
        "SUMMARY": "▌ Summary",
        "STATUS": "  ·",
        "RECEIPT": "  ✓",
    }
    if entry.role == "YOU" and not entry.markdown:
        prompt = Text()
        prompt.append("▌ You  ", style=f"bold {palette.accent}")
        prompt.append(entry.text, style=palette.text)
        row = Padding(prompt, (0, 1, 0, 0), style=Style(bgcolor=palette.surface))
        return Group(Padding(row, (1, 0, 0, 0)))
    if entry.role == "REASONING":
        from noah_code.ui.transcript import render_reasoning_panel

        panel = render_reasoning_panel(
            entry.text,
            collapsed=entry.reasoning_collapsed,
            palette=palette,
        )
        return Group(Padding(panel, (1, 0, 0, 2)))
    if entry.role in {"ACTIVITY", "STATUS", "RECEIPT"}:
        text = Text(entry.text, style=colors[entry.role])
        click_target = ""
        if entry.role == "ACTIVITY":
            click_target = (
                f"app.activity_history({entry.activity_id!r})"
                if entry.activity_id
                else "app.activity_history"
            )
            text.stylize(Style(underline=False, meta={"@click": click_target}))
        elif entry.role == "RECEIPT" and "/diff" in entry.text:
            text.stylize(Style(underline=False, meta={"@click": "app.review_changes"}))
        if entry.role in {"ACTIVITY", "STATUS"}:
            _stylize_file_refs(text, palette)
        diff_specs: list[tuple[str, str, int, int]] = []
        if entry.edit_diffs:
            diff_specs.extend(
                (path, diff_text, added, removed)
                for path, diff_text, added, removed in entry.edit_diffs
                if diff_text and diff_text.strip()
            )
        elif entry.edit_diff and entry.edit_diff.strip():
            diff_specs.append(
                (entry.diff_path or "file", entry.edit_diff, entry.added_lines, entry.removed_lines)
            )
        if diff_specs:
            from noah_code.ui.transcript import render_inline_edit_diff

            show_summary_line = bool(
                entry.text.startswith(("✗", "⊘")) or " · " in entry.text
            )
            parts: list[Any] = [Padding(text, (0, 0, 0, 2))] if show_summary_line else []
            if entry.text.startswith("✗"):
                glyph, glyph_color = "✗", palette.error
            elif entry.text.startswith("⊘"):
                glyph, glyph_color = "⊘", palette.warning
            else:
                glyph, glyph_color = "✓", palette.success
            verb = "Write" if re.match(r"^[✓✗⊘]\s+(?:Write|Wrote)\b", entry.text) else "Edit"
            title_meta = {"@click": click_target} if click_target else None
            for diff_path, diff_text, added, removed in diff_specs[:4]:
                display_path = diff_path
                if len(diff_specs) == 1 and diff_path:
                    ref_match = re.search(rf"{re.escape(diff_path)}:\d+", entry.text)
                    if ref_match is not None:
                        display_path = ref_match.group(0)
                panel_title = Text(no_wrap=True)
                panel_title.append(
                    f"{glyph} ",
                    style=Style(
                        color=glyph_color,
                        bold=True,
                        underline=False,
                        meta=title_meta,
                    ),
                )
                panel_title.append(
                    f"{verb} ",
                    style=Style(
                        color=palette.text,
                        bold=True,
                        underline=False,
                        meta=title_meta,
                    ),
                )
                panel_title.append(
                    display_path,
                    style=Style(
                        color=palette.text,
                        bold=True,
                        underline=False,
                        meta=title_meta,
                    ),
                )
                _stylize_file_refs(panel_title, palette)
                parts.append(
                    Padding(
                        render_inline_edit_diff(
                            diff_path,
                            diff_text,
                            added=added,
                            removed=removed,
                            max_lines=16,
                            palette=palette,
                            title_text=panel_title,
                            click_target=click_target or None,
                        ),
                        (0, 0, 0, 2),
                    )
                )
            return Group(*parts)
        if entry.role == "RECEIPT":
            return Group(Padding(text, (1, 0, 0, 2)))
        return Group(Padding(text, (0, 0, 0, 2)))
    label = Text(
        labels.get(entry.role, entry.role),
        style=f"bold {colors.get(entry.role, palette.muted)}",
    )
    if entry.markdown:
        if entry.role == "NOAH":
            from noah_code.ui.transcript import render_markdown_with_code_headers

            rendered = render_markdown_with_code_headers(entry.text, palette=palette)
            return Group(Padding(label, (1, 0, 0, 0)), Padding(rendered.renderable, (0, 0, 0, 2)))
        normalized = _normalize_markdown(entry.text)
        from noah_code.ui.transcript import NoahMarkdown

        body: Any = NoahMarkdown(
            normalized,
            palette=palette,
            code_theme=palette.code_theme,
            hyperlinks=True,
            style=palette.text,
        )
    else:
        body = Text(entry.text, style=palette.text)
        if entry.role in {"ERROR", "COMMAND"}:
            _stylize_file_refs(body, palette)
    return Group(Padding(label, (1, 0, 0, 0)), Padding(body, (0, 0, 0, 2)))


_HIDDEN_ACTIVITY = frozenset({"Think", "Thinking", "Preparing", "Preparing response", "Working"})
_PROGRESSIVE_ACTIVITY = (
    ("Reading ", "Read "),
    ("Writing ", "Write "),
    ("Editing ", "Edit "),
    ("Listing ", "Glob "),
    ("Searching ", "Grep "),
    ("Running command", "Bash"),
    ("Inspecting repository", "Inspect"),
    ("Wrote ", "Write "),
    ("Edited ", "Edit "),
    ("Listed ", "Glob "),
    ("Searched ", "Grep "),
)


def _completed_activity_label(
    label: str,
    *,
    failed: bool,
    cancelled: bool = False,
    partial_output: bool = False,
    mcp_error_kind: str = "",
    media_summary: str = "",
) -> str | None:
    """Collapse internal activity into one OpenCode-style transcript line."""

    if (
        label in _HIDDEN_ACTIVITY
        and not cancelled
        and not mcp_error_kind
        and not media_summary
    ):
        return None
    completed = label
    for prefix, replacement in _PROGRESSIVE_ACTIVITY:
        if completed == prefix:
            completed = replacement
            continue
        completed = completed.replace(prefix, replacement)
    completed = completed.strip()
    if cancelled:
        base = (
            f"⊘ {completed} · cancelled (partial output) · F2 details"
            if partial_output
            else f"⊘ {completed} · cancelled · F2 details"
        )
    elif failed:
        if mcp_error_kind == "tool_error":
            base = f"✗ {completed} · MCP tool error (pool alive) · F2 details"
        elif mcp_error_kind == "transport_error":
            base = f"✗ {completed} · MCP transport error · F2 details"
        else:
            base = f"✗ {completed} · failed · F2 details"
    else:
        base = f"✓ {completed}"
    if media_summary:
        return f"{base} · [media: {media_summary}]"
    return base


def _truncate_middle(value: str, limit: int) -> str:
    """Keep both the meaningful prefix and filename-like suffix in narrow UI areas."""

    value = " ".join(value.split())
    if cell_len(value) <= limit:
        return value
    if limit < 3:
        return set_cell_size(value, max(limit, 0))
    left = (limit - 1) // 2
    right = limit - left - 1
    # File names and branches may contain characters wider than one terminal cell.
    prefix = set_cell_size(value, left).rstrip()
    suffix = value[-right:]
    while cell_len(suffix) > right:
        suffix = suffix[1:]
    return f"{prefix}…{suffix}"


def _record_to_entries(record: SessionEventRecord) -> list[TranscriptEntry]:
    payload = record.payload
    event_type = record.event_type
    if event_type == "Task":
        text = str(payload.get("prompt", "") or "")
        return [TranscriptEntry("YOU", text, event_id=record.event_id)] if text else []
    if event_type in {"Message", "AgentMessage", "AssistantEvent"}:
        text = str(payload.get("content", "") or "")
        return [TranscriptEntry("NOAH", text, True, record.event_id)] if text else []
    if event_type == "Summary":
        text = str(payload.get("content", "") or payload.get("summary", "") or "")
        return [TranscriptEntry("SUMMARY", text, True, record.event_id)] if text else []
    if event_type == "Error":
        text = str(payload.get("content", "") or "")
        return [TranscriptEntry("ERROR", text, event_id=record.event_id)] if text else []
    if event_type == "ToolCallEvent":
        tool = str(payload.get("name", "tool") or "tool")
        result = payload.get("result")
        status = "recorded"
        if isinstance(result, dict):
            status = str(result.get("result_status", "complete") or "complete").lower()
        if tool == "execute_python":
            arguments = payload.get("arguments")
            code = str(arguments.get("code", "")) if isinstance(arguments, dict) else ""
            label = _describe_code_activity(code)
            activity: str | None = _completed_activity_label(
                label,
                failed=status in {"error", "failed", "fail"},
            )
            return (
                [TranscriptEntry("ACTIVITY", activity, event_id=record.event_id)]
                if activity
                else []
            )
        display_tool = tool.replace("_", " ").strip().capitalize() or "Tool"
        return [
            TranscriptEntry(
                "ACTIVITY",
                f"{display_tool} · {status}",
                event_id=record.event_id,
            )
        ]
    return []


def _undo_preview(host: AgentHost) -> str:
    """Describe the exact journal scope before an undo is authorized."""

    journal = getattr(getattr(host, "agent", None), "journal", None)
    latest = getattr(journal, "latest_turn", None)
    turn = latest() if callable(latest) else None
    if turn is None:
        return "There is no reversible WorkspaceTools turn to undo."
    paths = list(dict.fromkeys(str(item.path) for item in turn.mutations))
    root = Path(host.workspace.root)
    display_paths = []
    for value in paths[:8]:
        path = Path(value)
        with contextlib.suppress(ValueError):
            path = path.relative_to(root)
        display_paths.append(str(path))
    body = [f"Restore {len(paths)} file(s) from turn {turn.turn_id[:8]}:"]
    body.extend(f"  • {path}" for path in display_paths)
    if len(paths) > len(display_paths):
        body.append(f"  • … and {len(paths) - len(display_paths)} more")
    if turn.shell_may_bypass:
        body.extend(
            [
                "",
                "This turn used shell mutations outside the file journal, so full undo is unavailable.",
            ]
        )
    else:
        body.extend(["", "Files changed after the turn will be refused, not overwritten."])
    return "\n".join(body)


class ApprovalModal(ModalScreen[ApprovalChoice]):
    """Safe-by-default permission decision card."""

    BINDINGS = [
        Binding("1", "once", "Allow once", show=True),
        Binding("2", "session", "Allow session", show=True),
        Binding("3", "reject", "Reject", show=True),
        Binding("escape", "reject", "Reject", show=False),
        Binding("d", "toggle_details", "Details", show=True),
    ]

    def __init__(
        self,
        request: ApprovalRequest,
        *,
        diff_preview: str = "",
        diff_path: str = "",
    ) -> None:
        super().__init__()
        self.request = request
        self._details_expanded = False
        self._explicit_diff_preview = diff_preview
        self._explicit_diff_path = diff_path

    def _resolve_edit_diff_preview(self) -> tuple[str, str, int, int] | None:
        decision = self.request.decision
        meta = getattr(self.request, "meta", None)
        meta_dict = meta if isinstance(meta, dict) else {}
        diff_text = (
            self._explicit_diff_preview
            or str(getattr(self.request, "edit_diff", "") or "")
            or str(getattr(self.request, "diff_preview", "") or "")
            or str(meta_dict.get("edit_diff") or meta_dict.get("diff_preview") or "")
            or str(getattr(decision, "edit_diff", "") or "")
            or str(getattr(decision, "diff_preview", "") or "")
        ).strip()
        if not diff_text:
            return None
        path = (
            self._explicit_diff_path
            or str(getattr(self.request, "diff_path", "") or "")
            or str(meta_dict.get("diff_path") or "")
            or str(getattr(decision, "diff_path", "") or "")
            or decision.target
        )
        added = int(
            getattr(self.request, "added_lines", 0)
            or meta_dict.get("added_lines", 0)
            or getattr(decision, "added_lines", 0)
            or 0
        )
        removed = int(
            getattr(self.request, "removed_lines", 0)
            or meta_dict.get("removed_lines", 0)
            or getattr(decision, "removed_lines", 0)
            or 0
        )
        return (path, diff_text, added, removed)

    def compose(self) -> ComposeResult:
        palette = getattr(self.app, "theme_palette", THEMES["atom-one-dark"])
        decision = self.request.decision
        category = decision.category.replace("_", " ")
        title = {
            "computer": "Allow access to your desktop?",
            "bash": "Allow shell command?",
            "edit": "Allow file changes?",
            "read": "Allow file access?",
            "task": "Allow agent delegation?",
            "external_directory": "Allow access outside the workspace?",
        }.get(decision.category, f"Allow {category} request?")
        diff_info = self._resolve_edit_diff_preview()
        with Vertical(id="approval-dialog"):
            yield Label(title, id="approval-title")
            if decision.elevated_floor:
                yield Static("Elevated-risk action", id="approval-risk")
            with VerticalScroll(id="approval-scroll"):
                yield Static(Text(decision.target, style=palette.text), id="approval-body")
                if diff_info is not None:
                    from noah_code.ui.transcript import render_inline_edit_diff

                    d_path, d_text, d_added, d_removed = diff_info
                    yield Static(
                        render_inline_edit_diff(
                            d_path,
                            d_text,
                            added=d_added,
                            removed=d_removed,
                            max_lines=14,
                            palette=palette,
                        ),
                        id="approval-diff-preview",
                    )
            with VerticalScroll(id="approval-scope-scroll"):
                yield Static(
                    Text.assemble(
                        (
                            f"Session pattern · {category}\n"
                            if decision.remember_pattern else "One action only",
                            palette.muted,
                        ),
                        (decision.remember_pattern, palette.text),
                    ),
                    id="approval-scope",
                )
            with VerticalScroll(id="approval-details-scroll"):
                details = Text(decision.reason, style=palette.text)
                if decision.remember_pattern:
                    details.append(
                        "\nAllow once permits this request. Session allows future matches "
                        "of the pattern without asking again.",
                        style=palette.muted,
                    )
                if decision.tool:
                    details.append(f"\nTool: {decision.tool}", style=palette.muted)
                if decision.matching_rule is not None:
                    rule = decision.matching_rule
                    details.append(
                        f"\nRule: {rule.category} / {rule.pattern} → {rule.action}",
                        style=palette.muted,
                    )
                yield Static(details, id="approval-details")
            yield Button("D Show details", id="approval-toggle")
            with Horizontal(id="approval-buttons"):
                yield Button("1 Allow once", id="once", variant="primary")
                if decision.remember_pattern:
                    yield Button("2 Session", id="session")
                yield Button("3/Esc Reject", id="reject", variant="error")

    def on_mount(self) -> None:
        self._size_content()
        self.query_one("#reject", Button).focus()

    def on_resize(self, event: events.Resize) -> None:
        self._size_content(event.size.height)

    def _size_content(self, height: int | None = None) -> None:
        """Reserve room for the choices even when targets or reasons are long."""

        rows = height if height is not None else self.size.height
        fixed = 8 + int(self.request.decision.elevated_floor)
        available = max(3, int(rows * 0.9) - fixed)
        scope_rows = min(3, max(1, available // 3))
        details_rows = min(5, max(1, available // 3)) if self._details_expanded else 0
        has_diff = self._resolve_edit_diff_preview() is not None
        base_target_cap = 14 if has_diff else (10 if self._details_expanded else 3)
        target_rows = min(
            base_target_cap,
            max(1, available - scope_rows - details_rows),
        )
        self.query_one("#approval-scroll").styles.max_height = target_rows
        self.query_one("#approval-scope-scroll").styles.max_height = scope_rows
        details = self.query_one("#approval-details-scroll")
        details.display = self._details_expanded
        details.styles.max_height = max(1, details_rows)

    @on(Button.Pressed, "#approval-toggle")
    def action_toggle_details(self) -> None:
        self._details_expanded = not self._details_expanded
        self.query_one("#approval-toggle", Button).label = (
            "D Hide details" if self._details_expanded else "D Show details"
        )
        self._size_content()

    def action_once(self) -> None:
        self.dismiss(ApprovalChoice.ONCE)

    def action_session(self) -> None:
        if self.request.decision.remember_pattern:
            self.dismiss(ApprovalChoice.SESSION)

    def action_reject(self) -> None:
        self.dismiss(ApprovalChoice.REJECT)

    @on(Button.Pressed, "#once")
    def _once(self) -> None:
        self.dismiss(ApprovalChoice.ONCE)

    @on(Button.Pressed, "#session")
    def _session(self) -> None:
        self.dismiss(ApprovalChoice.SESSION)

    @on(Button.Pressed, "#reject")
    def _reject(self) -> None:
        self.dismiss(ApprovalChoice.REJECT)


class QuestionModal(ModalScreen[QuestionAnswer | None]):
    """Keyboard-first single- or multi-choice card for the question tool."""

    BINDINGS = [
        Binding("escape", "cancel", "Skip question", show=True),
        Binding("enter", "accept", "Choose", show=True),
        Binding("space", "toggle_choice", "Toggle", show=False),
        Binding("0", "other", "Other", show=False),
        *[Binding(str(number), f"choose({number})", "Choose", show=False) for number in range(1, 10)],
    ]

    def __init__(self, prompt: QuestionPrompt, *, number: int = 1, total: int = 1) -> None:
        super().__init__()
        self.prompt = prompt
        self.number = number
        self.total = total
        self._selected_indices: set[int] = set()
        self._space_toggled = False

    def _is_multi_mode(self) -> bool:
        return bool(getattr(self.prompt, "multi_select", False)) or self._space_toggled

    def _hint_text(self) -> str:
        if self._is_multi_mode():
            return "Space/1–9 toggle · Enter submit · 0 other · Esc skip question"
        return "1–9 choose · Space multi-select · ↑/↓ Enter · 0 other · Esc skip question"

    def _format_option(self, index: int, option: str, palette: ThemePalette) -> Text:
        label_part = option
        desc_part = ""
        for sep in (" — ", " - "):
            if sep in option:
                head, tail = option.split(sep, 1)
                label_part = head
                desc_part = f"{sep}{tail}"
                break
        text = Text()
        if self._is_multi_mode():
            checked = (index - 1) in self._selected_indices
            marker = "[✓] " if checked else "[ ] "
            marker_style = f"bold {palette.success}" if checked else palette.muted
            text.append(marker, style=marker_style)
        text.append(f"{index}. {label_part}", style=palette.text)
        if desc_part:
            text.append(desc_part, style=palette.muted)
        return text

    def _refresh_question_options(self, *, highlighted: int | None = None) -> None:
        palette = getattr(self.app, "theme_palette", THEMES["atom-one-dark"])
        option_list = self.query_one("#question-list", OptionList)
        prev = option_list.highlighted if highlighted is None else highlighted
        option_list.clear_options()
        options = [
            Option(self._format_option(index, option, palette), id=f"opt-{index}")
            for index, option in enumerate(self.prompt.options, start=1)
        ]
        option_list.add_options(options)
        if options:
            option_list.highlighted = min(max(prev or 0, 0), len(options) - 1)
        self.query_one("#picker-hint", Static).update(self._hint_text(), layout=False)

    def compose(self) -> ComposeResult:
        with Vertical(id="approval-dialog"):
            yield Label(self.prompt.header.upper(), id="approval-title", markup=False)
            yield Static(f"Question {self.number} of {self.total}", id="question-progress")
            yield Static(Text(self.prompt.prompt), id="approval-body")
            yield OptionList(id="question-list", compact=True)
            yield Static(self._hint_text(), id="picker-hint")

    def on_mount(self) -> None:
        self._refresh_question_options(highlighted=0)
        self.query_one("#question-list", OptionList).focus()

    def action_toggle_choice(self) -> None:
        option_list = self.query_one("#question-list", OptionList)
        index = option_list.highlighted
        if index is None or not (0 <= index < len(self.prompt.options)):
            return
        self._space_toggled = True
        if index in self._selected_indices:
            self._selected_indices.discard(index)
        else:
            self._selected_indices.add(index)
        self._refresh_question_options(highlighted=index)

    def action_choose(self, number: int) -> None:
        if not (1 <= number <= len(self.prompt.options)):
            return
        idx = number - 1
        if self._is_multi_mode():
            if idx in self._selected_indices:
                self._selected_indices.discard(idx)
            else:
                self._selected_indices.add(idx)
            self._refresh_question_options(highlighted=idx)
            return
        self.dismiss(QuestionAnswer(selections=[self.prompt.options[idx]], custom=""))

    def action_accept(self) -> None:
        option_list = self.query_one("#question-list", OptionList)
        if self._selected_indices:
            chosen = [self.prompt.options[i] for i in sorted(self._selected_indices)]
            self.dismiss(QuestionAnswer(selections=chosen, custom=""))
            return
        index = option_list.highlighted
        if index is None or index < 0 or index >= len(self.prompt.options):
            self.dismiss(None)
            return
        self.dismiss(QuestionAnswer(selections=[self.prompt.options[index]], custom=""))

    def action_other(self) -> None:
        """Chain a free-text prompt, mirroring the console ``other`` flow."""

        def _submit_custom(answer: str | None) -> None:
            if answer is not None:
                chosen = [self.prompt.options[i] for i in sorted(self._selected_indices)]
                self.dismiss(QuestionAnswer(selections=chosen, custom=answer))

        self.app.push_screen(
            TextPromptModal(
                self.prompt.header,
                "Type your own answer",
                "Enter submit · Esc back to choices",
            ),
            _submit_custom,
        )

    def action_cancel(self) -> None:
        self.dismiss(None)

    @on(OptionList.OptionSelected, "#question-list")
    def _selected(self) -> None:
        self.action_accept()


class OnboardingScreen(ModalScreen[bool]):
    """Calm first-run handoff into Noah's existing provider setup flow."""

    BINDINGS = [
        Binding("enter", "start", "Set up model", show=True),
        Binding("escape", "later", "Later", show=True),
    ]

    def __init__(self, model: str, reason: str = "") -> None:
        super().__init__()
        self.model = model
        self.reason = reason

    def compose(self) -> ComposeResult:
        palette = getattr(self.app, "theme_palette", THEMES["atom-one-dark"])
        with VerticalScroll(id="onboarding-dialog"):
            yield Label("WELCOME TO NOAH CODE", id="onboarding-title")
            yield Static(
                "Connect one model provider before starting your first coding task.",
                id="onboarding-lead",
            )
            yield Static(
                Text.assemble(
                    ("1  PROVIDER\n", f"bold {palette.accent}"),
                    (
                        "   Connect a Codex / ChatGPT account, an API provider, or a local model.\n",
                        palette.text,
                    ),
                    ("2  CREDENTIALS\n", f"bold {palette.accent}"),
                    (
                        "   Sign in through Codex, or enter a masked API key stored in Noah's private auth file.\n",
                        palette.text,
                    ),
                    ("3  MODEL + REASONING\n", f"bold {palette.warning}"),
                    (
                        "   Pick the exact model ID and reasoning level. You can change both later with /model.",
                        palette.text,
                    ),
                ),
                id="onboarding-steps",
            )
            yield Static(
                f"Current model: {self.model}"
                + (f"\nSetup needed: {self.reason}" if self.reason else ""),
                id="onboarding-current",
                markup=False,
            )
            with Horizontal(id="onboarding-buttons"):
                yield Button("Set up model", id="onboarding-start", variant="primary")
                yield Button("Later", id="onboarding-later")
            yield Static("Enter set up · Esc stay in setup mode", id="onboarding-hint")

    def on_mount(self) -> None:
        self.query_one("#onboarding-start", Button).focus()

    def action_start(self) -> None:
        self.dismiss(True)

    def action_later(self) -> None:
        self.dismiss(False)

    @on(Button.Pressed, "#onboarding-start")
    def _start(self) -> None:
        self.action_start()

    @on(Button.Pressed, "#onboarding-later")
    def _later(self) -> None:
        self.action_later()


class CodexLoginScreen(ModalScreen[bool]):
    """Keep account authorization inside a cancellable, transient dialog."""

    BINDINGS = [Binding("escape", "cancel", "Cancel sign-in", show=True)]

    def __init__(self, host: AgentHost) -> None:
        super().__init__()
        self.host = host
        self._login_url = ""

    def compose(self) -> ComposeResult:
        with VerticalScroll(id="codex-login-dialog"):
            yield Label("CODEX / CHATGPT ACCOUNT", id="codex-login-title")
            yield Static("Checking your Codex sign-in…", id="codex-login-status", markup=False)
            yield Link("", id="codex-login-link", disabled=True)
            yield Static("", id="codex-login-code", markup=False)
            yield Static(
                "Complete sign-in in your browser. If it does not open, copy the link above. "
                "Your account credentials stay with Codex.",
                id="codex-login-help",
                markup=False,
            )
            with Horizontal(id="codex-login-buttons"):
                yield Button(
                    "Open browser", id="codex-login-open", variant="primary", disabled=True
                )
                yield Button(r"Cancel \[Esc]", id="codex-login-cancel")

    def on_mount(self) -> None:
        self.query_one("#codex-login-cancel", Button).focus()
        self._connect()

    @work(exclusive=True, group="codex-login")
    async def _connect(self) -> None:
        try:
            async with self.host.codex_login() as login:
                challenge = await login.start()
                if challenge is not None:
                    self._login_url = challenge.url
                    link = self.query_one("#codex-login-link", Link)
                    link.text = challenge.url
                    link.url = challenge.url
                    link.disabled = False
                    self.query_one("#codex-login-code", Static).update(
                        f"Device code: {challenge.code}" if challenge.code else ""
                    )
                    self.query_one("#codex-login-status", Static).update(
                        "Waiting for you to finish signing in…"
                    )
                    self.query_one("#codex-login-open", Button).disabled = False
                    await login.wait()
            self.dismiss(True)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            self.query_one("#codex-login-status", Static).update(f"Sign-in failed: {exc}")
            self.query_one("#codex-login-help", Static).update(
                "Close this dialog and select Codex / ChatGPT account to try again."
            )
            self.query_one("#codex-login-open", Button).disabled = True
            self.query_one("#codex-login-link", Link).disabled = True

    @on(Button.Pressed, "#codex-login-open")
    def _open_browser(self) -> None:
        if self._login_url:
            self.app.open_url(self._login_url)

    @on(Button.Pressed, "#codex-login-cancel")
    def action_cancel(self) -> None:
        self.dismiss(False)


class FilteredPicker(ModalScreen[str | None]):
    """Reusable keyboard-first searchable option picker."""

    BINDINGS = [Binding("escape", "cancel", "Close", show=True)]

    def __init__(self, title: str, rows: list[PickerItem], hint: str) -> None:
        super().__init__()
        self.picker_title = title
        self._rows = rows
        self._filtered = list(rows)
        self._hint = hint

    def compose(self) -> ComposeResult:
        with Vertical(id="picker-dialog"):
            yield Label(self.picker_title.upper(), id="picker-title")
            yield Input(placeholder="Type to filter…", id="picker-filter")
            yield OptionList(id="picker-list", compact=True)
            yield Static(self._hint, id="picker-hint")

    def on_mount(self) -> None:
        self._refresh_options()
        self.query_one("#picker-filter", Input).focus()

    def _refresh_options(self) -> None:
        palette = getattr(self.app, "theme_palette", THEMES["atom-one-dark"])
        option_list = self.query_one("#picker-list", OptionList)
        option_list.clear_options()
        options = []
        for value, label, description in self._filtered:
            label_style = (
                f"bold {palette.warning}"
                if label.startswith(("! ", "⚠ "))
                else f"bold {palette.accent}"
            )
            prompt = Text()
            prompt.append(label, style=label_style)
            if description:
                prompt.append("  ")
                for idx, segment in enumerate(description.split(" · ")):
                    if idx > 0:
                        prompt.append(" · ", style=palette.muted)
                    seg_lower = segment.lower()
                    if (
                        "locked by " in seg_lower
                        or "conflict" in seg_lower
                        or "transport_errors=" in seg_lower
                        and "transport_errors=0" not in seg_lower
                    ):
                        prompt.append(segment, style=f"bold {palette.warning}")
                    elif "tool_errors=" in seg_lower and "tool_errors=0" not in seg_lower:
                        prompt.append(segment, style=palette.warning)
                    else:
                        prompt.append(segment, style=palette.muted)
            options.append(Option(prompt, id=value))
        if options:
            option_list.add_options(options)
            option_list.highlighted = 0
        else:
            option_list.add_option(Option(Text("No matches", style=palette.muted), disabled=True))

    @staticmethod
    def _token_score(token: str, label: str, haystack: str) -> int | None:
        if label.startswith(token):
            return 0
        if any(part.startswith(token) for part in re.split(r"[\s/_.:-]+", label) if part):
            return 1
        if token in haystack:
            return 2
        pos = 0
        for ch in token:
            pos = label.find(ch, pos)
            if pos == -1:
                return None
            pos += 1
        return 3

    @on(Input.Changed, "#picker-filter")
    def _filter(self, event: Input.Changed) -> None:
        raw = event.value.strip().lower()
        tokens = [part.lstrip("/$") for part in raw.split() if part.lstrip("/$")]
        if tokens:
            scored: list[tuple[tuple[int, int], PickerItem]] = []
            for index, row in enumerate(self._rows):
                label = row[1].lower().lstrip("/$")
                haystack = f"{row[0]} {row[1]} {row[2]}".lower()
                total = 0
                matched = True
                for token in tokens:
                    score = self._token_score(token, label, haystack)
                    if score is None:
                        matched = False
                        break
                    total += score
                if matched:
                    scored.append(((total, index), row))
            scored.sort(key=lambda item: item[0])
            self._filtered = [row for _, row in scored]
        else:
            self._filtered = list(self._rows)
        self._refresh_options()

    def on_key(self, event: events.Key) -> None:
        option_list = self.query_one("#picker-list", OptionList)
        if event.key == "down":
            option_list.action_cursor_down()
            event.prevent_default()
            event.stop()
        elif event.key == "up":
            option_list.action_cursor_up()
            event.prevent_default()
            event.stop()
        elif event.key == "pagedown":
            option_list.action_page_down()
            event.prevent_default()
            event.stop()
        elif event.key == "pageup":
            option_list.action_page_up()
            event.prevent_default()
            event.stop()

    def _submit_highlighted(self) -> None:
        option_list = self.query_one("#picker-list", OptionList)
        if option_list.highlighted is None or not self._filtered:
            return
        option = option_list.get_option_at_index(option_list.highlighted)
        if option.id:
            self.dismiss(option.id)

    @on(Input.Submitted, "#picker-filter")
    def _input_submitted(self) -> None:
        self._submit_highlighted()

    @on(OptionList.OptionSelected, "#picker-list")
    def _option_selected(self, event: OptionList.OptionSelected) -> None:
        if event.option.id:
            self.dismiss(event.option.id)

    def action_cancel(self) -> None:
        self.dismiss(None)


class PermissionOnboardingScreen(FilteredPicker):
    """First-run permission mode selector."""

    def __init__(self) -> None:
        super().__init__(
            "First-time setup · Permission mode",
            [(mode.key, mode.label, mode.description) for mode in PERMISSION_MODES],
            "Saved as your default · Enter select · Esc decide later",
        )


class KeyboardHelpScreen(FilteredPicker):
    """Searchable shortcut reference ordered for the currently focused panel."""


class _ResumeFilterInput(Input):
    """Filter input that lets 1/2/3 immediately resume a chat when empty."""

    async def _on_key(self, event: events.Key) -> None:
        if not self.value and event.key in {"1", "2", "3"}:
            screen = self.screen
            if isinstance(screen, ResumeSessionPicker) and screen.quick_select_digit(
                int(event.key)
            ):
                event.stop()
                event.prevent_default()
                return
        await super()._on_key(event)


class ResumeSessionPicker(FilteredPicker):
    """Last-3-chats repo resume picker with instant 1/2/3 key selection."""

    BINDINGS = [
        Binding("escape", "cancel", "Close", show=True),
        Binding("1", "quick_select(1)", "Chat 1", show=True),
        Binding("2", "quick_select(2)", "Chat 2", show=True),
        Binding("3", "quick_select(3)", "Chat 3", show=True),
    ]

    def compose(self) -> ComposeResult:
        with Vertical(id="picker-dialog"):
            yield Label(self.picker_title.upper(), id="picker-title")
            yield _ResumeFilterInput(placeholder="Type to filter…", id="picker-filter")
            yield OptionList(id="picker-list", compact=True)
            yield Static(self._hint, id="picker-hint")

    def quick_select_digit(self, number: int) -> bool:
        idx = number - 1
        if 0 <= idx < len(self._rows):
            self.dismiss(self._rows[idx][0])
            return True
        return False

    def action_quick_select(self, number: int) -> None:
        with contextlib.suppress(Exception):
            if self.query_one("#picker-filter", Input).value:
                return
        self.quick_select_digit(number)


class SessionPickerScreen(FilteredPicker):
    """Searchable session browser with inline rename, delete, fork, and worktree actions."""

    BINDINGS = [
        Binding("escape", "cancel", "Close", show=True),
        Binding("ctrl+r,f2", "rename_session", "Rename", show=True, priority=True),
        Binding("ctrl+d", "delete_session", "Delete", show=True, priority=True),
        Binding("delete", "delete_session", "Delete", show=False),
        Binding("ctrl+f", "fork_session", "Fork", show=True, priority=True),
        Binding("ctrl+w", "new_worktree", "Worktree", show=True, priority=True),
    ]

    def __init__(
        self,
        host: Any,
        title: str = "Sessions",
        rows: list[PickerItem] | None = None,
        hint: str = (
            "Enter resume · Ctrl+R rename · Ctrl+F fork · "
            "Ctrl+D delete · Ctrl+W worktree · Esc close"
        ),
    ) -> None:
        self.host = host
        resolved_rows = self._rows_from_host() if rows is None else list(rows)
        super().__init__(title, resolved_rows, hint)

    def _lock_owner_for(self, session_id: str, active_id: str | None) -> str:
        if active_id and session_id == active_id:
            return ""
        for target in (self.host, getattr(self.host, "store", None)):
            fn = getattr(target, "session_lock_owner_label", None)
            if not callable(fn):
                continue
            with contextlib.suppress(Exception):
                try:
                    raw = fn(session_id, check_active=True)
                except TypeError:
                    raw = fn(session_id)
                if isinstance(raw, str) and raw.strip():
                    return raw.strip()
        return ""

    def _rows_from_metas(self, sessions: list[Any]) -> list[PickerItem]:
        active_id = getattr(getattr(self.host, "meta", None), "session_id", None)
        built: list[PickerItem] = []
        for session in sessions:
            sid = str(session.session_id)
            title = (
                str(session.title)
                if getattr(session, "title", "") and session.title != "untitled"
                else sid[:8]
            )
            wt = getattr(session, "worktree_name", "")
            parts = []
            if sid == active_id:
                parts.append("current")
            lock_owner = self._lock_owner_for(sid, active_id)
            if lock_owner:
                parts.append(f"locked by {lock_owner}")
            if wt:
                parts.append(str(wt))
            parts.append(str(getattr(session, "mode", "build")))
            parts.append(str(getattr(session, "model", "")))
            built.append((sid, title, " · ".join(p for p in parts if p)))
        return built

    def _rows_from_host(self) -> list[PickerItem]:
        lister = getattr(self.host, "list_session_metas", None)
        if not callable(lister):
            return []
        try:
            metas = list(lister())
        except Exception:  # noqa: BLE001
            return []
        return self._rows_from_metas(metas)

    def _highlighted_row(self) -> PickerItem | None:
        option_list = self.query_one("#picker-list", OptionList)
        if option_list.highlighted is None or not self._filtered:
            return None
        if not (0 <= option_list.highlighted < len(self._filtered)):
            return None
        return self._filtered[option_list.highlighted]

    def _reapply_filter_and_refresh(self, preferred_id: str | None = None) -> None:
        query = self.query_one("#picker-filter", Input).value
        self._filter(Input.Changed(self.query_one("#picker-filter", Input), query))
        if preferred_id:
            option_list = self.query_one("#picker-list", OptionList)
            for idx, row in enumerate(self._filtered):
                if row[0] == preferred_id:
                    option_list.highlighted = idx
                    break

    def on_key(self, event: events.Key) -> None:
        if event.key == "delete":
            filter_input = self.query_one("#picker-filter", Input)
            if not filter_input.has_focus or not filter_input.value:
                event.prevent_default()
                event.stop()
                self.action_delete_session()
                return
        super().on_key(event)

    @work(exclusive=True, group="session-picker-action")
    async def action_rename_session(self) -> None:
        row = self._highlighted_row()
        if row is None:
            return
        sid, current_label, desc = row
        new_title = await self.app.push_screen_wait(
            TextPromptModal(
                f"Rename session {sid[:8]}",
                current_label,
                "Enter save · Esc cancel",
            )
        )
        if not new_title:
            return
        try:
            renamed = await self.host.rename_session(sid, new_title)
            updated_label = getattr(renamed, "title", None)
            if not isinstance(updated_label, str) or not updated_label:
                updated_label = new_title.strip()[:60]
        except Exception as exc:  # noqa: BLE001
            self.query_one("#picker-hint", Static).update(f"Rename failed: {exc}")
            return
        self._rows = [
            (r[0], updated_label, r[2]) if r[0] == sid else r
            for r in self._rows
        ]
        metas = await asyncio.to_thread(self._rows_from_host)
        if metas:
            self._rows = metas
        self._reapply_filter_and_refresh(preferred_id=sid)
        self.query_one("#picker-hint", Static).update(f"Renamed to {updated_label}")

    @work(exclusive=True, group="session-picker-action")
    async def action_delete_session(self) -> None:
        row = self._highlighted_row()
        if row is None:
            return
        sid, label, _desc = row
        active_id = getattr(getattr(self.host, "meta", None), "session_id", None)
        if active_id and sid == active_id:
            self.query_one("#picker-hint", Static).update(
                "Switch to another session before deleting the active session"
            )
            return
        confirmed = await self.app.push_screen_wait(
            ConfirmationModal(
                f"Delete session {label}?",
                "This permanently deletes the session database, journal, and checkpoints.",
                "Delete session",
            )
        )
        if not confirmed:
            return
        try:
            await self.host.delete_session_by_id(sid)
        except Exception as exc:  # noqa: BLE001
            self.query_one("#picker-hint", Static).update(f"Delete failed: {exc}")
            return
        self._rows = [r for r in self._rows if r[0] != sid]
        metas = await asyncio.to_thread(self._rows_from_host)
        if metas:
            self._rows = metas
        self._reapply_filter_and_refresh()
        self.query_one("#picker-hint", Static).update(f"Deleted session {sid[:8]}")

    @work(exclusive=True, group="session-picker-action")
    async def action_fork_session(self) -> None:
        row = self._highlighted_row()
        if row is None:
            return
        sid = row[0]
        try:
            await self.host.fork_session(sid)
        except Exception as exc:  # noqa: BLE001
            self.query_one("#picker-hint", Static).update(f"Fork failed: {exc}")
            return
        self.dismiss(None)

    @work(exclusive=True, group="session-picker-action")
    async def action_new_worktree(self) -> None:
        try:
            await self.host.create_worktree_session()
        except Exception as exc:  # noqa: BLE001
            self.query_one("#picker-hint", Static).update(f"Worktree failed: {exc}")
            return
        self.dismiss(None)


class TextPromptModal(ModalScreen[str | None]):
    """Small focused prompt used by the skill and MCP setup flows."""

    BINDINGS = [Binding("escape", "cancel", "Close", show=True)]

    def __init__(
        self,
        title: str,
        placeholder: str,
        hint: str,
        *,
        password: bool = False,
    ) -> None:
        super().__init__()
        self.prompt_title = title
        self.placeholder = placeholder
        self.hint = hint
        self.password = password

    def compose(self) -> ComposeResult:
        with Vertical(id="prompt-dialog"):
            yield Label(self.prompt_title.upper(), id="prompt-title", markup=False)
            yield Input(placeholder=self.placeholder, password=self.password, id="prompt-input")
            yield Static(self.hint, id="prompt-hint")

    def on_mount(self) -> None:
        self.query_one("#prompt-input", Input).focus()

    @on(Input.Submitted, "#prompt-input")
    def _submitted(self, event: Input.Submitted) -> None:
        value = event.value.strip()
        if value:
            self.dismiss(value)

    def action_cancel(self) -> None:
        self.dismiss(None)


class ConfirmationModal(ModalScreen[bool]):
    """Explicit confirmation with a safe default for destructive actions."""

    BINDINGS = [
        Binding("y", "confirm", "Confirm", show=True),
        Binding("escape,n", "cancel", "Cancel", show=True),
    ]

    def __init__(self, title: str, body: str, confirm_label: str) -> None:
        super().__init__()
        self.confirmation_title = title
        self.body = body
        self.confirm_label = confirm_label

    def compose(self) -> ComposeResult:
        with Vertical(id="confirmation-dialog"):
            yield Label(self.confirmation_title.upper(), id="confirmation-title")
            yield Static(self.body, id="confirmation-body", markup=False)
            with Horizontal(id="confirmation-buttons"):
                yield Button(r"Cancel  \[Esc]", id="confirmation-cancel")
                yield Button(
                    f"{escape_markup(self.confirm_label)}  \\[Y]",
                    id="confirmation-accept",
                    variant="error",
                )

    def on_mount(self) -> None:
        self.query_one("#confirmation-cancel", Button).focus()

    def action_confirm(self) -> None:
        self.dismiss(True)

    def action_cancel(self) -> None:
        self.dismiss(False)

    @on(Button.Pressed, "#confirmation-accept")
    def _confirmed(self) -> None:
        self.dismiss(True)

    @on(Button.Pressed, "#confirmation-cancel")
    def _cancelled(self) -> None:
        self.dismiss(False)


class NoticeDetailsScreen(ModalScreen[None]):
    """Scrollable details for notices that do not fit in the status lane."""

    BINDINGS = [Binding("escape,f6", "close", "Close", show=True)]

    def __init__(self, title: str, detail: str) -> None:
        super().__init__()
        self.notice_title = title
        self.detail = detail

    def compose(self) -> ComposeResult:
        with Vertical(id="notice-detail-dialog"):
            yield Label(self.notice_title.upper(), id="notice-detail-title")
            yield SelectableRichLog(
                id="notice-detail-body",
                markup=False,
                highlight=False,
                wrap=True,
                min_width=0,
                max_lines=2_000,
            )
            yield Static("Page Up/Down inspect · F6 or Esc close", id="notice-detail-hint")

    def on_mount(self) -> None:
        palette = getattr(self.app, "theme_palette", THEMES["atom-one-dark"])
        self.query_one("#notice-detail-body", RichLog).write(Text(self.detail, style=palette.text))

    def action_close(self) -> None:
        self.dismiss(None)


def _sanitize_update_error(exc: BaseException) -> str:
    """Return a concise, control-char-free summary of an upgrade failure."""

    raw = str(exc) or exc.__class__.__name__
    cleaned = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", raw)
    cleaned = re.sub(r"[\x00-\x1f\x7f]+", " ", cleaned)
    cleaned = " ".join(cleaned.split()).strip()
    if not cleaned:
        return "upgrade failed"
    if len(cleaned) > 220:
        return cleaned[:219].rstrip() + "…"
    return cleaned


class UpdateAvailableModal(ModalScreen[str | None]):
    """Sleek, zero-underline modal for upgrading Noah Code or copying the upgrade command."""

    BINDINGS = [
        Binding("u", "upgrade_now", "Upgrade now", show=False),
        Binding("r", "restart_now", "Restart now", show=False),
        Binding("c", "copy_command", "Copy command", show=False),
        Binding("l", "later", "Later", show=False),
        Binding("s", "skip_version", "Skip version", show=False),
        Binding("escape", "escape_action", "Close", show=False),
    ]

    def __init__(
        self,
        status: UpdateStatus,
        plan: UpgradePlan,
        upgrade_runner: Callable[[], str] | None = None,
        copy_command: Callable[[str], bool] | None = None,
    ) -> None:
        super().__init__()
        self.status = status
        self.plan = plan
        self._upgrade_runner = upgrade_runner
        self._copy_command = copy_command
        self._upgrading = False
        self._state = "idle"  # "idle" | "upgrading" | "upgraded" | "failed"

    def _palette(self) -> ThemePalette:
        palette = getattr(self.app, "theme_palette", None)
        return palette if isinstance(palette, ThemePalette) else THEMES["atom-one-dark"]

    def compose(self) -> ComposeResult:
        palette = self._palette()
        version_line = Text()
        version_line.append(
            "Noah Code ",
            style=Style(color=palette.text, bold=True, underline=False),
        )
        version_line.append(
            f"v{self.status.current}",
            style=Style(color=palette.muted, underline=False),
        )
        version_line.append(" → ", style=Style(color=palette.muted, underline=False))
        version_line.append(
            f"v{self.status.latest}",
            style=Style(color=palette.accent, bold=True, underline=False),
        )
        version_line.append(
            f"  ·  {self.plan.method}",
            style=Style(color=palette.muted, underline=False),
        )

        if self.plan.can_self_upgrade:
            explanation = (
                "A newer release of Noah Code is ready. "
                "Upgrade in place now, or run the command below later."
            )
            hint = "U upgrade now · L/Esc later · S skip this version"
        else:
            explanation = (
                f"A newer release of Noah Code is ready. "
                f"This copy is a {self.plan.method} install — copy the command below to update."
            )
            hint = "C copy command · L/Esc later · S skip this version"

        command_preview = Text()
        command_preview.append("$ ", style=Style(color=palette.accent, bold=True, underline=False))
        command_preview.append(
            self.plan.command,
            style=Style(color=palette.text, bold=True, underline=False),
        )

        with Vertical(id="update-dialog"):
            yield Label("UPDATE AVAILABLE", id="update-title", markup=False)
            yield Static(version_line, id="update-version")
            yield Static(explanation, id="update-summary", markup=False)
            yield Static(command_preview, id="update-command")
            yield Static("", id="update-status", markup=False)
            with Horizontal(id="update-buttons"):
                yield Button("Upgrade now", id="update-upgrade", variant="primary")
                yield Button("Copy command", id="update-copy", variant="primary")
                yield Button("Restart now", id="update-restart", variant="primary")
                yield Button("Keep working", id="update-keep-working")
                yield Button("Later", id="update-later")
                yield Button(
                    escape_markup(f"Skip v{self.status.latest}"),
                    id="update-skip",
                )
                yield Button("Close", id="update-close")
            yield Static(hint, id="update-hint", markup=False)

    def on_mount(self) -> None:
        self.set_class(self.app.size.width < 100, "narrow")
        self.query_one("#update-status", Static).display = False
        self._sync_buttons(focus_primary=True)

    def on_resize(self, event: events.Resize) -> None:
        self.set_class(event.size.width < 100, "narrow")

    def _set_status(self, message: Text | str) -> None:
        widget = self.query_one("#update-status", Static)
        widget.update(message)
        widget.display = True

    def _sync_buttons(self, *, focus_primary: bool = False) -> None:
        if self._state == "idle":
            visible_ids = (
                {"update-upgrade", "update-later", "update-skip"}
                if self.plan.can_self_upgrade
                else {"update-copy", "update-later", "update-skip"}
            )
            primary_id = "update-upgrade" if self.plan.can_self_upgrade else "update-copy"
            disabled = False
        elif self._state == "upgrading":
            visible_ids = {"update-upgrade", "update-later", "update-skip"}
            primary_id = None
            disabled = True
        elif self._state == "upgraded":
            visible_ids = {"update-restart", "update-keep-working"}
            primary_id = "update-restart"
            disabled = False
        else:  # "failed"
            visible_ids = {"update-copy", "update-close"}
            primary_id = "update-copy"
            disabled = False

        for button in self.query("#update-buttons Button"):
            assert isinstance(button, Button)
            is_visible = button.id in visible_ids
            button.display = is_visible
            button.disabled = disabled or not is_visible

        if focus_primary and primary_id is not None:
            with contextlib.suppress(Exception):
                self.query_one(f"#{primary_id}", Button).focus()

    def _warn_upgrading(self) -> None:
        palette = self._palette()
        self._set_status(
            Text(
                f"Upgrade to v{self.status.latest} is in progress — please wait…",
                style=Style(color=palette.warning, bold=True, underline=False),
            )
        )

    def _copy_upgrade_command(self) -> None:
        palette = self._palette()
        copied = False
        if self._copy_command is not None:
            try:
                copied = bool(self._copy_command(self.plan.command))
            except Exception:  # noqa: BLE001
                copied = False
        else:
            try:
                self.app.copy_to_clipboard(self.plan.command)
                copied = True
            except Exception:  # noqa: BLE001
                copied = False
        if copied:
            self._set_status(
                Text(
                    f"Copied to clipboard: {self.plan.command}",
                    style=Style(color=palette.success, bold=True, underline=False),
                )
            )
        else:
            self._set_status(
                Text(
                    f"Copy manually: {self.plan.command}",
                    style=Style(color=palette.warning, underline=False),
                )
            )

    @work(exclusive=True, group="update-upgrade")
    async def _perform_upgrade(self) -> None:
        palette = self._palette()
        self._upgrading = True
        self._state = "upgrading"
        self._sync_buttons()
        self._set_status(
            Text(
                f"Upgrading Noah Code to v{self.status.latest}…",
                style=Style(color=palette.warning, bold=True, underline=False),
            )
        )
        self.query_one("#update-hint", Static).update("Upgrading in background… please wait")
        runner = self._upgrade_runner if self._upgrade_runner is not None else updates.upgrade
        try:
            await asyncio.to_thread(runner)
        except asyncio.CancelledError:
            self._upgrading = False
            raise
        except (UpdateError, Exception) as exc:  # noqa: BLE001
            self._upgrading = False
            self._state = "failed"
            if not self.is_mounted:
                return
            reason = _sanitize_update_error(exc)
            error_text = Text()
            error_text.append(
                "Upgrade failed: ",
                style=Style(color=palette.error, bold=True, underline=False),
            )
            error_text.append(
                reason,
                style=Style(color=palette.error, underline=False),
            )
            error_text.append(
                "\nManual upgrade: ",
                style=Style(color=palette.muted, underline=False),
            )
            error_text.append(
                self.plan.command,
                style=Style(color=palette.text, bold=True, underline=False),
            )
            self._set_status(error_text)
            self.query_one("#update-hint", Static).update("C copy command · Esc close")
            self._sync_buttons(focus_primary=True)
            return

        self._upgrading = False
        self._state = "upgraded"
        if not self.is_mounted:
            return
        self._set_status(
            Text(
                f"Upgraded to v{self.status.latest}. Restart Noah Code to load the new version.",
                style=Style(color=palette.success, bold=True, underline=False),
            )
        )
        self.query_one("#update-hint", Static).update("R/Enter restart now · Esc keep working")
        self._sync_buttons(focus_primary=True)

    def on_key(self, event: events.Key) -> None:
        if event.key in {"left", "right"} and not self._upgrading:
            visible = [
                btn
                for btn in self.query("#update-buttons Button")
                if isinstance(btn, Button) and btn.display and not btn.disabled
            ]
            if len(visible) > 1:
                step = 1 if event.key == "right" else -1
                if self.focused in visible:
                    idx = visible.index(self.focused)
                    visible[(idx + step) % len(visible)].focus()
                else:
                    visible[0].focus()
                event.prevent_default()
                event.stop()

    def action_upgrade_now(self) -> None:
        if self._upgrading or self._state != "idle" or not self.plan.can_self_upgrade:
            return
        self._perform_upgrade()

    def action_restart_now(self) -> None:
        if self._upgrading or self._state != "upgraded":
            return
        self.dismiss("restart")

    def action_copy_command(self) -> None:
        if self._upgrading or self._state not in {"idle", "failed"}:
            return
        self._copy_upgrade_command()

    def action_later(self) -> None:
        if self._upgrading:
            self._warn_upgrading()
            return
        if self._state in {"idle", "failed"}:
            self.dismiss("later")

    def action_skip_version(self) -> None:
        if self._upgrading:
            self._warn_upgrading()
            return
        if self._state == "idle":
            self.dismiss("skip")

    def action_escape_action(self) -> None:
        if self._upgrading:
            self._warn_upgrading()
            return
        if self._state == "upgraded":
            self.dismiss("upgraded")
            return
        self.dismiss("later")

    @on(Button.Pressed, "#update-upgrade")
    def _pressed_upgrade(self) -> None:
        self.action_upgrade_now()

    @on(Button.Pressed, "#update-copy")
    def _pressed_copy(self) -> None:
        self.action_copy_command()

    @on(Button.Pressed, "#update-restart")
    def _pressed_restart(self) -> None:
        self.action_restart_now()

    @on(Button.Pressed, "#update-keep-working")
    def _pressed_keep_working(self) -> None:
        if not self._upgrading:
            self.dismiss("upgraded")

    @on(Button.Pressed, "#update-later")
    def _pressed_later(self) -> None:
        self.action_later()

    @on(Button.Pressed, "#update-skip")
    def _pressed_skip(self) -> None:
        self.action_skip_version()

    @on(Button.Pressed, "#update-close")
    def _pressed_close(self) -> None:
        self.action_later()


class QueueManagerScreen(ModalScreen[None]):
    """Manage pending attachments and mid-turn follow-up prompts."""

    BINDINGS = [
        Binding("escape", "close", "Close", show=True),
        Binding("d,delete", "remove", "Remove", show=True),
        Binding("u,shift+up", "move_up", "Move up", show=True),
        Binding("j,shift+down", "move_down", "Move down", show=True),
        Binding("e", "edit", "Edit prompt", show=True),
        Binding("r", "resume", "Resume queue", show=True),
        Binding("x", "discard", "Discard all", show=True),
    ]

    def __init__(self, host: AgentHost) -> None:
        super().__init__()
        self.host = host
        self._displayed_items: list[Any] = []
        self._displayed_paths: tuple[Path, ...] = ()

    def compose(self) -> ComposeResult:
        with Vertical(id="queue-dialog"):
            yield Label("INPUT QUEUE", id="queue-title")
            yield Static("", id="queue-summary")
            yield OptionList(id="queue-list", compact=True)
            yield Static(
                "E edit · R resume · X discard all · U/J reorder · D remove · Esc close",
                id="queue-hint",
            )

    def on_mount(self) -> None:
        self.set_class(self.app.size.width < 100, "narrow")
        self._refresh()

    def on_resize(self, event: events.Resize) -> None:
        self.set_class(event.size.width < 100, "narrow")

    def _pending_paths(self) -> tuple[Path, ...]:
        getter = getattr(self.host, "pending_attach_paths", None)
        if callable(getter):
            return tuple(getter())
        return tuple(getattr(self.host, "_pending_attach_paths", ()))

    def _queued_items(self) -> list[Any]:
        queue = getattr(self.host, "steer_queue", None)
        getter = getattr(queue, "items", None)
        return list(getter()) if callable(getter) else []

    def _refresh(self, *, highlighted: int | None = None) -> None:
        paths = self._pending_paths()
        queued = self._queued_items()
        self._displayed_paths, self._displayed_items = paths, queued
        palette = self.app.theme_palette  # type: ignore[attr-defined]
        state = "PAUSED" if getattr(self.host, "queue_paused", False) is True else "WAITING"
        self.query_one("#queue-summary", Static).update(
            f"{state} · {len(paths)} attachment(s) · {len(queued)} prompt(s)\n"
            "Consumed prompts appear in the transcript; only waiting prompts can be edited.",
            layout=False,
        )
        option_list = self.query_one("#queue-list", OptionList)
        option_list.clear_options()
        options: list[Option] = []
        for index, path in enumerate(paths):
            options.append(
                Option(Text(f"ATTACH  {path}", style=palette.accent), id=f"attach:{index}")
            )
        for index, item in enumerate(queued):
            preview = " ".join(str(item.text).split())[:100]
            suffix = f"  · {len(item.attach_paths)} file(s)" if item.attach_paths else ""
            options.append(
                Option(
                    Text.assemble(
                        (f"{index + 1:>2}. ", f"bold {palette.warning}"),
                        (preview, palette.text),
                        (suffix, palette.muted),
                    ),
                    id=f"queue:{index}",
                )
            )
        if not options:
            option_list.add_option(
                Option(Text("Nothing queued or attached", style=palette.muted), disabled=True)
            )
            return
        option_list.add_options(options)
        option_list.highlighted = min(highlighted or 0, len(options) - 1)
        option_list.focus()

    def _selected(self) -> tuple[str, int] | None:
        option_list = self.query_one("#queue-list", OptionList)
        if option_list.highlighted is None:
            return None
        option = option_list.get_option_at_index(option_list.highlighted)
        if not option.id or ":" not in option.id:
            return None
        kind, raw_index = option.id.split(":", 1)
        index = int(raw_index)
        if kind == "attach":
            path = self._displayed_paths[index]
            for current, candidate in enumerate(self._pending_paths()):
                if candidate == path:
                    return kind, current
        else:
            item = self._displayed_items[index]
            for current, candidate in enumerate(self._queued_items()):
                if candidate is item:
                    return kind, current
        self._refresh()
        self.query_one("#queue-summary", Static).update(
            "This input was already consumed or removed."
        )
        return None

    def action_remove(self) -> None:
        selected = self._selected()
        if selected is None:
            return
        kind, index = selected
        if kind == "attach":
            remover = getattr(self.host, "remove_pending_attach", None)
        else:
            remover = getattr(self.host, "remove_queued_steer", None)
        if callable(remover):
            remover(index)
        self._refresh()

    def _move(self, delta: int) -> None:
        selected = self._selected()
        if selected is None or selected[0] != "queue":
            return
        index = selected[1]
        mover = getattr(self.host, "move_queued_steer", None)
        if callable(mover) and mover(index, delta):
            attachments = len(self._pending_paths())
            self._refresh(
                highlighted=attachments + min(max(index + delta, 0), len(self._queued_items()) - 1)
            )

    def action_move_up(self) -> None:
        self._move(-1)

    def action_move_down(self) -> None:
        self._move(1)

    def action_edit(self) -> None:
        selected = self._selected()
        if selected is None or selected[0] != "queue":
            return
        item = self.host.recall_queued_steer(selected[1])
        if item is not None:
            self.action_close()
            self.app._replace_composer_draft(item.text)  # type: ignore[attr-defined]

    def action_resume(self) -> None:
        self.action_close()
        app = self.app
        if app.ui.busy:  # type: ignore[attr-defined]
            self.host.resume_queued_input()
        else:
            app._run_turn("/queue resume")  # type: ignore[attr-defined]

    @work(exclusive=True, group="queue-discard")
    async def action_discard(self) -> None:
        confirmed = await self.app.push_screen_wait(
            ConfirmationModal(
                "Discard waiting input?",
                "Remove all queued prompts and pending attachments.",
                "Discard all",
            )
        )
        if confirmed:
            self.host.discard_queued_input()
            self._refresh()

    def action_close(self) -> None:
        with contextlib.suppress(Exception):
            updater = getattr(self.app, "update_chrome", None)
            if callable(updater):
                updater(force=True)
        self.dismiss(None)


class ContextVisibilityScreen(ModalScreen[None]):
    """Explain exactly which durable and turn-local sources Noah can see."""

    BINDINGS = [
        Binding("escape,f7", "close", "Close", show=True),
        Binding("r", "refresh", "Refresh", show=True),
        Binding("alt+1", "switch_timeline", "Timeline", show=False),
        Binding("alt+2", "switch_work", "Work", show=False),
        Binding("alt+3", "switch_context", "Context", show=False),
    ]

    def __init__(self, host: AgentHost) -> None:
        super().__init__()
        self.host = host
        self._rows: dict[str, dict[str, str]] = {}

    def compose(self) -> ComposeResult:
        with Vertical(id="context-dialog"):
            yield Label("ACTIVE CONTEXT", id="context-title")
            yield Static(
                "Sources listed here can influence Noah's next response. Secrets are never shown.",
                id="context-summary",
            )
            with Horizontal(id="context-body"):
                yield OptionList(id="context-list", compact=True)
                yield SelectableRichLog(
                    id="context-detail",
                    markup=False,
                    highlight=False,
                    wrap=True,
                    min_width=0,
                    max_lines=500,
                )
            yield Static("R refresh · ↑/↓ inspect · F7 or Esc close", id="context-detail-hint")

    def on_mount(self) -> None:
        self.set_class(self.app.size.width < 100, "narrow")
        self._refresh()

    def on_resize(self, event: events.Resize) -> None:
        self.set_class(event.size.width < 100, "narrow")

    def _snapshot(self) -> list[dict[str, str]]:
        getter = getattr(self.host, "context_snapshot", None)
        return list(getter()) if callable(getter) else []

    def _refresh(self) -> None:
        palette = getattr(self.app, "theme_palette", THEMES["atom-one-dark"])
        summary = Text(
            "Sources listed here can influence Noah's next response. Secrets are never shown.",
            style=palette.muted,
        )
        with contextlib.suppress(Exception):
            usage_fn = getattr(self.host, "usage_snapshot", None)
            usage = usage_fn() if callable(usage_fn) else None
            last_in = int(getattr(usage, "last_input_tokens", 0) or 0)
            ctx_win = int(getattr(usage, "context_window", 0) or 0)
            if last_in > 0 and ctx_win > 0:
                ratio = min(max(last_in / ctx_win, 0.0), 1.0)
                filled = round(ratio * 12)
                bar = "━" * filled + "─" * (12 - filled)
                bar_style = (
                    palette.error
                    if ratio >= 0.9
                    else palette.warning
                    if ratio >= 0.7
                    else palette.accent
                )
                summary.append("\nContext window  ", style=palette.muted)
                summary.append(bar, style=bar_style)
                summary.append(
                    f"  {last_in:,} / {ctx_win:,} tokens ({ratio:.0%})",
                    style=palette.text,
                )
                cache_ratio = float(getattr(usage, "cache_hit_ratio", 0.0) or 0.0)
                if cache_ratio > 0:
                    summary.append(f" · {cache_ratio:.0%} cached", style=palette.success)
        with contextlib.suppress(Exception):
            self.query_one("#context-summary", Static).update(summary)
        rows = self._snapshot()
        options: list[Option] = []
        self._rows = {}
        kind_colors = {
            "instruction": palette.accent,
            "plan": palette.warning,
            "memory": palette.success,
            "attachment": palette.accent,
            "pending": palette.warning,
            "skill": palette.accent,
            "mcp": palette.accent,
        }
        for index, row in enumerate(rows):
            row_id = f"context:{index}"
            self._rows[row_id] = row
            kind = row.get("kind", "context")
            options.append(
                Option(
                    Text.assemble(
                        (f"{kind.upper():<11}", f"bold {kind_colors.get(kind, palette.muted)}"),
                        (row.get("label", "Context source"), palette.text),
                    ),
                    id=row_id,
                )
            )
        option_list = self.query_one("#context-list", OptionList)
        option_list.clear_options()
        if not options:
            option_list.add_option(
                Option(
                    Text("Workspace defaults only · no extra context sources", style=palette.muted),
                    disabled=True,
                )
            )
            detail = self.query_one("#context-detail", RichLog)
            detail.clear()
            detail.write(
                Text(
                    "Add AGENTS.md for repository instructions, /memory save for durable "
                    "conventions, or @mention a file in the composer.",
                    style=palette.text,
                )
            )
            return
        option_list.add_options(options)
        option_list.highlighted = 0
        option_list.focus()
        self._show(rows[0])

    def _show(self, row: dict[str, str]) -> None:
        palette = getattr(self.app, "theme_palette", THEMES["atom-one-dark"])
        detail = self.query_one("#context-detail", RichLog)
        detail.clear()
        detail.write(
            Text.assemble(
                (f"{row.get('label', 'Context source')}\n", f"bold {palette.accent}"),
                (f"{row.get('kind', 'context').upper()}\n\n", palette.muted),
                (row.get("detail", "Active context source"), palette.text),
            )
        )

    @on(OptionList.OptionHighlighted, "#context-list")
    def _highlighted(self, event: OptionList.OptionHighlighted) -> None:
        if event.option.id and event.option.id in self._rows:
            self._show(self._rows[event.option.id])

    def action_refresh(self) -> None:
        self._refresh()

    def action_switch_timeline(self) -> None:
        launch = getattr(self.app, "action_activity_history", None)
        self.dismiss(None)
        if callable(launch):
            self.app.call_later(launch)

    def action_switch_work(self) -> None:
        launch = getattr(self.app, "action_work_ledger", None)
        self.dismiss(None)
        if callable(launch):
            self.app.call_later(launch)

    def action_switch_context(self) -> None:
        return

    def action_close(self) -> None:
        self.dismiss(None)


class WorkLedgerScreen(ModalScreen[None]):
    """Live operator view of delegated agents, terminals, and background jobs."""

    BINDINGS = [
        Binding("escape,f4", "close", "Close", show=True),
        Binding("r", "refresh", "Refresh", show=True),
        Binding("slash", "search", "Search", show=True),
        Binding("n", "new_team", "New team", show=True),
        Binding("k", "stop_item", "Stop", show=True),
        Binding("f", "follow_up_agent", "Follow up", show=True),
        Binding("d", "diff_agent", "Diff", show=True),
        Binding("a", "apply_agent", "Apply", show=True),
        Binding("x", "cleanup_agent", "Clean up", show=True),
        Binding("alt+1", "switch_timeline", "Timeline", show=False),
        Binding("alt+2", "switch_work", "Work", show=False),
        Binding("alt+3", "switch_context", "Context", show=False),
    ]

    def __init__(self, host: AgentHost) -> None:
        super().__init__()
        self.host = host
        self._records: dict[str, dict[str, Any]] = {}
        self._selected_id: str | None = None
        self._filter = "all"
        self._diff_preview: tuple[str, str] | None = None

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        _ = parameters
        return not (
            isinstance(self.focused, Input)
            and action
            in {
                "refresh",
                "search",
                "new_team",
                "stop_item",
                "follow_up_agent",
                "diff_agent",
                "apply_agent",
                "cleanup_agent",
            }
        )

    def compose(self) -> ComposeResult:
        with Vertical(id="work-dialog"):
            yield Label("Team & work", id="work-title")
            yield Static("", id="work-summary")
            with Horizontal(id="work-filters"):
                yield Button("All", id="work-all", variant="primary")
                yield Button("Active", id="work-active")
                yield Button("Needs attention", id="work-attention")
                yield Button("New team", id="work-new")
            yield Input(placeholder="Search assignments, agents, results…", id="work-filter")
            with Horizontal(id="work-body"):
                yield OptionList(id="work-list", compact=True)
                yield SelectableRichLog(
                    id="work-detail",
                    markup=False,
                    highlight=False,
                    wrap=True,
                    min_width=0,
                    max_lines=500,
                )
            yield Static(
                "/ search · N team · K stop · F follow · D diff · A apply · X clean · Esc close",
                id="work-hint",
            )

    def on_mount(self) -> None:
        self.set_class(self.size.width < 100, "narrow")
        self._refresh()
        self.query_one("#work-list", OptionList).focus()
        self.set_interval(0.75, self._poll_active_work)

    def _poll_active_work(self) -> None:
        had_active = any(
            item.get("state") in {"queued", "running", "stopping"}
            for item in self._records.values()
        )
        snapshot = self.host.work_snapshot()
        roster = getattr(self.app, "_subagent_roster", None)
        roster_active = (
            any(
                item.get("state") in {"queued", "running"}
                for item in roster.values()
            )
            if isinstance(roster, dict)
            else False
        )
        now_active = roster_active or any(
            item.get("state") in {"queued", "running", "stopping"}
            for item in [*snapshot.get("agents", []), *snapshot.get("jobs", [])]
        )
        if had_active or now_active:
            self._refresh(snapshot=snapshot)

    def on_resize(self, event: events.Resize) -> None:
        self.set_class(event.size.width < 100, "narrow")

    @on(Input.Changed, "#work-filter")
    def _search_changed(self) -> None:
        self._refresh()

    @on(Input.Submitted, "#work-filter")
    def _search_submitted(self) -> None:
        self.query_one("#work-list", OptionList).focus()

    @on(Button.Pressed, "#work-filters Button")
    def _choose_filter(self, event: Button.Pressed) -> None:
        if event.button.id == "work-new":
            self.action_new_team()
            return
        self._filter = str(event.button.id).removeprefix("work-")
        for name in ("all", "active", "attention"):
            self.query_one(f"#work-{name}", Button).variant = (
                "primary" if self._filter == name else "default"
            )
        self._refresh()

    def action_search(self) -> None:
        self.query_one("#work-filter", Input).focus()

    def action_new_team(self) -> None:
        launch = getattr(self.app, "action_team_setup", None)
        self.dismiss(None)
        if callable(launch):
            self.app.call_later(launch)

    def _refresh(self, *, snapshot: dict[str, list[dict[str, Any]]] | None = None) -> None:
        palette = getattr(self.app, "theme_palette", THEMES["atom-one-dark"])
        if snapshot is None:
            snapshot = self.host.work_snapshot()
        roster_raw = getattr(self.app, "_subagent_roster", None)
        roster: dict[str, dict[str, Any]] = (
            dict(roster_raw) if isinstance(roster_raw, dict) else {}
        )
        records: list[tuple[str, dict[str, Any]]] = []
        seen_agent_ids: set[str] = set()
        for item in snapshot["agents"]:
            agent_id = str(item.get("id", ""))
            seen_agent_ids.add(agent_id)
            merged = {"unit": "agent", **item}
            live = roster.get(agent_id)
            if isinstance(live, dict):
                if not merged.get("current_action") and live.get("current_action"):
                    merged["current_action"] = live["current_action"]
                if not merged.get("step_count") and live.get("step_count"):
                    merged["step_count"] = live["step_count"]
            records.append((f"agent:{agent_id}", merged))
        now = time.monotonic()
        for roster_id, live in roster.items():
            if roster_id in seen_agent_ids:
                continue
            started_at = float(live.get("started_at", now) or now)
            finished_at = live.get("finished_at")
            raw_dur = float(live.get("duration", 0.0) or 0.0)
            elapsed_val = (
                max(raw_dur, (float(finished_at) if finished_at else now) - started_at)
                if live.get("state") in {"queued", "running"}
                else (raw_dur if raw_dur > 0 else max(0.0, (float(finished_at) if finished_at else now) - started_at))
            )
            records.append(
                (
                    f"agent:{roster_id}",
                    {
                        "unit": "agent",
                        "id": roster_id,
                        "agent": live.get("agent", "agent"),
                        "state": live.get("state", "running"),
                        "prompt": live.get("prompt", ""),
                        "mode": live.get("mode", "build"),
                        "readonly": bool(live.get("readonly", not live.get("isolated", False))),
                        "duration": elapsed_val,
                        "isolated": bool(live.get("isolated", False)),
                        "workflow": live.get("workflow", ""),
                        "phase": live.get("phase", ""),
                        "team_id": live.get("team_id", ""),
                        "current_action": live.get("current_action", ""),
                        "step_count": int(live.get("step_count", 0) or 0),
                    },
                )
            )
        for item in snapshot["jobs"]:
            records.append((f"job:{item['id']}", {"unit": "job", **item}))
        active = sum(
            item.get("state") in {"queued", "running", "stopping"} for _key, item in records
        )
        attention = sum(item.get("state") in {"needs_input", "failed"} for _key, item in records)
        terminals = sum(item.get("kind") == "terminal" for _key, item in records)
        self.query_one("#work-summary", Static).update(
            Text.assemble(
                (f"{active} active", f"bold {palette.warning}" if active else palette.muted),
                (f"   {attention} need attention", palette.error if attention else palette.muted),
                (f"   {terminals} terminals", palette.accent),
            ),
            layout=False,
        )
        option_list = self.query_one("#work-list", OptionList)
        selected_id = None
        if (
            option_list.highlighted is not None
            and option_list.highlighted < len(option_list.options)
        ):
            selected_id = option_list.get_option_at_index(option_list.highlighted).id
        option_list.clear_options()
        query = self.query_one("#work-filter", Input).value.strip().casefold()
        has_records = bool(records)
        records.reverse()
        records.sort(
            key=lambda row: (
                0
                if row[1].get("state") in {"needs_input", "failed"}
                else 1
                if row[1].get("state") in {"queued", "running", "stopping"}
                else 2
            )
        )
        records = [
            (key, item)
            for key, item in records
            if (
                self._filter == "all"
                or self._filter == "active"
                and item.get("state") in {"queued", "running", "stopping"}
                or self._filter == "attention"
                and item.get("state") in {"needs_input", "failed"}
            )
            and all(
                word in " ".join(str(value) for value in item.values()).casefold()
                for word in query.split()
            )
        ]
        self._records = dict(records)
        options: list[Option] = []
        for key, item in records:
            state = str(item.get("state", "unknown"))
            running = state in {"queued", "running", "stopping"}
            state_style = (
                palette.warning
                if running
                else palette.success
                if state in {"completed", "stopped"}
                else palette.muted
                if state == "cancelled"
                else palette.error
            )
            if item["unit"] == "agent":
                title = str(item.get("agent", "unknown"))
                elapsed = float(item.get("duration", 0.0))
                assignment = str(item.get("prompt", ""))
            else:
                kind = "terminal" if item.get("kind") == "terminal" else "job"
                title = f"{kind} · {item.get('name', 'unknown')}"
                elapsed = float(item.get("elapsed", 0.0))
                assignment = str(item.get("command") or "Persistent shell")
            prompt = Text()
            label = "Input needed" if state == "needs_input" else state.capitalize()
            prompt.append(f"{label}  ", style=f"bold {state_style}")
            prompt.append(title, style=palette.text)
            if item["unit"] == "agent" and item.get("isolated"):
                prompt.append("  [isolated]", style=palette.accent)
                if item.get("applied"):
                    prompt.append(" [applied]", style=palette.success)
            prompt.append(f"  {elapsed:.0f}s\n", style=palette.muted)
            prompt.append(_truncate_middle(assignment, 76), style=palette.text)
            if item["unit"] == "agent":
                step_count = int(item.get("step_count", 0) or 0)
                current_action = str(item.get("current_action", "") or "").strip()
                if current_action or step_count > 0:
                    if step_count > 0 and current_action:
                        live_line = f"\nLive step {step_count} · {_truncate_middle(current_action, 56)}"
                    elif current_action:
                        live_line = f"\nLive · {_truncate_middle(current_action, 62)}"
                    else:
                        live_line = f"\nStep {step_count}"
                    prompt.append(live_line, style=palette.warning if running else palette.muted)
            if item.get("workflow"):
                prompt.append(
                    f"\n{item['workflow']} / {item.get('phase', '')} / {item.get('team_id', '')}",
                    style=palette.muted,
                )
            options.append(Option(prompt, id=key))
        if not options:
            option_list.add_option(
                Option(
                    Text("No matches" if has_records else "No work yet", style=palette.muted),
                    disabled=True,
                )
            )
            detail = self.query_one("#work-detail", RichLog)
            detail.clear()
            detail.write(
                Text(
                    "No work matches these filters. Try All or clear the search."
                    if has_records
                    else "Give a team a clear outcome. Press N to choose Build, Review, or Investigate. "
                    "Assignments, handoffs, and results will appear here as the team works.\n\n"
                    "For example: /team review Check the authentication changes for regressions",
                    style=palette.text,
                )
            )
            self._selected_id = None
            return
        option_list.add_options(options)
        index = next(
            (index for index, option in enumerate(options) if option.id == selected_id),
            0,
        )
        option_list.highlighted = index
        self._show(records[index][1])

    @on(OptionList.OptionHighlighted, "#work-list")
    def _highlighted(self, event: OptionList.OptionHighlighted) -> None:
        if event.option.id and event.option.id in self._records:
            if self._diff_preview is not None and self._diff_preview[0] != event.option.id:
                self._diff_preview = None
            self._show(self._records[event.option.id])

    def _selected_item(self) -> dict[str, Any] | None:
        option_list = self.query_one("#work-list", OptionList)
        if (
            option_list.highlighted is not None
            and 0 <= option_list.highlighted < len(option_list.options)
        ):
            opt_id = option_list.get_option_at_index(option_list.highlighted).id
            if opt_id and opt_id in self._records:
                return self._records[opt_id]
        if self._selected_id and self._selected_id in self._records:
            return self._records[self._selected_id]
        return None

    def _show(self, item: dict[str, Any]) -> None:
        palette = getattr(self.app, "theme_palette", THEMES["atom-one-dark"])
        detail = self.query_one("#work-detail", RichLog)
        selected_id = f"{item['unit']}:{item.get('id', '')}"
        scroll_y = detail.scroll_y if selected_id == self._selected_id else 0
        self._selected_id = selected_id
        detail.clear()
        if self._diff_preview is not None and self._diff_preview[0] == selected_id:
            header = Text()
            header.append(
                f"{item.get('agent', 'agent')} · isolated worktree diff\n",
                style=f"bold {palette.accent}",
            )
            header.append("Press R to return to assignment details · A apply · X clean up\n\n", style=palette.muted)
            detail.write(header, scroll_end=False)
            for raw_line in self._diff_preview[1].splitlines():
                line_style = (
                    palette.success
                    if raw_line.startswith("+") and not raw_line.startswith("+++")
                    else palette.error
                    if raw_line.startswith("-") and not raw_line.startswith("---")
                    else f"bold {palette.accent}"
                    if raw_line.startswith("@@")
                    else palette.text
                )
                detail.write(Text(raw_line, style=line_style), scroll_end=False)
            self.call_after_refresh(lambda: detail.scroll_to(y=scroll_y, animate=False, force=True))
            return

        text = Text()
        if item["unit"] == "agent":
            text.append(f"{item.get('agent', 'agent')}", style=f"bold {palette.accent}")
            if item.get("isolated"):
                text.append("  [isolated]", style=palette.accent)
                if item.get("applied"):
                    text.append(" [applied]", style=palette.success)
                if item.get("worktree_cleaned"):
                    text.append(" [cleaned]", style=palette.muted)
            text.append("\n")
            text.append(
                f"{item.get('state')} · {item.get('mode')} · "
                f"{'read-only' if item.get('readonly') else 'workspace writer'} · "
                f"{float(item.get('duration', 0.0)):.1f}s\n\n",
                style=palette.muted,
            )
            if item.get("workflow"):
                text.append(
                    f"Team {item.get('team_id', '')} · {item['workflow']} · "
                    f"{item.get('phase', '')}\n\n",
                    style=palette.accent,
                )
            step_count = int(item.get("step_count", 0) or 0)
            current_action = str(item.get("current_action", "") or "").strip()
            if current_action or step_count > 0:
                if step_count > 0 and current_action:
                    live_detail = f"Live step {step_count} · {current_action}\n\n"
                elif current_action:
                    live_detail = f"Live · {current_action}\n\n"
                else:
                    live_detail = f"Steps completed · {step_count}\n\n"
                text.append(
                    live_detail,
                    style=(
                        palette.warning
                        if item.get("state") in {"queued", "running"}
                        else palette.muted
                    ),
                )
            if item.get("state") == "needs_input":
                text.append(
                    "Input needed. Press F to reply directly to this agent, or close this "
                    "panel and reply in the main conversation.\n\n",
                    style=palette.warning,
                )
            text.append("Assignment\n", style=f"bold {palette.accent}")
            text.append(str(item.get("prompt") or "No assignment text"), style=palette.text)
            if item.get("result_preview"):
                result_style = palette.error if item.get("state") == "failed" else palette.accent
                text.append("\n\nResult preview\n", style=f"bold {result_style}")
                text.append(str(item["result_preview"]), style=palette.text)
        else:
            kind = "terminal" if item.get("kind") == "terminal" else "background job"
            text.append(f"{item.get('name', kind)}\n", style=f"bold {palette.accent}")
            text.append(
                f"{kind} · {item.get('state')} · {float(item.get('elapsed', 0.0)):.1f}s · "
                f"cursor {item.get('cursor', 0)}\n\n",
                style=palette.muted,
            )
            text.append("COMMAND\n", style=f"bold {palette.accent}")
            text.append(str(item.get("command") or "Persistent shell"), style=palette.text)
            log_getter = getattr(self.host, "work_job_logs", None)
            raw_logs = log_getter(str(item.get("id", ""))) if callable(log_getter) else ""
            logs = raw_logs if isinstance(raw_logs, str) else ""
            if logs:
                text.append("\n\nOUTPUT\n", style=f"bold {palette.accent}")
                for idx, log_line in enumerate(logs.splitlines()):
                    if idx > 0:
                        text.append("\n")
                    is_err = log_line.startswith("! ")
                    text.append(log_line, style=palette.error if is_err else palette.text)
        detail.write(text, scroll_end=False)
        self.call_after_refresh(lambda: detail.scroll_to(y=scroll_y, animate=False, force=True))

    @work(exclusive=True, group="work-action")
    async def action_stop_item(self) -> None:
        item = self._selected_item()
        if item is None:
            return
        if item.get("state") not in {"running", "queued", "stopping"}:
            self.query_one("#work-hint", Static).update("Selected work item is already stopped")
            return
        label = str(item.get("agent") if item["unit"] == "agent" else item.get("name", item["id"]))
        confirmed = await self.app.push_screen_wait(
            ConfirmationModal(
                f"Stop {label}?",
                f"Interrupt running {item['unit']} {item['id']}?",
                "Stop",
            )
        )
        if not confirmed:
            return
        try:
            await self.host.stop_work_item(item["unit"], str(item["id"]))
        except Exception as exc:  # noqa: BLE001
            self.query_one("#work-hint", Static).update(f"Stop failed: {exc}")
            return
        self._diff_preview = None
        self._refresh()
        self.query_one("#work-hint", Static).update(f"Stopped {label}")

    @work(exclusive=True, group="work-action")
    async def action_follow_up_agent(self) -> None:
        item = self._selected_item()
        if item is None or item.get("unit") != "agent":
            self.query_one("#work-hint", Static).update("Select a child agent to send a follow-up")
            return
        if item.get("state") in {"running", "queued"}:
            self.query_one("#work-hint", Static).update(
                "Wait or press K to stop before sending a follow-up"
            )
            return
        reply = await self.app.push_screen_wait(
            TextPromptModal(
                f"Follow up · {item.get('agent', 'agent')}",
                "Enter instructions or answer…",
                "Enter send to child agent · Esc cancel",
            )
        )
        if not reply:
            return
        try:
            await self.host.follow_up_work_agent(str(item["id"]), reply)
        except Exception as exc:  # noqa: BLE001
            self.query_one("#work-hint", Static).update(f"Follow-up failed: {exc}")
            return
        self._diff_preview = None
        self._refresh()
        self.query_one("#work-hint", Static).update(
            f"Sent follow-up to {item.get('agent', 'agent')}"
        )

    @work(exclusive=True, group="work-action")
    async def action_diff_agent(self) -> None:
        item = self._selected_item()
        if item is None or item.get("unit") != "agent" or not item.get("isolated"):
            self.query_one("#work-hint", Static).update(
                "Select an isolated child agent to preview its worktree diff"
            )
            return
        try:
            diff_text = await self.host.work_agent_diff(str(item["id"]))
        except Exception as exc:  # noqa: BLE001
            self.query_one("#work-hint", Static).update(f"Diff unavailable: {exc}")
            return
        key = f"agent:{item['id']}"
        self._diff_preview = (key, str(diff_text or "(no changes)"))
        self._show(item)
        self.query_one("#work-hint", Static).update(
            f"Showing isolated worktree diff for {item.get('agent', 'agent')}"
        )

    @work(exclusive=True, group="work-action")
    async def action_apply_agent(self) -> None:
        item = self._selected_item()
        if item is None or item.get("unit") != "agent" or not item.get("isolated"):
            self.query_one("#work-hint", Static).update(
                "Select an isolated child agent to apply its changes"
            )
            return
        if item.get("state") in {"running", "queued"}:
            self.query_one("#work-hint", Static).update(
                "Wait for the child agent to finish before applying changes"
            )
            return
        confirmed = await self.app.push_screen_wait(
            ConfirmationModal(
                f"Apply changes from {item.get('agent', 'agent')}?",
                f"Apply isolated worktree edits from {item['id']} into the workspace?",
                "Apply changes",
            )
        )
        if not confirmed:
            return
        try:
            report = await self.host.apply_work_agent(str(item["id"]))
        except Exception as exc:  # noqa: BLE001
            self.query_one("#work-hint", Static).update(f"Apply failed: {exc}")
            return
        self._diff_preview = None
        self._refresh()
        self.query_one("#work-hint", Static).update(str(report))

    @work(exclusive=True, group="work-action")
    async def action_cleanup_agent(self) -> None:
        item = self._selected_item()
        if item is None or item.get("unit") != "agent" or not item.get("isolated"):
            self.query_one("#work-hint", Static).update(
                "Select an isolated child agent to clean up its worktree"
            )
            return
        if item.get("state") in {"running", "queued"}:
            self.query_one("#work-hint", Static).update(
                "Wait or stop the child agent before cleaning up its worktree"
            )
            return
        confirmed = await self.app.push_screen_wait(
            ConfirmationModal(
                f"Clean up worktree for {item.get('agent', 'agent')}?",
                f"Remove retained linked worktree for {item['id']}?",
                "Clean up",
            )
        )
        if not confirmed:
            return
        try:
            report = await self.host.cleanup_work_agent(str(item["id"]))
        except Exception as exc:  # noqa: BLE001
            self.query_one("#work-hint", Static).update(f"Cleanup failed: {exc}")
            return
        self._diff_preview = None
        self._refresh()
        self.query_one("#work-hint", Static).update(str(report))

    def action_refresh(self) -> None:
        self._diff_preview = None
        self._refresh()

    def action_switch_timeline(self) -> None:
        launch = getattr(self.app, "action_activity_history", None)
        self.dismiss(None)
        if callable(launch):
            self.app.call_later(launch)

    def action_switch_work(self) -> None:
        return

    def action_switch_context(self) -> None:
        launch = getattr(self.app, "action_context_visibility", None)
        self.dismiss(None)
        if callable(launch):
            self.app.call_later(launch)

    def action_close(self) -> None:
        self.dismiss(None)


class ActivityHistoryScreen(ModalScreen[None]):
    """Collapsible long-task timeline for thoughts, tools, retries, and waits."""

    BINDINGS = [
        Binding("escape", "close", "Close", show=True),
        Binding("ctrl+f,slash", "search", "Search", show=True),
        Binding("t", "toggle_thought", "Thought", show=True),
        Binding("a", "toggle_action", "Action", show=True),
        Binding("o", "toggle_output", "Output", show=True),
        Binding("e", "toggle_all", "Expand all", show=False),
        Binding("alt+1", "switch_timeline", "Timeline", show=False),
        Binding("alt+2", "switch_work", "Work", show=False),
        Binding("alt+3", "switch_context", "Context", show=False),
    ]

    def __init__(
        self,
        records: list[ActivityRecord],
        *,
        initial_activity_id: str | None = None,
    ) -> None:
        super().__init__()
        self.records = list(reversed(records))
        self._by_id = {record.activity_id: record for record in self.records}
        self._expanded: dict[str, set[str]] = {}
        self._selected: ActivityRecord | None = None
        self._initial_activity_id = initial_activity_id

    def compose(self) -> ComposeResult:
        with Vertical(id="detail-dialog"):
            yield Label("LONG-TASK TIMELINE", id="detail-title")
            yield Input(
                placeholder="Search actions, errors, and captured output…", id="activity-filter"
            )
            with Horizontal(id="detail-body"):
                yield OptionList(id="activity-list", compact=True)
                yield SelectableRichLog(
                    id="activity-detail",
                    markup=False,
                    highlight=False,
                    wrap=True,
                    min_width=0,
                    max_lines=2_000,
                )
            yield Static(
                "/ search · ↑/↓ select · T thought · A action · O output · E expand all · Esc close",
                id="detail-hint",
            )

    def on_mount(self) -> None:
        self.set_class(self.app.size.width < 100, "narrow")
        self._refresh_options()
        self.query_one("#activity-list", OptionList).focus()

    def on_resize(self, event: events.Resize) -> None:
        self.set_class(event.size.width < 100, "narrow")

    def _refresh_options(self) -> None:
        palette = getattr(self.app, "theme_palette", THEMES["atom-one-dark"])
        query = self.query_one("#activity-filter", Input).value.strip().casefold()
        selected_id = (
            self._selected.activity_id
            if self._selected is not None
            else self._initial_activity_id
        )
        self._initial_activity_id = None
        records = [
            record
            for record in self.records
            if query
            in " ".join(
                (
                    record.label,
                    record.tool,
                    record.state,
                    record.thought,
                    record.detail,
                    record.output,
                    record.result,
                    record.media_summary,
                    record.mcp_error_kind,
                )
            ).casefold()
        ]
        options = []
        for record in records:
            icon = (
                "✓"
                if record.state == "complete"
                else "×"
                if record.state == "error"
                else "⊘"
                if record.state == "cancelled"
                else "!"
                if record.state == "waiting"
                else "◆"
            )
            extras = []
            if record.thought:
                extras.append("✎")
            if record.detail:
                extras.append("⋮")
            if record.media_count > 0:
                extras.append(f"▣ {record.media_summary or f'{record.media_count} image(s)'}")
            suffix = f"  {' '.join(extras)}" if extras else ""
            row_style = (
                palette.error
                if record.state == "error"
                else palette.warning
                if record.state == "cancelled"
                else palette.text
            )
            prompt = Text(
                f"{icon} {record.state.upper()} · {record.label}  {record.duration:.1f}s{suffix}",
                style=row_style,
            )
            options.append(Option(prompt, id=record.activity_id))
        option_list = self.query_one("#activity-list", OptionList)
        option_list.clear_options()
        if options:
            option_list.add_options(options)
            index = next(
                (i for i, record in enumerate(records) if record.activity_id == selected_id), 0
            )
            option_list.highlighted = index
            self._show_record(records[index])
        else:
            self._selected = None
            self.query_one("#activity-detail", RichLog).clear()
            option_list.add_option(
                Option(
                    Text(
                        "No matching events" if query else "No task events yet",
                        style=palette.muted,
                    ),
                    disabled=True,
                )
            )

    @on(Input.Changed, "#activity-filter")
    def _filter(self) -> None:
        self._refresh_options()

    @on(Input.Submitted, "#activity-filter")
    def _search_submitted(self) -> None:
        self.query_one("#activity-list", OptionList).focus()

    def action_search(self) -> None:
        self.query_one("#activity-filter", Input).focus()

    def _sections_for(self, record: ActivityRecord) -> set[str]:
        return self._expanded.setdefault(record.activity_id, {"output"})

    def _toggle(self, section: str) -> None:
        if self._selected is None:
            return
        sections = self._sections_for(self._selected)
        if section in sections:
            sections.discard(section)
        else:
            sections.add(section)
        self._show_record(self._selected)

    def action_toggle_thought(self) -> None:
        self._toggle("thought")

    def action_toggle_action(self) -> None:
        self._toggle("action")

    def action_toggle_output(self) -> None:
        self._toggle("output")

    def action_toggle_all(self) -> None:
        if self._selected is None:
            return
        sections = self._sections_for(self._selected)
        available = {
            name
            for name, content in (
                ("thought", self._selected.thought),
                ("action", self._selected.detail),
            )
            if content
        }
        available.add("output")
        if available <= sections:
            sections.clear()
            sections.add("output")
        else:
            sections.update(available)
        self._show_record(self._selected)

    def _section_block(self, title: str, body: str, *, style: str) -> list[Any]:
        palette = getattr(self.app, "theme_palette", THEMES["atom-one-dark"])
        blocks: list[Any] = [Text(f"▼ {title}", style=f"bold {style}")]
        for line in (body or "").splitlines() or [""]:
            blocks.append(Text(f"  {line}", style=palette.text))
        blocks.append(Text(""))
        return blocks

    def _collapsed_block(self, title: str, preview: str) -> list[Any]:
        palette = getattr(self.app, "theme_palette", THEMES["atom-one-dark"])
        preview = " ".join((preview or "").split())
        if len(preview) > 64:
            preview = preview[:61] + "…"
        return [
            Text.assemble(
                (f"▶ {title}", f"bold {palette.muted}"),
                (f"  {preview}" if preview else "", palette.muted),
            ),
            Text(""),
        ]

    def _show_record(self, record: ActivityRecord) -> None:
        palette = getattr(self.app, "theme_palette", THEMES["atom-one-dark"])
        self._selected = record
        detail = self.query_one("#activity-detail", RichLog)
        detail.clear()
        output_body = record.output
        if record.state == "error" and record.result and record.result not in output_body:
            output_body = "\n".join(filter(None, (output_body.rstrip(), record.result)))
        output_body = output_body or record.result
        lines = max(record.line_count, len(output_body.splitlines()))
        meta_parts = [record.tool, record.state, f"{record.duration:.2f}s"]
        if lines:
            meta_parts.append("1 line" if lines == 1 else f"{lines} lines")
        if record.partial_output:
            meta_parts.append("partial output preserved")
        if record.mcp_error_kind == "tool_error":
            meta_parts.append("MCP tool error (pool alive)")
        elif record.mcp_error_kind == "transport_error":
            meta_parts.append("MCP transport error")
        if record.media_count > 0:
            meta_parts.append(
                f"media: {record.media_summary or f'{record.media_count} image(s)'}"
            )
        detail.write(
            Text.assemble(
                (f"{record.label}\n", f"bold {palette.accent}"),
                (" · ".join(meta_parts) + "\n\n", palette.muted),
            )
        )
        sections = self._sections_for(record)
        if record.thought:
            if "thought" in sections:
                for block in self._section_block("THOUGHT", record.thought, style=palette.accent):
                    detail.write(block)
            else:
                for block in self._collapsed_block("THOUGHT", record.thought):
                    detail.write(block)
        if record.detail:
            if "action" in sections:
                for block in self._section_block("ACTION", record.detail, style=palette.accent):
                    detail.write(block)
            else:
                for block in self._collapsed_block("ACTION", record.detail):
                    detail.write(block)
        if "output" in sections or not output_body:
            detail.write(Text("▼ OUTPUT", style=f"bold {palette.warning}"))
            for line in output_body.splitlines() or ["(no captured output)"]:
                detail.write(Text(f"  {line}", style=palette.text))
        else:
            head = "\n".join(output_body.splitlines()[:4])
            for block in self._collapsed_block("OUTPUT", head):
                detail.write(block)

    @on(OptionList.OptionHighlighted, "#activity-list")
    def _highlighted(self, event: OptionList.OptionHighlighted) -> None:
        if event.option.id and event.option.id in self._by_id:
            self._show_record(self._by_id[event.option.id])

    def action_switch_timeline(self) -> None:
        return

    def action_switch_work(self) -> None:
        launch = getattr(self.app, "action_work_ledger", None)
        self.dismiss(None)
        if callable(launch):
            self.app.call_later(launch)

    def action_switch_context(self) -> None:
        launch = getattr(self.app, "action_context_visibility", None)
        self.dismiss(None)
        if callable(launch):
            self.app.call_later(launch)

    def action_close(self) -> None:
        self.dismiss(None)


class ConversationHistoryScreen(ModalScreen[None]):
    """Lazy, paginated persisted conversation viewer."""

    BINDINGS = [
        Binding("ctrl+home", "load_older", "Load older", show=True),
        Binding("ctrl+f,slash", "search", "Search", show=True),
        Binding("escape", "close", "Close", show=True),
    ]

    def __init__(self, host: AgentHost) -> None:
        super().__init__()
        self.host = host
        self._before: int | None = None
        self._loading = False
        self._has_more = True
        self._entries: list[TranscriptEntry] = []

    def compose(self) -> ComposeResult:
        with Vertical(id="history-dialog"):
            yield Label("CONVERSATION HISTORY", id="detail-title")
            yield Input(placeholder="Search loaded messages…", id="history-filter")
            yield SelectableRichLog(
                id="history-log",
                markup=False,
                highlight=False,
                wrap=True,
                min_width=0,
                max_lines=None,
            )
            yield Static(
                "/ search · Ctrl+Home load older · Page Up/Down inspect · Esc close",
                id="detail-hint",
            )

    def on_mount(self) -> None:
        self.query_one("#history-log", RichLog).focus()
        self._load_page()

    @work(exclusive=True, group="history-page")
    async def _load_page(self) -> None:
        palette = getattr(self.app, "theme_palette", THEMES["atom-one-dark"])
        if self._loading or not self._has_more:
            return
        self._loading = True
        page_size = _effective_history_page_size()
        try:
            loaded_entries: list[TranscriptEntry] = []
            for _ in range(4):
                records = await self.host.load_history_page(before=self._before, limit=page_size)
                self._has_more = len(records) == page_size
                if not records:
                    break
                next_before = min(record.insertion_order for record in records)
                if next_before == self._before:
                    break
                self._before = next_before
                batch_entries = [
                    entry for record in records for entry in _record_to_entries(record)
                ]
                loaded_entries = batch_entries + loaded_entries
                if loaded_entries or not self._has_more:
                    break
            had_entries = bool(self._entries)
            self._entries = loaded_entries + self._entries
            self._render_entries(preserve_anchor=had_entries, latest=not had_entries)
        except Exception as exc:  # noqa: BLE001
            self.query_one("#history-log", RichLog).write(
                Text(f"History could not be loaded: {exc}", style=palette.error)
            )
        finally:
            self._loading = False

    def _render_entries(self, *, preserve_anchor: bool = False, latest: bool = False) -> None:
        palette = getattr(self.app, "theme_palette", THEMES["atom-one-dark"])
        log = self.query_one("#history-log", RichLog)
        old_rows, old_scroll = len(log.lines), log.scroll_y
        query = self.query_one("#history-filter", Input).value.strip().casefold()
        entries = [
            entry for entry in self._entries if query in f"{entry.role} {entry.text}".casefold()
        ]
        log.clear()
        for entry in entries:
            log.write(_role_renderable(entry, palette), scroll_end=False)
        if not entries:
            message = (
                "No matching loaded messages." if query else "No persisted conversation yet."
            )
            log.write(Text(message, style=palette.muted), scroll_end=False)
        more = "Ctrl+Home load older" if self._has_more else "All history loaded"
        self.query_one("#detail-hint", Static).update(
            f"{len(entries)} / {len(self._entries)} messages · {more} · / search · Enter read · Esc close"
        )
        if preserve_anchor:
            target = old_scroll + max(len(log.lines) - old_rows, 0)
            self.call_after_refresh(lambda: log.scroll_to(y=target, animate=False, force=True))
        elif latest and not query:
            self.call_after_refresh(lambda: log.scroll_end(animate=False))
        else:
            log.scroll_to(y=0, animate=False, force=True)

    @on(Input.Changed, "#history-filter")
    def _filter(self) -> None:
        self._render_entries()

    @on(Input.Submitted, "#history-filter")
    def _search_submitted(self) -> None:
        self.query_one("#history-log", RichLog).focus()

    def on_key(self, event: events.Key) -> None:
        if event.key == "home" and not isinstance(self.focused, Input):
            event.stop()
            event.prevent_default()
            self._load_page()

    def action_search(self) -> None:
        self.query_one("#history-filter", Input).focus()

    def action_load_older(self) -> None:
        self._load_page()

    def action_close(self) -> None:
        self.dismiss(None)


ActivityScreen = ActivityHistoryScreen
HistoryScreen = ConversationHistoryScreen
ContextScreen = ContextVisibilityScreen
QueueScreen = QueueManagerScreen
UpdateScreen = NoticeDetailsScreen
