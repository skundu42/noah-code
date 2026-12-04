"""Rich transcript & approval rendering helpers for Noah Code.

Provides reusable, theme-aware Rich renderables for:
- Compact inline edit diff cards with aligned line numbers and overflow hints
  (shared between ``#conversation`` and ``ApprovalModal``)
- Visually separated model reasoning/thinking panels (expanded or collapsed)
- Markdown rendering with per-block code headers (``lang · N lines · Copy #i``)
  without any block-count cap
- Case-insensitive search match highlighting across ``str``, ``Text``,
  composite renderables, and Textual ``Strip`` rows for ``Ctrl+F``.
"""

from __future__ import annotations

import hashlib
import inspect
import re
from dataclasses import dataclass
from typing import ClassVar, NamedTuple

from rich import box
from rich.console import Console, ConsoleOptions, Group, JustifyMethod, RenderableType, RenderResult
from rich.markdown import Heading, Markdown, MarkdownElement
from rich.padding import Padding
from rich.panel import Panel
from rich.segment import Segment
from rich.style import Style
from rich.syntax import Syntax
from rich.text import Text
from rich.theme import Theme
from textual.strip import Strip

from noah_code.themes import THEMES, ThemePalette
from noah_code.ui.diff_screen import (
    _blend_hex,
    _lexer_for_path,
    _split_patch_lines,
    _style_hunk_lines,
    _token_style_lookup,
    compute_diff_line_numbers,
)
from noah_code.ui.modals import _overlay_style, register_code_block

_FENCE_OPEN_RE = re.compile(r"^\s*(`{3,}|~{3,})(.*)$")
_PREAMBLE_PREFIXES = (
    "diff ",
    "index ",
    "--- ",
    "+++ ",
    "new file",
    "deleted file",
    "old mode",
    "new mode",
    "similarity ",
    "dissimilarity ",
    "rename ",
    "copy ",
)


@dataclass(frozen=True)
class CodeBlockInfo:
    """Metadata and body for one extracted fenced Markdown code block."""

    index: int
    language: str
    code: str
    line_count: int
    block_id: str


class MarkdownWithCodeHeaders(NamedTuple):
    """Return value of :func:`render_markdown_with_code_headers`."""

    renderable: Group
    code_blocks: list[CodeBlockInfo]


def _resolve_palette(palette: ThemePalette | None) -> ThemePalette:
    return palette or THEMES["atom-one-dark"]


def build_markdown_theme(palette: ThemePalette | None = None) -> Theme:
    """Build a theme-aware Rich Markdown ``Theme`` with zero underlines or neon clashes."""

    resolved = _resolve_palette(palette)
    return Theme(
        {
            "markdown.h1": Style(color=resolved.accent, bold=True, underline=False),
            "markdown.h1.border": Style(color=resolved.border),
            "markdown.h2": Style(color=resolved.text, bold=True, underline=False),
            "markdown.h3": Style(color=resolved.accent, bold=False, underline=False),
            "markdown.h4": Style(color=resolved.text, bold=False, italic=True, underline=False),
            "markdown.h5": Style(color=resolved.muted, bold=True, underline=False),
            "markdown.h6": Style(color=resolved.muted, italic=True, underline=False),
            "markdown.h7": Style(color=resolved.muted, italic=True, underline=False),
            "markdown.code": Style(
                color=resolved.accent,
                bgcolor=resolved.raised,
                underline=False,
            ),
            "markdown.code_block": Style(
                color=resolved.accent,
                bgcolor=resolved.raised,
                underline=False,
            ),
            "markdown.link": Style(color=resolved.accent, bold=False, underline=False),
            "markdown.link_url": Style(color=resolved.muted, underline=False),
            "markdown.block_quote": Style(color=resolved.muted, italic=True),
            "markdown.hr": Style(color=resolved.border),
            "markdown.item.bullet": Style(color=resolved.accent, bold=True),
            "markdown.item.number": Style(color=resolved.accent, bold=True),
            "markdown.list": Style(color=resolved.accent),
            "markdown.kbd": Style(
                color=resolved.accent,
                bgcolor=resolved.raised,
                bold=True,
            ),
            "markdown.table.border": Style(color=resolved.border),
            "markdown.table.header": Style(color=resolved.accent, bold=True),
        }
    )


class LeftHeading(Heading):
    """Markdown heading element that keeps H1–H6 left-aligned instead of centering H1."""

    LEVEL_ALIGN: ClassVar[dict[str, JustifyMethod]] = {
        "h1": "left",
        "h2": "left",
        "h3": "left",
        "h4": "left",
        "h5": "left",
        "h6": "left",
    }


class NoahMarkdown(Markdown):
    """Theme-aware Rich ``Markdown`` with left-aligned headings and zero underlines."""

    elements: ClassVar[dict[str, type[MarkdownElement]]] = {
        **Markdown.elements,
        "heading_open": LeftHeading,
    }

    def __init__(
        self,
        markup: str,
        code_theme: str | None = None,
        justify: JustifyMethod | None = None,
        style: str | Style | None = None,
        hyperlinks: bool = True,
        inline_code_lexer: str | None = None,
        inline_code_theme: str | None = None,
        *,
        palette: ThemePalette | None = None,
    ) -> None:
        resolved = _resolve_palette(palette)
        self._noah_palette = resolved
        self._noah_theme = build_markdown_theme(resolved)
        super().__init__(
            markup,
            code_theme=code_theme or resolved.code_theme,
            justify=justify,
            style=resolved.text if style is None else style,
            hyperlinks=hyperlinks,
            inline_code_lexer=inline_code_lexer,
            inline_code_theme=inline_code_theme,
        )

    def __rich_console__(
        self, console: Console, options: ConsoleOptions
    ) -> RenderResult:
        theme = self._noah_theme
        if self.hyperlinks:
            # Rich uses ``markdown.link_url`` for visible link text when hyperlinks=True;
            # keep visible link labels accent-colored with zero underline.
            theme = Theme(
                {
                    **theme.styles,
                    "markdown.link_url": Style(
                        color=self._noah_palette.accent,
                        bold=False,
                        underline=False,
                    ),
                }
            )
        with console.use_theme(theme):
            yield from super().__rich_console__(console, options)


def _count_diff_changes(raw_lines: list[str]) -> tuple[int, int]:
    added = 0
    removed = 0
    for line in raw_lines:
        if line.startswith("+") and not line.startswith("+++ "):
            added += 1
        elif line.startswith("-") and not line.startswith("--- "):
            removed += 1
    return added, removed


def render_inline_edit_diff(
    path: str,
    diff_text: str,
    added: int = 0,
    removed: int = 0,
    max_lines: int = 18,
    *,
    palette: ThemePalette | None = None,
    title_text: Text | None = None,
    status_prefix: str = "Edit",
    click_target: str | None = None,
) -> Panel:
    """Render a compact, colored unified diff card with line numbers and ``+N -M`` summary.

    Usable both inline inside ``#conversation`` and inside ``ApprovalModal``
    for file edit approvals.
    """

    resolved = _resolve_palette(palette)
    clean_path = (path or "file").strip() or "file"
    raw_lines = _split_patch_lines(diff_text) if diff_text and diff_text.strip() else []

    if added == 0 and removed == 0 and raw_lines:
        added, removed = _count_diff_changes(raw_lines)

    click_meta = {"@click": click_target} if click_target else None
    if title_text is not None:
        header = title_text.copy()
        header.no_wrap = True
    else:
        header = Text(no_wrap=True)
        prefix = f"{status_prefix} " if status_prefix else ""
        header.append(
            f"{prefix}{clean_path}",
            style=Style(color=resolved.text, bold=True, underline=False, meta=click_meta),
        )
    header.append(
        f"  +{max(0, int(added))}",
        style=Style(color=resolved.success, bold=True, underline=False, meta=click_meta),
    )
    header.append(
        f" -{max(0, int(removed))}",
        style=Style(color=resolved.error, bold=True, underline=False, meta=click_meta),
    )

    if not raw_lines:
        body: RenderableType = Text("(no textual diff)", style=resolved.muted)
        return Panel(
            body,
            title=header,
            title_align="left",
            box=box.ROUNDED,
            style=Style(bgcolor=resolved.surface),
            border_style=resolved.border,
            padding=(0, 1),
            expand=True,
        )

    # Drop redundant git file-header preamble because the card title already shows `path`.
    body_raw = [line for line in raw_lines if not line.startswith(_PREAMBLE_PREFIXES)]
    if not body_raw:
        body_raw = list(raw_lines)
    while len(body_raw) > 1 and body_raw[-1] == "":
        body_raw.pop()

    lexer = _lexer_for_path(clean_path)
    token_lookup = _token_style_lookup(resolved.code_theme)
    line_alpha = 0.12 if resolved.is_light else 0.14
    emph_alpha = 0.28 if resolved.is_light else 0.36
    add_bg = _blend_hex(resolved.success, resolved.canvas, line_alpha)
    del_bg = _blend_hex(resolved.error, resolved.canvas, line_alpha)
    add_emph_bg = _blend_hex(resolved.success, resolved.canvas, emph_alpha)
    del_emph_bg = _blend_hex(resolved.error, resolved.canvas, emph_alpha)

    _, max_line = compute_diff_line_numbers(body_raw)
    gutter_width = max(3, len(str(max_line))) if max_line > 0 else 0
    styled_lines = _style_hunk_lines(
        body_raw,
        resolved,
        lexer=lexer,
        token_lookup=token_lookup,
        add_bg=add_bg,
        del_bg=del_bg,
        add_emph_bg=add_emph_bg,
        del_emph_bg=del_emph_bg,
        gutter_width=gutter_width,
    )
    while len(styled_lines) > 1 and not styled_lines[-1].plain.strip():
        styled_lines.pop()

    visible: list[RenderableType]
    if max_lines > 0 and len(styled_lines) > max_lines:
        remaining = len(styled_lines) - max_lines
        unit = "line" if remaining == 1 else "lines"
        overflow_hint = Text(
            f"… {remaining} more {unit} — press Ctrl+X d or F6 for full diff",
            style=Style(color=resolved.muted, italic=True),
        )
        visible = [*styled_lines[:max_lines], overflow_hint]
    else:
        visible = list(styled_lines)

    cleaned_visible: list[RenderableType] = [
        item[:-1] if isinstance(item, Text) and item.plain.endswith("\n") else item
        for item in visible
    ]

    return Panel(
        Group(*cleaned_visible),
        title=header,
        title_align="left",
        box=box.ROUNDED,
        style=Style(bgcolor=resolved.surface),
        border_style=resolved.border,
        padding=(0, 1),
        expand=True,
    )


def render_reasoning_panel(
    text: str,
    collapsed: bool = False,
    *,
    palette: ThemePalette | None = None,
) -> Panel | Text:
    """Render model thinking/reasoning visually separated from assistant answers."""

    resolved = _resolve_palette(palette)
    cleaned = (text or "").strip("\n")
    raw_lines = cleaned.splitlines() if cleaned.strip() else []
    line_count = len(raw_lines)
    unit = "line" if line_count == 1 else "lines"
    header_label = f"Thinking · {line_count} {unit}"

    if collapsed:
        first_non_empty = next((line.strip() for line in raw_lines if line.strip()), "")
        preview = " ".join(first_non_empty.split())
        if len(preview) > 72:
            preview = preview[:71].rstrip() + "…"
        summary = Text(no_wrap=False)
        summary.append("┆ ", style=resolved.border)
        summary.append(f"▶ {header_label}", style=Style(color=resolved.muted, bold=True, italic=True))
        if preview:
            summary.append(f" — {preview}", style=Style(color=resolved.muted, italic=True))
        return summary

    title = Text(f"▼ {header_label}", style=Style(color=resolved.muted, bold=True, italic=True))
    body_text = cleaned if cleaned.strip() else "(empty reasoning)"
    body = Text(body_text, style=Style(color=resolved.muted, italic=True))
    return Panel(
        body,
        title=title,
        title_align="left",
        box=box.ROUNDED,
        style=Style(bgcolor=resolved.surface),
        border_style=resolved.border,
        padding=(0, 1),
        expand=True,
    )


def _normalize_markdown_source(text: str) -> str:
    cleaned = inspect.cleandoc(text or "")
    lines = cleaned.splitlines()
    if (
        len(lines) >= 2
        and lines[0].strip().lower() in {"```markdown", "```md"}
        and lines[-1].strip() == "```"
    ):
        cleaned = inspect.cleandoc("\n".join(lines[1:-1]))
    return cleaned


def _split_markdown_segments(text: str) -> list[tuple[str, str, str]]:
    """Split Markdown into ordered ``('prose', '', body)`` and ``('code', lang, body)`` parts."""

    segments: list[tuple[str, str, str]] = []
    prose_lines: list[str] = []
    fence_char = ""
    fence_len = 0
    fence_lang = ""
    code_lines: list[str] = []

    def _flush_prose() -> None:
        if prose_lines:
            chunk = "\n".join(prose_lines)
            if chunk.strip():
                segments.append(("prose", "", chunk))
            prose_lines.clear()

    for line in text.splitlines():
        if not fence_char:
            match = _FENCE_OPEN_RE.match(line)
            if match is not None:
                marker, info = match.group(1), match.group(2)
                if not (marker[0] == "`" and "`" in info):
                    _flush_prose()
                    fence_char = marker[0]
                    fence_len = len(marker)
                    raw_lang = info.strip().split()[0] if info.strip() else ""
                    fence_lang = re.sub(r"[^A-Za-z0-9_.+-]", "", raw_lang) or "text"
                    code_lines = []
                    continue
            prose_lines.append(line)
        else:
            stripped = line.strip()
            if len(stripped) >= fence_len and stripped == fence_char * len(stripped):
                segments.append(("code", fence_lang, "\n".join(code_lines)))
                fence_char = ""
                fence_len = 0
                fence_lang = ""
                code_lines = []
            else:
                code_lines.append(line)

    if fence_char:
        # Unclosed fence (e.g. partial streaming output): emit what we have cleanly.
        segments.append(("code", fence_lang, "\n".join(code_lines)))
    else:
        _flush_prose()

    return segments


def render_markdown_with_code_headers(
    text: str,
    *,
    palette: ThemePalette | None = None,
    register_copy_links: bool = True,
) -> MarkdownWithCodeHeaders:
    """Render Markdown with per-block headers (``lang · N lines · Copy #i``) and no block cap.

    Returns a :class:`MarkdownWithCodeHeaders` named tuple ``(renderable, code_blocks)``.
    """

    resolved = _resolve_palette(palette)
    normalized = _normalize_markdown_source(text)
    segments = _split_markdown_segments(normalized)

    renderables: list[RenderableType] = []
    code_blocks: list[CodeBlockInfo] = []
    block_index = 0

    for kind, lang, body in segments:
        if kind == "prose":
            renderables.append(
                NoahMarkdown(
                    body,
                    palette=resolved,
                    code_theme=resolved.code_theme,
                    hyperlinks=True,
                    style=resolved.text,
                )
            )
            continue

        block_index += 1
        line_count = len(body.splitlines()) if body else 0
        unit = "line" if line_count == 1 else "lines"
        if register_copy_links:
            block_id = register_code_block(body)
        else:
            block_id = hashlib.sha256(body.encode("utf-8", errors="surrogatepass")).hexdigest()[:12]

        code_blocks.append(
            CodeBlockInfo(
                index=block_index,
                language=lang,
                code=body,
                line_count=line_count,
                block_id=block_id,
            )
        )

        header = Text(no_wrap=True, overflow="ellipsis")
        header.append(
            f" {lang} · {line_count} {unit} ·",
            style=Style(color=resolved.muted, bgcolor=resolved.raised),
        )
        header.append(
            f" Copy #{block_index} ",
            style=Style(
                color=resolved.accent,
                bgcolor=resolved.surface,
                bold=True,
                underline=False,
                meta={"@click": f"app.copy_code_id('{block_id}')"},
            ),
        )
        header_bar = Padding(
            header,
            (0, 0),
            style=Style(bgcolor=resolved.raised),
            expand=True,
        )

        syntax = Syntax(
            body,
            lang,
            theme=resolved.code_theme,
            background_color=resolved.surface,
            word_wrap=False,
            padding=(0, 1),
        )
        renderables.append(Group(header_bar, syntax))

    if not renderables:
        renderables.append(Text("", style=resolved.text))

    return MarkdownWithCodeHeaders(Group(*renderables), code_blocks)


def _search_highlight_style(palette: ThemePalette, *, is_active: bool) -> Style:
    if is_active:
        return Style(color=palette.canvas, bgcolor=palette.accent, bold=True)
    subtle_bg = _blend_hex(
        palette.warning,
        palette.canvas,
        0.30 if palette.is_light else 0.36,
    )
    return Style(color=palette.text, bgcolor=subtle_bg, bold=True)


def _find_match_spans(plain: str, query: str) -> list[tuple[int, int]]:
    needle = query.strip()
    if not needle or not plain:
        return []
    pattern = re.compile(re.escape(needle), re.IGNORECASE)
    return [(match.start(), match.end()) for match in pattern.finditer(plain)]


def _highlight_text(text: Text, query: str, style: Style) -> Text:
    out = text.copy()
    spans = _find_match_spans(out.plain, query)
    for start, end in spans:
        out.stylize(style, start, end)
    return out


def _overlay_line_segments(
    line_segments: list[Segment],
    query: str,
    highlight_style: Style,
) -> list[Segment]:
    plain = "".join(seg.text for seg in line_segments if not seg.control)
    spans = _find_match_spans(plain, query)
    if not spans:
        return line_segments

    highlighted_chars = [False] * len(plain)
    for start, end in spans:
        for pos in range(start, min(end, len(plain))):
            highlighted_chars[pos] = True

    out: list[Segment] = []
    cursor = 0
    for seg in line_segments:
        if seg.control or not seg.text:
            out.append(seg)
            continue
        seg_len = len(seg.text)
        idx = 0
        while idx < seg_len:
            is_hit = highlighted_chars[cursor + idx]
            run_start = idx
            while idx < seg_len and highlighted_chars[cursor + idx] == is_hit:
                idx += 1
            chunk = seg.text[run_start:idx]
            if is_hit:
                out.append(Segment(chunk, _overlay_style(seg.style, highlight_style)))
            else:
                out.append(Segment(chunk, seg.style))
        cursor += seg_len
    return out


class _HighlightedRenderable:
    """Rich renderable proxy that overlays search highlights onto arbitrary renderables."""

    def __init__(self, inner: RenderableType, query: str, style: Style) -> None:
        self.inner = inner
        self.query = query
        self.style = style

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        lines = console.render_lines(self.inner, options, pad=False, new_lines=False)
        for index, line_segments in enumerate(lines):
            if index > 0:
                yield Segment.line()
            yield from _overlay_line_segments(line_segments, self.query, self.style)


def highlight_search_matches(
    renderable_or_text: RenderableType | str,
    query: str,
    is_active: bool = False,
    *,
    palette: ThemePalette | None = None,
) -> RenderableType:
    """Highlight case-insensitive search matches on text or Rich renderables.

    Active matches receive a high-contrast accent highlight; inactive matches
    receive a subtler warning-tinted highlight so ``Ctrl+F`` navigation stands out.
    """

    resolved = _resolve_palette(palette)
    needle = (query or "").strip()

    if isinstance(renderable_or_text, str):
        base = Text(renderable_or_text, style=resolved.text)
        if not needle:
            return base
        return _highlight_text(base, needle, _search_highlight_style(resolved, is_active=is_active))

    if not needle:
        return renderable_or_text

    style = _search_highlight_style(resolved, is_active=is_active)

    if isinstance(renderable_or_text, Text):
        return _highlight_text(renderable_or_text, needle, style)

    if isinstance(renderable_or_text, Group):
        return Group(
            *(
                highlight_search_matches(child, needle, is_active=is_active, palette=resolved)
                for child in renderable_or_text.renderables
            )
        )

    if isinstance(renderable_or_text, Padding):
        inner = highlight_search_matches(
            renderable_or_text.renderable,
            needle,
            is_active=is_active,
            palette=resolved,
        )
        return Padding(
            inner,
            pad=(
                renderable_or_text.top,
                renderable_or_text.right,
                renderable_or_text.bottom,
                renderable_or_text.left,
            ),
            style=renderable_or_text.style,
            expand=renderable_or_text.expand,
        )

    if isinstance(renderable_or_text, Panel):
        inner = highlight_search_matches(
            renderable_or_text.renderable,
            needle,
            is_active=is_active,
            palette=resolved,
        )
        title: str | Text | None = renderable_or_text.title
        if isinstance(title, str):
            title = _highlight_text(Text(title, style=resolved.text), needle, style)
        elif isinstance(title, Text):
            title = _highlight_text(title, needle, style)
        return Panel(
            inner,
            box=renderable_or_text.box,
            title=title,
            title_align=renderable_or_text.title_align,
            subtitle=renderable_or_text.subtitle,
            subtitle_align=renderable_or_text.subtitle_align,
            safe_box=renderable_or_text.safe_box,
            expand=renderable_or_text.expand,
            style=renderable_or_text.style,
            border_style=renderable_or_text.border_style,
            width=renderable_or_text.width,
            height=renderable_or_text.height,
            padding=renderable_or_text.padding,
            highlight=renderable_or_text.highlight,
        )

    return _HighlightedRenderable(renderable_or_text, needle, style)


def highlight_strip_matches(
    strip: Strip,
    query: str,
    is_active: bool = False,
    *,
    palette: ThemePalette | None = None,
) -> Strip:
    """Overlay case-insensitive search match highlights onto a rendered Textual ``Strip``."""

    needle = (query or "").strip()
    if not needle or strip.cell_length <= 0:
        return strip
    resolved = _resolve_palette(palette)
    style = _search_highlight_style(resolved, is_active=is_active)
    updated = _overlay_line_segments(list(strip), needle, style)
    return Strip(updated, strip.cell_length)
