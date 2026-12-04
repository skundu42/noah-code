"""Tests for Diff Viewer gutters/active-hunk/narrow-fallback and Rich transcript helpers."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
from rich.console import Console, Group
from rich.markdown import Markdown
from rich.padding import Padding
from rich.panel import Panel
from rich.segment import Segment
from rich.style import Style
from rich.text import Text
from textual.strip import Strip
from textual.widgets import RichLog, Static

from noah_code.themes import THEMES
from noah_code.tools.git_tools import DiffFile, DiffReview
from noah_code.ui.diff_screen import (
    DiffReviewScreen,
    _blend_hex,
    _diff_renderable,
    _lexer_for_path,
    _style_hunk_lines_split,
    _token_style_lookup,
    compute_diff_line_numbers,
    parse_hunk_header,
)
from noah_code.ui.modals import get_registered_code_block
from noah_code.ui.textual_app import NoahCodeApp, TextualUI
from noah_code.ui.transcript import (
    CodeBlockInfo,
    NoahMarkdown,
    build_markdown_theme,
    highlight_search_matches,
    highlight_strip_matches,
    render_inline_edit_diff,
    render_markdown_with_code_headers,
    render_reasoning_panel,
)

_tui_helpers: Any = importlib.import_module("test_textual_tui")
_fake_host: Any = _tui_helpers._fake_host
_log_text: Any = _tui_helpers._log_text


@pytest.fixture(autouse=True)
def _disable_live_update_checks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "noah_code.ui.textual_app.maybe_check_for_update",
        lambda **_kwargs: None,
    )


def _render_to_str(renderable: Any, *, width: int = 100) -> str:
    console = Console(width=width, color_system="truecolor", record=True)
    console.print(renderable)
    return console.export_text()


# ---------------------------------------------------------------------------
# 1. Diff Hunk Header Parsing, Line-Number Gutters & Active-Hunk Highlight
# ---------------------------------------------------------------------------


def test_parse_hunk_header_and_compute_line_numbers() -> None:
    assert parse_hunk_header("@@ -10,4 +12,6 @@ def foo():") == (10, 4, 12, 6, " def foo():")
    assert parse_hunk_header("@@ -1 +1 @@") == (1, 1, 1, 1, "")
    assert parse_hunk_header("@@ -0,0 +1,3 @@") == (0, 0, 1, 3, "")
    assert parse_hunk_header("not a hunk") is None

    patch_lines = [
        "--- a/app.py",
        "+++ b/app.py",
        "@@ -10,4 +12,5 @@ def main():",
        " keep_a()",
        "-old_line()",
        "+new_line_1()",
        "+new_line_2()",
        " keep_b()",
    ]
    nums, max_line = compute_diff_line_numbers(patch_lines)
    assert max_line == 15
    assert nums == [
        (None, None),
        (None, None),
        (None, None),
        (10, 12),
        (11, None),
        (None, 13),
        (None, 14),
        (12, 15),
    ]


def test_unified_and_split_diff_render_aligned_gutters_and_active_hunk() -> None:
    patch = (
        "--- a/service.py\n"
        "+++ b/service.py\n"
        "@@ -10,3 +10,3 @@ def alpha():\n"
        " ctx_a = 1\n"
        "-val = old_fn()\n"
        "+val = new_fn()\n"
        "@@ -100,3 +100,4 @@ def beta():\n"
        " ctx_b = 2\n"
        "-return old_val\n"
        "+tmp = compute()\n"
        "+return tmp\n"
    )
    for theme_name in ("atom-one-dark", "daylight"):
        palette = THEMES[theme_name]
        rendered = _diff_renderable(patch, palette, path="service.py", active_hunk=1)
        plain = _render_to_str(rendered, width=120)
        # Uniformly aligned gutters include both hunk 1 and hunk 2 line numbers.
        assert "10  10 │" in plain
        assert "11     │" in plain
        assert "    11 │" in plain
        assert "100 100 │" in plain
        assert "101     │" in plain
        assert "    101 │" in plain
        assert "    102 │" in plain
        # Active hunk badge and accent rail appear for hunk 2/2.
        assert "HUNK 2/2" in plain
        assert "HUNK 1/2" not in plain
        assert "▌" in plain

    # Split mode also renders old gutter on left, new gutter on right, and active badge.
    palette = THEMES["atom-one-dark"]
    hunk_lines = [
        "@@ -42,3 +50,4 @@ def split_demo():",
        " base = 1",
        "-old = 2",
        "+new_a = 2",
        "+new_b = 3",
    ]
    rows = _style_hunk_lines_split(
        hunk_lines,
        palette,
        col_width=46,
        lexer=_lexer_for_path("service.py"),
        token_lookup=_token_style_lookup(palette.code_theme),
        add_bg=_blend_hex(palette.success, palette.canvas, 0.14),
        del_bg=_blend_hex(palette.error, palette.canvas, 0.14),
        add_emph_bg=_blend_hex(palette.success, palette.canvas, 0.36),
        del_emph_bg=_blend_hex(palette.error, palette.canvas, 0.36),
        gutter_width=3,
        active=True,
        hunk_number=1,
        total_hunks=2,
        show_active_rail=True,
    )
    split_plain = "\n".join(row.plain for row in rows)
    assert "HUNK 1/2" in split_plain
    assert "42 │" in split_plain and "50 │" in split_plain
    assert "43 │" in split_plain and "51 │" in split_plain
    assert "52 │" in split_plain


@pytest.mark.asyncio
async def test_diff_review_screen_active_hunk_and_narrow_split_fallback(tmp_path: Path) -> None:
    host = _fake_host(tmp_path)
    host._turn_running.return_value = False
    host.agent.lsp.document_symbols = AsyncMock(return_value="func_1")
    host.diff_diagnostics = AsyncMock()
    host.agent.git._review_signature = AsyncMock(return_value="rev-1")

    patch_text = (
        "--- a/mod.py\n"
        "+++ b/mod.py\n"
        "@@ -5,3 +5,3 @@ def first():\n"
        " a = 1\n"
        "-return a + 1\n"
        "+return a + 10\n"
        "@@ -40,3 +40,3 @@ def second():\n"
        " b = 2\n"
        "-return b + 2\n"
        "+return b + 20\n"
    )
    item = DiffFile(
        "mod.py",
        "unstaged",
        "modified",
        additions=2,
        deletions=2,
        patch=patch_text,
        loaded=True,
        revision="rev-1",
    )

    # 1) Standard (120, 36): stepping N/P highlights active hunk & enables split view;
    #    resizing down to (80, 24) auto-falls back split view to unified with hint!
    app = NoahCodeApp(host, TextualUI())
    async with app.run_test(size=(120, 36)) as pilot:
        screen = DiffReviewScreen(host, DiffReview([item]))
        await app.push_screen(screen)
        await pilot.pause()

        patch_log = screen.query_one("#diff-patch", RichLog)
        initial_text = _log_text(patch_log)
        assert "  5   5 │" in initial_text
        assert " 40  40 │" in initial_text
        assert "HUNK 1/2" not in initial_text

        # Step to hunk 1 with 'n'
        await pilot.press("n")
        await pilot.pause()
        after_n1 = _log_text(patch_log)
        assert "HUNK 1/2" in after_n1
        assert "HUNK 2/2" not in after_n1
        assert "▌" in after_n1
        assert "Hunk 1/2" in str(screen.query_one("#diff-status", Static).render())

        # Step to hunk 2 with 'n'
        await pilot.press("n")
        await pilot.pause()
        after_n2 = _log_text(patch_log)
        assert "HUNK 2/2" in after_n2
        assert "HUNK 1/2" not in after_n2

        # Step back to hunk 1 with 'p'
        await pilot.press("p")
        await pilot.pause()
        assert "HUNK 1/2" in _log_text(patch_log)

        # Enable split view at 120 cols
        await pilot.press("s")
        await pilot.pause()
        assert screen._split_view is True
        assert "5 │" in _log_text(patch_log)

        # Resize down to (80, 24) -> auto-falls back to unified with concise status hint!
        await pilot.resize_terminal(80, 24)
        await pilot.pause()
        assert screen._split_view is False
        assert screen.has_class("narrow")
        status_text = str(screen.query_one("#diff-status", Static).render())
        assert "100 cols" in status_text and "unified" in status_text
        assert screen.query_one("#diff-hint").region.bottom < app.size.height

        # Resize back to (120, 36) -> restores requested split view!
        await pilot.resize_terminal(120, 36)
        await pilot.pause()
        assert screen._split_view is True

    # 2) Opening directly at (80, 24) and pressing 's' stays unified with status hint.
    app_narrow = NoahCodeApp(host, TextualUI())
    async with app_narrow.run_test(size=(80, 24)) as pilot:
        screen_n = DiffReviewScreen(host, DiffReview([item]))
        await app_narrow.push_screen(screen_n)
        await pilot.pause()
        await pilot.press("s")
        await pilot.pause()
        assert screen_n._split_view is False
        status_n = str(screen_n.query_one("#diff-status", Static).render())
        assert "100 cols" in status_n and "unified" in status_n


# ---------------------------------------------------------------------------
# 2. Inline Edit Diff Card, Reasoning Panel, Code Headers & Search Highlight
# ---------------------------------------------------------------------------


def test_render_inline_edit_diff_line_numbers_counts_and_overflow() -> None:
    diff_lines = [
        "--- a/src/auth.py",
        "+++ b/src/auth.py",
        "@@ -1,22 +1,24 @@",
        *[f" ctx_{i} = {i}" for i in range(1, 10)],
        "-old_token = None",
        "+new_token = refresh()",
        "+audit(new_token)",
        *[f" tail_{i} = {i}" for i in range(1, 13)],
    ]
    diff_text = "\n".join(diff_lines)
    card = render_inline_edit_diff("src/auth.py", diff_text, max_lines=10)
    assert isinstance(card, Panel)
    rendered = _render_to_str(card, width=100)
    assert "src/auth.py" in rendered
    assert "+2" in rendered and "-1" in rendered
    assert "  1   1 │" in rendered
    assert "more lines — press Ctrl+X d or F6 for full diff" in rendered

    # Explicit counts & empty diff handled cleanly.
    empty_card = render_inline_edit_diff("src/empty.py", "", added=3, removed=1)
    empty_rendered = _render_to_str(empty_card, width=80)
    assert "src/empty.py" in empty_rendered
    assert "+3" in empty_rendered and "-1" in empty_rendered
    assert "(no textual diff)" in empty_rendered


def test_render_reasoning_panel_expanded_and_collapsed() -> None:
    reasoning = "Inspecting imports.\nChecking cache invalidation path.\nReady to patch."
    expanded = render_reasoning_panel(reasoning, collapsed=False)
    assert isinstance(expanded, Panel)
    expanded_str = _render_to_str(expanded, width=90)
    assert "Thinking · 3 lines" in expanded_str
    assert "Inspecting imports." in expanded_str
    assert isinstance(expanded.renderable, Text)
    assert isinstance(expanded.renderable.style, Style)
    assert expanded.renderable.style.italic is True

    collapsed = render_reasoning_panel(reasoning, collapsed=True)
    assert isinstance(collapsed, Text)
    assert "Thinking · 3 lines" in collapsed.plain
    assert "Inspecting imports." in collapsed.plain
    assert "Ready to patch." not in collapsed.plain

    singular = render_reasoning_panel("One thought only.", collapsed=True)
    assert isinstance(singular, Text)
    assert "Thinking · 1 line" in singular.plain


def test_render_markdown_with_code_headers_no_cap_and_click_links() -> None:
    parts = ["Intro paragraph with `inline` and ```inline not block``` text.\n"]
    for idx in range(1, 7):
        fence = "~~~" if idx % 2 == 0 else "```"
        parts.append(f"{fence}python\nx_{idx} = {idx}\nprint(x_{idx})\n{fence}\n")
    parts.append("Closing summary.")
    markdown = "\n".join(parts)

    renderable, blocks = render_markdown_with_code_headers(markdown)
    assert isinstance(renderable, Group)
    # No 4-block cap — all 6 blocks extracted and given Copy #1..#6 headers!
    assert len(blocks) == 6
    assert all(isinstance(b, CodeBlockInfo) for b in blocks)
    assert [b.index for b in blocks] == [1, 2, 3, 4, 5, 6]
    assert all(b.language == "python" and b.line_count == 2 for b in blocks)
    for b in blocks:
        assert get_registered_code_block(b.block_id) == b.code

    rendered_str = _render_to_str(renderable, width=100)
    for idx in range(1, 7):
        assert f"python · 2 lines · Copy #{idx}" in rendered_str

    # Verify @click metadata exists on code header spans.
    console = Console(width=100, color_system="truecolor")
    clicks = [
        str(seg.style.meta.get("@click"))
        for seg in console.render(renderable)
        if seg.style and seg.style.meta and seg.style.meta.get("@click")
    ]
    assert len(clicks) == 6
    assert all(click.startswith("app.copy_code_id('") for click in clicks)


def test_highlight_search_matches_active_vs_inactive_and_renderables() -> None:
    palette = THEMES["atom-one-dark"]
    source = Text("Find Needle here and needle again", style=palette.text)
    source.stylize(Style(meta={"@click": "app.open_file_id('abc')"}), 5, 11)

    active = highlight_search_matches(source, "needle", is_active=True, palette=palette)
    inactive = highlight_search_matches(source, "needle", is_active=False, palette=palette)
    assert isinstance(active, Text) and isinstance(inactive, Text)
    # Original Text not mutated.
    assert len(source.spans) == 1

    console = Console(width=120, color_system="truecolor")
    active_hits = [
        seg for seg in active.render(console) if seg.text.lower() == "needle" and seg.style
    ]
    inactive_hits = [
        seg for seg in inactive.render(console) if seg.text.lower() == "needle" and seg.style
    ]
    assert len(active_hits) == 2
    assert len(inactive_hits) == 2
    assert active_hits[0].style is not None and inactive_hits[0].style is not None
    assert active_hits[0].style.bgcolor != inactive_hits[0].style.bgcolor
    assert active_hits[0].style.bold is True
    # Preserves original @click meta on matched span.
    assert active_hits[0].style.meta.get("@click") == "app.open_file_id('abc')"

    # Composite renderables (Group, Padding, Panel, Markdown) highlight cleanly.
    composite = Group(
        Padding(Text("Alpha target beta"), (0, 1)),
        Panel(Text("Inside panel TARGET"), title="Header Target"),
        Markdown("Markdown **target** line"),
    )
    hl_comp = highlight_search_matches(composite, "target", is_active=True, palette=palette)
    comp_segs = [seg for seg in console.render(hl_comp) if seg.text.lower() == "target"]
    assert len(comp_segs) >= 4
    assert all(seg.style is not None and seg.style.bold for seg in comp_segs)

    # Empty query is a no-op.
    assert isinstance(highlight_search_matches("hello", ""), Text)

    # Strip-level highlighting overlays without changing cell length.
    strip = Strip([Segment("Check auth token now", Style(color=palette.text))], 20)
    hl_strip = highlight_strip_matches(strip, "token", is_active=True, palette=palette)
    assert hl_strip.cell_length == 20
    token_segs = [seg for seg in hl_strip if seg.text == "token"]
    assert len(token_segs) == 1 and token_segs[0].style is not None and token_segs[0].style.bold


@pytest.mark.parametrize("theme_name", ["tokyo-night", "daylight", "catppuccin-latte", "one-light"])
def test_noah_markdown_eliminates_underlines_neon_magenta_and_black_inline_code(
    theme_name: str,
) -> None:
    palette = THEMES[theme_name]
    md_theme = build_markdown_theme(palette)
    for key in (
        "markdown.h1",
        "markdown.h2",
        "markdown.h3",
        "markdown.h4",
        "markdown.h5",
        "markdown.h6",
        "markdown.link",
        "markdown.link_url",
        "markdown.code",
    ):
        assert md_theme.styles[key].underline is not True

    sample = (
        "# Primary Title\n\n"
        "## Section Heading\n\n"
        "### Subsection\n\n"
        "Use `inline_expr()` and see [Noah Docs](https://example.com).\n\n"
        "> Quoted context without magenta.\n\n"
        "- First bullet\n"
        "1. First numbered\n\n"
        "---\n\n"
        "| Key | Value |\n"
        "| --- | ----- |\n"
        "| a   | b     |\n"
    )
    console = Console(width=96, color_system="truecolor")
    options = console.options.update_width(96)

    for hyperlinks in (True, False):
        md = NoahMarkdown(sample, palette=palette, hyperlinks=hyperlinks)
        segments = list(console.render(md, options))
        assert all(not (seg.style and seg.style.underline is True) for seg in segments)
        # No raw ANSI magenta or black background leakage on headings/blockquotes/inline code.
        for seg in segments:
            if seg.style is None or not seg.text.strip():
                continue
            if seg.style.color is not None:
                assert seg.style.color.name != "magenta"
            if "inline_expr()" in seg.text:
                assert seg.style.color is not None
                assert seg.style.bgcolor is not None
                assert seg.style.color.triplet is not None
                assert seg.style.bgcolor.triplet is not None
                assert seg.style.color.triplet.hex.lower() == palette.accent.lower()
                assert seg.style.bgcolor.triplet.hex.lower() == palette.raised.lower()

    # H1 stays left-aligned rather than floating centered in the pane.
    h1_lines = console.render_lines(NoahMarkdown("# Primary Title", palette=palette), options, pad=False)
    assert "".join(seg.text for seg in h1_lines[0]).startswith("Primary Title")


@pytest.mark.parametrize("theme_name", ["tokyo-night", "daylight"])
def test_code_block_header_and_cards_are_full_width_surface_filled_and_ununderlined(
    theme_name: str,
) -> None:
    palette = THEMES[theme_name]
    console = Console(width=96, color_system="truecolor")
    options = console.options.update_width(96)

    rendered, blocks = render_markdown_with_code_headers(
        "Intro `foo()`\n\n```python\nx = 1\nprint(x)\n```\n",
        palette=palette,
    )
    assert len(blocks) == 1
    segments = list(console.render(rendered, options))
    assert all(not (seg.style and seg.style.underline is True) for seg in segments)

    lines = console.render_lines(rendered, options, pad=False)
    copy_line = next(line for line in lines if "Copy #1" in "".join(seg.text for seg in line))
    code_line = next(line for line in lines if "print(x)" in "".join(seg.text for seg in line))
    assert sum(seg.cell_length for seg in copy_line) == sum(seg.cell_length for seg in code_line) == 96
    assert "python · 2 lines · Copy #1" in "".join(seg.text for seg in copy_line)

    copy_seg = next(seg for seg in copy_line if "Copy #1" in seg.text)
    assert copy_seg.style is not None
    assert copy_seg.style.underline is False
    assert copy_seg.style.bgcolor is not None and copy_seg.style.bgcolor.triplet is not None
    assert copy_seg.style.bgcolor.triplet.hex.lower() == palette.surface.lower()

    diff_card = render_inline_edit_diff(
        "src/app.py",
        "@@ -1 +1 @@\n-old\n+new\n",
        palette=palette,
    )
    assert isinstance(diff_card.style, Style)
    assert diff_card.style.bgcolor is not None and diff_card.style.bgcolor.name == palette.surface

    reasoning_card = render_reasoning_panel("Checking edge cases.", collapsed=False, palette=palette)
    assert isinstance(reasoning_card, Panel)
    assert isinstance(reasoning_card.style, Style)
    assert (
        reasoning_card.style.bgcolor is not None
        and reasoning_card.style.bgcolor.name == palette.surface
    )
