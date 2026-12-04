"""Tests for unified command palette, 1-step model picker, reasoning cycler, and leader keybinds."""

from __future__ import annotations

import pytest
from rich.style import Style
from rich.text import Text
from textual.app import App, ComposeResult
from textual.widgets import Input, OptionList, Static

from noah_code.commands import all_command_suggestions
from noah_code.themes import THEMES, ThemePalette
from noah_code.ui.keybinds import LeaderKeyController
from noah_code.ui.model_picker import (
    ModelPickerEntry,
    QuickModelPickerModal,
    build_quick_model_entries,
    cycle_reasoning_effort,
    format_context_tokens,
)
from noah_code.ui.palette import (
    PALETTE_CATEGORIES,
    CommandPaletteModal,
    PaletteItem,
    build_unified_palette_items,
)


class _ModalHarnessApp(App[None]):
    ENABLE_COMMAND_PALETTE = False
    BINDINGS = [("ctrl+p", "open_palette", "Palette")]

    def __init__(self) -> None:
        super().__init__()
        self.result: object = "__unset__"
        self.app_palette_calls = 0

    @property
    def theme_palette(self) -> ThemePalette:
        return THEMES["atom-one-dark"]

    def compose(self) -> ComposeResult:
        yield Static("Harness", id="harness-root")

    def action_open_palette(self) -> None:
        self.app_palette_calls += 1


# ---------------------------------------------------------------------------
# 1. Unified Categorized Command Palette
# ---------------------------------------------------------------------------


def test_build_unified_palette_items_deduplicates_slash_commands_vs_ui_actions() -> None:
    commands = all_command_suggestions()
    ui_actions = [
        PaletteItem(
            id="__ui_action__:review_changes",
            label="Review file changes",
            category="Actions",
            detail="Open interactive Git diff review",
            shortcut="Ctrl+X d",
            action_kind="ui_action",
        ),
        PaletteItem(
            id="__ui_action__:coding_models",
            label="Switch model",
            category="Models",
            detail="1-step model picker",
            shortcut="Ctrl+X m",
            action_kind="ui_action",
        ),
        PaletteItem(
            id="__ui_action__:model_setup",
            label="Duplicate model setup",
            category="Models",
            detail="Should be deduplicated with coding_models",
            action_kind="ui_action",
        ),
        PaletteItem(
            id="__ui_action__:sessions",
            label="Switch / manage sessions",
            category="Sessions",
            detail="Resume, rename, fork, or delete sessions",
            shortcut="Ctrl+X s",
            action_kind="ui_action",
        ),
        PaletteItem(
            id="__ui_action__:work_ledger",
            label="Work ledger",
            category="Actions",
            detail="Inspect agents and jobs",
            shortcut="Ctrl+X w",
            action_kind="ui_action",
        ),
    ]
    sessions = [
        PaletteItem(
            id="session:abc",
            label="Fix TUI palette",
            category="Sessions",
            detail="2m ago",
            action_kind="session",
        )
    ]
    models = [
        PaletteItem(
            id="model:claude-sonnet-5.5",
            label="Claude Sonnet 5.5",
            category="Models",
            detail="Anthropic · 200k",
            action_kind="model",
        )
    ]
    themes = [
        PaletteItem(
            id="theme:tokyo-night",
            label="Tokyo Night",
            category="Themes",
            detail="Dark theme",
            action_kind="theme",
        )
    ]
    agents = [
        PaletteItem(
            id="agent:reviewer",
            label="@reviewer",
            category="Agents",
            detail="Read-only reviewer",
            action_kind="agent",
        )
    ]
    tools = [
        PaletteItem(
            id="tool:lsp",
            label="Workspace LSP Symbols",
            category="Tools",
            detail="Jump to symbol",
            action_kind="tool",
        )
    ]

    items = build_unified_palette_items(
        commands=commands,
        ui_actions=ui_actions,
        sessions=sessions,
        models=models,
        themes=themes,
        agents=agents,
        tools=tools,
    )

    ids = [item.id for item in items]
    # Zero duplicate IDs
    assert len(ids) == len(set(ids))
    # Overlapping slash commands were deduplicated in favor of UI actions
    assert "__ui_action__:review_changes" in ids
    assert "/diff" not in ids
    assert "__ui_action__:coding_models" in ids
    assert "__ui_action__:model_setup" not in ids
    assert not any(item_id.startswith("/model") for item_id in ids)
    assert "__ui_action__:sessions" in ids
    assert not any(item_id.startswith("/sessions") for item_id in ids)
    assert "__ui_action__:work_ledger" in ids
    assert "/work" not in ids

    # UI actions keep slash keyword aliases searchable
    diff_item = next(item for item in items if item.id == "__ui_action__:review_changes")
    assert "/diff" in diff_item.keywords
    assert diff_item.shortcut == "Ctrl+X d"

    # All 6 unified categories exist and follow canonical ordering
    present_categories = list(dict.fromkeys(item.category for item in items))
    assert present_categories == list(PALETTE_CATEGORIES)


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(120, 36), (80, 24)])
async def test_command_palette_modal_categories_shortcuts_highlights_and_navigation(
    size: tuple[int, int],
) -> None:
    items = [
        PaletteItem("act:diff", "Review Diff", "Actions", "Inspect git diff", "Ctrl+X d", ("/diff",)),
        PaletteItem("act:undo", "Undo Turn", "Actions", "Revert last turn", "Ctrl+X u", ("/undo",)),
        PaletteItem("ses:1", "Resume Refactor", "Sessions", "3m ago", "Ctrl+X s", (), "session"),
        PaletteItem("mod:1", "Claude Sonnet 5.5", "Models", "Anthropic", "Ctrl+X m", (), "model"),
        PaletteItem("thm:1", "Tokyo Night", "Themes", "Dark", "Ctrl+X t", (), "theme"),
    ]
    app = _ModalHarnessApp()
    async with app.run_test(size=size) as pilot:
        modal = CommandPaletteModal(items)
        app.push_screen(modal, callback=lambda res: setattr(app, "result", res))
        await pilot.pause()

        dialog = modal.query_one("#palette-dialog")
        assert dialog.region.right <= size[0]
        assert dialog.region.bottom <= size[1]

        option_list = modal.query_one("#palette-list", OptionList)
        # First option is a disabled category section header; highlight lands on first selectable item!
        assert option_list.get_option_at_index(0).disabled is True
        header0 = str(option_list.get_option_at_index(0).prompt)
        assert "ACTIONS" in header0 and "2" in header0
        assert "─" not in header0
        assert modal._highlighted_item() == items[0]

        # Shortcut badge appears in rendered row.
        row0 = option_list.get_option_at_index(1).prompt
        assert isinstance(row0, Text)
        assert "Ctrl+X d" in row0.plain

        # Navigation with down, ctrl+n, ctrl+j skips category headers cleanly.
        await pilot.press("down")
        assert modal._highlighted_item() == items[1]
        await pilot.press("ctrl+n")
        assert modal._highlighted_item() == items[2]  # jumped cleanly across SESSIONS header!
        await pilot.press("ctrl+j")
        assert modal._highlighted_item() == items[3]  # jumped cleanly across MODELS header!
        await pilot.press("ctrl+k")
        assert modal._highlighted_item() == items[2]
        await pilot.press("ctrl+p")
        assert modal._highlighted_item() == items[1]
        assert app.app_palette_calls == 0
        await pilot.press("up")
        assert modal._highlighted_item() == items[0]

        # Fuzzy filter highlights matched characters in bold accent and submits item on Enter.
        modal.query_one("#palette-filter", Input).value = "tkn"
        await pilot.pause()
        assert modal._highlighted_item() == items[4]
        matched_prompt = option_list.get_option_at_index(option_list.highlighted or 0).prompt
        assert isinstance(matched_prompt, Text)
        assert any(
            isinstance(span.style, Style)
            and span.style.bold is True
            and span.style.color is not None
            and span.style.color.name == THEMES["atom-one-dark"].accent
            for span in matched_prompt.spans
        )

        await pilot.press("enter")
        await pilot.pause()
        assert app.result == items[4]


# ---------------------------------------------------------------------------
# 2. 1-Step Model Picker & 1-Key Reasoning Effort Cycler
# ---------------------------------------------------------------------------


def test_cycle_reasoning_effort_wraps_and_formats_toast() -> None:
    step1 = cycle_reasoning_effort("default")
    assert step1.effort == "low"
    assert step1.label == "Low"
    assert "Low" in step1.toast

    step2 = cycle_reasoning_effort("xhigh")
    assert step2.effort == "default"
    assert step2.label == "Default"

    custom = cycle_reasoning_effort("medium", supported_efforts=["low", "medium", "high"])
    assert custom.effort == "high"
    assert custom.index == 2
    assert custom.total == 3
    assert "High" in custom.toast

    rev = cycle_reasoning_effort("low", supported_efforts=["low", "medium", "high"], reverse=True)
    assert rev.effort == "high"

    assert format_context_tokens(200_000) == "200k"
    assert format_context_tokens(1_048_576) == "1M"
    assert format_context_tokens(2_000_000) == "2M"
    assert format_context_tokens(None) == ""


def test_build_quick_model_entries_populates_catalog_and_local_models() -> None:
    local = ModelPickerEntry(
        model_id="qwen2.5-coder:32b",
        provider="ollama",
        provider_label="Ollama",
        context_tokens=131_072,
        local=True,
    )
    entries = build_quick_model_entries(
        favorite_keys={"openrouter:anthropic/claude-sonnet-5.5"},
        recent_keys=["openrouter:openai/gpt-5.3-codex"],
        configured_providers={"openrouter", "ollama"},
        active_model="openrouter/anthropic/claude-sonnet-5.5",
        local_models=[local],
    )
    assert entries
    fav = next(e for e in entries if e.model_id == "anthropic/claude-sonnet-5.5")
    assert fav.favorite is True
    assert fav.active is True
    assert fav.configured is True
    assert any(e.local and e.provider == "ollama" for e in entries)


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(120, 36), (80, 24)])
async def test_quick_model_picker_sections_badges_favorite_toggle_and_one_step_select(
    size: tuple[int, int],
) -> None:
    entries = [
        ModelPickerEntry(
            model_id="claude-sonnet-5.5",
            provider="anthropic",
            provider_label="Anthropic",
            context_tokens=200_000,
            reasoning_effort="high",
            supports_reasoning=True,
            favorite=True,
            active=True,
        ),
        ModelPickerEntry(
            model_id="gpt-5.3-codex",
            provider="openai",
            provider_label="OpenAI",
            context_tokens=400_000,
            supports_reasoning=True,
            recent=True,
        ),
        ModelPickerEntry(
            model_id="deepseek-v4-pro",
            provider="openrouter",
            provider_label="OpenRouter",
            context_tokens=1_048_576,
            supports_reasoning=True,
            section="Popular Coding",
        ),
        ModelPickerEntry(
            model_id="qwen3-coder:32b",
            provider="ollama",
            provider_label="Ollama",
            context_tokens=128_000,
            local=True,
            section="Configured/Local",
        ),
    ]
    toggled: list[tuple[str, bool]] = []
    app = _ModalHarnessApp()
    async with app.run_test(size=size) as pilot:
        modal = QuickModelPickerModal(
            entries,
            on_toggle_favorite=lambda entry, is_fav: toggled.append((entry.key, is_fav)),
        )
        app.push_screen(modal, callback=lambda res: setattr(app, "result", res))
        await pilot.pause()

        dialog = modal.query_one("#model-picker-dialog")
        assert dialog.region.right <= size[0]
        assert dialog.region.bottom <= size[1]

        option_list = modal.query_one("#model-picker-list", OptionList)
        all_prompts = [
            str(option_list.get_option_at_index(i).prompt)
            for i in range(option_list.option_count)
        ]
        joined = "\n".join(all_prompts)
        assert "FAVORITES" in joined
        assert "RECENT" in joined
        assert "POPULAR CODING" in joined
        assert "CONFIGURED/LOCAL" in joined
        assert "★" in joined
        assert "─" not in joined
        assert "Anthropic" in joined
        assert "200k ctx" in joined
        assert "reasoning:high" in joined

        # Move down to Recent entry (gpt-5.3-codex) and toggle favorite via Ctrl+F.
        await pilot.press("down")
        assert modal._highlighted_entry() is not None
        assert modal._highlighted_entry().model_id == "gpt-5.3-codex"
        await pilot.press("ctrl+f")
        await pilot.pause()
        assert toggled == [("openai:gpt-5.3-codex", True)]
        assert modal._highlighted_entry().favorite is True

        # Focus OptionList directly and toggle back off with 'f'.
        option_list.focus()
        await pilot.pause()
        await pilot.press("f")
        await pilot.pause()
        assert toggled[-1] == ("openai:gpt-5.3-codex", False)
        assert modal._highlighted_entry().favorite is False

        # Fuzzy filter for local model and select in 1 step via Enter.
        filter_input = modal.query_one("#model-picker-filter", Input)
        filter_input.focus()
        filter_input.value = "qwen ollama"
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        assert isinstance(app.result, ModelPickerEntry)
        assert app.result.model_id == "qwen3-coder:32b"
        assert app.result.provider == "ollama"


# ---------------------------------------------------------------------------
# 3. macOS/tmux-Friendly Leader Keybinds
# ---------------------------------------------------------------------------


def test_leader_key_controller_chords_hint_esc_timeout_and_overrides() -> None:
    now = [100.0]
    dispatched: list[str] = []
    controller = LeaderKeyController(
        timeout_seconds=1.5,
        clock=lambda: now[0],
        on_action=dispatched.append,
    )

    # Normal keys are ignored when disarmed.
    res = controller.handle_key("m", "m")
    assert res.status == "ignored"
    assert res.consumed is False

    # Verify every documented default Ctrl+X <key> chord dispatches accurately.
    expected_chords = {
        ("m", "m"): "models",
        ("t", "t"): "themes",
        ("d", "d"): "diff",
        ("s", "s"): "sessions",
        ("l", "l"): "timeline",
        ("f", "f"): "fork",
        ("u", "u"): "undo",
        ("e", "e"): "export",
        ("k", "k"): "palette",
        ("n", "n"): "new_session",
        ("v", "v"): "cycle_reasoning",
        ("b", "b"): "toggle_sidebar",
        ("w", "w"): "work_ledger",
        ("a", "a"): "activity",
        ("q", "q"): "queue",
        ("question_mark", "?"): "help",
    }
    for (key_name, char), expected_action in expected_chords.items():
        armed = controller.handle_key("ctrl+x")
        assert armed.status == "armed"
        assert armed.consumed is True
        assert armed.hint.startswith("Ctrl+X …")
        assert controller.is_pending is True

        fired = controller.handle_key(key_name, char)
        assert fired.status == "dispatched"
        assert fired.consumed is True
        assert fired.action == expected_action
        assert controller.is_pending is False

    assert dispatched == list(expected_chords.values())

    # Esc cancels cleanly.
    controller.handle_key("ctrl+x")
    assert controller.is_pending is True
    cancelled = controller.handle_key("escape")
    assert cancelled.status == "cancelled"
    assert cancelled.consumed is True
    assert controller.is_pending is False

    # Unknown second key disarms cleanly without crashing.
    controller.handle_key("ctrl+x")
    unknown = controller.handle_key("z", "z")
    assert unknown.status == "unknown"
    assert unknown.consumed is True
    assert controller.is_pending is False

    # Timeout automatically expires pending chord.
    controller.handle_key("ctrl+x")
    now[0] += 2.0
    assert controller.check_timeout() is True
    assert controller.is_pending is False
    # Subsequent key is NOT consumed as a chord after expiry.
    after_timeout = controller.handle_key("m", "m")
    assert after_timeout.status == "ignored"
    assert after_timeout.consumed is False

    # Narrow terminal hint stays bounded and always begins with "Ctrl+X …".
    narrow_hint = controller.pending_hint(max_width=40)
    assert narrow_hint.startswith("Ctrl+X …")
    assert len(narrow_hint) <= 40

    # User keybind override merging (leader change, action rebind, key add, unbind).
    custom = LeaderKeyController(
        user_overrides={
            "leader": "ctrl+a",
            "models": "p",
            "g": "diff",
            "queue": None,
            "r": "redo",
        }
    )
    assert custom.leader_key == "ctrl+a"
    assert custom.shortcut_for("models") == "Ctrl+A p"
    assert custom.binding_for_action("queue") is None
    assert custom.handle_key("ctrl+x").status == "ignored"
    assert custom.handle_key("ctrl+a").status == "armed"
    assert custom.handle_key("p", "p").action == "models"
    assert custom.handle_key("ctrl+a").status == "armed"
    assert custom.handle_key("r", "r").action == "redo"
