"""Tests for PasteChipManager, PromptStashStore, TimelineScreen, and responsive narrow CSS."""

from __future__ import annotations

import importlib
import json
import time
from pathlib import Path
from typing import Any

import pytest
from nooa.events import Message, Task
from nooa.runtime import EventManager
from textual.widgets import Input, OptionList, RichLog, Static

from noah_code.checkpoints import CheckpointManager
from noah_code.sessions import SessionEventRecord, SessionStore
from noah_code.ui.composer_stash import PasteChipManager, PromptStashStore
from noah_code.ui.modals import (
    ActivityHistoryScreen,
    ActivityRecord,
    ContextVisibilityScreen,
)
from noah_code.ui.textual_app import NoahCodeApp, TextualUI
from noah_code.ui.timeline_screen import (
    TimelineAction,
    TimelineEntry,
    TimelineScreen,
    build_timeline_entries,
)
from noah_code.workspace import Workspace

_tui_helpers: Any = importlib.import_module("test_textual_tui")
_fake_host: Any = _tui_helpers._fake_host
_log_text: Any = _tui_helpers._log_text


@pytest.fixture(autouse=True)
def _disable_live_update_checks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "noah_code.ui.textual_app.maybe_check_for_update",
        lambda **_kwargs: None,
    )


# ---------------------------------------------------------------------------
# 1. PasteChipManager
# ---------------------------------------------------------------------------


def test_paste_chip_manager_thresholds_lossless_expand_inspect_and_delete() -> None:
    mgr = PasteChipManager()

    # Small paste (< 6 lines and < 500 chars) stays raw.
    small = "line 1\nline 2\nline 3\nline 4\nline 5"
    text_out, chip = mgr.collapse_paste(small)
    assert text_out == small
    assert chip is None
    assert len(mgr) == 0

    # Multiline paste (>= 6 lines) collapses to token.
    big_multi = "\n".join(f"row {i}: regex \\1 \\g<0>" for i in range(1, 9))
    tok1, chip1 = mgr.collapse_paste(big_multi)
    assert chip1 is not None
    assert tok1 == "[Pasted text #1 · 8 lines]"
    assert chip1.line_count == 8
    assert chip1.char_count == len(big_multi)

    # Single-line paste (>= 500 chars) also collapses cleanly.
    big_single = "x" * 520
    tok2, chip2 = mgr.collapse_paste(big_single)
    assert chip2 is not None
    assert tok2 == "[Pasted text #2 · 1 line]"

    # Chip 1 content containing chip 2's literal token must NOT double-expand!
    tricky_body = f"line1\nline2\nline3\nline4\nline5\ncontains {tok2}"
    tok3, chip3 = mgr.collapse_paste(tricky_body)
    assert chip3 is not None
    assert tok3 == "[Pasted text #3 · 6 lines]"

    draft = f"Please review:\n{tok1}\nAnd:\n{tok3}\nPlus:\n{tok2}"
    expanded = mgr.expand(draft)
    assert expanded == f"Please review:\n{big_multi}\nAnd:\n{tricky_body}\nPlus:\n{big_single}"

    # Inspect by ID, string ID, or token.
    assert mgr.inspect(1) == chip1
    assert mgr.inspect("#2") == chip2
    assert mgr.inspect(tok3) == chip3
    assert mgr.inspect(99) is None

    # List chips filtered by composer text & prune unused.
    partial_draft = f"Keep {tok1} only"
    assert [c.chip_id for c in mgr.list_chips(partial_draft)] == [1]
    assert mgr.prune_unused(partial_draft) == 2
    assert [c.chip_id for c in mgr.list_chips()] == [1]

    # Delete from text removes both registry entry and placeholder token.
    stripped, removed = mgr.delete_from_text(partial_draft, 1)
    assert removed == chip1
    assert stripped == "Keep  only"
    assert mgr.inspect(1) is None

    # expand_and_clear resets numbering back to #1.
    tok_fresh, _ = mgr.collapse_paste(big_multi)
    assert tok_fresh == "[Pasted text #4 · 8 lines]"
    assert mgr.expand_and_clear(tok_fresh) == big_multi
    assert len(mgr) == 0
    tok_reset, _ = mgr.collapse_paste(big_multi)
    assert tok_reset == "[Pasted text #1 · 8 lines]"


# ---------------------------------------------------------------------------
# 2. PromptStashStore
# ---------------------------------------------------------------------------


def test_prompt_stash_store_persistence_lifo_apply_drop_and_bounds(tmp_path: Path) -> None:
    store = PromptStashStore(tmp_path, max_items=3)
    assert store.path == (tmp_path / ".noah-code" / "prompt_stash.json").resolve()
    assert store.list() == []
    assert store.pop() is None
    assert store.apply() is None

    with pytest.raises(ValueError, match="empty"):
        store.push("   \n  ")

    e1 = store.push("first draft\nline 2", label="wip")
    e2 = store.push("second draft")
    e3 = store.push("third draft")
    e4 = store.push("fourth draft")

    # File permissions secured (0600) and bounded to max_items=3 (LIFO).
    assert (store.path.stat().st_mode & 0o777) == 0o600
    reloaded = PromptStashStore(tmp_path, max_items=3)
    listed = reloaded.list()
    assert [item.stash_id for item in listed] == [e4.stash_id, e3.stash_id, e2.stash_id]
    assert e1.stash_id not in {item.stash_id for item in listed}

    # apply() is non-destructive; pop() removes top of stack.
    applied = reloaded.apply(0)
    assert applied is not None and applied.text == "fourth draft"
    assert len(reloaded.list()) == 3

    popped = reloaded.pop()
    assert popped is not None and popped.text == "fourth draft"
    assert [item.text for item in reloaded.list()] == ["third draft", "second draft"]

    # drop() supports lookup by stash_id and custom explicit state_path works cleanly.
    dropped = reloaded.drop(e2.stash_id)
    assert dropped is not None and dropped.stash_id == e2.stash_id
    assert [item.text for item in reloaded.list()] == ["third draft"]
    assert "stash@{0}" in reloaded.format_list()
    assert reloaded.clear() == 1
    assert reloaded.list() == []

    # Corrupt JSON does not crash list().
    custom_path = tmp_path / "custom_stash.json"
    custom_path.write_text("{corrupt-json", encoding="utf-8")
    custom_store = PromptStashStore(tmp_path, state_path=custom_path)
    assert custom_store.list() == []
    custom_store.push("recovered draft")
    assert [item.text for item in custom_store.list()] == ["recovered draft"]

    # Deterministic check: all-digit hex stash_id must resolve by exact ID & prefix, not fail as out-of-range index.
    digit_path = tmp_path / "digit_stash.json"
    digit_path.write_text(
        json.dumps(
            {
                "version": 1,
                "items": [
                    {
                        "stash_id": "01234567",
                        "text": "all-digit id top",
                        "label": "",
                        "created_at": 1.0,
                        "line_count": 1,
                        "char_count": 16,
                        "preview": "all-digit id top",
                    },
                    {
                        "stash_id": "89012345",
                        "text": "all-digit id second",
                        "label": "",
                        "created_at": 1.0,
                        "line_count": 1,
                        "char_count": 19,
                        "preview": "all-digit id second",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    digit_store = PromptStashStore(tmp_path, state_path=digit_path)
    assert digit_store.apply("89012345") is not None
    assert digit_store.apply("89012345").text == "all-digit id second"
    assert digit_store.apply("8901") is not None
    assert digit_store.apply("8901").stash_id == "89012345"
    assert digit_store.apply("0") is not None
    assert digit_store.apply("0").stash_id == "01234567"
    dropped_digit = digit_store.drop("89012345")
    assert dropped_digit is not None and dropped_digit.stash_id == "89012345"
    assert [item.stash_id for item in digit_store.list()] == ["01234567"]


# ---------------------------------------------------------------------------
# 3. Timeline Builder & Headless TimelineScreen Actions (120x36 & 80x24)
# ---------------------------------------------------------------------------


def test_build_timeline_entries_counts_tools_tokens_and_links_checkpoints() -> None:
    t0 = 1_700_000_000.0
    events = [
        SessionEventRecord(0, "e0", "Task", {"prompt": "Add rate limiter", "timestamp": t0}),
        SessionEventRecord(
            1,
            "e1",
            "ToolCallEvent",
            {"name": "execute_python", "result": {"result_status": "complete"}},
        ),
        SessionEventRecord(
            2,
            "e2",
            "LLMResponse",
            {"usage": {"input_tokens": 800, "output_tokens": 200}},
        ),
        SessionEventRecord(3, "e3", "Message", {"content": "Implemented token bucket."}),
        SessionEventRecord(4, "e4", "Task", {"prompt": "Add unit tests", "timestamp": t0 + 30}),
        SessionEventRecord(5, "e5", "Message", {"content": "Added 5 tests."}),
    ]
    checkpoints = [
        {
            "ref": "refs/noah-code/checkpoints/abc/00000001",
            "commit": "111111111111abcd",
            "seq": 1,
            "label": "turn 1",
            "timestamp": t0 + 2,
        },
        {
            "ref": "refs/noah-code/checkpoints/abc/00000002",
            "commit": "222222222222abcd",
            "seq": 2,
            "label": "turn 2",
            "timestamp": t0 + 32,
        },
    ]
    entries = build_timeline_entries(events, checkpoints)
    assert len(entries) == 2
    assert entries[0].turn_index == 1
    assert entries[0].insertion_order == 0
    assert entries[0].tool_count == 1
    assert entries[0].token_count == 1_000
    assert entries[0].checkpoint_ref.endswith("00000001")
    assert entries[0].checkpoint_label == "turn 1"
    assert entries[1].turn_index == 2
    assert entries[1].insertion_order == 4
    assert entries[1].checkpoint_ref.endswith("00000002")


async def _push_timeline_and_collect(
    app: NoahCodeApp,
    screen: TimelineScreen,
    sink: list[TimelineAction | None],
) -> None:
    sink.append(await app.push_screen_wait(screen))


@pytest.mark.asyncio
async def test_timeline_screen_all_actions_and_filter_guard_at_standard_and_narrow(
    tmp_path: Path,
) -> None:
    host = _fake_host(tmp_path)
    now = time.time()
    entries = [
        TimelineEntry(
            turn_index=1,
            insertion_order=0,
            event_id="e0",
            prompt="Refactor parser module",
            response_preview="Refactored parser cleanly.",
            timestamp=now - 60,
            tool_count=3,
            token_count=2_400,
            checkpoint_ref="refs/noah-code/checkpoints/s1/00000001",
            checkpoint_label="before parser refactor",
            checkpoint_commit="aabbccdd1122",
        ),
        TimelineEntry(
            turn_index=2,
            insertion_order=6,
            event_id="e6",
            prompt="Explain error handling",
            response_preview="Errors propagate via SessionError.",
            timestamp=now - 10,
            tool_count=0,
            token_count=450,
            checkpoint_ref="",
        ),
    ]

    # Standard (120, 36): test filter input guard, Jump (Enter), Fork (f),
    # Restore prompt (r), Restore checkpoint (c + no-checkpoint guard), Export (e).
    app = NoahCodeApp(host, TextualUI())
    async with app.run_test(size=(120, 36)) as pilot:
        # 1) Filter guard + Enter jump
        out: list[TimelineAction | None] = []
        screen = TimelineScreen(
            host,
            entries=entries,
            session_id="abcdef123456",
            session_title="Parser Work",
        )
        app.run_worker(_push_timeline_and_collect(app, screen, out))
        await pilot.pause()

        assert "Parser Work" in str(screen.query_one("#timeline-summary", Static).render())
        assert "before parser refactor" in _log_text(screen.query_one("#timeline-detail", RichLog))

        # Focus filter with '/', type action letters 'f', 'r', 'c', 'e', 'q' -> must stay in filter!
        await pilot.press("slash")
        flt = screen.query_one("#timeline-filter", Input)
        assert screen.focused is flt
        await pilot.press("f", "r", "c", "e", "q")
        await pilot.pause()
        assert flt.value == "frceq"
        assert isinstance(app.screen, TimelineScreen)

        # Clear filter and return focus to list, then press Enter -> jump to turn 1
        flt.value = ""
        await pilot.press("enter")
        await pilot.pause()
        assert screen.focused is screen.query_one("#timeline-list", OptionList)
        await pilot.press("enter")
        await pilot.pause()
        assert out[-1] is not None
        assert out[-1].kind == "jump"
        assert out[-1].insertion_order == 0

        # 2) Move to turn 2: 'c' warns (no checkpoint), then 'f' forks at order 6
        out2: list[TimelineAction | None] = []
        screen2 = TimelineScreen(host, entries=entries, session_id="abcdef123456")
        app.run_worker(_push_timeline_and_collect(app, screen2, out2))
        await pilot.pause()
        await pilot.press("j")
        await pilot.pause()
        await pilot.press("c")
        await pilot.pause()
        assert isinstance(app.screen, TimelineScreen)
        assert "no linked checkpoint" in str(screen2.query_one("#timeline-status", Static).render())
        await pilot.press("f")
        await pilot.pause()
        assert out2[-1] is not None
        assert out2[-1].kind == "fork"
        assert out2[-1].insertion_order == 6

        # 3) 'r' restores prompt
        out3: list[TimelineAction | None] = []
        app.run_worker(
            _push_timeline_and_collect(
                app, TimelineScreen(host, entries=entries, session_id="abcdef123456"), out3
            )
        )
        await pilot.pause()
        await pilot.press("r")
        await pilot.pause()
        assert out3[-1] is not None
        assert out3[-1].kind == "restore_prompt"
        assert out3[-1].prompt == "Refactor parser module"

        # 4) 'c' on turn 1 restores checkpoint
        out4: list[TimelineAction | None] = []
        app.run_worker(
            _push_timeline_and_collect(
                app, TimelineScreen(host, entries=entries, session_id="abcdef123456"), out4
            )
        )
        await pilot.pause()
        await pilot.press("c")
        await pilot.pause()
        assert out4[-1] is not None
        assert out4[-1].kind == "restore_checkpoint"
        assert out4[-1].checkpoint_ref.endswith("00000001")

        # 5) 'e' exports markdown
        out5: list[TimelineAction | None] = []
        app.run_worker(
            _push_timeline_and_collect(
                app, TimelineScreen(host, entries=entries, session_id="abcdef123456"), out5
            )
        )
        await pilot.pause()
        await pilot.press("e")
        await pilot.pause()
        assert out5[-1] is not None
        assert out5[-1].kind == "export_markdown"

    # Narrow (80, 24): TimelineScreen stacks vertically and never clips!
    app_narrow = NoahCodeApp(host, TextualUI())
    async with app_narrow.run_test(size=(80, 24)) as pilot:
        narrow_screen = TimelineScreen(host, entries=entries, session_id="abcdef123456")
        await app_narrow.push_screen(narrow_screen)
        await pilot.pause()
        assert narrow_screen.has_class("narrow")
        t_list = narrow_screen.query_one("#timeline-list")
        t_detail = narrow_screen.query_one("#timeline-detail")
        t_hint = narrow_screen.query_one("#timeline-hint")
        # Stacked vertically: detail sits below list (same x, greater y), hint fits in viewport.
        assert t_detail.region.y >= t_list.region.bottom
        assert t_list.size.height >= 4
        assert t_detail.size.height >= 4
        assert t_hint.region.bottom <= app_narrow.size.height


@pytest.mark.asyncio
async def test_timeline_screen_loads_async_from_host_store_and_checkpoints(tmp_path: Path) -> None:
    import subprocess

    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "t@e.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=repo, check=True)
    (repo / "a.txt").write_text("v1\n")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-qm", "init"], cwd=repo, check=True)

    store = SessionStore(tmp_path / "sessions")
    ws = Workspace(root=repo)
    meta = store.create(ws, model="gpt-5.2")
    with store.open_storage(meta.session_id) as storage:
        em = EventManager(storage.event_backend)
        em.add(Task(prompt="First host task"))
        em.add(Message(content="First host reply"))
    cp = CheckpointManager(repo, meta.session_id)
    cp.capture("turn 1")

    host = _fake_host(repo)
    host.store = store
    host.meta = meta
    host._checkpoints = cp

    app = NoahCodeApp(host, TextualUI())
    async with app.run_test(size=(120, 36)) as pilot:
        screen = TimelineScreen(host)
        await app.push_screen(screen)
        for _ in range(30):
            if screen._entries:
                break
            await pilot.pause()
        assert len(screen._entries) == 1
        assert screen._entries[0].prompt == "First host task"
        assert screen._entries[0].checkpoint_label == "turn 1"


# ---------------------------------------------------------------------------
# 4. Responsive Narrow-Terminal CSS Verification (80x24)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_narrow_80x24_context_and_activity_modals_stack_without_clipping(
    tmp_path: Path,
) -> None:
    host = _fake_host(tmp_path)
    host.context_snapshot.return_value = [
        {"kind": "instruction", "label": "AGENTS.md", "detail": "Repository conventions"},
        {"kind": "memory", "label": "memory.md", "detail": "Learned facts"},
    ]

    app = NoahCodeApp(host, TextualUI())
    async with app.run_test(size=(80, 24)) as pilot:
        # ContextVisibilityScreen with .narrow stacks #context-body vertically without clipping.
        ctx_screen = ContextVisibilityScreen(host)
        await app.push_screen(ctx_screen)
        ctx_screen.add_class("narrow")
        await pilot.pause()
        ctx_list = ctx_screen.query_one("#context-list")
        ctx_detail = ctx_screen.query_one("#context-detail")
        ctx_hint = ctx_screen.query_one("#context-detail-hint")
        assert ctx_detail.region.y >= ctx_list.region.bottom
        assert ctx_list.size.height >= 4
        assert ctx_detail.size.height >= 4
        assert ctx_hint.region.bottom <= app.size.height
        await pilot.press("escape")
        await pilot.pause()

        # ActivityHistoryScreen with .narrow stacks #detail-body vertically without clipping.
        rec = ActivityRecord("a1", "Run pytest", state="complete", detail="pytest -q")
        rec.append("12 passed", 1_000)
        act_screen = ActivityHistoryScreen([rec])
        await app.push_screen(act_screen)
        act_screen.add_class("narrow")
        await pilot.pause()
        act_list = act_screen.query_one("#activity-list")
        act_detail = act_screen.query_one("#activity-detail")
        act_hint = act_screen.query_one("#detail-hint")
        assert act_detail.region.y >= act_list.region.bottom
        assert act_list.size.height >= 4
        assert act_detail.size.height >= 4
        assert act_hint.region.bottom <= app.size.height
