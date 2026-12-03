"""Interactive message-level session timeline with jump, fork, rewind, checkpoint, and export."""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from rich.text import Text
from textual import events, on, work
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Input, Label, OptionList, RichLog, Static
from textual.widgets.option_list import Option

from noah_code.sessions import (
    SessionEventRecord,
    _parse_event_timestamp,
    extract_user_prompt,
)
from noah_code.themes import THEMES, ThemePalette
from noah_code.ui.modals import SelectableRichLog

if TYPE_CHECKING:
    from noah_code.host import AgentHost

TimelineActionKind = Literal[
    "jump",
    "fork",
    "restore_prompt",
    "restore_checkpoint",
    "export_markdown",
]

NARROW_BREAKPOINT = 100


@dataclass(frozen=True)
class TimelineEntry:
    """One user turn in the interactive session timeline."""

    turn_index: int
    insertion_order: int
    event_id: str
    prompt: str
    response_preview: str = ""
    timestamp: float = 0.0
    tool_count: int = 0
    token_count: int = 0
    checkpoint_ref: str = ""
    checkpoint_label: str = ""
    checkpoint_commit: str = ""
    transcript_index: int | None = None


@dataclass(frozen=True)
class TimelineAction:
    """Action returned when the user acts on a turn inside :class:`TimelineScreen`."""

    kind: TimelineActionKind
    entry: TimelineEntry | None = None
    insertion_order: int | None = None
    prompt: str = ""
    checkpoint_ref: str = ""
    session_id: str = ""


def _extract_event_tokens(payload: dict[str, Any]) -> int:
    usage = payload.get("usage")
    if isinstance(usage, dict):
        total = usage.get("total_tokens")
        if isinstance(total, (int, float)) and total > 0:
            return int(total)
        in_tok = usage.get("input_tokens") or usage.get("prompt_tokens") or 0
        out_tok = usage.get("output_tokens") or usage.get("completion_tokens") or 0
        combined = int(in_tok or 0) + int(out_tok or 0)
        if combined > 0:
            return combined
    for key in ("token_count", "tokens", "total_tokens"):
        val = payload.get(key)
        if isinstance(val, (int, float)) and val > 0:
            return int(val)
    return 0


def _compact_preview(text: str, *, limit: int = 56) -> str:
    single = " ".join((text or "").split())
    if len(single) <= limit:
        return single
    return single[: max(limit - 1, 1)].rstrip() + "…"


def _format_turn_time(ts: float) -> str:
    if ts <= 0:
        return "--:--:--"
    try:
        return time.strftime("%H:%M:%S", time.localtime(ts))
    except (OSError, OverflowError, ValueError):
        return "--:--:--"


def _format_tokens(count: int) -> str:
    if count <= 0:
        return "0 tok"
    if count >= 1_000:
        return f"{count / 1_000:.1f}k tok"
    return f"{count} tok"


def _link_checkpoints(
    turns: list[dict[str, Any]],
    checkpoints: Sequence[dict[str, Any]],
) -> None:
    if not turns or not checkpoints:
        return
    remaining: list[dict[str, Any]] = [dict(cp) for cp in checkpoints]

    def _assign(turn: dict[str, Any], cp: dict[str, Any]) -> None:
        turn["checkpoint_ref"] = str(cp.get("ref", ""))
        turn["checkpoint_label"] = str(cp.get("label", ""))
        turn["checkpoint_commit"] = str(cp.get("commit", ""))[:12]

    # Pass 1: explicit label match (e.g., "turn 1" or prompt snippet match).
    for turn in turns:
        t_idx = int(turn["turn_index"])
        prompt_head = _compact_preview(str(turn["prompt"]), limit=24).casefold()
        for idx, cp in enumerate(remaining):
            label = str(cp.get("label", "") or "").strip().casefold()
            if not label:
                continue
            if label in {f"turn {t_idx}", f"turn #{t_idx}"} or (
                len(prompt_head) >= 6 and (prompt_head in label or label in prompt_head)
            ):
                _assign(turn, remaining.pop(idx))
                break

    if not remaining:
        return

    # Pass 2: timestamp proximity when timestamps are present.
    has_ts = any(float(t["timestamp"]) > 0 for t in turns) and any(
        float(cp.get("timestamp") or 0.0) > 0 for cp in remaining
    )
    if has_ts:
        for i, turn in enumerate(turns):
            if turn["checkpoint_ref"]:
                continue
            t_ts = float(turn["timestamp"])
            if t_ts <= 0:
                continue
            next_ts = (
                float(turns[i + 1]["timestamp"])
                if i + 1 < len(turns) and float(turns[i + 1]["timestamp"]) > 0
                else float("inf")
            )
            best_idx: int | None = None
            best_dist = float("inf")
            for idx, cp in enumerate(remaining):
                cp_ts = float(cp.get("timestamp") or 0.0)
                if cp_ts <= 0:
                    continue
                if t_ts - 5.0 <= cp_ts < next_ts:
                    dist = abs(cp_ts - t_ts)
                    if dist < best_dist:
                        best_dist = dist
                        best_idx = idx
            if best_idx is not None:
                _assign(turn, remaining.pop(best_idx))

    if not remaining:
        return

    # Pass 3: sequence/positional fallback for synthetic or timestamp-less turns.
    unlinked_turns = [turn for turn in turns if not turn["checkpoint_ref"]]
    for turn in unlinked_turns:
        if not remaining:
            break
        t_idx = int(turn["turn_index"])
        seq_match = next(
            (idx for idx, cp in enumerate(remaining) if int(cp.get("seq", 0) or 0) == t_idx),
            None,
        )
        if seq_match is not None:
            _assign(turn, remaining.pop(seq_match))
        else:
            _assign(turn, remaining.pop(0))


def build_timeline_entries(
    events: Sequence[SessionEventRecord],
    checkpoints: Sequence[dict[str, Any]] = (),
) -> list[TimelineEntry]:
    """Group chronological session events into user turns enriched with counts & checkpoints."""

    ordered = sorted(events, key=lambda rec: rec.insertion_order)
    turns: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None

    for record in ordered:
        prompt = extract_user_prompt(record)
        ts = _parse_event_timestamp(record.payload)
        if prompt:
            current = {
                "turn_index": len(turns) + 1,
                "insertion_order": record.insertion_order,
                "event_id": record.event_id,
                "prompt": prompt,
                "response_parts": [],
                "timestamp": ts,
                "tool_count": 0,
                "token_count": _extract_event_tokens(record.payload),
                "checkpoint_ref": "",
                "checkpoint_label": "",
                "checkpoint_commit": "",
            }
            turns.append(current)
            continue

        if current is None:
            continue

        if current["timestamp"] <= 0 and ts > 0:
            current["timestamp"] = ts

        current["token_count"] += _extract_event_tokens(record.payload)

        etype = record.event_type
        if etype in {"ToolCallEvent", "ToolCall"}:
            current["tool_count"] += 1
        elif etype in {"Message", "AgentMessage", "AssistantEvent", "TextOnlyReply"}:
            content = str(record.payload.get("content", "") or "").strip()
            if content:
                current["response_parts"].append(content)

    _link_checkpoints(turns, checkpoints)

    return [
        TimelineEntry(
            turn_index=int(turn["turn_index"]),
            insertion_order=int(turn["insertion_order"]),
            event_id=str(turn["event_id"]),
            prompt=str(turn["prompt"]),
            response_preview="\n\n".join(turn["response_parts"]),
            timestamp=float(turn["timestamp"]),
            tool_count=int(turn["tool_count"]),
            token_count=int(turn["token_count"]),
            checkpoint_ref=str(turn["checkpoint_ref"]),
            checkpoint_label=str(turn["checkpoint_label"]),
            checkpoint_commit=str(turn["checkpoint_commit"]),
        )
        for turn in turns
    ]


class TimelineScreen(ModalScreen[TimelineAction | None]):
    """Interactive message-level session timeline (jump, fork, rewind, checkpoint, export)."""

    BINDINGS = [
        Binding("enter", "jump", "Jump", show=True),
        Binding("f", "fork_turn", "Fork", show=True),
        Binding("r", "restore_prompt", "Restore prompt", show=True),
        Binding("c", "restore_checkpoint", "Checkpoint", show=True),
        Binding("e", "export_markdown", "Export MD", show=True),
        Binding("slash,ctrl+f", "search", "Filter", show=True),
        Binding("j", "cursor_down", "Next", show=False),
        Binding("k", "cursor_up", "Previous", show=False),
        Binding("q", "quit_timeline", "Close", show=False),
        Binding("escape", "close", "Close", show=True),
    ]

    def __init__(
        self,
        host: AgentHost | None = None,
        *,
        entries: Sequence[TimelineEntry] | None = None,
        session_id: str = "",
        session_title: str = "",
    ) -> None:
        super().__init__()
        self.host = host
        self._entries: list[TimelineEntry] = list(entries) if entries is not None else []
        self._preloaded = entries is not None
        meta = getattr(host, "meta", None) if host is not None else None
        self._session_id = session_id or str(getattr(meta, "session_id", "") or "")
        self._session_title = session_title or str(getattr(meta, "title", "") or "")
        self._by_option: dict[str, TimelineEntry] = {}
        self._selected: TimelineEntry | None = None

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        _ = parameters
        if action != "close" and self.is_mounted:
            with contextlib.suppress(Exception):
                if self.query_one("#timeline-filter", Input).has_focus:
                    return False
        return True

    def compose(self) -> ComposeResult:
        with Vertical(id="timeline-dialog"):
            yield Label("SESSION TIMELINE", id="timeline-title")
            yield Static("", id="timeline-summary")
            yield Input(
                placeholder="Filter turns, prompts, or checkpoints… (/ to focus)",
                id="timeline-filter",
            )
            with Horizontal(id="timeline-body"):
                yield OptionList(id="timeline-list", compact=True)
                yield SelectableRichLog(
                    id="timeline-detail",
                    markup=False,
                    highlight=False,
                    wrap=True,
                    min_width=0,
                    max_lines=1_000,
                )
            yield Static("", id="timeline-status", markup=False)
            yield Static(
                "Enter jump · F fork · R prompt · C checkpoint · E export · / filter · Esc close",
                id="timeline-hint",
            )

    def on_mount(self) -> None:
        self.set_class(self.app.size.width < NARROW_BREAKPOINT, "narrow")
        if self._preloaded or self.host is None:
            self._render_entries()
            self.query_one("#timeline-list", OptionList).focus()
        else:
            self._render_loading()
            self._load_from_host()

    def on_resize(self, event: events.Resize) -> None:
        self.set_class(event.size.width < NARROW_BREAKPOINT, "narrow")

    def _render_loading(self) -> None:
        palette = self._palette()
        self.query_one("#timeline-summary", Static).update(
            Text("Loading session timeline…", style=palette.muted),
            layout=False,
        )

    def _palette(self) -> ThemePalette:
        return getattr(self.app, "theme_palette", THEMES["atom-one-dark"])

    @work(exclusive=True, group="timeline-load")
    async def _load_from_host(self) -> None:
        host = self.host
        if host is None:
            return
        events_list: list[SessionEventRecord] = []
        checkpoints: list[dict[str, Any]] = []
        try:
            store = getattr(host, "store", None)
            if self._session_id and store is not None and hasattr(store, "load_all_events"):
                events_list = await asyncio.to_thread(store.load_all_events, self._session_id)
            elif callable(getattr(host, "load_history_page", None)):
                loaded = await host.load_history_page(before=None, limit=200)
                if isinstance(loaded, list):
                    events_list = loaded

            cp_manager = getattr(host, "_checkpoints", None)
            if cp_manager is not None and callable(getattr(cp_manager, "list", None)):
                raw_cps = await asyncio.to_thread(cp_manager.list)
                if isinstance(raw_cps, list):
                    checkpoints = raw_cps
        except Exception as exc:  # noqa: BLE001
            self.query_one("#timeline-status", Static).update(f"Could not load timeline: {exc}")
            return

        self._entries = build_timeline_entries(events_list, checkpoints)
        self._render_entries()
        self.query_one("#timeline-list", OptionList).focus()

    def _filtered_entries(self) -> list[TimelineEntry]:
        query = self.query_one("#timeline-filter", Input).value.strip().casefold()
        if not query:
            return list(self._entries)
        matched: list[TimelineEntry] = []
        for entry in self._entries:
            haystack = " ".join(
                (
                    f"#{entry.turn_index}",
                    entry.prompt,
                    entry.response_preview,
                    entry.checkpoint_ref,
                    entry.checkpoint_label,
                    entry.checkpoint_commit,
                )
            ).casefold()
            if query in haystack:
                matched.append(entry)
        return matched

    def _render_entries(self) -> None:
        palette = self._palette()
        filtered = self._filtered_entries()
        total_tools = sum(item.tool_count for item in self._entries)
        total_tokens = sum(item.token_count for item in self._entries)
        cp_count = sum(1 for item in self._entries if item.checkpoint_ref)
        title_prefix = f"{self._session_title} · " if self._session_title else ""
        self.query_one("#timeline-summary", Static).update(
            Text(
                f"{title_prefix}{len(filtered)}/{len(self._entries)} turns · "
                f"{total_tools} tools · {_format_tokens(total_tokens)} · {cp_count} checkpoints",
                style=palette.muted,
            ),
            layout=False,
        )

        option_list = self.query_one("#timeline-list", OptionList)
        prev_order = self._selected.insertion_order if self._selected is not None else None
        option_list.clear_options()
        self._by_option.clear()

        if not filtered:
            self._selected = None
            query = self.query_one("#timeline-filter", Input).value.strip()
            option_list.add_option(
                Option(
                    Text(
                        "No matching turns" if query else "No user turns recorded yet",
                        style=palette.muted,
                    ),
                    disabled=True,
                )
            )
            detail = self.query_one("#timeline-detail", RichLog)
            detail.clear()
            detail.write(
                Text(
                    "Press E to export session metadata, or Esc to close.",
                    style=palette.muted,
                ),
                scroll_end=False,
            )
            return

        selected_idx = 0
        for index, entry in enumerate(filtered):
            opt_id = f"turn-{entry.turn_index}-{entry.insertion_order}"
            self._by_option[opt_id] = entry
            if prev_order is not None and entry.insertion_order == prev_order:
                selected_idx = index

            stamp = _format_turn_time(entry.timestamp)
            snippet = _compact_preview(entry.prompt, limit=46)
            prompt = Text()
            prompt.append(f"#{entry.turn_index:<2} ", style=f"bold {palette.accent}")
            prompt.append(f"{stamp} ", style=palette.muted)
            prompt.append(f"{snippet}\n", style=palette.text)

            meta_parts: list[str] = []
            if entry.tool_count:
                unit = "tool" if entry.tool_count == 1 else "tools"
                meta_parts.append(f"{entry.tool_count} {unit}")
            if entry.token_count:
                meta_parts.append(_format_tokens(entry.token_count))
            meta_line = "   " + (" · ".join(meta_parts) if meta_parts else "direct turn")
            prompt.append(meta_line, style=palette.muted)
            if entry.checkpoint_ref:
                cp_tag = (
                    f"  ⚑ {entry.checkpoint_label}"
                    if entry.checkpoint_label
                    else f"  ⚑ cp:{entry.checkpoint_commit or entry.checkpoint_ref.rsplit('/', 1)[-1]}"
                )
                prompt.append(cp_tag, style=palette.success)

            option_list.add_option(Option(prompt, id=opt_id))

        option_list.highlighted = selected_idx
        self._show_entry(filtered[selected_idx])

    def _show_entry(self, entry: TimelineEntry) -> None:
        self._selected = entry
        palette = self._palette()
        detail = self.query_one("#timeline-detail", RichLog)
        detail.clear()

        header = Text()
        header.append(f"Turn #{entry.turn_index}", style=f"bold {palette.accent}")
        header.append(
            f"  ·  {_format_turn_time(entry.timestamp)}  ·  event #{entry.insertion_order}\n",
            style=palette.muted,
        )
        header.append(
            f"Tools: {entry.tool_count}  ·  Tokens: {_format_tokens(entry.token_count)}\n",
            style=palette.muted,
        )
        if entry.checkpoint_ref:
            cp_label = f" ({entry.checkpoint_label})" if entry.checkpoint_label else ""
            cp_sha = f" [{entry.checkpoint_commit}]" if entry.checkpoint_commit else ""
            header.append("Checkpoint: ", style=f"bold {palette.success}")
            header.append(f"{entry.checkpoint_ref}{cp_sha}{cp_label}\n", style=palette.text)
        else:
            header.append("Checkpoint: ", style=palette.muted)
            header.append("none linked\n", style=palette.muted)

        detail.write(header, scroll_end=False)
        detail.write(Text("\nPROMPT", style=f"bold {palette.accent}"), scroll_end=False)
        detail.write(Text(entry.prompt, style=palette.text), scroll_end=False)

        if entry.response_preview:
            detail.write(Text("\nASSISTANT", style=f"bold {palette.success}"), scroll_end=False)
            detail.write(Text(entry.response_preview, style=palette.text), scroll_end=False)

        detail.scroll_home(animate=False)

    def _make_action(
        self,
        kind: TimelineActionKind,
        entry: TimelineEntry | None,
    ) -> TimelineAction:
        return TimelineAction(
            kind=kind,
            entry=entry,
            insertion_order=entry.insertion_order if entry is not None else None,
            prompt=entry.prompt if entry is not None else "",
            checkpoint_ref=entry.checkpoint_ref if entry is not None else "",
            session_id=self._session_id,
        )

    @on(Input.Changed, "#timeline-filter")
    def _filter_changed(self) -> None:
        self._render_entries()

    @on(Input.Submitted, "#timeline-filter")
    def _filter_submitted(self) -> None:
        self.query_one("#timeline-list", OptionList).focus()

    @on(OptionList.OptionHighlighted, "#timeline-list")
    def _highlighted(self, event: OptionList.OptionHighlighted) -> None:
        if event.option.id and event.option.id in self._by_option:
            self._show_entry(self._by_option[event.option.id])
            self.query_one("#timeline-status", Static).update("")

    @on(OptionList.OptionSelected, "#timeline-list")
    def _selected_option(self, event: OptionList.OptionSelected) -> None:
        if event.option.id and event.option.id in self._by_option:
            self._selected = self._by_option[event.option.id]
            self.action_jump()

    def action_search(self) -> None:
        self.query_one("#timeline-filter", Input).focus()

    def action_cursor_down(self) -> None:
        self.query_one("#timeline-list", OptionList).action_cursor_down()

    def action_cursor_up(self) -> None:
        self.query_one("#timeline-list", OptionList).action_cursor_up()

    def action_jump(self) -> None:
        if self._selected is None:
            self.query_one("#timeline-status", Static).update("No turn selected to jump to")
            return
        self.dismiss(self._make_action("jump", self._selected))

    def action_fork_turn(self) -> None:
        if self._selected is None:
            self.query_one("#timeline-status", Static).update("No turn selected to fork from")
            return
        self.dismiss(self._make_action("fork", self._selected))

    def action_restore_prompt(self) -> None:
        if self._selected is None:
            self.query_one("#timeline-status", Static).update("No turn selected to restore")
            return
        self.dismiss(self._make_action("restore_prompt", self._selected))

    def action_restore_checkpoint(self) -> None:
        if self._selected is None:
            self.query_one("#timeline-status", Static).update("No turn selected")
            return
        if not self._selected.checkpoint_ref:
            self.query_one("#timeline-status", Static).update(
                f"Turn #{self._selected.turn_index} has no linked checkpoint"
            )
            return
        self.dismiss(self._make_action("restore_checkpoint", self._selected))

    def action_export_markdown(self) -> None:
        self.dismiss(self._make_action("export_markdown", self._selected))

    def action_quit_timeline(self) -> None:
        self.dismiss(None)

    def action_close(self) -> None:
        filter_input = self.query_one("#timeline-filter", Input)
        if filter_input.has_focus:
            self.query_one("#timeline-list", OptionList).focus()
        else:
            self.dismiss(None)
