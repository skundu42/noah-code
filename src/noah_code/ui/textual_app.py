"""Polished, performance-conscious Textual client for :class:`AgentHost`."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import itertools
import os as os
import re
import shlex
import subprocess
import sys as sys
import tempfile
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from rich.cells import cell_len
from rich.console import Group
from rich.padding import Padding
from rich.segment import Segment
from rich.style import Style
from rich.text import Text
from textual import events, on, work
from textual.app import App, ComposeResult, SuspendNotSupported
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.geometry import Offset
from textual.message import Message
from textual.screen import ModalScreen
from textual.selection import Selection
from textual.timer import Timer
from textual.widgets import Input, RichLog, Static, TextArea
from textual.widgets.text_area import Selection as DocumentSelection
from textual.widgets.text_area import TextAreaTheme

from noah_code import updates as _updates_module
from noah_code.approvals import ApprovalChoice, ApprovalRequest
from noah_code.commands import (
    CommandSuggestion,
    all_command_suggestions,
    config_command_suggestions,
    parse_slash,
)
from noah_code.composer import (
    WorkspaceSymbol,
    _resolve,
    get_cached_workspace_index,
    mention_text,
    ranked_mention_suggestions,
    schedule_workspace_index_refresh,
)
from noah_code.composer import (
    mention_suggestions as mention_suggestions,
)
from noah_code.config import (
    effective_keybind_overrides,
    save_user_favorite_models,
    save_user_recent_models,
    save_user_theme,
)
from noah_code.events import HostEvent, HostEventKind
from noah_code.permission_modes import PERMISSION_MODES
from noah_code.sessions import SessionEventRecord
from noah_code.steer import SAFE_SLASH_WHILE_BUSY
from noah_code.themes import AUTO_THEME_NAME, THEMES, ThemePalette, available_themes, get_theme
from noah_code.tools.question_tools import QuestionAnswer, QuestionPrompt
from noah_code.ui import clipboard as _clipboard_module
from noah_code.ui import modals as _modals_module
from noah_code.ui.clipboard import (
    OSC_52_MAX_BYTES,
    _running_in_wsl,
)
from noah_code.ui.clipboard import (
    PNG_MAGIC as PNG_MAGIC,
)
from noah_code.ui.command_menu import (
    CommandSuggestions,
    MenuItem,
    command_menu_renderable,
    menu_items_from_mentions,
)
from noah_code.ui.composer_stash import PasteChipManager, PromptStashStore
from noah_code.ui.diff_screen import (
    DiffReviewScreen,
)
from noah_code.ui.diff_screen import (
    _diff_renderable as _diff_renderable,
)
from noah_code.ui.diff_screen import (
    _recorded_checks_text as _diff_recorded_checks_text,
)
from noah_code.ui.keybinds import LeaderKeyController
from noah_code.ui.modals import (
    _HIDDEN_ACTIVITY,
    ActionStatic,
    ActivityHistoryScreen,
    ActivityRecord,
    ApprovalModal,
    CodexLoginScreen,
    ConfirmationModal,
    ContextVisibilityScreen,
    ConversationHistoryScreen,
    FilteredPicker,
    KeyboardHelpScreen,
    NoticeDetailsScreen,
    QuestionModal,
    QueueManagerScreen,
    ResumeSessionPicker,
    SelectableRichLog,
    TextPromptModal,
    TranscriptEntry,
    WorkLedgerScreen,
    _completed_activity_label,
    _record_to_entries,
    _role_renderable,
    _truncate_middle,
    _undo_preview,
)
from noah_code.ui.modals import (
    _PROGRESSIVE_ACTIVITY as _PROGRESSIVE_ACTIVITY,
)
from noah_code.ui.modals import (
    HISTORY_PAGE_SIZE as HISTORY_PAGE_SIZE,
)
from noah_code.ui.modals import (
    ActivityScreen as ActivityScreen,
)
from noah_code.ui.modals import (
    ContextScreen as ContextScreen,
)
from noah_code.ui.modals import (
    HistoryScreen as HistoryScreen,
)
from noah_code.ui.modals import (
    OnboardingScreen as OnboardingScreen,
)
from noah_code.ui.modals import (
    PermissionOnboardingScreen as PermissionOnboardingScreen,
)
from noah_code.ui.modals import (
    PickerItem as PickerItem,
)
from noah_code.ui.modals import (
    QueueScreen as QueueScreen,
)
from noah_code.ui.modals import (
    UpdateAvailableModal as UpdateAvailableModal,
)
from noah_code.ui.modals import (
    UpdateScreen as UpdateScreen,
)
from noah_code.ui.modals import (
    _normalize_markdown as _normalize_markdown,
)
from noah_code.ui.modals import (
    _overlay_style as _overlay_style,
)
from noah_code.ui.modals import (
    _style_strip_span as _style_strip_span,
)
from noah_code.ui.model_picker import (
    ModelPickerEntry,
    QuickModelPickerModal,
    build_quick_model_entries,
    cycle_reasoning_effort,
)
from noah_code.ui.palette import (
    CommandPaletteModal,
    PaletteItem,
    build_unified_palette_items,
)
from noah_code.ui.team_screen import TeamLauncherScreen
from noah_code.ui.theme_picker import ThemePickerModal
from noah_code.ui.timeline_screen import TimelineAction, TimelineScreen
from noah_code.ui.transcript import (
    NoahMarkdown,
    render_reasoning_panel,
)
from noah_code.ui.transcript import (
    highlight_search_matches as highlight_search_matches,
)
from noah_code.updates import (
    UpdateError,
    UpdateStatus,
    UpgradePlan,
    check_for_update,
    check_update_in_background,
    describe_upgrade_plan,
    dismiss_update_version,
    is_update_dismissed,
    maybe_check_for_update,
    upgrade,
    upgrade_command_hint,
)
from noah_code.verification import CheckLedger
from noah_code.workspace import parse_porcelain_z

_ORIGINAL_UPDATES_FUNCS: dict[str, Any] = {
    "check_for_update": check_for_update,
    "describe_upgrade_plan": describe_upgrade_plan,
    "dismiss_update_version": dismiss_update_version,
    "is_update_dismissed": is_update_dismissed,
    "upgrade": upgrade,
}

if TYPE_CHECKING:
    from noah_code.host import AgentHost


def _text_area_theme(theme: ThemePalette) -> TextAreaTheme:
    return TextAreaTheme(
        name=theme.name,
        base_style=Style(color=theme.text, bgcolor=theme.surface),
        cursor_style=Style(color=theme.canvas, bgcolor=theme.accent),
        cursor_line_style=Style(bgcolor=theme.surface),
        bracket_matching_style=Style(color=theme.warning, bold=True),
        selection_style=Style(color=theme.canvas, bgcolor=theme.accent),
    )


TEXT_AREA_THEMES = tuple(_text_area_theme(theme) for theme in THEMES.values())

MAX_TRANSCRIPT_LINES = 10_000
TRANSCRIPT_MAX_ENTRIES = 500
TRANSCRIPT_TRIM_THRESHOLD = 550
MAX_ACTIVITY_HISTORY = 100
MAX_TIMELINE_HISTORY = 200
RECENT_HISTORY_SIZE = 24
ROW_COUNT_CACHE_MAX = 1_024
RESIZE_DEBOUNCE_SECONDS = 0.05
STREAM_FLUSH_SECONDS = 0.05
MODEL_STREAM_FLUSH_SECONDS = 0.04
BUSY_REFRESH_SECONDS = 0.08
WIDE_MIN_COLUMNS = 128
COMPACT_MAX_ROWS = 25
UPDATE_BANNER_SECONDS = 12.0
STATUS_REFRESH_SECONDS = 1.0

# A compact orbiting pulse. The fading wake wraps across the fixed-width field,
# so the right-to-left reset reads as continuous forward motion instead of a jump.
WORKING_COMET_FRAMES = (
    "◆      ·•◈",
    "◈◆      ·•",
    "•◈◆      ·",
    "·•◈◆      ",
    " ·•◈◆     ",
    "  ·•◈◆    ",
    "   ·•◈◆   ",
    "    ·•◈◆  ",
    "     ·•◈◆ ",
    "      ·•◈◆",
)


class AgentDisplayState(StrEnum):
    """Small, explicit user-facing state machine for the TUI."""

    READY = "ready"
    SETUP_REQUIRED = "setup_required"
    STARTING = "starting"
    QUEUED = "queued"
    THINKING = "thinking"
    RUNNING = "running"
    WAITING_APPROVAL = "waiting_approval"
    WAITING_INPUT = "waiting_input"
    WAITING = "waiting"
    RETRYING = "retrying"
    COMPACTING = "compacting"
    CANCELLING = "cancelling"
    ERROR = "error"


_STATE_LABELS = {
    AgentDisplayState.READY: "ready",
    AgentDisplayState.SETUP_REQUIRED: "setup needed",
    AgentDisplayState.STARTING: "starting",
    AgentDisplayState.QUEUED: "queued",
    AgentDisplayState.THINKING: "thinking",
    AgentDisplayState.RUNNING: "working",
    AgentDisplayState.WAITING_APPROVAL: "approval needed",
    AgentDisplayState.WAITING_INPUT: "input needed",
    AgentDisplayState.WAITING: "waiting",
    AgentDisplayState.RETRYING: "retrying",
    AgentDisplayState.COMPACTING: "compacting",
    AgentDisplayState.CANCELLING: "cancelling",
    AgentDisplayState.ERROR: "error",
}
_ANIMATED_STATES = frozenset(
    {
        AgentDisplayState.STARTING,
        AgentDisplayState.QUEUED,
        AgentDisplayState.THINKING,
        AgentDisplayState.RUNNING,
        AgentDisplayState.RETRYING,
        AgentDisplayState.COMPACTING,
    }
)
_PERSISTENT_STATES = frozenset(
    {
        AgentDisplayState.SETUP_REQUIRED,
        AgentDisplayState.WAITING_APPROVAL,
        AgentDisplayState.WAITING_INPUT,
        AgentDisplayState.WAITING,
        AgentDisplayState.CANCELLING,
        AgentDisplayState.ERROR,
    }
)
_STATUS_LANE_STATES = _PERSISTENT_STATES - {AgentDisplayState.ERROR}

NOAH_WORDMARK = (
    "███╗   ██╗ ██████╗  █████╗ ██╗  ██╗",
    "████╗  ██║██╔═══██╗██╔══██╗██║  ██║",
    "██╔██╗ ██║██║   ██║███████║███████║",
    "██║╚██╗██║██║   ██║██╔══██║██╔══██║",
    "██║ ╚████║╚██████╔╝██║  ██║██║  ██║",
    "╚═╝  ╚═══╝ ╚═════╝ ╚═╝  ╚═╝╚═╝  ╚═╝",
)


class HostEventsReady(Message):
    """One or more host events are waiting in the UI queue."""


class UIStateChanged(Message):
    """Busy/status state changed outside the widget tree."""


def _clipboard_commands() -> list[tuple[list[str], str]]:
    """Return ``(command, payload_encoding)`` pairs, delegating to ``ui.clipboard``."""

    return _clipboard_module._clipboard_commands(running_in_wsl=_running_in_wsl)


def _clipboard_read_commands() -> list[tuple[list[str], str]]:
    """Return native clipboard read commands, delegating to ``ui.clipboard``."""

    return _clipboard_module._clipboard_read_commands(running_in_wsl=_running_in_wsl)


def write_os_clipboard(text: str) -> bool:
    """Write *text* to the native OS clipboard without raising."""

    return _clipboard_module.write_os_clipboard(text, commands_fn=_clipboard_commands)


def read_os_clipboard() -> str | None:
    """Read text from the native OS clipboard without raising."""

    return _clipboard_module.read_os_clipboard(commands_fn=_clipboard_read_commands)


def read_os_clipboard_image(dest_dir: Path | None = None) -> Path | None:
    """Export binary clipboard image data to a ``0600`` PNG file if present."""

    return _clipboard_module.read_os_clipboard_image(
        dest_dir=dest_dir, running_in_wsl=_running_in_wsl
    )


@dataclass(frozen=True)
class RepositorySnapshot:
    """Small, presentation-ready view of the current Git worktree."""

    branch: str
    staged: int = 0
    modified: int = 0
    untracked: int = 0
    paths: tuple[str, ...] = ()

    @property
    def is_clean(self) -> bool:
        return not (self.staged or self.modified or self.untracked)


def _parse_git_status(output: str) -> RepositorySnapshot | None:
    """Parse porcelain v1 branch output without depending on GitPython."""

    branch_header, entries = parse_porcelain_z(output)
    if branch_header is None:
        return None
    if branch_header.startswith("No commits yet on "):
        branch = branch_header.removeprefix("No commits yet on ")
    elif branch_header.startswith("HEAD (no branch)"):
        branch = "detached"
    else:
        branch = branch_header.split("...", 1)[0].split(" [", 1)[0].strip()
    branch = branch or "detached"
    staged = modified = untracked = 0
    paths: list[str] = []
    for entry in entries:
        paths.append(entry.path)
        x, y = entry.index_status, entry.worktree_status
        if x == "?" and y == "?":
            untracked += 1
            continue
        if x not in {" ", "?"}:
            staged += 1
        if y not in {" ", "?"}:
            modified += 1
    return RepositorySnapshot(branch, staged, modified, untracked, tuple(dict.fromkeys(paths)))


def _read_repository_snapshot(root: Path) -> RepositorySnapshot | None:
    """Read Git state with a short timeout; failures mean the root is not a worktree."""

    try:
        result = subprocess.run(
            [
                "git",
                "-C",
                str(root),
                "status",
                "--porcelain=v1",
                "-z",
                "--branch",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=2.0,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    return _parse_git_status(result.stdout)


_DONE_FILE_ACTIVITY = re.compile(
    r"^✓ (?P<verb>Read|Write|Wrote|Edit|Edited|Glob|Grep|List|Listed|Search|Searched) (?P<body>.+)$"
)
_FILE_PLUS = re.compile(r" \+(?P<extra>\d+)$")


_VERB_ALIASES = {
    "Wrote": "Write",
    "Edited": "Edit",
    "Listed": "Glob",
    "List": "Glob",
    "Searched": "Grep",
    "Search": "Grep",
}


def _split_activity_files(body: str) -> tuple[list[str], int]:
    extra = 0
    match = _FILE_PLUS.search(body)
    if match:
        extra = int(match.group("extra"))
        body = body[: match.start()]
    paths = [part.strip() for part in body.split(",") if part.strip()]
    return paths, extra


def _format_activity_files(paths: list[str], extra: int = 0) -> str:
    unique = list(dict.fromkeys(paths))
    shown = unique[:2]
    hidden = extra + max(len(unique) - len(shown), 0)
    text = ", ".join(shown)
    if hidden:
        text = f"{text} +{hidden}"
    return text


_IDLE_COMPOSER_PLACEHOLDER = "Ask Noah anything or mention @files"
_BUSY_COMPOSER_PLACEHOLDER = "Queue a follow-up or steer Noah"
_RAW_STREAM_TOOL_RE = re.compile(
    r"^(?:Streaming|Calling)\s+(?P<tool>[A-Za-z0-9_.-]+)(?:\s*\([^)]*\))?\.{0,3}…*$",
    re.IGNORECASE,
)


def _recorded_checks_text(results: list[dict[str, Any]], *, compact: bool = False) -> str:
    """Summarize recorded checks; compact=True drops verbose prefixes for turn receipts."""

    summary = _diff_recorded_checks_text(results)
    if not compact:
        return summary
    if summary == "checks: no results recorded":
        return ""
    return summary.removeprefix("recorded check commands: ")


def _humanize_tool_progress(raw: str) -> str:
    """Turn low-level model tool-streaming heartbeats into calm, user-facing copy."""

    cleaned = " ".join((raw or "").split()).strip()
    if not cleaned:
        return ""
    lowered = cleaned.lower()
    if "execute_python" in lowered:
        return "Preparing next step…"
    match = _RAW_STREAM_TOOL_RE.match(cleaned)
    if match is not None:
        tool_name = match.group("tool").replace("_", " ").strip()
        if not tool_name or "python" in tool_name.lower():
            return "Preparing next step…"
        return f"Preparing {tool_name}…"
    return cleaned


def _compact_working_label(label: str, limit: int) -> str:
    """Shorten a long active tool label while preserving the verb (and LSP/Git subverb)."""

    compact = " ".join(label.split())
    if cell_len(compact) <= limit:
        return compact
    parts = compact.split(" ", 2)
    if len(parts) == 3 and parts[0] in {"LSP", "Git", "Process"}:
        prefix = f"{parts[0]} {parts[1]} "
        if cell_len(prefix) + 8 <= limit:
            return prefix + _truncate_middle(parts[2], limit - cell_len(prefix))
    elif len(parts) >= 2:
        prefix = f"{parts[0]} "
        rest = compact[len(prefix) :]
        if cell_len(prefix) + 8 <= limit:
            return prefix + _truncate_middle(rest, limit - cell_len(prefix))
    return _truncate_middle(compact, limit)


def _humanize_status_detail(detail: str) -> str:
    cleaned = " ".join((detail or "").split()).strip()
    if not cleaned:
        return ""
    if "execute_python" in cleaned.lower() or _RAW_STREAM_TOOL_RE.match(cleaned):
        return _humanize_tool_progress(cleaned)
    return cleaned


def _todo_effective_status(todo: Any, *, active_id: str = "", todos_obj: Any = None) -> str:
    raw = str(getattr(todo, "status", "pending") or "pending").lower().strip()
    if raw == "done":
        return "done"
    if raw in {"in_progress", "active"}:
        return "in_progress"
    if raw == "blocked":
        return "blocked"
    tid = str(getattr(todo, "id", "") or "")
    if active_id and tid and tid == active_id:
        return "in_progress"
    eff_fn = getattr(todos_obj, "_effective_status", None)
    if callable(eff_fn):
        with contextlib.suppress(Exception):
            if str(eff_fn(todo) or "").lower() == "blocked":
                return "blocked"
    return "open"


_READONLY_GIT_SUBVERBS = frozenset({"status", "diff", "log", "review"})
_READONLY_COUNT_RE = re.compile(r"^(?P<count>\d+)\s+(?:files?|searches|lists|queries|checks)$")


def _shorten_explore_target(value: str, limit: int = 28) -> str:
    compact = " ".join(value.split())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 1].rstrip() + "…"


_TWO_WORD_LSP_SUBVERBS = (
    "type definition",
    "incoming calls",
    "outgoing calls",
    "code actions",
)


def _lsp_subverb(body: str) -> str:
    lowered = body.strip().lower()
    for phrase in _TWO_WORD_LSP_SUBVERBS:
        if lowered == phrase or lowered.startswith(f"{phrase} "):
            return phrase
    return lowered.split(" ", 1)[0].strip()


def _parse_readonly_discovery_segment(segment: str) -> tuple[str, int, list[str]] | None:
    """Parse one read-only discovery step (without leading '✓ ') into (verb, count, items)."""

    cleaned = segment.strip()
    if not cleaned:
        return None
    verb_raw, _, body = cleaned.partition(" ")
    verb = _VERB_ALIASES.get(verb_raw, verb_raw)
    body = body.strip()
    if verb == "Read":
        if not body:
            return ("Read", 1, [])
        cnt = _READONLY_COUNT_RE.fullmatch(body)
        if cnt:
            return ("Read", int(cnt.group("count")), [])
        paths, extra = _split_activity_files(body)
        total = max(len(paths) + extra, 1)
        return ("Read", total, paths[:1] if total == 1 else [])
    if verb in {"Grep", "Glob"}:
        if not body:
            return (verb, 1, [])
        cnt = _READONLY_COUNT_RE.fullmatch(body)
        if cnt:
            return (verb, int(cnt.group("count")), [])
        return (verb, 1, [body])
    if verb == "LSP":
        if not body:
            return None
        cnt = _READONLY_COUNT_RE.fullmatch(body)
        if cnt:
            return ("LSP", int(cnt.group("count")), [])
        if "," in body:
            subs = [_lsp_subverb(part) for part in body.split(",") if part.strip()]
            if not subs or any(sub.startswith("rename") for sub in subs):
                return None
            return ("LSP", max(len(subs), 1), subs)
        sub_part = _lsp_subverb(body)
        if not sub_part or sub_part.startswith("rename"):
            return None
        return ("LSP", 1, [sub_part])
    if verb == "Git":
        if not body:
            return None
        cnt = _READONLY_COUNT_RE.fullmatch(body)
        if cnt:
            return ("Git", int(cnt.group("count")), [])
        if "," in body:
            subs = [part.strip().lower() for part in body.split(",") if part.strip()]
            if not subs or not all(sub in _READONLY_GIT_SUBVERBS for sub in subs):
                return None
            return ("Git", len(subs), subs)
        sub_part = body.split(" ", 1)[0].strip().lower()
        if sub_part not in _READONLY_GIT_SUBVERBS:
            return None
        return ("Git", 1, [sub_part])
    return None


def _parse_exploration_line(text: str) -> list[tuple[str, int, list[str]]] | None:
    """Parse either a single read-only discovery row or an existing '✓ Explored · ...' row."""

    if not text.startswith("✓ ") or "[media:" in text:
        return None
    body = text[2:].strip()
    if body.startswith("Explored · "):
        parts = [part.strip() for part in body.removeprefix("Explored · ").split(" · ") if part.strip()]
        if not parts:
            return None
        parsed: list[tuple[str, int, list[str]]] = []
        for part in parts:
            seg = _parse_readonly_discovery_segment(part)
            if seg is None:
                return None
            parsed.append(seg)
        return parsed
    if " · " in body:
        return None
    single = _parse_readonly_discovery_segment(body)
    return [single] if single is not None else None


def _format_exploration_segment(verb: str, count: int, items: list[str]) -> str:
    if verb == "Read":
        if count == 1 and items:
            return f"Read {_shorten_explore_target(items[0], 32)}"
        return f"Read {count} {'file' if count == 1 else 'files'}"
    if verb == "Grep":
        if count == 1 and items:
            return f"Grep {_shorten_explore_target(items[0], 24)}"
        return f"Grep {count} searches"
    if verb == "Glob":
        if count == 1 and items:
            return f"Glob {_shorten_explore_target(items[0], 24)}"
        return f"Glob {count} lists"
    if verb == "LSP":
        unique_subs = list(dict.fromkeys(items))
        if unique_subs and len(unique_subs) <= 2 and count <= 2:
            return f"LSP {', '.join(unique_subs)}"
        return f"LSP {count} queries"
    if verb == "Git":
        unique_subs = list(dict.fromkeys(items))
        if unique_subs and len(unique_subs) <= 2 and count <= 2:
            return f"Git {', '.join(unique_subs)}"
        return f"Git {count} checks"
    return verb


def _coalesce_activity_text(previous: str, current: str) -> str | None:
    """Merge consecutive same-verb file rows or read-only exploration steps compactly."""

    left = _DONE_FILE_ACTIVITY.fullmatch(previous)
    right = _DONE_FILE_ACTIVITY.fullmatch(current)
    if left and right:
        left_verb = _VERB_ALIASES.get(left.group("verb"), left.group("verb"))
        right_verb = _VERB_ALIASES.get(right.group("verb"), right.group("verb"))
        if (
            left_verb == right_verb
            and " · " not in left.group("body")
            and " · " not in right.group("body")
        ):
            paths, extra = _split_activity_files(left.group("body"))
            more, more_extra = _split_activity_files(right.group("body"))
            return f"✓ {left_verb} {_format_activity_files(paths + more, extra + more_extra)}"

    left_segs = _parse_exploration_line(previous)
    if left_segs is None:
        return None
    if not current.startswith("✓ ") or "[media:" in current:
        return None
    current_body = current[2:].strip()
    if " · " in current_body or current_body.startswith("Explored"):
        return None
    right_seg = _parse_readonly_discovery_segment(current_body)
    if right_seg is None:
        return None

    merged: list[tuple[str, int, list[str]]] = [
        (verb, count, list(items)) for verb, count, items in left_segs
    ]
    r_verb, r_count, r_items = right_seg
    updated = False
    for idx, (m_verb, m_count, m_items) in enumerate(merged):
        if m_verb == r_verb:
            merged[idx] = (
                m_verb,
                m_count + r_count,
                list(dict.fromkeys([*m_items, *r_items])) if m_verb in {"LSP", "Git"} else [],
            )
            updated = True
            break
    if not updated:
        merged.append((r_verb, r_count, list(r_items)))
    rendered_parts = [_format_exploration_segment(v, c, it) for v, c, it in merged]
    return "✓ Explored · " + " · ".join(rendered_parts)


def _welcome_renderable(
    theme: ThemePalette,
    *,
    compact: bool = False,
    width: int = 80,
) -> Group:
    """Keep each shortcut intact even when the terminal is narrower than the row."""

    rows: list[Text] = []
    if compact or width < len(NOAH_WORDMARK[0]):
        rows.append(Text("◆ NOAH", style=f"bold {theme.accent}", justify="center"))
    else:
        rows.extend(
            Text(line, style=f"bold {theme.accent}", justify="center") for line in NOAH_WORDMARK
        )
    rows.append(Text(""))
    actions = (
        ("Ctrl+O", "Resume work", "sessions"),
        ("Ctrl+D", "Review changes", "review_changes"),
        ("F9", "Start a team", "team_setup"),
    )
    stacked = width < sum(len(key) + len(label) + 3 for key, label, _ in actions) + 6
    shortcuts = Text(justify="center")
    for key, label, action in actions:
        meta = {"@click": f"app.{action}"}
        if shortcuts:
            shortcuts.append("   ")
        shortcuts.append(
            f" {key} ",
            style=Style(color=theme.accent, bgcolor=theme.raised, bold=True, meta=meta),
        )
        shortcuts.append(
            f" {label}",
            style=Style(color=theme.text, meta=meta),
        )
        if stacked:
            rows.append(shortcuts)
            shortcuts = Text(justify="center")
    if shortcuts:
        rows.append(shortcuts)
    return Group(*rows)


def _read_plan_cached_state(
    root: Path,
    prev_sig: tuple[int, int] | None,
    prev_text: str,
) -> tuple[tuple[int, int] | None, str]:
    """Stat-guarded plan reader: 0 file opens when plan.md is absent or unchanged."""

    plan_path = Path(root) / ".noah-code" / "plan.md"
    try:
        st = plan_path.lstat()
    except OSError:
        return None, ""
    sig = (st.st_mtime_ns, st.st_size)
    if sig == prev_sig:
        return sig, prev_text
    try:
        from noah_code.project_notes import PlanStore

        text = PlanStore(Path(root)).read().strip()
    except Exception:  # noqa: BLE001
        text = ""
    return sig, text


_FENCE_LINE_RE = re.compile(r"^[ \t]*(`{3,}|~{3,})(.*)$")
_ACTIVE_SKILL_RE = re.compile(r"(?:^|(?<=\s))\$([A-Za-z0-9._-]*)$")


def _close_unbalanced_markdown_fence(full_text: str, max_tail_chars: int = 3200) -> str:
    """Slice streaming Markdown to *max_tail_chars* and auto-close any open code fence."""

    if len(full_text) <= max_tail_chars:
        tail = full_text
        prefix = ""
    else:
        cut = len(full_text) - max_tail_chars
        nl = full_text.find("\n", cut)
        if nl != -1 and nl - cut < 200:
            cut = nl + 1
        prefix = full_text[:cut]
        tail = full_text[cut:]

    open_marker: str | None = None
    open_header = ""
    if prefix:
        for line in prefix.splitlines():
            match = _FENCE_LINE_RE.match(line)
            if match is None:
                continue
            marker, rest = match.group(1), match.group(2).strip()
            if open_marker is None:
                open_marker = marker
                open_header = line.strip()
            elif marker[0] == open_marker[0] and len(marker) >= len(open_marker) and not rest:
                open_marker = None
                open_header = ""

    rendered = f"{open_header}\n{tail}" if open_marker is not None else tail
    tail_open: str | None = None
    for line in rendered.splitlines():
        match = _FENCE_LINE_RE.match(line)
        if match is None:
            continue
        marker, rest = match.group(1), match.group(2).strip()
        if tail_open is None:
            tail_open = marker
        elif marker[0] == tail_open[0] and len(marker) >= len(tail_open) and not rest:
            tail_open = None
    if tail_open is not None:
        sep = "" if rendered.endswith("\n") else "\n"
        return f"{rendered}{sep}{tail_open}"
    return rendered


def _extract_fenced_code_blocks(text: str) -> list[str]:
    """Return pristine source code for each fenced code block in *text*."""

    normalized = _normalize_markdown(text)
    blocks: list[str] = []
    open_fence: str | None = None
    current: list[str] = []
    for line in normalized.splitlines():
        match = _FENCE_LINE_RE.match(line)
        if open_fence is None:
            if match is not None:
                open_fence = match.group(1)
                current = []
        else:
            if (
                match is not None
                and match.group(1)[0] == open_fence[0]
                and len(match.group(1)) >= len(open_fence)
                and not match.group(2).strip()
            ):
                blocks.append("\n".join(current))
                open_fence = None
                current = []
            else:
                current.append(line)
    return blocks


def _non_code_prose_lines(text: str) -> set[str]:
    """Collect stripped prose lines outside fenced code blocks."""

    normalized = _normalize_markdown(text)
    prose: set[str] = set()
    open_fence: str | None = None
    for line in normalized.splitlines():
        match = _FENCE_LINE_RE.match(line)
        if open_fence is None:
            if match is not None:
                open_fence = match.group(1)
            elif line.strip():
                prose.add(line.strip())
        elif (
            match is not None
            and match.group(1)[0] == open_fence[0]
            and len(match.group(1)) >= len(open_fence)
            and not match.group(2).strip()
        ):
            open_fence = None
    return prose


def _try_match_rows_to_block(
    rows: list[str],
    block_lines: list[str],
    *,
    anchor_start: bool = False,
) -> str | None:
    starts = [0] if anchor_start else list(range(len(block_lines)))
    for start_idx in starts:
        r_idx = 0
        b_idx = start_idx
        while r_idx < len(rows) and b_idx < len(block_lines):
            src = block_lines[b_idx].strip()
            rendered = rows[r_idx].lstrip(" │┃▎▍▌▏").rstrip()
            if src == "":
                if rendered == "":
                    r_idx += 1
                    b_idx += 1
                    continue
                break
            if rendered == src:
                r_idx += 1
                b_idx += 1
                continue
            if rendered and src.startswith(rendered):
                acc = rendered
                k = r_idx + 1
                matched_wrap = False
                while k < len(rows):
                    part = rows[k].lstrip(" │┃▎▍▌▏").rstrip()
                    if not part:
                        break
                    if src.startswith(acc + part):
                        acc = acc + part
                    elif src.startswith(acc + " " + part):
                        acc = f"{acc} {part}"
                    else:
                        break
                    k += 1
                    if acc == src:
                        matched_wrap = True
                        break
                if matched_wrap:
                    r_idx = k
                    b_idx += 1
                    continue
            break
        if r_idx == len(rows) and b_idx > start_idx:
            candidate = "\n".join(block_lines[start_idx:b_idx])
            if candidate.strip():
                return candidate
    return None


def _match_fenced_code_selection(entry_text: str, selected_strips: list[Any]) -> str | None:
    """If *selected_strips* lie strictly inside one fenced code block, return pristine code."""

    blocks = _extract_fenced_code_blocks(entry_text)
    if not blocks or not selected_strips:
        return None
    has_code_chrome = any(
        (segment.style is not None and segment.style.bgcolor is not None)
        or any(ch in segment.text for ch in "│┃▎▍▌▏")
        for strip in selected_strips
        for segment in strip
        if segment.text.strip()
    )
    raw_lines = [strip.text.rstrip() for strip in selected_strips]
    while raw_lines and not raw_lines[0].strip(" │┃▎▍▌▏╭╮╰╯─━"):
        raw_lines.pop(0)
    while raw_lines and not raw_lines[-1].strip(" │┃▎▍▌▏╭╮╰╯─━"):
        raw_lines.pop()
    if not raw_lines:
        return None
    prose = _non_code_prose_lines(entry_text)
    for block in blocks:
        block_lines = block.splitlines()
        if not block_lines:
            continue
        matched = _try_match_rows_to_block(raw_lines, block_lines)
        if matched is None and len(raw_lines) >= 2 and "copy" in raw_lines[0].lower():
            matched = _try_match_rows_to_block(raw_lines[1:], block_lines, anchor_start=True)
        if matched is not None and (
            has_code_chrome
            or not all(line.strip() in prose for line in matched.splitlines() if line.strip())
        ):
            return matched
    return None


def _command_insertion(invocation: str) -> str:
    """Turn a display invocation into editable composer text."""

    if invocation.startswith(("@", "$")):
        return invocation if invocation.endswith(" ") else f"{invocation} "
    if invocation.startswith("/model --global"):
        return "/model --global "
    if " [" in invocation:
        return invocation.split(" [", 1)[0] + " "
    return invocation


def _runs_on_selection(invocation: str) -> bool:
    """Mentions, skills and commands requiring input stay in the composer."""
    return (
        invocation.startswith("/")
        and not invocation.endswith(" ")
        and _command_insertion(invocation).strip() != "/attach"
    )


def _cursor_index(text: str, cursor_location: tuple[int, int] | None = None) -> int:
    if cursor_location is None:
        return len(text)
    row, col = cursor_location
    if row < 0:
        return 0
    lines = text.split("\n")
    if row >= len(lines):
        return len(text)
    line = lines[row]
    offset = sum(len(part) + 1 for part in lines[:row])
    return min(offset + min(max(col, 0), len(line)), len(text))


def _location_for_offset(text: str, offset: int) -> tuple[int, int]:
    prefix = text[: max(0, min(offset, len(text)))]
    lines = prefix.split("\n")
    return (len(lines) - 1, len(lines[-1]))


def _active_mention(text: str, cursor_location: tuple[int, int] | None = None) -> str | None:
    head = text[: _cursor_index(text, cursor_location)]
    match = re.search(r'(?<![\w/])@(?:"[^"\r\n]*"?|[A-Za-z0-9_./:-]*)$', head)
    return match.group(0) if match else None


def _replace_active_mention(
    text: str, insertion: str, cursor_location: tuple[int, int] | None = None
) -> tuple[str, tuple[int, int]]:
    pos = _cursor_index(text, cursor_location)
    head = text[:pos]
    tail = text[pos:]
    match = re.search(r'(?<![\w/])@(?:"[^"\r\n]*"?|[A-Za-z0-9_./:-]*)$', head)
    if match is None:
        prefix = f"{head.rstrip()} " if head.rstrip() else ""
        updated = f"{prefix}{insertion}{tail}"
        return updated, _location_for_offset(updated, len(prefix) + len(insertion))
    prefix = head[: match.start()]
    updated = f"{prefix}{insertion}{tail}"
    return updated, _location_for_offset(updated, len(prefix) + len(insertion))


def _active_skill(text: str, cursor_location: tuple[int, int] | None = None) -> str | None:
    head = text[: _cursor_index(text, cursor_location)]
    match = _ACTIVE_SKILL_RE.search(head)
    return f"${match.group(1)}" if match else None


def _replace_active_skill(
    text: str, insertion: str, cursor_location: tuple[int, int] | None = None
) -> tuple[str, tuple[int, int]]:
    pos = _cursor_index(text, cursor_location)
    head = text[:pos]
    tail = text[pos:]
    match = _ACTIVE_SKILL_RE.search(head)
    if match is None:
        prefix = f"{head.rstrip()} " if head.rstrip() else ""
        updated = f"{prefix}{insertion}{tail}"
        return updated, _location_for_offset(updated, len(prefix) + len(insertion))
    prefix = head[: match.start()]
    updated = f"{prefix}{insertion}{tail}"
    return updated, _location_for_offset(updated, len(prefix) + len(insertion))


def _relative_age(timestamp: float) -> str:
    seconds = max(0, int(time.time() - timestamp))
    if seconds < 60:
        return "just now"
    if seconds < 3600:
        return f"{seconds // 60}m ago"
    if seconds < 86_400:
        return f"{seconds // 3600}h ago"
    if seconds < 604_800:
        return f"{seconds // 86_400}d ago"
    return time.strftime("%Y-%m-%d", time.localtime(timestamp))


def _is_mock_object(value: Any) -> bool:
    return type(value).__module__.startswith("unittest.mock")


def _bool_attr(obj: Any, name: str) -> bool:
    value = getattr(obj, name, False)
    if _is_mock_object(value):
        return False
    return bool(value)


@dataclass(frozen=True)
class _MCPPresetFallback:
    key: str
    label: str
    description: str
    transport: str
    target: str
    env_var: str | None = None


_FALLBACK_MCP_PRESETS: tuple[_MCPPresetFallback, ...] = (
    _MCPPresetFallback(
        "context7",
        "Context7",
        "Up-to-date library & framework docs",
        "stdio",
        "npx -y @upstash/context7-mcp",
    ),
    _MCPPresetFallback(
        "playwright",
        "Playwright",
        "Browser automation & UI verification",
        "stdio",
        "npx -y @playwright/mcp@latest",
    ),
    _MCPPresetFallback(
        "filesystem",
        "Filesystem",
        "Scoped local directory access",
        "stdio",
        "npx -y @modelcontextprotocol/server-filesystem .",
    ),
    _MCPPresetFallback(
        "fetch",
        "Fetch",
        "Web page & Markdown fetcher",
        "stdio",
        "uvx mcp-server-fetch",
    ),
    _MCPPresetFallback(
        "memory",
        "Memory",
        "Persistent knowledge graph memory",
        "stdio",
        "npx -y @modelcontextprotocol/server-memory",
    ),
    _MCPPresetFallback(
        "sequential-thinking",
        "Sequential Thinking",
        "Structured multi-step problem decomposition",
        "stdio",
        "npx -y @modelcontextprotocol/server-sequential-thinking",
    ),
    _MCPPresetFallback(
        "github",
        "GitHub",
        "Issues, PRs, code search & actions",
        "stdio",
        "npx -y @modelcontextprotocol/server-github",
        "GITHUB_PERSONAL_ACCESS_TOKEN",
    ),
    _MCPPresetFallback(
        "postgres",
        "PostgreSQL",
        "Read-only SQL schema & query inspection",
        "stdio",
        "npx -y @modelcontextprotocol/server-postgres",
        "POSTGRES_URL",
    ),
    _MCPPresetFallback(
        "brave-search",
        "Brave Search",
        "Web & documentation search API",
        "stdio",
        "npx -y @modelcontextprotocol/server-brave-search",
        "BRAVE_API_KEY",
    ),
    _MCPPresetFallback(
        "linear",
        "Linear",
        "Issues, cycles, and project tracking",
        "http",
        "https://mcp.linear.app/mcp",
    ),
    _MCPPresetFallback(
        "sentry",
        "Sentry",
        "Production errors, stacktraces & releases",
        "http",
        "https://mcp.sentry.dev/mcp",
    ),
    _MCPPresetFallback(
        "cloudflare-docs",
        "Cloudflare Docs",
        "Workers, R2, D1 & platform documentation",
        "http",
        "https://docs.mcp.cloudflare.com/mcp",
    ),
)


def _resolve_mcp_presets(host: Any) -> list[Any]:
    getter = getattr(host, "list_mcp_presets", None)
    if callable(getter):
        with contextlib.suppress(Exception):
            raw = getter()
            if isinstance(raw, (list, tuple)) and raw and all(
                not _is_mock_object(item)
                and isinstance(getattr(item, "key", getattr(item, "name", None)), str)
                for item in raw
            ):
                return list(raw)
    with contextlib.suppress(ImportError, AttributeError):
        from noah_code import mcp_setup as _mcp_mod

        fn = getattr(_mcp_mod, "list_mcp_presets", None)
        if callable(fn):
            items = list(fn() or ())
            if items:
                return items
        const_items = getattr(_mcp_mod, "MCP_PRESETS", None)
        if isinstance(const_items, (list, tuple)) and const_items:
            return list(const_items)
    return list(_FALLBACK_MCP_PRESETS)


def _build_base_commands(custom: Any) -> list[CommandSuggestion]:
    custom_map = custom if isinstance(custom, dict) else None
    suggestions = list(all_command_suggestions(custom_map))
    has_resume = any(
        (parse_slash(item.invocation) or ("", ""))[0] == "resume"
        for item in suggestions
    )
    if not has_resume:
        resume_suggestion = CommandSuggestion(
            "/resume",
            "Pick up right where you left off from the last 3 chats in this repo",
            "Session",
        )
        insert_at = next(
            (
                idx + 1
                for idx, item in enumerate(suggestions)
                if (parse_slash(item.invocation) or ("", ""))[0] == "continue"
            ),
            len(suggestions),
        )
        suggestions.insert(insert_at, resume_suggestion)
    return suggestions


class TranscriptFindInput(Input):
    """Inline find field with Enter/Shift+Enter match stepping and Esc close."""

    async def _on_key(self, event: events.Key) -> None:
        app = self.app
        if event.key == "escape":
            event.stop()
            event.prevent_default()
            app.close_transcript_find()  # type: ignore[attr-defined]
            return
        if event.key in {"enter", "down"}:
            event.stop()
            event.prevent_default()
            app.step_transcript_find(1)  # type: ignore[attr-defined]
            return
        if event.key in {"shift+enter", "up"}:
            event.stop()
            event.prevent_default()
            app.step_transcript_find(-1)  # type: ignore[attr-defined]
            return
        await super()._on_key(event)


class ComposerTextArea(TextArea):
    """Composer with send/newline behavior and inline suggestion navigation."""

    BINDINGS = [
        Binding("ctrl+a", "select_all", "Select all", show=False),
        Binding("ctrl+e", "app.edit_prompt_external", "Editor", show=False),
        Binding("ctrl+home", "cursor_document(False)", show=False),
        Binding("ctrl+end", "cursor_document(True)", show=False),
        Binding("ctrl+shift+home", "cursor_document(False, True)", show=False),
        Binding("ctrl+shift+end", "cursor_document(True, True)", show=False),
        Binding("f6", "app.notice_details", show=False),
        Binding("f7", "app.context_visibility", show=False),
    ]

    _cursor_from_load: bool = False
    _loading_text: bool = False

    def load_text(self, text: str) -> None:
        self._loading_text = True
        try:
            self._cursor_from_load = bool(text)
            super().load_text(text)
        finally:
            self._loading_text = False

    def move_cursor(
        self,
        location: tuple[int, int],
        select: bool = False,
        center: bool = False,
        record_width: bool = True,
    ) -> None:
        was_from_load = self._cursor_from_load
        if not self._loading_text:
            self._cursor_from_load = False
        super().move_cursor(
            location, select=select, center=center, record_width=record_width
        )
        if was_from_load and not self._loading_text and self.is_mounted:
            self.post_message(self.SelectionChanged(self.selection, self))

    def _watch_selection(
        self, previous_selection: DocumentSelection, selection: DocumentSelection
    ) -> None:
        if not self._loading_text:
            self._cursor_from_load = False
        super()._watch_selection(previous_selection, selection)

    def action_cursor_document(self, end: bool, select: bool = False) -> None:
        self.move_cursor(self.document.end if end else (0, 0), select=select)

    def scroll_cursor_visible(self, center: bool = False, animate: bool = False) -> Offset:
        # Textual 8.2 refreshes scrollbars before restoring an undo/redo selection.
        # Wait for that selection update if its old cursor is outside the new text.
        if self.cursor_location != self.clamp_visitable(self.cursor_location):
            return Offset(0, 0)
        return super().scroll_cursor_visible(center=center, animate=animate)

    class Submitted(Message):
        def __init__(self, text_area: ComposerTextArea) -> None:
            super().__init__()
            self.text_area = text_area

        @property
        def control(self) -> ComposerTextArea:
            return self.text_area

    async def _on_key(self, event: events.Key) -> None:
        app = self.app
        leader = getattr(app, "_leader_keys", None)
        leader_handler = getattr(app, "_handle_leader_key", None)
        if (
            leader is not None
            and callable(leader_handler)
            and not isinstance(app.screen, ModalScreen)
            and (leader.is_pending or (event.key == leader.leader_key and self.selection.is_empty))
            and leader_handler(event)
        ):
            return
        suggestions_open = bool(getattr(app, "suggestions_open", False))
        if not suggestions_open and event.key == "ctrl+k" and not self.text:
            palette_fn = getattr(app, "action_palette", None)
            if callable(palette_fn):
                event.stop()
                event.prevent_default()
                palette_fn()
                return
        if suggestions_open and event.key in {"up", "down"}:
            event.stop()
            event.prevent_default()
            app.move_suggestion(-1 if event.key == "up" else 1)  # type: ignore[attr-defined]
            return
        if suggestions_open and event.key == "tab":
            event.stop()
            event.prevent_default()
            app.accept_suggestion()  # type: ignore[attr-defined]
            return
        if suggestions_open and event.key == "enter":
            event.stop()
            event.prevent_default()
            app.accept_suggestion(submit=True)  # type: ignore[attr-defined]
            return
        if suggestions_open and event.key == "escape":
            event.stop()
            event.prevent_default()
            app.close_suggestions()  # type: ignore[attr-defined]
            return
        if (
            not suggestions_open
            and self.selection.is_empty
            and event.key == "up"
            and self.cursor_location[0] == 0
        ):
            cycle = getattr(app, "cycle_composer_history", None)
            if callable(cycle) and cycle(-1):
                event.stop()
                event.prevent_default()
                return
        if (
            not suggestions_open
            and self.selection.is_empty
            and event.key == "down"
            and getattr(app, "_history_index", None) is not None
            and self.cursor_location[0] == self.document.line_count - 1
        ):
            cycle = getattr(app, "cycle_composer_history", None)
            if callable(cycle) and cycle(1):
                event.stop()
                event.prevent_default()
                return
        if event.key in {"tab", "shift+tab"}:
            event.stop()
            event.prevent_default()
            (app.action_focus_next if event.key == "tab" else app.action_focus_previous)()
            return
        if event.key == "enter":
            event.stop()
            event.prevent_default()
            self.post_message(self.Submitted(self))
            return
        if event.key in {"shift+enter", "ctrl+j"}:
            event.stop()
            event.prevent_default()
            self.replace("\n", *self.selection, maintain_selection_offset=False)
            return
        await super()._on_key(event)

    async def _on_paste(self, event: events.Paste) -> None:
        raw_text = event.text or ""
        pasted = raw_text.strip()
        if pasted and "\n" not in pasted:
            raw = pasted[1:-1] if pasted[0] in {"'", '"'} and pasted[-1] == pasted[0] else pasted
            path = Path(raw).expanduser()
            if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"}:
                root = Path(self.app.host.workspace.root).resolve()  # type: ignore[attr-defined]
                resolved = _resolve(root, raw)
                if resolved is not None:
                    event.stop()
                    event.prevent_default()
                    try:
                        rel = resolved.relative_to(root).as_posix()
                    except ValueError:
                        rel = str(resolved)
                    mention = mention_text(rel)
                    self.replace(f"{mention} ", *self.selection, maintain_selection_offset=False)
                    return
        paste_chips = getattr(self.app, "_paste_chips", None)
        if isinstance(paste_chips, PasteChipManager) and paste_chips.should_collapse(raw_text):
            collapsed, chip = paste_chips.collapse_paste(raw_text)
            if chip is not None:
                event.stop()
                event.prevent_default()
                self.replace(collapsed, *self.selection, maintain_selection_offset=False)
                update_ctx = getattr(self.app, "_update_input_context", None)
                if callable(update_ctx):
                    update_ctx()
                show_notice = getattr(self.app, "_show_notice", None)
                if callable(show_notice):
                    show_notice(
                        f"Collapsed paste into {chip.token} (expands on submit)",
                        temporary=True,
                    )
                return
        await super()._on_paste(event)


class TextualUI:
    """HostUI adapter with a coalesced, thread-safe event queue."""

    def __init__(self) -> None:
        self._app: NoahCodeApp | None = None
        self._status = ""
        self._busy = False
        self._events: deque[HostEvent] = deque()
        self._event_pending = False
        self._lock = threading.Lock()

    def bind_app(self, app: NoahCodeApp) -> None:
        self._app = app
        with self._lock:
            pending = self._event_pending
        if pending:
            app.post_message(HostEventsReady())

    def set_status(self, text: str) -> None:
        if text == self._status:
            return
        self._status = text
        if self._app is not None:
            self._app.post_message(UIStateChanged())

    def set_busy(self, busy: bool) -> None:
        if busy == self._busy:
            return
        self._busy = busy
        if self._app is not None:
            self._app.post_message(UIStateChanged())

    @property
    def busy(self) -> bool:
        return self._busy

    def render(self, event: HostEvent) -> None:
        should_post = False
        with self._lock:
            self._events.append(event)
            if not self._event_pending:
                self._event_pending = True
                should_post = True
        if should_post and self._app is not None:
            self._app.post_message(HostEventsReady())

    def drain_events(self) -> list[HostEvent]:
        with self._lock:
            events = list(self._events)
            self._events.clear()
            self._event_pending = False
        return events

    async def ask_approval(self, request: ApprovalRequest) -> ApprovalChoice:
        if self._app is None:
            return ApprovalChoice.REJECT
        return await self._app.request_approval(request)

    async def ask_questions(self, prompts: list[QuestionPrompt]) -> QuestionAnswer:
        if self._app is None:
            return QuestionAnswer(selections=[], custom="")
        return await self._app.request_questions(prompts)

    async def prompt(self, status: str) -> str | None:
        self.set_status(status)
        return None


class NoahCodeApp(App[None]):
    """Fast, keyboard-first coding interface."""

    TITLE = "Noah Code"
    CSS_PATH = "textual.css"
    ENABLE_COMMAND_PALETTE = False

    BINDINGS = [
        Binding("ctrl+q", "quit_app", "Quit", show=True),
        Binding("ctrl+c", "cancel_or_quit", "Stop", show=True, priority=True),
        Binding("super+a", "select_focused_text", "Select all", show=False, priority=True),
        Binding("super+c,ctrl+shift+c", "copy_selection", "Copy", show=True, priority=True),
        Binding("ctrl+v,super+v", "paste_clipboard", "Paste", show=False, priority=True),
        Binding("ctrl+p", "palette", "Commands", show=True),
        Binding("ctrl+k", "palette", "Commands", show=False),
        Binding("ctrl+g", "skills", "Skills", show=True),
        Binding("ctrl+l", "model_setup", "Model", show=True),
        Binding("ctrl+o", "sessions", "Sessions", show=True),
        Binding("ctrl+r", "prompt_history", "Recall", show=True),
        Binding("ctrl+n", "new_session", "New", show=True),
        Binding("ctrl+t", "toggle_activity_output", "Tool output", show=False),
        Binding("alt+up", "recall_queued_prompt", "Recall queued", show=False),
        Binding("alt+e", "reasoning_setup", "Reasoning", show=False),
        Binding("alt+v", "cycle_reasoning", "Cycle reasoning", show=False),
        Binding("ctrl+b", "toggle_mode", "Build/Plan", show=True),
        Binding("ctrl+e", "edit_prompt_external", "Editor", show=False),
        Binding("ctrl+f", "find_in_transcript", "Find", show=False, priority=True),
        Binding("alt+c", "copy_latest_code", "Copy code", show=False),
        Binding("alt+i", "work_ledger", "Inspect", show=False),
        Binding("alt+enter", "expand_composer", "Expand prompt", show=False),
        Binding("alt+z", "restore_draft", "Restore draft", show=False),
        Binding("ctrl+d", "review_changes", "Review", show=True, priority=True),
        Binding("f1", "show_help", "Help", show=True),
        Binding("f2", "activity_history", "Timeline", show=True),
        Binding("f3", "conversation_history", "History", show=True),
        Binding("f4", "work_ledger", "Work", show=True),
        Binding("f5", "queue_manager", "Queue", show=True),
        Binding("f6", "notice_details", "Details", show=True),
        Binding("f7", "context_visibility", "Context", show=True),
        Binding("f8", "toggle_context_rail", "Sidebar", show=True),
        Binding("f9", "team_setup", "Team", show=True),
        Binding("shift+f7", "focus_context_rail", "Context rail", show=False),
        Binding("ctrl+]", "scroll_live", "Latest", show=False),
        Binding("question_mark", "show_help", "Help", show=False),
    ]

    def __init__(
        self,
        host: AgentHost,
        ui: TextualUI,
        *,
        onboarding_required: bool = False,
        permission_setup_required: bool = False,
    ) -> None:
        self.host = host
        self.ui = ui
        self._theme_name = host.config.ui.theme
        super().__init__()
        self._turn_task: asyncio.Task[None] | None = None
        self._agent_ready = host._agent is not None
        self._onboarding_required = onboarding_required
        self._auto_provider_applied = False
        self._permission_setup_required = permission_setup_required
        self._permission_setup_open = False
        self._session_has_prompt = False
        self._pre_prompt_status = (
            "Choose a permission mode to finish setup"
            if permission_setup_required
            else "Choose a model to finish setup" if onboarding_required else ""
        )
        self._pending_submit: str | None = None
        self._session_id = host.meta.session_id if host.meta else None
        self._interrupt_count = 0
        self._header_text = ""
        self._rail_text: Text | str = ""
        self._rail_dirty = True
        self._sidebar_preference: bool | None = None
        self._rail_has_work = False
        self._sidebar_width = 0
        self._repository_snapshot: RepositorySnapshot | None = None
        self._repository_status_loaded = False
        self._repository_refreshed_at = 0.0
        self._agent_state = (
            AgentDisplayState.SETUP_REQUIRED
            if onboarding_required or permission_setup_required
            else AgentDisplayState.READY
        )
        self._state_detail = ""
        self._loader_index = 0
        self._loader_timer: Timer | None = None
        self._status_timer: Timer | None = None
        self._working_loader_signature: str | None = None
        self._working_status_signature: tuple[object, ...] | None = None
        self._working_banner_visible = False
        self._activity_title_signature: tuple[str, ...] | None = None
        self._stream_timer: Timer | None = None
        self._notice_timer: Timer | None = None
        self._leader_timeout_timer: Timer | None = None
        self._transcript_resize_timer: Timer | None = None
        self._last_notice_title = "Notice"
        self._last_notice_detail = ""
        self._notice_queue: deque[tuple[str, str, bool, str | None]] = deque(maxlen=8)
        self._active_notice: tuple[str, str, bool, str | None] | None = None
        self._leader_keys = LeaderKeyController(
            user_overrides=effective_keybind_overrides(host.config),
        )
        self._paste_chips = PasteChipManager()
        self._prompt_stash = PromptStashStore(Path(host.workspace.root))
        self._native_clipboard_task: asyncio.Task[None] | None = None
        self._pending_native_clipboard: str | None = None
        self._available_update: UpdateStatus | None = None
        self._update_dialog_shown = False
        self._pending_update_modal: UpdateStatus | None = None
        self.restart_requested = False
        self._stream_fragments: list[tuple[str, str]] = []
        self._model_preview = ""
        self._model_reasoning_preview = ""
        self._model_tool_progress = ""
        self._model_thinking_chars = 0
        self._model_call_id = ""
        self._model_preview_timer: Timer | None = None
        self._model_preview_dirty = False
        self._cached_plan_stat: tuple[int, int] | None = None
        self._cached_plan_text = ""
        self._activities: dict[str, ActivityRecord] = {}
        self._subagent_roster: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._subagent_logged_queued: set[str] = set()
        self._activity_seq = itertools.count(1)
        self._activity_history: deque[ActivityRecord] = deque(maxlen=MAX_ACTIVITY_HISTORY)
        self._timeline_history: deque[ActivityRecord] = deque(maxlen=MAX_TIMELINE_HISTORY)
        self._thinking_timeline: ActivityRecord | None = None
        self._active_activity_id: str | None = None
        self._last_thought: str = ""
        self._transcript_entries: list[TranscriptEntry] = []
        self._transcript_event_ids: set[str] = set()
        # Visual row counts parallel to _transcript_entries; together they map
        # a mouse selection's line range back to pristine entry text.
        self._transcript_line_counts: list[int] = []
        self._row_count_cache: OrderedDict[tuple[object, ...], int] = OrderedDict()
        self._conversation_width = 0
        self._recent_mouse_selection: tuple[float, str] | None = None
        self._unread_count = 0
        self._activity_unread_lines = 0
        self._activity_expanded = False
        self._checkpoint_pending = False
        self._follow_batch: bool | None = None
        self._suggestion_matches: list[CommandSuggestion | MenuItem] = []
        self._suggestion_index = 0
        self._active_suggestion_query = ""
        self._skip_suggestion_text: str | None = None
        self._base_commands = _build_base_commands(host._custom_commands)
        self._recent_commands: deque[str] = deque(maxlen=8)
        self._recent_touched_files: deque[str] = deque(maxlen=24)
        self._cached_workspace_symbols: list[WorkspaceSymbol] = []
        self._workspace_symbols_refreshed_at = 0.0
        self._config_commands: list[CommandSuggestion] | None = None
        self._composer_rows = 3
        self._composer_expanded = False
        self._layout_width = 0
        self._layout_height = 0
        self._turn_started_at: float | None = None
        self._welcome_signature: object = None
        self._composer_drafts: list[str] = []
        self._history_index: int | None = None
        self._history_stash = ""
        self._history_prompts: list[str] = []
        self._history_applied_text: str | None = None
        self._find_matches: list[int] = []
        self._find_index = -1
        self._find_query = ""
        self._input_context_signature: object = None
        self._app_mounted = False
        host.on_session_changed = lambda _meta: self.call_later(self._session_changed)

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        if action == "find_in_transcript" and isinstance(self.screen, ModalScreen):
            return False
        return super().check_action(action, parameters)

    @property
    def suggestions_open(self) -> bool:
        return bool(self._suggestion_matches)

    @property
    def theme_palette(self) -> ThemePalette:
        return get_theme(self._theme_name)

    def get_css_variables(self) -> dict[str, str]:
        variables = super().get_css_variables()
        variables.update(get_theme(self._theme_name).css_variables())
        return variables

    def compose(self) -> ComposeResult:
        yield ActionStatic("", id="header")
        yield Static("", id="notice-banner", markup=False)
        with Horizontal(id="workspace-layout"):
            with Vertical(id="primary-pane"):
                yield ActionStatic(
                    _welcome_renderable(self.theme_palette),
                    id="welcome",
                )
                with Horizontal(id="transcript-find-bar"):
                    yield TranscriptFindInput(
                        placeholder="Find in transcript… (Enter next · Shift+Enter prev · Esc close)",
                        id="transcript-find-input",
                    )
                    yield Static("", id="transcript-find-count", markup=False)
                yield SelectableRichLog(
                    id="conversation",
                    markup=False,
                    highlight=False,
                    wrap=True,
                    auto_scroll=False,
                    min_width=0,
                    max_lines=MAX_TRANSCRIPT_LINES,
                )
                yield ActionStatic("", id="model-stream-preview", markup=False)
                yield ActionStatic("", id="subagent-strip", markup=False)
                with Horizontal(id="working-banner"):
                    yield Static("", id="working-loader")
                    yield Static("", id="working-status")
                with Vertical(id="live-activity"):
                    yield ActionStatic("", id="activity-title")
                    yield SelectableRichLog(
                        id="activity-output",
                        markup=False,
                        highlight=False,
                        wrap=True,
                        auto_scroll=True,
                        min_width=0,
                        max_lines=500,
                    )
            with VerticalScroll(id="context-rail"):
                yield ActionStatic("", id="context-rail-content")
        yield CommandSuggestions("", id="command-suggestions")
        yield ActionStatic("", id="input-context", markup=False)
        yield ComposerTextArea(
            id="composer",
            language=None,
            soft_wrap=True,
            placeholder=_IDLE_COMPOSER_PLACEHOLDER,
        )
        yield ActionStatic(
            "Enter send · / commands · Ctrl+D review · F1 help",
            id="context-hint",
        )

    def _is_remote_host(self) -> bool:
        return _bool_attr(self.host, "is_remote")

    def _host_is_busy(self) -> bool:
        return _bool_attr(self.host, "is_busy")

    def on_mount(self) -> None:
        self._app_mounted = True
        self.ui.bind_app(self)
        self.query_one("#conversation", RichLog).anchor()
        self.query_one("#activity-output", RichLog).anchor()
        self._apply_layout(self.size.width, self.size.height)
        composer = self.query_one("#composer", ComposerTextArea)
        for theme in TEXT_AREA_THEMES:
            composer.register_theme(theme)
        initial_palette = self.theme_palette
        self.theme = "textual-light" if initial_palette.is_light else "textual-dark"
        composer.register_theme(_text_area_theme(initial_palette))
        composer.theme = initial_palette.name
        composer.focus()
        self._schedule_workspace_index_refresh()
        self._loader_timer = self.set_interval(
            BUSY_REFRESH_SECONDS,
            self._advance_working_loader,
            pause=not self._animation_active(),
        )
        self._status_timer = self.set_interval(
            STATUS_REFRESH_SECONDS,
            self._refresh_working_status,
            pause=not self._working_state_visible(),
        )
        self.update_chrome(force=True)
        self.screen_change_signal.subscribe(self, self._on_screen_changed)
        self._refresh_repository_snapshot()
        self._check_update_notice()
        if self._permission_setup_required:
            self._set_agent_state(AgentDisplayState.SETUP_REQUIRED)
            self.call_after_refresh(self.action_permission_setup)
        elif self._onboarding_required:
            self._set_agent_state(AgentDisplayState.SETUP_REQUIRED)
            self.call_after_refresh(self.action_onboarding)
        elif self._agent_ready:
            if self._host_is_busy():
                self.ui.set_busy(True)
                self._set_agent_state(AgentDisplayState.RUNNING)
                self._sync_status_timers()
                self.update_chrome(force=True)
            self._load_recent_history()
            if getattr(self.host, "_open_resume_on_start", False) is True:
                host_any: Any = self.host
                host_any._open_resume_on_start = False
                self.call_after_refresh(self.action_resume_session)
        else:
            self._set_agent_state(AgentDisplayState.STARTING)
            self._pre_prompt_status = "Starting Noah…"
            self.ui.set_busy(True)
            self._start_host()

    def on_unmount(self) -> None:
        """Stop UI timers before the widget tree is dismantled."""

        self._app_mounted = False
        for timer in (
            self._loader_timer,
            self._status_timer,
            self._stream_timer,
            self._model_preview_timer,
            self._notice_timer,
            self._leader_timeout_timer,
            self._transcript_resize_timer,
        ):
            if timer is not None:
                timer.stop()
        self._loader_timer = None
        self._status_timer = None
        self._stream_timer = None
        self._model_preview_timer = None
        self._notice_timer = None
        self._leader_timeout_timer = None
        self._transcript_resize_timer = None
        self._stream_fragments.clear()

    def _schedule_workspace_index_refresh(self, *, force: bool = False) -> None:
        root = Path(self.host.workspace.root)

        def _on_ready(_snap: Any) -> None:
            self.call_later(self._refresh_open_mention_suggestions)

        schedule_workspace_index_refresh(
            root,
            force=force,
            on_ready=_on_ready,
        )

    def _refresh_open_mention_suggestions(self) -> None:
        if not self._app_mounted:
            return
        with contextlib.suppress(Exception):
            composer = self.query_one("#composer", ComposerTextArea)
            cursor = self._effective_composer_cursor(composer)
            if _active_mention(composer.text, cursor) is not None:
                self._update_command_suggestions(composer.text, cursor)

    def _clear_leader_timeout(self) -> None:
        if self._leader_timeout_timer is not None:
            self._leader_timeout_timer.stop()
            self._leader_timeout_timer = None

    def _on_leader_timeout(self) -> None:
        self._leader_timeout_timer = None
        if self._leader_keys.check_timeout() or self._leader_keys.cancel():
            self.update_chrome(force=True)

    def _handle_leader_key(self, event: events.Key) -> bool:
        if isinstance(self.screen, ModalScreen):
            return False
        result = self._leader_keys.handle_key(event.key, event.character)
        if not result.consumed:
            return False
        event.stop()
        event.prevent_default()
        self._clear_leader_timeout()
        if result.status == "armed":
            if self._leader_keys.timeout_seconds > 0:
                self._leader_timeout_timer = self.set_timer(
                    self._leader_keys.timeout_seconds,
                    self._on_leader_timeout,
                )
            self._update_context_hint(
                self._leader_keys.pending_hint(max_width=max(20, self.size.width - 8))
            )
            return True
        if result.status == "cancelled":
            self.update_chrome(force=True)
            return True
        if result.status == "unknown":
            self.update_chrome(force=True)
            self._show_notice(result.hint or "Unknown leader chord", temporary=True)
            return True
        if result.status == "dispatched" and result.action:
            self.update_chrome(force=True)
            self._dispatch_leader_action(result.action)
            return True
        return True

    def on_key(self, event: events.Key) -> None:
        if isinstance(self.screen, ModalScreen):
            return
        focused = self.focused
        if (
            isinstance(focused, TextArea)
            and not focused.selection.is_empty
            and not self._leader_keys.is_pending
            and event.key == self._leader_keys.leader_key
        ):
            return
        self._handle_leader_key(event)

    def _dispatch_leader_action(self, action: str) -> None:
        dispatch_map: dict[str, str] = {
            "models": "action_model_setup",
            "themes": "action_theme_setup",
            "diff": "action_review_changes",
            "sessions": "action_sessions",
            "timeline": "action_message_timeline",
            "fork": "action_fork_session",
            "undo": "action_confirm_undo",
            "export": "action_export_session",
            "palette": "action_palette",
            "new_session": "action_new_session",
            "cycle_reasoning": "action_cycle_reasoning",
            "toggle_sidebar": "action_toggle_context_rail",
            "work_ledger": "action_work_ledger",
            "activity": "action_activity_history",
            "queue": "action_queue_manager",
            "help": "action_show_help",
        }
        method_name = dispatch_map.get(action, f"action_{action}")
        method = getattr(self, method_name, None)
        if callable(method):
            method()
        else:
            self._show_notice(f"Unbound leader action: {action}", temporary=True)

    def apply_theme(self, name: str) -> None:
        """Apply a Noah palette (built-in, ``auto``, or custom JSON) immediately."""

        normalized = name.strip().lower() or "atom-one-dark"
        palette = get_theme(normalized)
        logical_name = AUTO_THEME_NAME if normalized == AUTO_THEME_NAME else palette.name
        self._theme_name = logical_name
        self.host.config.ui.theme = logical_name
        self.theme = "textual-light" if palette.is_light else "textual-dark"
        composer = self.query_one("#composer", ComposerTextArea)
        composer.register_theme(_text_area_theme(palette))
        composer.theme = palette.name
        self.refresh_css(animate=False)
        self._refresh_welcome(force=True)
        self._rerender_transcript()
        if self._has_stream_preview_content():
            self._render_model_stream_preview()
        subagent_strip = self.query_one_optional("#subagent-strip", Static)
        if subagent_strip is not None:
            subagent_strip.styles.background = palette.surface
            subagent_strip.styles.border_left = ("tall", palette.accent)
        self._update_subagent_strip()
        self._working_loader_signature = None
        self._working_status_signature = None
        self._activity_title_signature = None
        self.update_chrome(force=True)

    def _updates_fn(self, name: str) -> Any:
        local = globals().get(name)
        if local is not None and local is not _ORIGINAL_UPDATES_FUNCS.get(name):
            return local
        return getattr(_updates_module, name)

    def _is_busy_for_update_modal(self) -> bool:
        return bool(
            self.ui.busy
            or self._host_is_busy()
            or getattr(self, "_busy", False)
            or (self._turn_task is not None and not self._turn_task.done())
        )

    def _can_prompt_update_modal_now(self) -> bool:
        if not self._app_mounted:
            return False
        if isinstance(self.screen, ModalScreen):
            return False
        if self._onboarding_required or self._permission_setup_required:
            return False
        if getattr(self.host, "_open_resume_on_start", False) is True:
            return False
        return not self._is_busy_for_update_modal()

    def _on_screen_changed(self, _screen: Any) -> None:
        self._flush_pending_update_modal()

    def _focus_composer_safely(self) -> None:
        if not self._app_mounted:
            return
        with contextlib.suppress(Exception):
            self.query_one("#composer", ComposerTextArea).focus()

    def _apply_update_status(self, status: UpdateStatus) -> None:
        if not self._app_mounted:
            return
        self._available_update = status
        self._show_notice(
            f"Update available  {status.current} → {status.latest}  ·  run noah update, then restart",
            kind="update",
            temporary=True,
            detail=(
                f"Noah Code {status.latest} is available (current: {status.current}).\n\n"
                "Recommended: run `noah update`, then restart Noah Code.\n"
                "If this copy was installed with another package manager, upgrade the "
                "`noah-code` package with that manager instead."
            ),
        )
        self.update_chrome(force=True)
        self._maybe_prompt_update_dialog(status)

    def _maybe_prompt_update_dialog(self, status: UpdateStatus) -> None:
        if not self._app_mounted or self._update_dialog_shown:
            return
        try:
            if not status.available:
                return
        except UpdateError:
            return
        if self._updates_fn("is_update_dismissed")(status.latest):
            return
        if not self._can_prompt_update_modal_now():
            self._pending_update_modal = status
            return
        self._pending_update_modal = None
        self._update_dialog_shown = True
        self._open_update_modal(status, auto_prompt=True)

    def _flush_pending_update_modal(self) -> None:
        status = self._pending_update_modal
        if status is None:
            return
        if not self._app_mounted or self._update_dialog_shown:
            self._pending_update_modal = None
            return
        if not self._can_prompt_update_modal_now():
            return
        if self._updates_fn("is_update_dismissed")(status.latest):
            self._pending_update_modal = None
            return
        self._pending_update_modal = None
        self._update_dialog_shown = True
        self._open_update_modal(status, auto_prompt=True)

    async def _present_update_modal(
        self,
        status: UpdateStatus,
        *,
        auto_prompt: bool = False,
    ) -> None:
        if not self._app_mounted:
            return
        describe_plan = self._updates_fn("describe_upgrade_plan")
        try:
            plan = await asyncio.to_thread(describe_plan)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            plan = UpgradePlan(
                method="pip",
                can_self_upgrade=False,
                command=upgrade_command_hint("pip"),
            )
        if not self._app_mounted:
            return
        if auto_prompt and not self._can_prompt_update_modal_now():
            self._update_dialog_shown = False
            self._pending_update_modal = status
            return
        if not auto_prompt and isinstance(self.screen, ModalScreen):
            return
        upgrade_fn = self._updates_fn("upgrade")
        modal = UpdateAvailableModal(
            status,
            plan,
            upgrade_runner=upgrade_fn,
        )
        self.push_screen(
            modal,
            callback=lambda result: self._handle_update_modal_result(status, result),
        )

    @work(exclusive=True, group="update-modal")
    async def _open_update_modal(
        self,
        status: UpdateStatus,
        *,
        auto_prompt: bool = False,
    ) -> None:
        await self._present_update_modal(status, auto_prompt=auto_prompt)

    def _handle_update_modal_result(self, status: UpdateStatus, result: str | None) -> None:
        if not self._app_mounted:
            return
        if result == "skip":
            with contextlib.suppress(OSError):
                self._updates_fn("dismiss_update_version")(status.latest)
            self._hide_notice()
            self._show_notice(
                f"Skipped v{status.latest} · run /update anytime",
                temporary=True,
            )
            self._focus_composer_safely()
            return
        if result == "restart":
            self._available_update = None
            self.restart_requested = True
            with contextlib.suppress(Exception):
                host_any: Any = self.host
                host_any._restart_after_exit = True
            if self._is_remote_host():
                self._detach_and_exit(return_code=0)
                return
            self.exit(return_code=0)
            return
        if result == "upgraded":
            self._available_update = None
            self._show_notice(
                f"Upgraded to v{status.latest} · restart Noah Code to load the new version",
                kind="info",
                temporary=False,
            )
            self.update_chrome(force=True)
            self._focus_composer_safely()
            return
        self._focus_composer_safely()

    @work(exclusive=True, group="update-check")
    async def action_update_noah(self) -> None:
        """Open the upgrade dialog if an update is known, or check for updates on demand."""

        if not self._app_mounted or isinstance(self.screen, ModalScreen):
            return
        if self._available_update is not None:
            self._pending_update_modal = None
            self._update_dialog_shown = True
            await self._present_update_modal(self._available_update, auto_prompt=False)
            return
        self._show_notice("Checking for Noah Code updates…", temporary=True)
        check_fn = self._updates_fn("check_for_update")
        timeout = float(getattr(self.host.config.updates, "check_timeout_seconds", 5.0) or 5.0)

        def _invoke_check() -> UpdateStatus:
            try:
                return cast(UpdateStatus, check_fn(timeout=timeout))
            except TypeError:
                return cast(UpdateStatus, check_fn())

        try:
            status = await asyncio.to_thread(_invoke_check)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            self._show_notice(f"Update check failed: {exc}", kind="error", temporary=True)
            return
        if not self._app_mounted:
            return
        try:
            is_available = status.available
        except UpdateError as exc:
            self._show_notice(f"Update check failed: {exc}", kind="error", temporary=True)
            return
        if is_available:
            self._available_update = status
            self._pending_update_modal = None
            self._update_dialog_shown = True
            self._show_notice(
                f"Update available  {status.current} → {status.latest}  ·  run noah update, then restart",
                kind="update",
                temporary=True,
                detail=(
                    f"Noah Code {status.latest} is available (current: {status.current}).\n\n"
                    "Recommended: run `noah update`, then restart Noah Code.\n"
                    "If this copy was installed with another package manager, upgrade the "
                    "`noah-code` package with that manager instead."
                ),
            )
            self.update_chrome(force=True)
            await self._present_update_modal(status, auto_prompt=False)
            return
        current_version = status.current or _updates_module.__version__
        self._show_notice(f"Noah Code v{current_version} is up to date", temporary=True)

    def _check_update_notice(self) -> None:
        def _on_update(status: UpdateStatus) -> None:
            if not self._app_mounted:
                return
            if getattr(self, "_thread_id", None) == threading.get_ident():
                self._apply_update_status(status)
                return
            with contextlib.suppress(Exception):
                self.call_from_thread(self._apply_update_status, status)

        if maybe_check_for_update is not _updates_module.maybe_check_for_update:
            def _patched_worker() -> None:
                try:
                    status = maybe_check_for_update(
                        interval_hours=self.host.config.updates.interval_hours,
                        timeout=self.host.config.updates.check_timeout_seconds,
                    )
                    if status is not None:
                        _on_update(status)
                except Exception:  # noqa: BLE001
                    return

            threading.Thread(
                target=_patched_worker,
                name="noah-update-check",
                daemon=True,
            ).start()
            return

        check_update_in_background(
            _on_update,
            interval_hours=self.host.config.updates.interval_hours,
            timeout=self.host.config.updates.check_timeout_seconds,
            config=self.host.config,
        )

    def _render_notice_banner(
        self,
        message: str,
        *,
        kind: str = "info",
        temporary: bool = False,
        detail: str | None = None,
    ) -> None:
        banner = self.query_one("#notice-banner", Static)
        self._active_notice = (message, kind, temporary, detail)
        self._last_notice_title = "Error details" if kind == "error" else "Notice details"
        self._last_notice_detail = detail or message
        compact = " ".join(message.split())
        queued_count = len(self._notice_queue)
        queue_tag = f"  (+{queued_count})" if queued_count > 0 else ""
        available = max(min(self.size.width - 18, 140), 40)
        expandable = (
            kind == "error"
            or "\n" in message
            or len(compact) > available
            or (detail is not None and detail != message)
            or queued_count > 0
        )
        suffix = f"{queue_tag}  · F6 details" if expandable else queue_tag
        if len(compact) + len(suffix) > available:
            tail = compact.rsplit(" · ", 1)[-1] if " · " in compact else ""
            if "open /model" in tail:
                tail = "open /model to retry"
            elif "/work" in compact:
                tail = "open /work"
            if tail and len(tail) + len(suffix) + 6 < available:
                head_limit = available - len(tail) - len(suffix) - 4
                compact = compact[:head_limit].rstrip() + f"… · {tail}"
            else:
                compact = compact[: max(available - len(suffix) - 1, 1)].rstrip() + "…"
        banner.remove_class("info", "update", "error")
        banner.add_class(kind)
        banner.update(compact + suffix, layout=False)
        banner.styles.display = "block"
        if self._notice_timer is not None:
            self._notice_timer.stop()
            self._notice_timer = None
        if temporary:
            self._notice_timer = self.set_timer(UPDATE_BANNER_SECONDS, self._advance_notice)

    def _show_notice(
        self,
        message: str,
        *,
        kind: str = "info",
        temporary: bool = False,
        detail: str | None = None,
    ) -> None:
        if (
            self._active_notice is not None
            and self._active_notice[0] != message
            and self.query_one("#notice-banner", Static).styles.display == "block"
            and self._active_notice not in self._notice_queue
        ):
            self._notice_queue.append(self._active_notice)
        self._render_notice_banner(
            message,
            kind=kind,
            temporary=temporary,
            detail=detail,
        )

    def _advance_notice(self) -> None:
        self._notice_timer = None
        if self._notice_queue:
            next_msg, next_kind, next_temp, next_detail = self._notice_queue.popleft()
            self._render_notice_banner(
                next_msg,
                kind=next_kind,
                temporary=next_temp,
                detail=next_detail,
            )
            return
        self._hide_notice()

    def _hide_notice(self) -> None:
        if self._notice_timer is not None:
            self._notice_timer.stop()
            self._notice_timer = None
        self._active_notice = None
        self._notice_queue.clear()
        with contextlib.suppress(Exception):
            self.query_one("#notice-banner", Static).styles.display = "none"

    def action_notice_details(self) -> None:
        if self._last_notice_detail:
            self.push_screen(
                NoticeDetailsScreen(self._last_notice_title, self._last_notice_detail)
            )

    @work(exclusive=True, group="startup")
    async def _start_host(self) -> None:
        """Warm the agent after the first frame instead of blocking launch."""

        if self._permission_setup_required:
            self.ui.set_busy(False)
            self.action_permission_setup()
            return
        await self._try_auto_select_ready_provider(start_after=False)
        try:
            await self.host.start()
        except Exception as exc:  # noqa: BLE001
            self._pending_submit = None
            self._set_agent_state(AgentDisplayState.ERROR, "Startup failed")
            from noah_code.sessions import SessionLockedError

            if isinstance(exc, SessionLockedError):
                owner = getattr(exc, "owner", "") or ""
                lock_msg = (
                    f"Session {exc.session_id[:8]} locked by {owner} · use /worktree create"
                    if owner
                    else str(exc)
                )
                self._pre_prompt_status = lock_msg
                self._show_notice(lock_msg, kind="error", detail=str(exc))
                return
            self._pre_prompt_status = "Startup failed · open /model to retry"
            self._show_notice(
                f"Agent could not start: {exc} · open /model to configure a provider and retry",
                kind="error",
            )
            if any(
                marker in str(exc).casefold()
                for marker in ("api key", "credential", "model", "provider")
            ):
                self._onboarding_required = True
                self.call_after_refresh(
                    lambda: self.action_onboarding(
                        "Provider or model configuration is missing"
                    )
                )
        else:
            self._agent_ready = True
            self._onboarding_required = False
            if self._host_is_busy():
                self.ui.set_busy(True)
                self._set_agent_state(AgentDisplayState.RUNNING)
            else:
                self._set_agent_state(AgentDisplayState.READY)
                self._pre_prompt_status = "Ready for your first prompt"
            self._base_commands = _build_base_commands(self.host._custom_commands)
            self._refresh_welcome(force=True)
            resume = getattr(self.host, "resume_interrupted_run", None)
            if callable(resume):
                self._turn_task = asyncio.current_task()
                if hasattr(self.host, "_active_turn"):
                    self.host._active_turn = self._turn_task
                self.ui.set_busy(True)
                try:
                    pending_resume = resume()
                    if inspect.isawaitable(pending_resume):
                        await pending_resume
                except asyncio.CancelledError:
                    self._reset_transient_turn_widgets(state="error")
                finally:
                    if getattr(self.host, "_active_turn", None) is self._turn_task:
                        self.host._active_turn = None
                    self._turn_task = None
                    if not self._host_is_busy():
                        self.ui.set_busy(False)
                        self._set_agent_state(AgentDisplayState.READY)
            if self._pending_submit:
                pending = self._pending_submit
                self._pending_submit = None
                self._run_turn(pending)
            elif getattr(self.host, "_open_resume_on_start", False) is True:
                host_any: Any = self.host
                host_any._open_resume_on_start = False
                self.call_after_refresh(self.action_resume_session)
        finally:
            if not self._host_is_busy():
                self.ui.set_busy(False)
            self.update_chrome(force=True)
            self.call_after_refresh(self._flush_pending_update_modal)

    def on_resize(self, event: events.Resize) -> None:
        self._apply_layout(event.size.width, event.size.height)

    def _apply_layout(self, width: int, height: int) -> None:
        self._layout_width = width
        self._layout_height = height
        with contextlib.suppress(Exception):
            self._sync_sidebar()
            self._resize_activity_output()
            self.screen.set_class(height <= COMPACT_MAX_ROWS, "compact")
            self.screen.set_class(width < 100, "narrow")
        self._resize_composer(
            self.query_one("#composer", ComposerTextArea).text if self._app_mounted else ""
        )
        if self._app_mounted:
            self.update_chrome(force=True)
            if self._conversation_width == 0:
                self.call_after_refresh(self._sync_conversation_width)
            else:
                if self._transcript_resize_timer is not None:
                    self._transcript_resize_timer.stop()
                self._transcript_resize_timer = self.set_timer(
                    RESIZE_DEBOUNCE_SECONDS, self._on_debounced_resize
                )
            if self._suggestion_matches:
                self.call_after_refresh(self._render_suggestions)

    def _sync_sidebar(self) -> None:
        """Leave launch uncluttered. Keep existing work and manual F8 choices visible."""
        conversation = self.query_one_optional("#conversation", SelectableRichLog)
        if conversation is None:
            return
        width = self._layout_width
        if self._sidebar_preference is None:
            show = (
                width >= WIDE_MIN_COLUMNS
                and self._layout_height >= 24
                and (self._rail_has_work or conversation.display)
            )
        else:
            show = self._sidebar_preference and width >= 100
        self._sidebar_width = 32 if show else 0
        conversation.screen.set_class(show, "wide")

    def _on_debounced_resize(self) -> None:
        self._transcript_resize_timer = None
        self.call_after_refresh(self._sync_conversation_width)

    def _sync_conversation_width(self) -> None:
        with contextlib.suppress(Exception):
            log = self.query_one("#conversation", SelectableRichLog)
            width = log.scrollable_content_region.width
            if width <= 0 or width == self._conversation_width:
                return
            was_uninitialized = self._conversation_width == 0
            self._conversation_width = width
            if self._transcript_entries and not was_uninitialized:
                self._rerender_transcript()

    def action_toggle_context_rail(self) -> None:
        if self.size.width < 100:
            self._show_notice("Sidebar needs 100 columns. F7 opens context details.")
            return
        self._sidebar_preference = not self.screen.has_class("wide")
        self._apply_layout(self.size.width, self.size.height)
        if not self.screen.has_class("wide"):
            self.query_one("#composer", ComposerTextArea).focus()

    def on_descendant_focus(self, event: events.DescendantFocus) -> None:
        if self._app_mounted:
            self.update_chrome()

    def _set_agent_state(self, state: AgentDisplayState, detail: str = "") -> None:
        """Set the semantic state and its display detail."""

        self._agent_state = state
        self._state_detail = _humanize_status_detail(detail)
        self._sync_status_timers()

    def _working_state_visible(self) -> bool:
        return (
            self.ui.busy
            or bool(self._active_activity_id and self._active_activity_id in self._activities)
            or bool(self._model_tool_progress)
            or self._agent_state in _STATUS_LANE_STATES
        )

    def _animation_active(self) -> bool:
        return (
            bool(self.host.config.ui.animations)
            and (
                self.ui.busy
                or bool(self._active_activity_id and self._active_activity_id in self._activities)
                or bool(self._model_tool_progress)
            )
            and self._agent_state in _ANIMATED_STATES
        )

    def _has_active_subagents(self) -> bool:
        return any(
            item.get("state") in {"queued", "running"}
            for item in self._subagent_roster.values()
        )

    def _sync_status_timers(self) -> None:
        if self._loader_timer is not None:
            (self._loader_timer.resume if self._animation_active() else self._loader_timer.pause)()
        if self._status_timer is not None:
            (
                self._status_timer.resume
                if self._working_state_visible() or self._has_active_subagents()
                else self._status_timer.pause
            )()

    def _advance_working_loader(self) -> None:
        if not self._animation_active():
            return
        self._loader_index = (self._loader_index + 1) % len(WORKING_COMET_FRAMES)
        # The 80 ms animation tick invalidates only this fixed-width widget.
        self._update_working_loader()

    def _refresh_working_status(self) -> None:
        """Refresh elapsed time at 1 Hz without touching the animated loader."""

        if self._has_active_subagents():
            self._update_subagent_strip()
        if not self._working_state_visible():
            return
        self._update_working_status()
        self._update_activity_title()
        if self.screen.has_class("wide") and time.monotonic() - self._repository_refreshed_at >= 5:
            self._refresh_repository_snapshot()

    def _update_subagent_strip(self) -> None:
        """Render the live multi-subagent coordination card above the working banner."""

        strip = self.query_one_optional("#subagent-strip", Static)
        if strip is None:
            return
        if not self._subagent_roster:
            strip.update("", layout=False)
            strip.styles.display = "none"
            return

        palette = self.theme_palette
        items = list(self._subagent_roster.values())
        running = sum(1 for item in items if item.get("state") in {"queued", "running"})
        done = sum(1 for item in items if item.get("state") == "completed")
        failed = sum(1 for item in items if item.get("state") == "failed")
        needs_input = sum(1 for item in items if item.get("state") == "needs_input")
        workflow = next(
            (str(item["workflow"]) for item in items if item.get("workflow")),
            "",
        )

        content = Text()
        content.append("⬡ SUBAGENTS", style=f"bold {palette.accent}")
        content.append(
            f" · {running} running",
            style=f"bold {palette.warning}" if running else palette.muted,
        )
        content.append(
            f" · {done} done",
            style=palette.success if done else palette.muted,
        )
        if needs_input:
            content.append(f" · {needs_input} input needed", style=palette.warning)
        if failed:
            content.append(f" · {failed} failed", style=palette.error)
        if workflow:
            content.append(f" · {workflow}", style=palette.accent)
        content.append("  ·  ", style=palette.muted)
        content.append(
            "F4 / Alt+I",
            style=Style(
                color=palette.accent,
                bgcolor=palette.raised,
                bold=True,
                underline=False,
                meta={"@click": "app.work_ledger"},
            ),
        )
        content.append(
            " inspect",
            style=Style(
                color=palette.text,
                underline=False,
                meta={"@click": "app.work_ledger"},
            ),
        )

        active_rows = [
            item for item in items if item.get("state") in {"queued", "running", "needs_input"}
        ]
        finished_rows = list(
            reversed(
                [
                    item
                    for item in items
                    if item.get("state") not in {"queued", "running", "needs_input"}
                ]
            )
        )
        ordered = active_rows + finished_rows
        shown = ordered[:5]
        extra = len(ordered) - len(shown)
        now = time.monotonic()

        for item in shown:
            state = str(item.get("state", "running"))
            if state in {"running", "queued"}:
                icon, icon_style = "●", f"bold {palette.warning}"
            elif state == "completed":
                icon, icon_style = "✓", f"bold {palette.success}"
            elif state == "needs_input":
                icon, icon_style = "!", f"bold {palette.warning}"
            elif state == "failed":
                icon, icon_style = "✗", f"bold {palette.error}"
            else:
                icon, icon_style = "○", palette.muted

            started_at = float(item.get("started_at", now) or now)
            finished_at = item.get("finished_at")
            raw_duration = float(item.get("duration", 0.0) or 0.0)
            if state in {"queued", "running"}:
                elapsed = max(raw_duration, now - started_at)
            elif raw_duration > 0:
                elapsed = raw_duration
            else:
                end_time = float(finished_at) if finished_at is not None else now
                elapsed = max(0.0, end_time - started_at)

            current_action = str(item.get("current_action", "") or "").strip()
            prompt_text = str(item.get("prompt", "") or "").strip()
            if state in {"running", "queued"}:
                if current_action:
                    detail_text = _truncate_middle(current_action, 42)
                elif prompt_text:
                    detail_text = _truncate_middle(prompt_text, 42)
                else:
                    detail_text = "Queued" if state == "queued" else "Starting…"
            elif state == "completed":
                detail_text = "Completed"
            elif state == "needs_input":
                detail_text = "Input needed"
            elif state == "failed":
                detail_text = "Failed"
            else:
                detail_text = "Cancelled"

            content.append("\n  ")
            content.append(icon, style=icon_style)
            content.append(f" {item.get('agent', 'agent')}", style=f"bold {palette.text}")
            if item.get("isolated"):
                content.append(" [worktree]", style=palette.accent)
            if item.get("phase"):
                content.append(f" ({item['phase']})", style=palette.muted)
            content.append(f"  {detail_text}", style=palette.text)
            step_count = int(item.get("step_count", 0) or 0)
            if step_count > 0:
                content.append(f" · step {step_count}", style=palette.muted)
            content.append(f" · {elapsed:.1f}s", style=palette.muted)

        if extra > 0:
            content.append("\n  ")
            content.append(
                f" +{extra} more in F4 ",
                style=Style(
                    color=palette.accent,
                    bgcolor=palette.raised,
                    bold=True,
                    underline=False,
                    meta={"@click": "app.work_ledger"},
                ),
            )

        strip.update(content, layout=False)
        strip.styles.display = "block"

    @work(exclusive=True, group="repository-status")
    async def _refresh_repository_snapshot(self) -> None:
        self._repository_refreshed_at = time.monotonic()
        root = Path(self.host.workspace.root)
        prev_sig = self._cached_plan_stat
        prev_text = self._cached_plan_text

        def _probe() -> tuple[RepositorySnapshot | None, tuple[int, int] | None, str]:
            snap = _read_repository_snapshot(root)
            p_sig, p_text = _read_plan_cached_state(root, prev_sig, prev_text)
            return snap, p_sig, p_text

        snapshot, plan_sig, plan_text = await asyncio.to_thread(_probe)
        was_loaded = self._repository_status_loaded
        self._repository_status_loaded = True
        if not was_loaded or snapshot != self._repository_snapshot:
            self._repository_snapshot = snapshot
            self._rail_dirty = True
        if plan_sig != self._cached_plan_stat or plan_text != self._cached_plan_text:
            self._cached_plan_stat = plan_sig
            self._cached_plan_text = plan_text
            self._rail_dirty = True
        self.update_chrome()

    def _todo_items_and_active(self) -> tuple[list[Any], str, Any]:
        """Safely fetch (todos, active_todo_id, todos_obj) from local or remote host."""

        if self.host._agent is None:
            return [], "", None
        todos_obj = getattr(self.host.agent, "todos", None)
        if todos_obj is None:
            return [], "", None
        todos: list[Any] = []
        with contextlib.suppress(Exception):
            candidate = todos_obj.list_todos()
            if isinstance(candidate, list):
                todos = candidate
        active_id = ""
        active_fn = getattr(todos_obj, "active", None)
        if callable(active_fn):
            with contextlib.suppress(Exception):
                active_todo = active_fn()
                if active_todo is not None:
                    active_id = str(getattr(active_todo, "id", "") or "")
        return todos, active_id, todos_obj

    def _active_todo_summary(self) -> tuple[str, str] | None:
        """Return ``('done/total', 'active title')`` for the unified live turn bar."""

        todos, active_id, todos_obj = self._todo_items_and_active()
        if not todos:
            return None
        total = len(todos)
        done = 0
        in_progress_todo: Any = None
        next_open_todo: Any = None
        blocked_todo: Any = None
        for todo in todos:
            eff = _todo_effective_status(todo, active_id=active_id, todos_obj=todos_obj)
            if eff == "done":
                done += 1
            elif eff == "in_progress":
                if in_progress_todo is None:
                    in_progress_todo = todo
            elif eff == "blocked":
                if blocked_todo is None:
                    blocked_todo = todo
            else:
                if next_open_todo is None:
                    next_open_todo = todo
        chosen = in_progress_todo or next_open_todo or blocked_todo
        if chosen is None:
            return None
        title = " ".join(str(getattr(chosen, "title", "Untitled") or "Untitled").split())
        view_width = self._layout_width or self.size.width
        title_limit = 22 if view_width < 100 else 36
        return f"{done}/{total}", _truncate_middle(title, title_limit)

    def _refresh_welcome(self, *, force: bool = False) -> None:
        """The header already shows the repo, branch, model and mode."""
        welcome = self.query_one_optional("#welcome", Static)
        if welcome is None or not welcome.display:
            return
        height = self._layout_height or self.size.height
        width = (self._layout_width or self.size.width) - (4 if height <= COMPACT_MAX_ROWS else 8)
        width -= self._sidebar_width
        compact = height <= COMPACT_MAX_ROWS
        palette = self.theme_palette
        signature = (palette.name, compact, width)
        if force or signature != self._welcome_signature:
            self._welcome_signature = signature
            welcome.update(_welcome_renderable(palette, compact=compact, width=width))

    def _update_working_banner(self) -> None:
        """Keep the unified animated turn bar visible throughout the entire active turn."""

        with contextlib.suppress(Exception):
            banner = self.query_one("#working-banner", Horizontal)
            if not self._working_state_visible():
                if self._working_banner_visible:
                    banner.styles.display = "none"
                    self._working_banner_visible = False
                self._working_loader_signature = None
                self._working_status_signature = None
                return
            self._update_working_status()
            self._update_working_loader()
            if not self._working_banner_visible:
                banner.styles.display = "block"
                self._working_banner_visible = True
            live = self.query_one_optional("#live-activity", Vertical)
            if live is not None and live.styles.display == "block":
                self._update_activity_title()

    def _working_status_content(self) -> tuple[str, str, str, tuple[str, str] | None, str]:
        label = _humanize_status_detail(self._state_detail) or _STATE_LABELS[self._agent_state].capitalize()
        elapsed = ""
        progress = ""
        record = self._activities.get(self._active_activity_id or "")
        if record is not None:
            label = record.label
            progress = self._activity_progress(record)
            seconds = int(record.duration)
            if seconds >= 1:
                elapsed = f"{seconds}s"
        elif self._turn_started_at is not None and self._agent_state in _ANIMATED_STATES:
            seconds = int(max(time.monotonic() - self._turn_started_at, 0.0))
            if seconds >= 1:
                elapsed = f"{seconds}s"
        todo_summary = self._active_todo_summary()
        thought = ""
        if self._agent_state in _ANIMATED_STATES:
            raw_thought = self._last_thought
            if not raw_thought and record is not None and record.thought:
                raw_thought = record.thought.splitlines()[-1]
            thought = " ".join(raw_thought.split())
            if len(thought) > 60:
                thought = thought[:57] + "…"
        return label, elapsed, progress, todo_summary, thought

    @staticmethod
    def _activity_progress(record: ActivityRecord) -> str:
        """Turn streamed line counts into concise, tool-aware progress."""

        if record.line_count <= 0:
            return ""
        subject = f"{record.label} {record.tool}".casefold()
        if any(word in subject for word in ("search", "grep", "find", "glob", "rg ")):
            noun = "result" if record.line_count == 1 else "results"
        elif any(word in subject for word in ("list", "files", "directory", "tree")):
            noun = "item" if record.line_count == 1 else "items"
        else:
            noun = "line" if record.line_count == 1 else "lines"
        return f"{record.line_count} {noun}"

    def _timeline_begin(
        self,
        label: str,
        kind: str,
        *,
        detail: str = "",
        thought: str = "",
    ) -> ActivityRecord:
        record = ActivityRecord(
            activity_id=f"timeline-{next(self._activity_seq)}",
            label=label,
            tool=kind,
            detail=detail,
            thought=thought,
        )
        self._timeline_history.append(record)
        return record

    @staticmethod
    def _timeline_finish(
        record: ActivityRecord | None,
        *,
        state: str = "complete",
        result: str = "",
    ) -> None:
        if record is None or record.finished_at is not None:
            return
        record.state = state
        record.result = result
        record.finished_at = time.monotonic()

    def _timeline_milestone(
        self,
        label: str,
        kind: str,
        *,
        state: str = "complete",
        detail: str = "",
    ) -> ActivityRecord:
        record = self._timeline_begin(label, kind, detail=detail)
        self._timeline_finish(record, state=state)
        return record

    def _begin_thinking_timeline(self) -> None:
        if self._thinking_timeline is None or self._thinking_timeline.finished_at is not None:
            self._thinking_timeline = self._timeline_begin("Thinking", "model")

    def _finish_thinking_timeline(self, *, state: str = "complete") -> None:
        self._timeline_finish(self._thinking_timeline, state=state)
        self._thinking_timeline = None

    def _update_working_status(self) -> None:
        palette = self.theme_palette
        label, elapsed, progress, todo_summary, thought = self._working_status_content()
        width = self._layout_width or self.size.width
        # Leave elapsed time and progress visible even for long commands and paths.
        available = width - self._sidebar_width - 4
        available -= 12 if self.host.config.ui.animations else 2
        if elapsed:
            available -= cell_len(elapsed) + 2
        if progress:
            available -= cell_len(progress) + 4
        if todo_summary and width < 95:
            available = min(34, available)
        display_label = _compact_working_label(label, max(8, available))
        signature = (display_label, elapsed, progress, todo_summary, thought, palette.name)
        if signature == self._working_status_signature:
            return
        status = Text(no_wrap=True, overflow="ellipsis")
        status.append(display_label, style=palette.text)
        if elapsed:
            status.append(f"  {elapsed}", style=palette.muted)
        if progress:
            status.append(f"  · {progress}", style=palette.accent)
        if todo_summary is not None:
            ratio, todo_title = todo_summary
            status.append("  · ", style=palette.muted)
            status.append("▸ ", style=f"bold {palette.accent}")
            status.append(f"{ratio} {todo_title}", style=palette.muted)
        if thought:
            status.append(f"  ↳ {thought}", style=palette.muted)
        self.query_one("#working-status", Static).update(status, layout=False)
        self._working_status_signature = signature

    def _resize_activity_output(self) -> None:
        """Show the last two lines by default and keep room for chat when expanded."""
        record = self._activities.get(self._active_activity_id or "")
        if record is None:
            return
        live = self.query_one_optional("#live-activity", Vertical)
        if live is None or not live.display:
            return
        limit = min(12, max(3, self._layout_height // 2)) if self._activity_expanded else 3
        height = min(limit, max(2, record.line_count + 1))
        if live.styles.height is None or live.styles.height.value != height:
            live.styles.height = height

    def _update_activity_title(self) -> None:
        if not self._app_mounted:
            return
        record = self._activities.get(self._active_activity_id or "")
        if record is None or record.label in _HIDDEN_ACTIVITY:
            return
        unread = (
            f"{self._activity_unread_lines} new · Ctrl+] latest"
            if self._activity_unread_lines else ""
        )
        toggle = "Ctrl+T collapse" if self._activity_expanded else "Ctrl+T expand"
        palette = self.theme_palette
        signature = (palette.name, unread, toggle)
        if signature == self._activity_title_signature:
            return
        title_widget = self.query_one_optional("#activity-title", Static)
        if title_widget is None:
            return
        title = Text("Output  ·  ", style=palette.muted)
        if unread:
            title.append(unread, style=Style(color=palette.warning, meta={"@click": "app.scroll_live"}))
            title.append("  ·  ")
        title.append(toggle, style=Style(meta={"@click": "app.toggle_activity_output"}))
        title_widget.update(title, layout=False)
        self._activity_title_signature = signature

    def _update_working_loader(self) -> None:
        """Render one loader frame without invalidating status or surrounding chrome."""

        if not self._working_state_visible():
            return
        animations_enabled = bool(self.host.config.ui.animations)
        if self._animation_active():
            frame = WORKING_COMET_FRAMES[self._loader_index]
        elif not animations_enabled:
            frame = (
                "!         "
                if self._agent_state
                in {
                    AgentDisplayState.WAITING_APPROVAL,
                    AgentDisplayState.WAITING_INPUT,
                    AgentDisplayState.WAITING,
                    AgentDisplayState.SETUP_REQUIRED,
                }
                else "x         "
                if self._agent_state in {AgentDisplayState.ERROR, AgentDisplayState.CANCELLING}
                else "*         "
            )
        elif self._agent_state in {
            AgentDisplayState.WAITING_APPROVAL,
            AgentDisplayState.WAITING_INPUT,
            AgentDisplayState.WAITING,
            AgentDisplayState.SETUP_REQUIRED,
        }:
            frame = "!         "
        elif self._agent_state in {AgentDisplayState.ERROR, AgentDisplayState.CANCELLING}:
            frame = "×         "
        else:
            frame = "◆         "
        if frame == self._working_loader_signature:
            return
        palette = self.theme_palette
        loader_styles = {
            "◆": f"bold {palette.accent}",
            "◈": palette.accent,
            "•": palette.muted,
            "·": palette.muted,
            "!": f"bold {palette.warning}",
            "×": f"bold {palette.error}",
            "*": f"bold {palette.accent}",
            "x": f"bold {palette.error}",
            " ": palette.muted,
        }
        loader = self.query_one_optional("#working-loader", Static)
        if loader is None:
            return
        loader_width = 12 if animations_enabled else 2
        if loader.styles.width is None or loader.styles.width.value != loader_width:
            loader.styles.width = loader_width
        loader.update(
            Text.assemble(
                *((character, loader_styles[character]) for character in frame),
                ("  ", palette.muted),
            ),
            layout=False,
        )
        self._working_loader_signature = frame

    def update_chrome(self, *, force: bool = False) -> None:
        if not self.screen_stack:
            return
        meta = self.host.meta
        palette = self.theme_palette
        mode = self.host.agent.mode if self.host._agent else self.host.config.mode
        model = str(meta.model if meta else self.host.config.model)
        effort = getattr(meta, "reasoning_effort", None) if meta else None
        if not isinstance(effort, str):
            effort = self.host.config.reasoning_effort
        effort_label = "auto" if effort == "default" else effort
        repository = self.host.workspace.root.name or str(self.host.workspace.root)
        if meta and meta.worktree_name:
            repository = f"{repository} · {meta.worktree_name}"
        snapshot = self._repository_snapshot
        branch = snapshot.branch if snapshot else ""
        dirty_count = (
            snapshot.staged + snapshot.modified + snapshot.untracked
            if snapshot is not None
            else 0
        )
        state = "" if self._agent_state == AgentDisplayState.READY else _STATE_LABELS[self._agent_state]
        if (
            self._agent_state in {AgentDisplayState.RUNNING, AgentDisplayState.THINKING}
            and self._working_state_visible()
        ):
            state = ""
        unread = f"{self._unread_count} new" if self._unread_count else ""
        queued = self._steer_queued_label()
        view_width = self._layout_width or self.size.width
        display_model = (
            model.split("/", 1)[-1]
            if view_width < 105 and "/" in model
            else model
        )
        header_signature = "|".join(
            (
                repository,
                branch,
                str(dirty_count),
                mode,
                display_model,
                effort_label,
                state,
                queued,
                unread,
                str(view_width),
                palette.name,
            )
        )
        if force or header_signature != self._header_text:
            self._header_text = header_signature
            available = max(view_width - 4, 1)

            # Build right-aligned status, model, effort, and subtle clickable mode pill.
            right = Text(no_wrap=True)

            def _sep_right() -> None:
                if right.cell_len > 0:
                    right.append("  ", style=palette.muted)

            if state:
                state_color = (
                    palette.error
                    if self._agent_state in {AgentDisplayState.ERROR, AgentDisplayState.CANCELLING}
                    else palette.warning
                    if self._agent_state in _STATUS_LANE_STATES
                    else palette.accent
                )
                right.append(f"● {state}", style=state_color)
            if queued:
                _sep_right()
                right.append(
                    queued,
                    style=Style(
                        color=palette.warning,
                        underline=False,
                        meta={"@click": "app.queue_manager"},
                    ),
                )
            if unread:
                _sep_right()
                right.append(
                    unread,
                    style=Style(
                        color=palette.accent,
                        underline=False,
                        meta={"@click": "app.scroll_live"},
                    ),
                )
            dirty_suffix = f" ●{dirty_count}" if dirty_count > 0 else ""
            mode_label = f" {mode.upper()} "
            # Leave room for the mode and repository before adding optional metadata.
            room = available - right.cell_len - cell_len(mode_label + dirty_suffix) - 22
            if view_width >= 70 and display_model and room >= 8:
                _sep_right()
                show_effort = effort_label != "auto" and view_width >= 95 and room >= 24
                if show_effort:
                    room -= cell_len(effort_label) + 3
                shown_model = _truncate_middle(display_model, min(room, 44 if view_width >= 105 else 24))
                right.append(
                    shown_model,
                    style=Style(color=palette.muted, meta={"@click": "app.model_setup"}),
                )
                if show_effort:
                    right.append(" · ", style=palette.muted)
                    right.append(
                        effort_label,
                        style=Style(color=palette.muted, meta={"@click": "app.reasoning_setup"}),
                    )
            right.truncate(max(0, available - cell_len(mode_label) - 2), overflow="ellipsis")
            _sep_right()
            mode_style = Style(
                color=palette.accent if mode == "plan" else palette.muted,
                bgcolor=palette.raised,
                bold=True,
                underline=False,
                meta={"@click": "app.toggle_mode"},
            )
            right.append(mode_label, style=mode_style)

            # Build left-aligned mark + repo · branch [●N], bounded so right never clips.
            left = Text(no_wrap=True)
            budget = available - right.cell_len - cell_len(dirty_suffix) - 2
            if budget >= 14:
                left.append("◆ NOAH  ", style=f"bold {palette.accent}")
            loc_budget = budget - left.cell_len
            location = f"{repository} · {branch}" if branch else repository
            if cell_len(location) <= loc_budget:
                left.append(repository, style=palette.text)
                if branch:
                    left.append(f" · {branch}", style=palette.muted)
            elif loc_budget > 0:
                left.append(_truncate_middle(location, loc_budget), style=palette.text)
            if dirty_suffix and budget >= 0:
                left.append(
                    dirty_suffix,
                    style=Style(color=palette.warning, meta={"@click": "app.review_changes"}),
                )

            gap = max(available - left.cell_len - right.cell_len, 0)
            header = Text(no_wrap=True, overflow="ellipsis")
            header.append_text(left)
            header.append(" " * gap, style=palette.muted)
            header.append_text(right)
            with contextlib.suppress(Exception):
                self.query_one("#header", Static).update(header, layout=False)

        with contextlib.suppress(Exception):
            composer = self.query_one("#composer", ComposerTextArea)
            target_placeholder = (
                _BUSY_COMPOSER_PLACEHOLDER
                if self.ui.busy and self._agent_ready
                else _IDLE_COMPOSER_PLACEHOLDER
            )
            if composer.placeholder != target_placeholder:
                composer.placeholder = target_placeholder

        focused = getattr(self.focused, "id", None)
        if focused == "composer" and self.suggestions_open:
            hint = self._suggestion_hint()
        elif focused == "conversation":
            hint = "Conversation · ↑/↓ scroll · Ctrl+] latest · Tab next pane"
        elif focused == "activity-output":
            hint = "Tool output · ↑/↓ scroll · Ctrl+T resize · F2 history · Tab next pane"
        elif focused == "context-rail":
            hint = "Sidebar · ↑/↓ scroll · Ctrl+D review · F8 hide · Tab next pane"
        elif self.ui.busy and self._agent_ready:
            hint = "Enter queue · Ctrl+C stop · F5 manage · F1 help"
        elif getattr(self.host, "queue_paused", False) is True:
            hint = "Queue paused · Enter queue · F5 manage · Ctrl+P commands · F1 help"
        else:
            hint = "Enter send · / commands · Ctrl+D review · F1 help"
            if view_width >= 135:
                hint += " · Ctrl+B mode"
        self._update_context_hint(hint)

        if force or self._rail_dirty:
            rail = self._build_rail_text()
            if force or rail != self._rail_text:
                self._rail_text = rail
                with contextlib.suppress(Exception):
                    self.query_one("#context-rail-content", Static).update(rail)
            self._rail_dirty = False
            self._sync_sidebar()
        self._refresh_welcome(force=force)
        if force:
            self._input_context_signature = None
        self._update_input_context()
        self._update_working_banner()

    def _update_context_hint(self, hint: str) -> None:
        """Render contextual keys with pi-style session telemetry, compacting left hints on narrow terminals."""

        palette = self.theme_palette
        view_width = self._layout_width or self.size.width
        if self._leader_keys.is_pending:
            hint = self._leader_keys.pending_hint(max_width=max(20, view_width - 8))
        ctx_label = ""
        ctx_compact_label = ""
        ctx_style: Style | None = None
        ctx_span: Text | None = None
        ctx_compact: Text | None = None
        full_usage = ""
        short_usage = ""
        cost_only = ""
        with contextlib.suppress(AttributeError, TypeError, ValueError):
            usage = self.host.usage_snapshot()
            last_in = int(getattr(usage, "last_input_tokens", 0) or 0)
            ctx_win = int(getattr(usage, "context_window", 0) or 0)
            if last_in > 0 and ctx_win > 0:
                pct = last_in / ctx_win
                ctx_color = (
                    palette.error
                    if pct >= 0.90
                    else palette.warning
                    if pct >= 0.70
                    else palette.muted
                )
                ctx_label = f"ctx {last_in / 1000:.1f}k/{ctx_win // 1000}k ({pct:.0%})"
                ctx_compact_label = f"ctx {pct:.0%}"
                ctx_style = Style(
                    color=ctx_color,
                    underline=False,
                    meta={"@click": "app.context_visibility"},
                )
                ctx_span = Text()
                ctx_span.append(ctx_label, style=ctx_style)
                ctx_compact = Text()
                ctx_compact.append(ctx_compact_label, style=ctx_style)
            prompt_tokens = int(usage.prompt_tokens)
            completion_tokens = int(usage.completion_tokens)
            cost = float(usage.cost_usd)
            if prompt_tokens or completion_tokens or cost:
                full_usage = f"↑{prompt_tokens:,}  ↓{completion_tokens:,}"
                if prompt_tokens:
                    full_usage += f"  {float(usage.cache_hit_ratio):.0%} cache"
                full_usage += f"  ${cost:.4f}"
                short_usage = f"↑{prompt_tokens:,} ↓{completion_tokens:,} ${cost:.4f}"
                cost_only = f"${cost:.4f}"

        available = max(view_width - 6, 0)
        is_narrow = view_width < 90
        candidates: list[Text] = []
        if ctx_span is not None and ctx_style is not None and full_usage:
            for extra in (full_usage, short_usage, cost_only):
                cand = Text()
                cand.append(ctx_label, style=ctx_style)
                cand.append(f"  {extra}", style=palette.muted)
                candidates.append(cand)
            if ctx_compact is not None:
                compact_both = Text()
                compact_both.append(ctx_compact_label, style=ctx_style)
                compact_both.append(f" {cost_only}", style=palette.muted)
                candidates.append(compact_both)
            candidates.append(ctx_span.copy())
            if ctx_compact is not None:
                candidates.append(ctx_compact.copy())
        elif ctx_span is not None:
            candidates.append(ctx_span)
            if ctx_compact is not None:
                candidates.append(ctx_compact)
        elif full_usage:
            candidates.append(Text(full_usage, style=palette.muted))
            if short_usage != full_usage:
                candidates.append(Text(short_usage, style=palette.muted))
            if cost_only and cost_only != short_usage:
                candidates.append(Text(cost_only, style=palette.muted))

        # On narrow terminals (< 90 cols), progressively compact the left hint first so ctx % and $cost stay visible.
        hint_segments = [part for part in hint.split(" · ") if part]
        hint_variants: list[str] = [hint]
        if len(hint_segments) > 1 and not self._leader_keys.is_pending:
            for keep in range(len(hint_segments) - 1, 0, -1):
                hint_variants.append(" · ".join(hint_segments[:keep]))
            hint_variants.append("")

        chosen_hint = next((h for h in hint_variants if cell_len(h) <= available), hint)
        telemetry_renderable: Text | None = None
        gap = 0
        min_gap = 2 if is_narrow else 3
        # Candidates that retain BOTH ctx % and $cost (when both exist) outrank dropping $cost on narrow terminals.
        primary_cands = (
            [c for c in candidates if "$" in c.plain]
            if (is_narrow and ctx_span is not None and cost_only)
            else candidates
        )
        for cand in primary_cands:
            if available - cell_len(hint) - cand.cell_len >= min_gap:
                telemetry_renderable = cand
                gap = available - cell_len(hint) - cand.cell_len
                chosen_hint = hint
                break
        if telemetry_renderable is None and is_narrow and primary_cands:
            for h_variant in hint_variants[1:]:
                for cand in primary_cands:
                    cand_gap = available - cell_len(h_variant) - cand.cell_len
                    if cand_gap >= min_gap:
                        chosen_hint = h_variant
                        telemetry_renderable = cand
                        gap = cand_gap
                        break
                if telemetry_renderable is not None:
                    break
        if telemetry_renderable is None and candidates:
            for h_variant in hint_variants if is_narrow else (hint,):
                for cand in candidates:
                    cand_gap = available - cell_len(h_variant) - cand.cell_len
                    if cand_gap >= min_gap:
                        chosen_hint = h_variant
                        telemetry_renderable = cand
                        gap = cand_gap
                        break
                if telemetry_renderable is not None:
                    break

        actions = {
            "Enter send": "submit", "Enter queue": "submit",
            "Enter run": f"select_suggestion({self._suggestion_index})",
            "Enter insert": "edit_suggestion", "Tab edit": "edit_suggestion",
            "Esc close": "close_suggestions",
            "/ commands": "palette", "Ctrl+P commands": "palette",
            "Ctrl+D review": "review_changes", "F1 help": "show_help",
            "F5 queue": "queue_manager", "F5 manage": "queue_manager",
            "Ctrl+C stop": "cancel_or_quit", "Ctrl+] latest": "scroll_live",
            "F8 hide": "toggle_context_rail", "F2 history": "activity_history",
            "Ctrl+T resize": "toggle_activity_output", "Tab next pane": "focus_next",
            "Alt+Enter expand": "expand_composer",
            "F9 team": "team_setup", "Ctrl+B mode": "toggle_mode",
        }
        content = Text(style=palette.muted)
        sep_style = Style(color=palette.muted, dim=True)
        if chosen_hint:
            for label in chosen_hint.split(" · "):
                if content:
                    content.append(" · ", style=sep_style)
                action = actions.get(label)
                if action:
                    click_meta = {"@click": f"app.{action}"}
                    if " " in label:
                        key_part, verb_part = label.split(" ", 1)
                        content.append(
                            key_part,
                            style=Style(
                                color=palette.text,
                                bold=True,
                                underline=False,
                                meta=click_meta,
                            ),
                        )
                        content.append(
                            f" {verb_part}",
                            style=Style(
                                color=palette.muted,
                                underline=False,
                                meta=click_meta,
                            ),
                        )
                    else:
                        content.append(
                            label,
                            style=Style(
                                color=palette.text,
                                bold=True,
                                underline=False,
                                meta=click_meta,
                            ),
                        )
                elif self._leader_keys.is_pending:
                    content.append(label, style=Style(color=palette.accent, bold=True))
                else:
                    content.append(label, style=palette.muted)
        if telemetry_renderable is not None and gap >= 2:
            if content:
                content.append(" " * gap)
            content.append_text(telemetry_renderable)
        with contextlib.suppress(Exception):
            self.query_one("#context-hint", Static).update(content, layout=False)

    def _update_input_context(self) -> None:
        """Show pending files and queued prompts immediately above the composer."""

        pending_getter = getattr(self.host, "pending_attach_paths", None)
        if callable(pending_getter):
            pending = tuple(pending_getter())
        else:
            pending = tuple(getattr(self.host, "_pending_attach_paths", ()))
        queue = getattr(self.host, "steer_queue", None)
        queue_items_getter = getattr(queue, "items", None)
        queued = list(queue_items_getter()) if callable(queue_items_getter) else []
        paused = getattr(self.host, "queue_paused", False) is True
        active_chips = self._paste_chips.list_chips()
        signature = (
            tuple(str(path) for path in pending),
            paused,
            tuple(str(item.text) for item in queued),
            tuple((chip.chip_id, chip.line_count) for chip in active_chips),
            self._theme_name,
        )
        if signature == self._input_context_signature:
            return
        self._input_context_signature = signature
        palette = self.theme_palette
        content = Text(no_wrap=True, overflow="ellipsis")
        if pending:
            content.append("ATTACHED  ", style=palette.muted)
            for idx, path in enumerate(pending[:4]):
                if idx > 0:
                    content.append(" ", style=palette.muted)
                content.append(
                    f" × {path.name} ",
                    style=Style(
                        color=palette.accent,
                        bgcolor=palette.raised,
                        underline=False,
                        meta={"@click": f"app.remove_attachment({idx})"},
                    ),
                )
            if len(pending) > 4:
                content.append(f" +{len(pending) - 4}", style=palette.muted)
        if active_chips:
            if content:
                content.append("   ", style=palette.muted)
            total_lines = sum(chip.line_count for chip in active_chips)
            unit = "chip" if len(active_chips) == 1 else "chips"
            content.append("PASTED  ", style=palette.muted)
            content.append(
                f"{len(active_chips)} {unit} · {total_lines} lines",
                style=Style(color=palette.accent),
            )
        if queued:
            if content:
                content.append("   ", style=palette.muted)
            preview = " ".join(str(queued[0].text).split())[:44]
            state = "PAUSED" if paused else "QUEUED"
            content.append(
                f"{state}  {len(queued)} · {preview}",
                style=palette.warning if paused else palette.muted,
            )
        has_items = bool(pending or queued or active_chips)
        if pending or queued:
            content.append("   ", style=palette.muted)
            content.append(
                " F5 manage ",
                style=Style(
                    color=palette.accent,
                    bgcolor=palette.raised,
                    bold=True,
                    underline=False,
                    meta={"@click": "app.queue_manager"},
                ),
            )
        with contextlib.suppress(Exception):
            widget = self.query_one("#input-context", Static)
            widget.update(content if has_items else "", layout=False)
            widget.styles.display = "block" if has_items else "none"

    def action_remove_attachment(self, index: int) -> None:
        remover = getattr(self.host, "remove_pending_attach", None)
        removed = remover(index) if callable(remover) else None
        self._rail_dirty = True
        self.update_chrome(force=True)
        if removed is not None:
            name = getattr(removed, "name", str(removed))
            self._show_notice(f"Removed attachment {name}", temporary=True)

    def _build_rail_text(self) -> Text:
        palette = self.theme_palette
        text = Text()
        text.append("Now\n", style=f"bold {palette.accent}")
        if self._active_activity_id and self._active_activity_id in self._activities:
            text.append(
                _truncate_middle(self._activities[self._active_activity_id].label, 25),
                style=palette.text,
            )
        elif not self._session_has_prompt and self._pre_prompt_status:
            text.append(self._pre_prompt_status, style=palette.text)
        elif self._agent_state != AgentDisplayState.READY:
            text.append(_STATE_LABELS[self._agent_state].capitalize(), style=palette.warning)
            clean_detail = _humanize_status_detail(self._state_detail)
            if clean_detail:
                text.append(f"\n{_truncate_middle(clean_detail, 50)}", style=palette.text)
        else:
            text.append("Ready for your next prompt", style=palette.muted)
        queued = self._steer_queued_label()
        if queued:
            text.append(f"\n{queued} · F5 manage", style=palette.warning)

        text.append("\n\nChanges\n", style=f"bold {palette.accent}")
        snapshot = self._repository_snapshot
        if snapshot is None:
            text.append(
                "Not a Git worktree" if self._repository_status_loaded else "Reading Git status…",
                style=palette.muted,
            )
        elif snapshot.is_clean:
            text.append("Working tree clean", style=palette.success)
        else:
            counts = []
            if snapshot.staged:
                counts.append(f"{snapshot.staged} staged")
            if snapshot.modified:
                counts.append(f"{snapshot.modified} modified")
            if snapshot.untracked:
                counts.append(f"{snapshot.untracked} new")
            text.append(" · ".join(counts), style=palette.text)
            for name in snapshot.paths[:4]:
                display = name.replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t")
                text.append(f"\n{_truncate_middle(display, 25)}", style=palette.text)
            if len(snapshot.paths) > 4:
                text.append(f"\n+{len(snapshot.paths) - 4} more files", style=palette.muted)
            text.append("\n")
            text.append(
                "Ctrl+D",
                style=Style(
                    color=palette.accent,
                    bgcolor=palette.raised,
                    bold=True,
                    underline=False,
                    meta={"@click": "app.review_changes"},
                ),
            )
            text.append(
                " review changes",
                style=Style(
                    color=palette.accent,
                    underline=False,
                    meta={"@click": "app.review_changes"},
                ),
            )

        todos, active_todo_id, todos_obj = self._todo_items_and_active()
        self._cached_plan_stat, self._cached_plan_text = _read_plan_cached_state(
            Path(self.host.workspace.root),
            self._cached_plan_stat,
            self._cached_plan_text,
        )
        plan_text = self._cached_plan_text
        if todos or plan_text:
            text.append("\n\nPlan\n", style=f"bold {palette.accent}")
            if plan_text:
                first = plan_text.lstrip("# ").splitlines()[0].strip()
                text.append(f"{_truncate_middle(first, 25)}\n", style=palette.text)
            if todos:
                statuses = [
                    (todo, _todo_effective_status(todo, active_id=active_todo_id, todos_obj=todos_obj))
                    for todo in todos
                ]
                done = sum(1 for _todo, st in statuses if st == "done")
                text.append(f"{done}/{len(todos)} complete", style=palette.muted)
                incomplete = [(todo, st) for todo, st in statuses if st != "done"]
                if len(incomplete) > 4:
                    in_prog = [pair for pair in incomplete if pair[1] == "in_progress"]
                    others = [pair for pair in incomplete if pair[1] != "in_progress"]
                    visible = (in_prog + others)[:4]
                else:
                    visible = incomplete[:4]
                for todo, st in visible:
                    title = _truncate_middle(str(getattr(todo, "title", "Untitled")), 23)
                    text.append("\n")
                    if st == "in_progress":
                        text.append("▸ ", style=f"bold {palette.accent}")
                        text.append(title, style=f"bold {palette.text}")
                    elif st == "blocked":
                        text.append("! ", style=palette.error)
                        text.append(title, style=palette.error)
                    else:
                        text.append("○ ", style=palette.muted)
                        text.append(title, style=palette.text)
                remaining = len(incomplete) - len(visible)
                if remaining > 0:
                    text.append(f"\n+{remaining} more · /todos", style=palette.muted)

        work = self.host.work_snapshot()
        raw_agents = list(work.get("agents", [])) if isinstance(work, dict) else []
        merged_agents: OrderedDict[str, dict[str, Any]] = OrderedDict()
        for item in raw_agents:
            aid = str(item.get("id") or item.get("agent") or f"agent-{len(merged_agents)}")
            merged_agents[aid] = dict(item)
        for aid, live in self._subagent_roster.items():
            if aid in merged_agents:
                merged_agents[aid].update(
                    {k: v for k, v in live.items() if v or k not in merged_agents[aid]}
                )
            else:
                merged_agents[aid] = dict(live)
        all_agents = list(merged_agents.values())
        active_or_attention_agents = [
            item
            for item in reversed(all_agents)
            if item.get("state") in {"queued", "running", "needs_input", "failed"}
        ]
        active_or_attention_agents.sort(
            key=lambda item: item.get("state") not in {"needs_input", "failed"}
        )
        sidebar_agents = (
            active_or_attention_agents
            if active_or_attention_agents
            else (list(reversed(all_agents)) if self._subagent_roster else [])
        )
        jobs = [
            item
            for item in (work.get("jobs", []) if isinstance(work, dict) else [])
            if item.get("state") in {"running", "stopping"}
        ]
        self._rail_has_work = bool(todos or plan_text or sidebar_agents or jobs)
        if sidebar_agents:
            text.append("\n\nAgents\n", style=f"bold {palette.accent}")
            running_cnt = sum(
                1 for item in all_agents if item.get("state") in {"queued", "running"}
            )
            done_cnt = sum(1 for item in all_agents if item.get("state") == "completed")
            if len(all_agents) > 1 or self._subagent_roster:
                text.append(f"{running_cnt} active · {done_cnt} done\n", style=palette.muted)
            for item in sidebar_agents[:3]:
                attention = item.get("state") in {"needs_input", "failed"}
                state = (
                    "Input needed"
                    if item.get("state") == "needs_input"
                    else str(item.get("state", "running"))
                )
                badge = " [worktree]" if item.get("isolated") else ""
                text.append(
                    f"{state} · {item.get('agent', 'agent')}{badge}\n",
                    style=palette.warning if attention else palette.text,
                )
                if item.get("workflow"):
                    text.append(
                        f"{item['workflow']} / {item.get('phase', '')}\n",
                        style=palette.muted,
                    )
                cur_act = str(item.get("current_action", "") or "").strip()
                steps = int(item.get("step_count", 0) or 0)
                if cur_act:
                    step_tag = f" · s{steps}" if steps > 0 else ""
                    text.append(
                        f"{_truncate_middle(cur_act, 25)}{step_tag}\n",
                        style=palette.muted,
                    )
                if item.get("prompt") and (not cur_act or attention):
                    text.append(
                        f"{_truncate_middle(str(item['prompt']), 29)}\n",
                        style=palette.muted,
                    )
            if not jobs:
                text.append(
                    "F4",
                    style=Style(
                        color=palette.accent,
                        bgcolor=palette.raised,
                        bold=True,
                        underline=False,
                        meta={"@click": "app.work_ledger"},
                    ),
                )
                text.append(
                    " inspect work",
                    style=Style(
                        color=palette.accent,
                        underline=False,
                        meta={"@click": "app.work_ledger"},
                    ),
                )
        if jobs:
            text.append("\n\nWork\n", style=f"bold {palette.accent}")
            for item in jobs[:2]:
                text.append(
                    f"{item.get('state')} · {item.get('name', 'job')}\n", style=palette.text
                )
            text.append(
                "F4",
                style=Style(
                    color=palette.accent,
                    bgcolor=palette.raised,
                    bold=True,
                    underline=False,
                    meta={"@click": "app.work_ledger"},
                ),
            )
            text.append(
                " inspect work",
                style=Style(
                    color=palette.accent,
                    underline=False,
                    meta={"@click": "app.work_ledger"},
                ),
            )
        text.append(
            "\n\nF7 context",
            style=Style(color=palette.muted, meta={"@click": "app.context_visibility"}),
        )
        text.append(" · ", style=palette.muted)
        text.append(
            "F8 hide",
            style=Style(color=palette.muted, meta={"@click": "app.toggle_context_rail"}),
        )
        return text

    def _at_transcript_end(self) -> bool:
        log = self.query_one("#conversation", RichLog)
        return log.is_vertical_scroll_end or len(log.lines) == 0

    def _replace_last_transcript_entry(
        self,
        updated_entry: TranscriptEntry,
        *,
        at_end: bool,
    ) -> None:
        """Update the trailing transcript entry in O(1) without clearing RichLog."""

        self._transcript_entries[-1] = updated_entry
        log = self.query_one("#conversation", SelectableRichLog)
        if (
            len(self._transcript_line_counts) != len(self._transcript_entries)
            or self._transcript_line_counts[-1] == 0
        ) and len(log.lines) > 0:
            # First write after revealing #conversation had deferred rows until layout;
            # recover exact counts from cache without touching scroll or clearing log.
            previous_entry = updated_entry
            if len(self._transcript_entries) == 1:
                self._transcript_line_counts = [len(log.lines)]
            else:
                self._recount_transcript_rows()
            _ = previous_entry
        if (
            len(self._transcript_line_counts) == len(self._transcript_entries)
            and self._transcript_line_counts[-1] > 0
        ):
            old_rows = self._transcript_line_counts[-1]
            renderable = _role_renderable(updated_entry, self.theme_palette)
            replace_tail = getattr(log, "replace_tail_lines", None)
            new_rows = -1
            if callable(replace_tail):
                res = replace_tail(old_rows, renderable, scroll_end=at_end)
                if isinstance(res, int):
                    new_rows = res
            elif getattr(log, "_size_known", False) and old_rows <= len(log.lines):
                del log.lines[-old_rows:]
                log._line_cache.clear()
                total_before = len(log.lines) + getattr(log, "_start_line", 0)
                log.write(renderable, expand=True, scroll_end=at_end)
                log.refresh()
                total_after = len(log.lines) + getattr(log, "_start_line", 0)
                new_rows = max(total_after - total_before, 0)
            if new_rows >= 0:
                self._transcript_line_counts[-1] = new_rows
                width = log.scrollable_content_region.width
                if width > 0 and new_rows > 0:
                    self._cache_entry_row_count(
                        updated_entry, width, log.min_width, self.theme_palette.name, new_rows
                    )
                return
        self._rerender_transcript()

    def _append_entry(self, entry: TranscriptEntry) -> None:
        if entry.event_id and entry.event_id in self._transcript_event_ids:
            return
        if entry.role == "YOU":
            self._session_has_prompt = True
            self._pre_prompt_status = ""
        at_end = self._follow_batch if self._follow_batch is not None else self._at_transcript_end()
        if entry.event_id:
            self._transcript_event_ids.add(entry.event_id)
        self._reveal_transcript()
        if (
            entry.role == "ACTIVITY"
            and not entry.edit_diff
            and not entry.edit_diffs
            and self._transcript_entries
            and self._transcript_entries[-1].role == "ACTIVITY"
            and not self._transcript_entries[-1].edit_diff
            and not self._transcript_entries[-1].edit_diffs
        ):
            merged = _coalesce_activity_text(self._transcript_entries[-1].text, entry.text)
            if merged:
                previous = self._transcript_entries[-1]
                updated = TranscriptEntry(
                    previous.role,
                    merged,
                    previous.markdown,
                    previous.event_id,
                    activity_id=entry.activity_id or previous.activity_id,
                )
                self._replace_last_transcript_entry(updated, at_end=at_end)
                if not at_end:
                    self._unread_count += 1
                    self.update_chrome()
                return
        self._transcript_entries.append(entry)
        if len(self._transcript_entries) >= TRANSCRIPT_TRIM_THRESHOLD:
            self._transcript_entries = self._transcript_entries[-TRANSCRIPT_MAX_ENTRIES:]
            self._rerender_transcript()
            if not at_end:
                self._unread_count += 1
                self.update_chrome()
            return
        log = self.query_one("#conversation", SelectableRichLog)
        total_before = len(log.lines) + getattr(log, "_start_line", 0)
        log.write(
            _role_renderable(entry, self.theme_palette),
            expand=True,
            scroll_end=at_end,
        )
        # Deferred pre-mount renders report no new rows; the entry simply stays
        # unselectable until the next full rerender rebuilds the table.
        total_after = len(log.lines) + getattr(log, "_start_line", 0)
        row_delta = max(total_after - total_before, 0)
        self._transcript_line_counts.append(row_delta)
        width = log.scrollable_content_region.width
        if width > 0 and row_delta > 0:
            self._cache_entry_row_count(
                entry, width, log.min_width, self.theme_palette.name, row_delta
            )
        if not at_end:
            self._unread_count += 1
            self.update_chrome()

    def _cache_entry_row_count(
        self,
        entry: TranscriptEntry,
        width: int,
        min_width: int,
        theme_name: str,
        count: int,
    ) -> None:
        key = (entry.role, entry.text, entry.meta_key, width, min_width, theme_name)
        self._row_count_cache[key] = count
        self._row_count_cache.move_to_end(key)
        while len(self._row_count_cache) > ROW_COUNT_CACHE_MAX:
            self._row_count_cache.popitem(last=False)

    def _on_log_scrolled(self, widget: SelectableRichLog) -> None:
        if widget.id == "conversation" and self._unread_count:
            self._unread_count = 0
            self.update_chrome()
        elif widget.id == "activity-output" and self._activity_unread_lines:
            self._activity_unread_lines = 0
            self._activity_title_signature = None
            self._update_activity_title()

    def _reveal_transcript(self) -> None:
        """Swap the centered launch state for the conversation exactly once."""

        with contextlib.suppress(Exception):
            welcome = self.query_one("#welcome", Static)
            if welcome.display:
                welcome.display = False
                self.query_one("#conversation", RichLog).display = True
                self._sync_sidebar()

    def _rerender_transcript(self) -> None:
        log = self.query_one("#conversation", SelectableRichLog)
        width = log.scrollable_content_region.width
        if width > 0:
            self._conversation_width = width
        at_end = self._follow_batch if self._follow_batch is not None else self._at_transcript_end()
        scroll_y = log.scroll_y
        log.clear()
        counts: list[int] = []
        palette = self.theme_palette
        for entry in self._transcript_entries:
            total_before = len(log.lines) + getattr(log, "_start_line", 0)
            log.write(_role_renderable(entry, palette), expand=True, scroll_end=False)
            total_after = len(log.lines) + getattr(log, "_start_line", 0)
            row_delta = max(total_after - total_before, 0)
            counts.append(row_delta)
            if width > 0 and row_delta > 0:
                self._cache_entry_row_count(
                    entry, width, log.min_width, palette.name, row_delta
                )
        self._transcript_line_counts = counts
        if at_end:
            log.scroll_end(animate=False)
        else:
            log.scroll_to(y=scroll_y, animate=False, force=True)

    @work(exclusive=True, group="recent-history")
    async def _load_recent_history(self) -> None:
        loader = getattr(self.host, "load_history_page", None)
        if loader is None:
            return
        expected_session = self.host.meta.session_id if self.host.meta else None
        records: list[SessionEventRecord] = []
        before: int | None = None
        seen_before: set[int] = set()
        for page in range(4):
            try:
                batch = await (
                    loader(limit=RECENT_HISTORY_SIZE)
                    if page == 0
                    else loader(before=before, limit=RECENT_HISTORY_SIZE)
                )
            except Exception:  # noqa: BLE001 - history is an optional enhancement
                return
            current_session = self.host.meta.session_id if self.host.meta else None
            if current_session != expected_session:
                return
            if not batch:
                break
            records = list(batch) + records
            batch_entries = [entry for record in batch for entry in _record_to_entries(record)]
            if any(entry.role == "YOU" for entry in batch_entries):
                break
            if len(batch) < RECENT_HISTORY_SIZE:
                break
            next_before = min(record.insertion_order for record in batch)
            if next_before in seen_before:
                break
            seen_before.add(next_before)
            before = next_before
        entries = [entry for record in records for entry in _record_to_entries(record)]
        if not entries:
            return
        self._session_has_prompt = True
        self._pre_prompt_status = ""
        self._reveal_transcript()
        existing = list(self._transcript_entries)
        history = [
            entry
            for entry in entries
            if not entry.event_id or entry.event_id not in self._transcript_event_ids
        ]
        if not history:
            return
        for entry in history:
            if entry.event_id:
                self._transcript_event_ids.add(entry.event_id)
        self._transcript_entries = history + existing
        self._rerender_transcript()

    @on(HostEventsReady)
    def _drain_host_events(self) -> None:
        events_to_process = self.ui.drain_events()
        self._follow_batch = self._at_transcript_end()
        try:
            for event in events_to_process:
                self._process_host_event(event)
        finally:
            follow = self._follow_batch
            self._follow_batch = None
        if follow:
            self.query_one("#conversation", RichLog).scroll_end(animate=False)
        if any(event.kind != HostEventKind.SHELL_CHUNK for event in events_to_process):
            self._rail_dirty = True
        self.update_chrome()

    @on(UIStateChanged)
    def _ui_state_changed(self) -> None:
        if self.ui.busy:
            if self._turn_started_at is None:
                self._turn_started_at = time.monotonic()
            if self._agent_state == AgentDisplayState.READY:
                self._set_agent_state(AgentDisplayState.THINKING)
        elif (
            not self.ui.busy
            and self._agent_state in (_ANIMATED_STATES | {AgentDisplayState.CANCELLING})
            and self._turn_task is None
            and not self._host_is_busy()
        ):
            self._turn_started_at = None
            self._set_agent_state(AgentDisplayState.READY)
        self._sync_status_timers()
        self._rail_dirty = True
        self.update_chrome()
        if not self.ui.busy:
            self.call_after_refresh(self._flush_pending_update_modal)

    def _clear_model_stream_preview(self) -> None:
        if self._model_preview_timer is not None:
            self._model_preview_timer.stop()
            self._model_preview_timer = None
        self._model_preview_dirty = False
        self._model_preview = ""
        self._model_reasoning_preview = ""
        self._model_tool_progress = ""
        self._model_thinking_chars = 0
        with contextlib.suppress(Exception):
            preview = self.query_one("#model-stream-preview", Static)
            preview.update("", layout=False)
            preview.display = False

    def _has_stream_preview_content(self) -> bool:
        return bool(
            self._model_preview
            or (self._model_reasoning_preview and self.host.config.ui.show_reasoning)
        )

    def _render_model_stream_preview(self) -> None:
        preview = self.query_one("#model-stream-preview", Static)
        if not self._has_stream_preview_content():
            preview.update("", layout=False)
            preview.display = False
            return
        palette = self.theme_palette
        parts: list[Any] = []
        if self._model_reasoning_preview and self.host.config.ui.show_reasoning:
            parts.append(
                Padding(
                    render_reasoning_panel(
                        self._model_reasoning_preview,
                        collapsed=False,
                        palette=palette,
                    ),
                    (0, 0, 0, 2),
                )
            )
        if self._model_preview:
            header = Text("▌ Noah · streaming…", style=f"bold {palette.success}")
            md_source = _close_unbalanced_markdown_fence(self._model_preview, max_tail_chars=3200)
            body = NoahMarkdown(
                _normalize_markdown(md_source),
                code_theme=getattr(palette, "code_theme", "monokai"),
                hyperlinks=True,
                style=palette.text,
                palette=palette,
            )
            parts.extend([header, Padding(body, (0, 0, 0, 2))])
        preview.update(Group(*parts))
        preview.display = True
        with contextlib.suppress(Exception):
            preview.scroll_end(animate=False)
            follow = (
                self._follow_batch
                if self._follow_batch is not None
                else self._at_transcript_end()
            )
            if follow:
                self.query_one("#conversation", RichLog).scroll_end(animate=False)

    def _flush_model_stream_preview(self) -> None:
        self._model_preview_timer = None
        if not self._has_stream_preview_content():
            self._model_preview_dirty = False
            with contextlib.suppress(Exception):
                self.query_one("#model-stream-preview", Static).display = False
            return
        if self._model_preview_dirty:
            self._model_preview_dirty = False
            self._render_model_stream_preview()
            self._model_preview_timer = self.set_timer(
                MODEL_STREAM_FLUSH_SECONDS,
                self._flush_model_stream_preview,
            )

    def _schedule_model_stream_preview(self) -> None:
        if not self._has_stream_preview_content():
            self._clear_model_stream_preview()
        elif self._model_preview_timer is None:
            self._model_preview_dirty = False
            self._render_model_stream_preview()
            self._model_preview_timer = self.set_timer(
                MODEL_STREAM_FLUSH_SECONDS,
                self._flush_model_stream_preview,
            )
        else:
            self._model_preview_dirty = True

    def _process_host_event(self, event: HostEvent) -> None:
        text = event.text.rstrip()
        if event.kind == HostEventKind.MODEL_STREAM:
            phase = event.meta.get("phase")
            if phase == "start":
                self._clear_model_stream_preview()
                self._model_call_id = str(event.meta.get("call_id", ""))
            elif event.meta.get("call_id") == self._model_call_id:
                if phase in {"finish", "error", "cancel"}:
                    self._clear_model_stream_preview()
                    self._update_working_banner()
                elif phase == "reasoning":
                    self._model_thinking_chars += len(event.text)
                    self._model_reasoning_preview = (
                        self._model_reasoning_preview + event.text
                    )[-4_000:]
                    if self.host.config.ui.show_reasoning:
                        self._schedule_model_stream_preview()
                elif phase == "tool_progress":
                    progress_msg = _humanize_tool_progress(event.text.strip())
                    if progress_msg:
                        self._model_tool_progress = progress_msg
                        self._set_agent_state(AgentDisplayState.RUNNING, progress_msg)
                        self._update_working_banner()
                elif phase == "text":
                    self._model_tool_progress = ""
                    self._model_preview = (self._model_preview + event.text)[-12_000:]
                    self._schedule_model_stream_preview()
        elif event.kind == HostEventKind.MESSAGE:
            self._clear_model_stream_preview()
            self._session_has_prompt = True
            self._pre_prompt_status = ""
            self._finish_orphan_activity()
            plain_command = (
                event.meta.get("source") == "command" or event.meta.get("format") == "plain"
            )
            self._append_entry(
                TranscriptEntry(
                    "COMMAND" if plain_command else "NOAH",
                    text,
                    markdown=not plain_command,
                )
            )
        elif event.kind == HostEventKind.REASONING:
            if self._active_activity_id is None:
                self._begin_thinking_timeline()
            if self._thinking_timeline is not None:
                self._thinking_timeline.thought = (
                    text
                    if not self._thinking_timeline.thought
                    else f"{self._thinking_timeline.thought}\n{text}"
                )
            self._set_agent_state(AgentDisplayState.THINKING)
            self._attach_thought(text)
            if self.host.config.ui.show_reasoning:
                self._append_entry(TranscriptEntry("REASONING", text))
        elif event.kind == HostEventKind.TOOL_START:
            self._finish_thinking_timeline()
            self._start_activity(event)
        elif event.kind == HostEventKind.SHELL_CHUNK:
            self._queue_activity_output(event)
        elif event.kind == HostEventKind.TOOL_FINISH:
            self._flush_stream()
            self._finish_activity(event)
        elif event.kind == HostEventKind.ERROR:
            self._finish_thinking_timeline(state="error")
            self._timeline_milestone(text or "Action failed", "error", state="error")
            self._finish_orphan_activity(state="error")
            self._set_agent_state(AgentDisplayState.ERROR, "Action failed")
            self._last_notice_title = "Error details"
            self._last_notice_detail = text
            if self._session_has_prompt:
                self._append_entry(TranscriptEntry("ERROR", text))
            else:
                self._pre_prompt_status = text
                self._show_notice(text, kind="error")
        elif event.kind == HostEventKind.SUMMARY:
            self._append_entry(TranscriptEntry("SUMMARY", text, True))
        elif event.kind == HostEventKind.STATUS:
            kind = event.meta.get("kind")
            if kind == "todos":
                self._working_status_signature = None
                self._rail_dirty = True
                self._update_working_banner()
            elif kind == "theme":
                self.apply_theme(str(event.meta.get("theme", self._theme_name)))
            elif kind == "animations":
                self.host.config.ui.animations = bool(event.meta.get("enabled", True))
                self._working_loader_signature = None
                self._sync_status_timers()
            elif kind == "checkpoint":
                if self._transcript_entries and self._transcript_entries[-1].role == "RECEIPT":
                    receipt = self._transcript_entries[-1]
                    if not receipt.text.startswith("◆ "):
                        at_end = (
                            self._follow_batch
                            if self._follow_batch is not None
                            else self._at_transcript_end()
                        )
                        updated = TranscriptEntry(
                            "RECEIPT",
                            f"◆ {receipt.text}",
                            receipt.markdown,
                            receipt.event_id,
                        )
                        self._replace_last_transcript_entry(updated, at_end=at_end)
                else:
                    self._checkpoint_pending = True
            elif kind == "subagent":
                raw_id = event.meta.get("id")
                team_id = str(event.meta.get("team_id", "") or "")
                agent_name = str(event.meta.get("agent", "agent") or "agent")
                phase = str(event.meta.get("phase", "") or "")
                if raw_id:
                    task_id = str(raw_id)
                elif team_id or phase:
                    task_id = f"{team_id}:{agent_name}:{phase}"
                else:
                    task_id = agent_name or "subagent"
                state = str(event.meta.get("state", "running"))
                current_action = str(event.meta.get("current_action", "") or "")
                step_count = int(event.meta.get("step_count", 0) or 0)
                isolated = bool(event.meta.get("isolated", False))
                workflow = str(event.meta.get("workflow", "") or "")
                duration = float(event.meta.get("duration", 0.0) or 0.0)
                prompt = str(event.meta.get("prompt", "") or "")
                existing = self._subagent_roster.get(task_id)
                now = time.monotonic()
                started_at = float(existing["started_at"]) if existing else now
                terminal = state in {"completed", "needs_input", "failed", "cancelled"}
                finished_at = (
                    (existing.get("finished_at") if existing else None) or now
                    if terminal
                    else None
                )
                self._subagent_roster[task_id] = {
                    "id": task_id,
                    "agent": agent_name,
                    "state": state,
                    "current_action": current_action
                    or (existing.get("current_action", "") if existing and not terminal else ""),
                    "step_count": step_count
                    or (int(existing.get("step_count", 0) or 0) if existing else 0),
                    "isolated": isolated or bool(existing.get("isolated", False) if existing else False),
                    "phase": phase or (existing.get("phase", "") if existing else ""),
                    "workflow": workflow or (existing.get("workflow", "") if existing else ""),
                    "team_id": team_id or (existing.get("team_id", "") if existing else ""),
                    "duration": duration,
                    "prompt": prompt or (existing.get("prompt", "") if existing else ""),
                    "started_at": started_at,
                    "finished_at": finished_at,
                }
                active_subs = [
                    item
                    for item in self._subagent_roster.values()
                    if item["state"] in {"queued", "running"}
                ]
                running_count = len(active_subs)
                if state in {"queued", "running"} or running_count > 0:
                    active_name = active_subs[0]["agent"] if active_subs else agent_name
                    self._set_agent_state(
                        AgentDisplayState.RUNNING,
                        f"{running_count} subagents active"
                        if running_count > 1
                        else f"Agent {active_name}".strip(),
                    )
                if terminal:
                    self._append_entry(TranscriptEntry("ACTIVITY", text))
                elif state == "queued" and step_count == 0 and task_id not in self._subagent_logged_queued:
                    self._subagent_logged_queued.add(task_id)
                    self._append_entry(TranscriptEntry("ACTIVITY", text))
                self._update_subagent_strip()
                self._sync_status_timers()
                self._rail_dirty = True
            elif kind == "background_job":
                self._append_entry(TranscriptEntry("ACTIVITY", text))
            elif kind == "loop_guard":
                action = str(event.meta.get("action", "nudged") or "nudged").lower()
                detail = str(event.meta.get("detail", "") or text)
                self._timeline_milestone(
                    text or "Loop guard triggered",
                    "loop_guard",
                    state="error" if action == "stopped" else "waiting",
                )
                self._set_agent_state(
                    AgentDisplayState.ERROR
                    if action == "stopped"
                    else AgentDisplayState.RETRYING,
                    text or "Loop guard triggered",
                )
                self._show_notice(
                    text or "Loop guard triggered",
                    kind="error" if action == "stopped" else "update",
                    temporary=True,
                    detail=detail,
                )
                if self._session_has_prompt and text:
                    self._append_entry(TranscriptEntry("STATUS", text))
            elif kind == "media_recovery":
                detail = str(event.meta.get("detail", "") or text)
                self._timeline_milestone(
                    text or "Media recovery applied",
                    "media_recovery",
                    state="complete",
                )
                if self.ui.busy:
                    self._set_agent_state(AgentDisplayState.RETRYING, text or "Media recovery")
                self._show_notice(
                    text or "Media recovery applied",
                    kind="update",
                    temporary=True,
                    detail=detail,
                )
                if self._session_has_prompt and text:
                    self._append_entry(TranscriptEntry("STATUS", text))
            elif kind == "deadline_handover":
                toast_text = text if "/work" in text else f"{text} · open /work"
                detail = str(event.meta.get("detail", "") or toast_text)
                self._timeline_milestone(toast_text, "background_job", state="waiting")
                self._show_notice(
                    toast_text,
                    kind="update",
                    temporary=True,
                    detail=detail,
                )
                self._append_entry(TranscriptEntry("ACTIVITY", toast_text))
                self._rail_dirty = True
            elif kind == "llm_start":
                self._begin_thinking_timeline()
                self._set_agent_state(AgentDisplayState.THINKING)
            elif kind == "llm_end":
                self._finish_thinking_timeline(
                    state="error" if "failed" in text.casefold() else "complete"
                )
                self._finish_orphan_activity()
                self._set_agent_state(AgentDisplayState.RUNNING, "Finishing response")
            elif text.startswith("mode set to "):
                self._set_agent_state(AgentDisplayState.READY)
            elif "retry" in text.casefold():
                self._timeline_milestone(text, "retry")
                self._set_agent_state(AgentDisplayState.RETRYING, text)
            elif "compact" in text.casefold():
                self._timeline_milestone(text, "compaction")
                self._set_agent_state(AgentDisplayState.COMPACTING, text)
            elif not self._session_has_prompt:
                if text.startswith("session="):
                    self._pre_prompt_status = "Ready for your first prompt"
                elif text.startswith("title=") or text.startswith("MCP"):
                    pass
                else:
                    self._pre_prompt_status = text
            else:
                self._append_entry(TranscriptEntry("STATUS", text))
        elif event.kind == HostEventKind.STOP:
            self._finish_thinking_timeline()
            self._finish_orphan_activity()
            reason = str(event.meta.get("reason", "")).upper()
            if reason in {"NEED_INPUT", "GET_USER_INPUT"}:
                self._set_agent_state(AgentDisplayState.WAITING_INPUT, text or "Input needed")
            elif reason == "WAIT":
                self._set_agent_state(AgentDisplayState.WAITING, text or "Waiting")
            else:
                self._set_agent_state(AgentDisplayState.READY)
            timeline_state = (
                "waiting"
                if reason in {"NEED_INPUT", "GET_USER_INPUT", "WAIT"}
                else "complete"
            )
            self._timeline_milestone(
                text or ("Waiting for input" if timeline_state == "waiting" else "Completed"),
                "stop",
                state=timeline_state,
            )
            # DONE explanations are internal protocol summaries, not user
            # messages. Keep actionable wait/input states in the transcript.
            if reason != "DONE" and not text.casefold().startswith("completed"):
                self._append_entry(TranscriptEntry("STATUS", text))
        elif event.kind == HostEventKind.DIFF_REVIEW:
            review = event.meta.get("review")
            if review is not None:
                self.push_screen(DiffReviewScreen(self.host, review))

    def _attach_thought(self, text: str) -> None:
        """Attach reasoning to the live activity and the banner ticker."""

        self._last_thought = text
        record = self._activities.get(self._active_activity_id or "")
        if record is not None:
            record.thought = text if not record.thought else f"{record.thought}\n{text}"
        self._update_working_banner()

    def _activity_id(self, event: HostEvent, *, allow_active: bool = True) -> str:
        activity_id = str(event.meta.get("activity_id", "") or "")
        if activity_id:
            return activity_id
        if allow_active and self._active_activity_id:
            return self._active_activity_id
        return f"activity-{next(self._activity_seq)}"

    def _start_activity(self, event: HostEvent) -> None:
        activity_id = self._activity_id(event, allow_active=False)
        detail = str(event.meta.get("detail", "") or "")
        tool = str(event.meta.get("tool", "tool"))
        if re.search(
            r"\b(pytest|test|tests|ruff|mypy|lint|typecheck|build|cargo check)\b",
            f"{event.text} {detail}",
            re.I,
        ):
            tool = "validation"
        record = ActivityRecord(
            activity_id=activity_id,
            label=event.text or tool,
            tool=tool,
            detail=detail,
        )
        self._activities[activity_id] = record
        self._timeline_history.append(record)
        self._active_activity_id = activity_id
        self._last_thought = ""
        self._activity_unread_lines = 0
        self._set_agent_state(AgentDisplayState.RUNNING, record.label)
        output = self.query_one("#activity-output", RichLog)
        output.clear()
        live = self.query_one("#live-activity", Vertical)
        live.styles.display = "none"
        self._activity_title_signature = None
        self._update_working_banner()

    def _queue_activity_output(self, event: HostEvent) -> None:
        activity_id = self._activity_id(event)
        record = self._activities.get(activity_id)
        if record is None:
            record = ActivityRecord(activity_id=activity_id, label="shell output", tool="shell")
            self._activities[activity_id] = record
            self._active_activity_id = activity_id
            self._set_agent_state(AgentDisplayState.RUNNING, record.label)
        live = self.query_one("#live-activity", Vertical)
        if live.styles.display != "block":
            live.styles.display = "block"
        stream = str(event.meta.get("stream", "stdout"))
        record.append(event.text, self.host.config.max_output_chars)
        self._resize_activity_output()
        self._working_status_signature = None
        self._update_activity_title()
        self._update_working_status()
        self._update_working_banner()
        self._stream_fragments.append((stream, event.text))
        if self._stream_timer is None:
            self._stream_timer = self.set_timer(STREAM_FLUSH_SECONDS, self._flush_stream)

    def _flush_stream(self) -> None:
        self._stream_timer = None
        if not self._app_mounted:
            self._stream_fragments.clear()
            return
        if not self._stream_fragments:
            return
        log = self.query_one_optional("#activity-output", RichLog)
        if log is None:
            self._stream_fragments.clear()
            return
        grouped: list[tuple[str, list[str]]] = []
        for stream, fragment in self._stream_fragments:
            if grouped and grouped[-1][0] == stream:
                grouped[-1][1].append(fragment)
            else:
                grouped.append((stream, [fragment]))
        self._stream_fragments.clear()
        follow = log.is_vertical_scroll_end or len(log.lines) == 0
        new_lines = 0
        for stream, fragments in grouped:
            color = self.theme_palette.error if stream == "stderr" else self.theme_palette.text
            chunk = "".join(fragments)
            new_lines += chunk.count("\n") + (0 if chunk.endswith("\n") else 1)
            # RichLog already ends each write with a line break.
            log.write(Text(chunk.removesuffix("\n"), style=color), scroll_end=follow)
        if not follow:
            self._activity_unread_lines += new_lines
            self._update_activity_title()

    def _finish_activity(self, event: HostEvent) -> None:
        activity_id = self._activity_id(event)
        record = self._activities.pop(activity_id, None)
        if record is None:
            record = ActivityRecord(
                activity_id=activity_id,
                label=event.text or "activity",
                tool=str(event.meta.get("tool", "tool")),
            )
            self._timeline_history.append(record)
        result_status = str(event.meta.get("result_status", "complete")).lower().strip()
        cancelled = result_status == "cancelled" or bool(event.meta.get("cancelled", False))
        record.state = (
            "cancelled"
            if cancelled
            else "error"
            if result_status in {"error", "failed", "fail"}
            else "complete"
        )
        record.result = str(
            event.meta.get("error_detail") or event.meta.get("result_preview") or event.text
        )
        record.media_count = int(event.meta.get("media_count", 0) or 0)
        record.media_summary = str(event.meta.get("media_summary", "") or "")
        record.mcp_error_kind = str(event.meta.get("mcp_error_kind", "") or "").lower().strip()
        if cancelled and not record.output:
            p_out = str(event.meta.get("partial_stdout", "") or "")
            p_err = str(event.meta.get("partial_stderr", "") or "")
            if p_out:
                record.append(p_out, self.host.config.max_output_chars)
            if p_err:
                record.append(p_err, self.host.config.max_output_chars)
        record.partial_output = bool(
            event.meta.get("partial_output", False) or (cancelled and bool(record.output))
        )
        record.finished_at = time.monotonic()
        self._activity_history.append(record)
        if self._active_activity_id == activity_id:
            self._active_activity_id = None
        self._activity_title_signature = None
        completion = _completed_activity_label(
            record.label,
            failed=record.state == "error",
            cancelled=cancelled,
            partial_output=record.partial_output,
            mcp_error_kind=record.mcp_error_kind,
            media_summary=record.media_summary,
        )
        result_preview = str(event.meta.get("result_preview", "") or "").strip()
        if (
            completion
            and result_preview
            and record.state == "complete"
            and event.meta.get("structured_content")
            and result_preview not in completion
        ):
            completion = f"{completion} · {result_preview}"
        raw_edit_diff = event.meta.get("edit_diff")
        edit_diff = raw_edit_diff if isinstance(raw_edit_diff, str) else ""
        diff_path = str(event.meta.get("diff_path") or "")
        added_lines = int(event.meta.get("added_lines", 0) or 0)
        removed_lines = int(event.meta.get("removed_lines", 0) or 0)
        raw_multi = event.meta.get("edit_diffs")
        edit_diffs_list: list[tuple[str, str, int, int]] = []
        if isinstance(raw_multi, list):
            for item in raw_multi:
                if not isinstance(item, dict):
                    continue
                item_diff = str(item.get("edit_diff") or "")
                if item_diff.strip():
                    edit_diffs_list.append(
                        (
                            str(item.get("path") or item.get("diff_path") or diff_path or "file"),
                            item_diff,
                            int(item.get("added_lines", 0) or 0),
                            int(item.get("removed_lines", 0) or 0),
                        )
                    )
        has_inline_diff = bool(edit_diff.strip() or edit_diffs_list)
        if has_inline_diff:
            touched = [p for p, _, _, _ in edit_diffs_list if p] or ([diff_path] if diff_path else [])
            for path_str in touched:
                norm_p = path_str.replace("\\", "/").removeprefix("./")
                if norm_p:
                    with contextlib.suppress(ValueError):
                        self._recent_touched_files.remove(norm_p)
                    self._recent_touched_files.appendleft(norm_p)
            self._schedule_workspace_index_refresh(force=True)
        duplicate = bool(
            completion
            and not has_inline_diff
            and self._transcript_entries
            and self._transcript_entries[-1].role == "ACTIVITY"
            and self._transcript_entries[-1].text == completion
        )
        if completion and not duplicate:
            self._append_entry(
                TranscriptEntry(
                    "ACTIVITY",
                    completion,
                    activity_id=activity_id,
                    diff_path=diff_path,
                    edit_diff=edit_diff,
                    added_lines=added_lines,
                    removed_lines=removed_lines,
                    edit_diffs=tuple(edit_diffs_list),
                )
            )
        self.query_one("#live-activity", Vertical).styles.display = "none"
        self._activity_unread_lines = 0
        if self.ui.busy:
            active_subs = [
                item
                for item in self._subagent_roster.values()
                if item.get("state") in {"queued", "running"}
            ]
            if active_subs:
                self._set_agent_state(
                    AgentDisplayState.RUNNING,
                    f"{len(active_subs)} subagents active"
                    if len(active_subs) > 1
                    else f"Agent {active_subs[0].get('agent', '')}".strip(),
                )
            else:
                self._set_agent_state(AgentDisplayState.THINKING)
        else:
            self._set_agent_state(AgentDisplayState.READY)
        self._update_working_banner()

    def _finish_orphan_activity(self, *, state: str = "complete") -> None:
        activity_id = self._active_activity_id
        if not activity_id:
            return
        record = self._activities.get(activity_id)
        if record is None:
            return
        self._flush_stream()
        suffix = "complete" if state == "complete" else "interrupted"
        self._finish_activity(
            HostEvent(
                HostEventKind.TOOL_FINISH,
                f"{record.label} {suffix}",
                meta={
                    "activity_id": activity_id,
                    "tool": record.tool,
                    "result_status": state,
                },
            )
        )

    def _reset_transient_turn_widgets(self, *, state: str = "complete") -> None:
        if self._stream_timer is not None:
            self._stream_timer.stop()
            self._stream_timer = None
        if self._active_activity_id:
            self._finish_orphan_activity(state=state)
        self._stream_fragments.clear()
        self._activities.clear()
        self._active_activity_id = None
        self._activity_unread_lines = 0
        self._activity_title_signature = None
        self._subagent_roster.clear()
        self._subagent_logged_queued.clear()
        self._update_subagent_strip()
        self._clear_model_stream_preview()
        self._model_call_id = ""
        self._turn_started_at = None
        with contextlib.suppress(Exception):
            self.query_one("#live-activity", Vertical).styles.display = "none"

    @staticmethod
    def _effective_composer_cursor(composer: ComposerTextArea) -> tuple[int, int] | None:
        if getattr(composer, "_cursor_from_load", False) and composer.cursor_location == (0, 0):
            return None
        return composer.cursor_location

    def _mention_agent_candidates(self) -> list[tuple[str, str]]:
        """Return cached built-in + workspace agent candidates without blocking the UI thread."""

        cached = getattr(self, "_cached_mention_agents", None)
        if isinstance(cached, list) and cached:
            return cached
        from noah_code.agents import builtin_agents

        defaults = [(spec.name, spec.description) for spec in builtin_agents()]
        self._cached_mention_agents = defaults
        self._refresh_mention_agents_async()
        return defaults

    @work(exclusive=True, group="mention-agents")
    async def _refresh_mention_agents_async(self) -> None:
        from noah_code.agents import discover_agents

        try:
            specs = await asyncio.to_thread(discover_agents, Path(self.host.workspace.root))
        except Exception:  # noqa: BLE001
            return
        self._cached_mention_agents = [(spec.name, spec.description) for spec in specs]
        self._refresh_open_mention_suggestions()

    @work(exclusive=True, group="workspace-symbols")
    async def _refresh_workspace_symbols_async(self) -> None:
        from noah_code.tools.lsp_tools import RepositoryMap

        try:
            root = Path(self.host.workspace.root)
            repo_map = RepositoryMap(root)
            raw_syms = await asyncio.to_thread(repo_map.build, "", limit=250)
        except Exception:  # noqa: BLE001
            return
        self._cached_workspace_symbols = [
            WorkspaceSymbol(
                name=str(sym.name),
                kind=str(sym.kind),
                path=str(sym.path),
                line=int(sym.line) if getattr(sym, "line", None) is not None else None,
            )
            for sym in raw_syms
        ]
        self._workspace_symbols_refreshed_at = time.monotonic()
        self._refresh_open_mention_suggestions()

    def _workspace_symbol_candidates(self, query: str) -> list[WorkspaceSymbol]:
        _ = query
        now = time.monotonic()
        if (
            not self._cached_workspace_symbols
            or (now - self._workspace_symbols_refreshed_at) >= 15.0
        ):
            self._refresh_workspace_symbols_async()
        return list(self._cached_workspace_symbols)

    def _git_modified_files(self) -> tuple[str, ...]:
        snap = self._repository_snapshot
        if snap is not None and snap.paths:
            return snap.paths
        return ()

    def _matching_command_suggestions(
        self,
        text: str,
        cursor_location: tuple[int, int] | None = None,
    ) -> Sequence[CommandSuggestion | MenuItem]:
        query = text.strip()
        mention = _active_mention(text, cursor_location)
        if mention is not None:
            self._active_suggestion_query = mention
            root = Path(self.host.workspace.root)
            if get_cached_workspace_index(root) is None:
                self._schedule_workspace_index_refresh()
            ranked = ranked_mention_suggestions(
                root,
                mention,
                limit=8,
                agents=self._mention_agent_candidates(),
                symbol_provider=self._workspace_symbol_candidates,
                recent_files=list(self._recent_touched_files),
                git_modified=self._git_modified_files(),
                non_blocking=True,
            )
            return list(menu_items_from_mentions(ranked))
        skill = _active_skill(text, cursor_location)
        if skill is not None:
            self._active_suggestion_query = skill
            raw_skill_query = skill[1:].lower()
            try:
                infos = list(self.host.list_skill_infos())
            except Exception:  # noqa: BLE001
                infos = []
            doc_skills = [info for info in infos if getattr(info, "document_skill", False)]
            prefix_matches = [
                info
                for info in doc_skills
                if str(info.name).lower().startswith(raw_skill_query)
            ]
            prefix_names = {str(info.name) for info in prefix_matches}
            substring_matches = [
                info
                for info in doc_skills
                if str(info.name) not in prefix_names
                and raw_skill_query
                in f"{info.name} {getattr(info, 'description', '')}".lower()
            ]
            return [
                CommandSuggestion(
                    f"${info.name} ",
                    getattr(info, "description", "") or "Activate skill",
                    "Skills",
                )
                for info in [*prefix_matches, *substring_matches]
            ]
        if "\n" in text:
            self._active_suggestion_query = ""
            return []
        if not query.startswith("/"):
            self._active_suggestion_query = ""
            return []
        self._active_suggestion_query = query
        raw_lowered = text.lstrip().lower()
        if raw_lowered.startswith("/mode "):
            mode_query = raw_lowered.removeprefix("/mode ").strip()
            mode_options = [
                CommandSuggestion("/mode build", "Switch to build mode", "Agent"),
                CommandSuggestion("/mode plan", "Switch to plan mode", "Agent"),
            ]
            if not mode_query:
                return mode_options
            return [
                item
                for item in mode_options
                if item.invocation.rsplit(" ", 1)[-1].startswith(mode_query)
            ]
        if raw_lowered.startswith("/animations "):
            animation_query = raw_lowered.removeprefix("/animations ").strip()
            animation_options = [
                CommandSuggestion("/animations on", "Enable interface motion", "Settings"),
                CommandSuggestion(
                    "/animations off", "Use a static ASCII activity indicator", "Settings"
                ),
            ]
            if not animation_query:
                return animation_options
            return [
                item
                for item in animation_options
                if item.invocation.rsplit(" ", 1)[-1].startswith(animation_query)
            ]
        if raw_lowered.startswith("/plan "):
            plan_query = raw_lowered.removeprefix("/plan ").strip()
            plan_options = [
                CommandSuggestion("/plan", "Show the pinned plan", "Project"),
                CommandSuggestion("/plan clear", "Clear the pinned plan", "Project"),
            ]
            if not plan_query:
                return plan_options
            return [item for item in plan_options if plan_query in item.invocation]
        if raw_lowered.startswith("/memory "):
            memory_query = raw_lowered.removeprefix("/memory ").strip()
            memory_options = [
                CommandSuggestion("/memory", "Show project memory", "Project"),
                CommandSuggestion("/memory save ", "Remember a convention", "Project"),
                CommandSuggestion("/memory forget ", "Drop a convention", "Project"),
                CommandSuggestion("/memory clear", "Clear project memory", "Project"),
            ]
            if not memory_query:
                return memory_options
            return [item for item in memory_options if memory_query in item.invocation]
        if raw_lowered.startswith("/stash "):
            stash_query = raw_lowered.removeprefix("/stash ").strip()
            stash_options = [
                CommandSuggestion("/stash list", "List saved prompt drafts", "Project"),
                CommandSuggestion("/stash push ", "Push a draft onto the stash", "Project"),
                CommandSuggestion("/stash pop", "Pop the latest stashed draft into composer", "Project"),
                CommandSuggestion("/stash apply", "Apply a stashed draft without popping", "Project"),
                CommandSuggestion("/stash drop", "Drop the latest stashed draft", "Project"),
            ]
            if not stash_query:
                return stash_options
            return [item for item in stash_options if stash_query in item.invocation]
        if raw_lowered.startswith("/export "):
            export_query = raw_lowered.removeprefix("/export ").strip()
            export_options = [
                CommandSuggestion("/export md", "Export current session as Markdown", "Session"),
                CommandSuggestion("/export json", "Export current session as JSON", "Session"),
            ]
            if not export_query:
                return export_options
            return [item for item in export_options if export_query in item.invocation]
        if raw_lowered.startswith("/reasoning "):
            reason_query = raw_lowered.removeprefix("/reasoning ").strip()
            reason_options = [
                CommandSuggestion("/reasoning cycle", "Cycle to the next reasoning effort", "Model"),
                CommandSuggestion("/reasoning default", "Let the provider/model decide", "Model"),
                CommandSuggestion("/reasoning low", "Low reasoning effort", "Model"),
                CommandSuggestion("/reasoning medium", "Medium reasoning effort", "Model"),
                CommandSuggestion("/reasoning high", "High reasoning effort", "Model"),
                CommandSuggestion("/reasoning xhigh", "Extra-high reasoning effort", "Model"),
            ]
            if not reason_query:
                return reason_options
            return [item for item in reason_options if reason_query in item.invocation]
        if raw_lowered.startswith("/theme "):
            theme_query = raw_lowered.removeprefix("/theme ").strip()
            theme_options = [
                CommandSuggestion(
                    f"/theme {AUTO_THEME_NAME}",
                    "Follow host terminal dark/light polarity",
                    "Settings",
                ),
                *(
                    CommandSuggestion(f"/theme {theme.name}", theme.description, "Settings")
                    for theme in available_themes().values()
                ),
            ]
            if not theme_query:
                return theme_options
            return [
                item
                for item in theme_options
                if theme_query in item.invocation.rsplit(" ", 1)[-1].lower()
            ]
        commands = list(self._base_commands)
        lowered = query.lower()
        if lowered.startswith("/config"):
            if self._config_commands is None:
                self._config_commands = config_command_suggestions(self.host.config)
            commands.extend(self._config_commands)
        prefix = [item for item in commands if item.invocation.lower().startswith(lowered)]
        if prefix or lowered == "/":
            return list(prefix)
        token = lowered.lstrip("/")
        return [
            item for item in commands if token in f"{item.invocation} {item.description}".lower()
        ]

    def _update_command_suggestions(
        self, text: str, cursor_location: tuple[int, int] | None = None
    ) -> None:
        self._suggestion_matches = list(self._matching_command_suggestions(text, cursor_location))
        self._suggestion_index = 0
        self._render_suggestions()

    @on(CommandSuggestions.WidthChanged)
    def _suggestions_resized(self) -> None:
        if self._app_mounted and self._suggestion_matches:
            self._render_suggestions()

    def _render_suggestions(self) -> None:
        widget = self.query_one("#command-suggestions", Static)
        if not self._suggestion_matches:
            widget.update("")
            widget.styles.display = "none"
            self.update_chrome()
            return
        # Reserve space for the menu heading, composer, footer and some transcript.
        window_size = min(
            3 if self.screen.has_class("compact") else 5,
            max(1, self.size.height - self._composer_rows - 6),
        )
        widget.update(command_menu_renderable(
            self._suggestion_matches,
            self._suggestion_index,
            width=widget.content_size.width or max(8, min(106, self.size.width - 8)),
            window_size=window_size,
            palette=self.theme_palette,
            query=self._active_suggestion_query,
            show_category_pills=not self._suggestion_matches[0].invocation.startswith("/"),
        ))
        widget.styles.display = "block"
        self._update_context_hint(self._suggestion_hint())

    def _suggestion_hint(self) -> str:
        invocation = self._suggestion_matches[self._suggestion_index].invocation
        if _runs_on_selection(invocation):
            return "Enter run · Esc close · ↑/↓ choose · Tab edit"
        return "Enter insert · Esc close · ↑/↓ choose"

    def action_edit_suggestion(self) -> None:
        self.accept_suggestion()

    def action_close_suggestions(self) -> None:
        self.close_suggestions()

    def move_suggestion(self, delta: int) -> None:
        if not self._suggestion_matches:
            return
        self._suggestion_index = (self._suggestion_index + delta) % len(self._suggestion_matches)
        self._render_suggestions()

    def action_select_suggestion(self, index: int) -> None:
        if 0 <= index < len(self._suggestion_matches):
            self._suggestion_index = index
            self.accept_suggestion(submit=True)

    def accept_suggestion(self, *, submit: bool = False) -> None:
        if not self._suggestion_matches:
            return
        invocation = self._suggestion_matches[self._suggestion_index].invocation
        insertion = _command_insertion(invocation)
        composer = self.query_one("#composer", ComposerTextArea)
        current = composer.text
        cursor = self._effective_composer_cursor(composer)
        if invocation.startswith("/"):
            query = current.strip().lower()
            head = invocation.split(" [", 1)[0].rstrip().lower()
            if submit and (
                query == invocation.lower()
                or (query.startswith(head + " ") and not invocation.lower().startswith(query))
            ):
                insertion = current.strip()
            self._skip_suggestion_text = insertion
            composer.text = insertion
            composer.cursor_location = (0, len(insertion))
        elif invocation.startswith("$"):
            replaced, location = _replace_active_skill(current, insertion, cursor)
            self._skip_suggestion_text = replaced
            composer.text = replaced
            composer.cursor_location = location
        else:
            replaced, location = _replace_active_mention(current, insertion, cursor)
            self._skip_suggestion_text = replaced
            composer.text = replaced
            composer.cursor_location = location
        self.close_suggestions()
        composer.focus()
        if submit:
            self._submit_command_choice(invocation)

    def _submit_command_choice(self, invocation: str) -> None:
        """Run chosen commands; leave mentions and required arguments editable."""
        if _runs_on_selection(invocation):
            self.action_submit()

    def close_suggestions(self) -> None:
        self._suggestion_matches = []
        self._render_suggestions()

    def _resize_composer(self, text: str) -> None:
        if not self._app_mounted:
            return
        composer = self.query_one("#composer", ComposerTextArea)
        maximum = max(5, self.size.height // 2) if self._composer_expanded else 8
        if self.screen.has_class("compact") and not self._composer_expanded:
            maximum = 5
        rows = min(max(composer.wrapped_document.height + 2, 3), maximum)
        if self._composer_expanded:
            rows = maximum
        if rows == self._composer_rows:
            return
        self._composer_rows = rows
        composer.styles.height = rows

    def action_expand_composer(self) -> None:
        if isinstance(self.screen, ModalScreen):
            return
        self._composer_expanded = not self._composer_expanded
        composer = self.query_one("#composer", ComposerTextArea)
        composer.set_class(self._composer_expanded, "composer-expanded")
        self._resize_composer(composer.text)
        composer.focus()
        self.update_chrome(force=True)

    def _replace_composer_draft(self, text: str) -> None:
        composer = self.query_one("#composer", ComposerTextArea)
        if composer.text.strip() and composer.text != text:
            self._composer_drafts.append(composer.text)
            self._show_notice("Draft saved · Alt+Z restores it", temporary=True)
        composer.replace(text, (0, 0), composer.document.end)
        composer.cursor_location = composer.document.end
        composer.focus()

    def action_restore_draft(self) -> None:
        if isinstance(self.screen, ModalScreen) or not self._composer_drafts:
            return
        composer = self.query_one("#composer", ComposerTextArea)
        composer.replace(self._composer_drafts.pop(), (0, 0), composer.document.end)
        composer.cursor_location = composer.document.end
        composer.focus()

    def _collect_prompt_history(self) -> list[str]:
        """Merge in-memory session prompts with cross-session persisted history."""

        seen: set[str] = set()
        prompts: list[str] = []
        for entry in reversed(self._transcript_entries):
            if entry.role != "YOU":
                continue
            prompt = entry.text.strip()
            if prompt and prompt not in seen:
                seen.add(prompt)
                prompts.append(prompt)
        getter = getattr(self.host, "list_prompt_history", None)
        if callable(getter):
            with contextlib.suppress(Exception):
                for raw in getter() or ():
                    if not isinstance(raw, str):
                        continue
                    prompt = raw.strip()
                    if prompt and prompt not in seen:
                        seen.add(prompt)
                        prompts.append(prompt)
        return prompts

    def cycle_composer_history(self, delta: int) -> bool:
        """Step backward (delta=-1) or forward (delta=+1) through prompt history."""

        composer = self.query_one("#composer", ComposerTextArea)
        if delta < 0:
            if self._history_index is None:
                prompts = self._collect_prompt_history()
                if not prompts:
                    return False
                self._history_prompts = prompts
                self._history_stash = composer.text
                self._history_index = 0
            else:
                if not self._history_prompts:
                    return False
                self._history_index = min(
                    self._history_index + 1, len(self._history_prompts) - 1
                )
            target = self._history_prompts[self._history_index]
            first_line = target.split("\n", 1)[0]
            self._history_applied_text = target
            self._skip_suggestion_text = target
            composer.replace(target, (0, 0), composer.document.end)
            composer.cursor_location = (0, len(first_line))
            self.close_suggestions()
            return True
        if delta > 0 and self._history_index is not None:
            if self._history_index <= 0:
                target = self._history_stash
                self._history_index = None
                self._history_prompts = []
            else:
                self._history_index -= 1
                target = self._history_prompts[self._history_index]
            self._history_applied_text = target
            self._skip_suggestion_text = target
            composer.replace(target, (0, 0), composer.document.end)
            composer.cursor_location = composer.document.end
            self.close_suggestions()
            return True
        return False

    def _run_external_editor(self, cmd: list[str]) -> subprocess.CompletedProcess[Any]:
        try:
            cm = self.suspend()
            cm.__enter__()
        except SuspendNotSupported:
            return subprocess.run(cmd, check=False)
        try:
            return subprocess.run(cmd, check=False)
        finally:
            cm.__exit__(*sys.exc_info())

    def action_edit_prompt_external(self) -> None:
        """Open the current composer draft in $VISUAL / $EDITOR / vi."""

        if isinstance(self.screen, ModalScreen):
            return
        composer = self.query_one("#composer", ComposerTextArea)
        raw_editor = (
            (os.environ.get("VISUAL") or "").strip()
            or (os.environ.get("EDITOR") or "").strip()
            or "vi"
        )
        try:
            editor = shlex.split(raw_editor) or ["vi"]
        except ValueError:
            editor = [raw_editor]
        fd, raw_tmp = tempfile.mkstemp(prefix="noah-prompt-", suffix=".md")
        tmp_file = Path(raw_tmp)
        try:
            os.chmod(fd, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(composer.text)
            result = self._run_external_editor([*editor, str(tmp_file)])
            if result.returncode == 0 and tmp_file.is_file():
                edited = tmp_file.read_text(encoding="utf-8").rstrip("\r\n")
                self._skip_suggestion_text = edited
                composer.replace(edited, (0, 0), composer.document.end)
                composer.cursor_location = composer.document.end
                self.close_suggestions()
                composer.focus()
            elif result.returncode != 0:
                self._show_notice(
                    f"Editor exited with code {result.returncode} · kept draft",
                    temporary=True,
                )
        except Exception as exc:  # noqa: BLE001
            self._show_notice(f"Could not open editor: {exc}", kind="error", temporary=True)
        finally:
            with contextlib.suppress(OSError):
                tmp_file.unlink(missing_ok=True)

    @on(TextArea.Changed, "#composer")
    def _composer_changed(self, event: TextArea.Changed) -> None:
        text = event.text_area.text
        if self._history_applied_text == text:
            self._history_applied_text = None
        else:
            self._history_applied_text = None
            self._history_index = None
            self._history_prompts = []
        if self._skip_suggestion_text == text:
            self._skip_suggestion_text = None
        else:
            self._skip_suggestion_text = None
            cursor = self._effective_composer_cursor(event.text_area)  # type: ignore[arg-type]
            self._update_command_suggestions(text, cursor)
        if self._paste_chips and self._paste_chips.prune_unused(text) > 0:
            self._update_input_context()
        self._resize_composer(text)

    @on(TextArea.SelectionChanged, "#composer")
    def _composer_selection_changed(self, event: TextArea.SelectionChanged) -> None:
        if not self._suggestion_matches:
            return
        first = self._suggestion_matches[0].invocation
        if not first.startswith(("@", "$")):
            return
        text = event.text_area.text
        cursor = self._effective_composer_cursor(event.text_area)  # type: ignore[arg-type]
        if (first.startswith("@") and _active_mention(text, cursor) is None) or (
            first.startswith("$") and _active_skill(text, cursor) is None
        ):
            self.close_suggestions()

    @on(ComposerTextArea.Submitted, "#composer")
    def _composer_submitted(self) -> None:
        self.action_submit()

    async def request_approval(self, request: ApprovalRequest) -> ApprovalChoice:
        previous = self._agent_state
        result: ApprovalChoice | None = None
        timeline = self._timeline_begin(
            f"Approval · {request.decision.category}",
            "approval",
            detail=f"{request.decision.target}\n{request.decision.reason}",
        )
        self._set_agent_state(AgentDisplayState.WAITING_APPROVAL, "Permission required")
        self.update_chrome(force=True)
        try:
            result = await self.push_screen_wait(ApprovalModal(request))
        except asyncio.CancelledError:
            # The turn was cancelled while the modal was up; dismissing it here
            # keeps input from being blocked by a stranded overlay.
            self._dismiss_stranded_modal()
            raise
        finally:
            self._timeline_finish(
                timeline,
                state="complete" if result is not None else "error",
                result=getattr(result, "value", "cancelled"),
            )
            if self._agent_state == AgentDisplayState.WAITING_APPROVAL:
                self._set_agent_state(
                    previous
                    if previous in _ANIMATED_STATES
                    else (AgentDisplayState.THINKING if self.ui.busy else AgentDisplayState.READY)
                )
                self.update_chrome(force=True)
        return result if result is not None else ApprovalChoice.REJECT

    async def request_questions(self, prompts: list[QuestionPrompt]) -> QuestionAnswer:
        selections: list[str] = []
        custom_parts: list[str] = []
        for number, prompt in enumerate(prompts, start=1):
            previous = self._agent_state
            result: QuestionAnswer | None = None
            skipped = False
            timeline = self._timeline_begin(
                f"Input requested · {prompt.header}",
                "input",
                detail=prompt.prompt,
            )
            self._set_agent_state(AgentDisplayState.WAITING_INPUT, prompt.header)
            self.update_chrome(force=True)
            try:
                result = await self.push_screen_wait(
                    QuestionModal(prompt, number=number, total=len(prompts))
                )
                skipped = result is None
            except asyncio.CancelledError:
                self._dismiss_stranded_modal()
                raise
            finally:
                self._timeline_finish(
                    timeline,
                    state="complete" if result is not None or skipped else "waiting",
                    result="Skipped by user" if skipped else "",
                )
                if self._agent_state == AgentDisplayState.WAITING_INPUT:
                    self._set_agent_state(
                        previous
                        if previous in _ANIMATED_STATES
                        else (
                            AgentDisplayState.THINKING if self.ui.busy else AgentDisplayState.READY
                        )
                    )
                    self.update_chrome(force=True)
            if result is None:
                continue
            selections.extend(result.selections)
            if result.custom:
                custom_parts.append(result.custom)
        return QuestionAnswer(selections=selections, custom=" ".join(custom_parts).strip())

    def _dismiss_stranded_modal(self) -> None:
        """Dismiss modals left on screen by a cancelled push_screen_wait await.

        QuestionModal can stack a TextPromptModal for its Other free-text
        answer, and Ctrl+D can stack a DiffReviewScreen over a modal, so every
        blocking overlay above the base screen is released cleanly.
        """

        with contextlib.suppress(Exception):
            dismissable = (ApprovalModal, QuestionModal, TextPromptModal)
            if any(isinstance(screen, dismissable) for screen in self.screen_stack):
                while len(self.screen_stack) > 1 and isinstance(
                    self.screen, (*dismissable, DiffReviewScreen, ConfirmationModal)
                ):
                    self.screen.dismiss(None)
                for screen in reversed(list(self.screen_stack[1:])):
                    if isinstance(screen, dismissable):
                        screen.dismiss(None)

    @work(exclusive=True, group="keyboard-help")
    async def action_show_help(self) -> None:
        focused = self.focused
        if isinstance(focused, ComposerTextArea):
            focus_name = "Composer"
        elif isinstance(focused, SelectableRichLog):
            focus_name = "Transcript"
        elif focused is None:
            focus_name = "Global"
        else:
            focus_name = str(focused.id or type(focused).__name__).replace("-", " ").title()
        shortcuts = [
            ("Enter / Click", "Run the selected command", "Composer"),
            ("Enter", "Send prompt", "Composer"),
            ("Shift+Enter / Ctrl+J", "Insert a new line", "Composer"),
            ("/", "Search commands", "Composer"),
            ("@path", "Attach a workspace file", "Composer"),
            ("$skill", "Activate a document skill inline", "Composer"),
            ("↑ / ↓", "Move through suggestions or prompt history", "Composer"),
            ("Tab / Shift+Tab", "Complete suggestions or move focus forward / back", "Composer"),
            ("Ctrl+E", "Edit the current prompt in $EDITOR", "Composer"),
            ("Ctrl+B", "Toggle Build and Plan", "Global"),
            ("Alt+Enter", "Expand or collapse the prompt editor", "Composer"),
            ("Alt+Z", "Restore a draft replaced by a picker", "Composer"),
            ("Ctrl+A / Cmd+A", "Select all prompt text", "Composer"),
            ("Ctrl+X / Cmd+X", "Cut selected prompt text, or the current line", "Composer"),
            ("Ctrl+C / V", "Copy a selection or paste into the prompt", "Composer"),
            ("Ctrl+Z / Ctrl+Y", "Undo or redo prompt edits", "Composer"),
            ("Home / End", "Move to the start or end of the prompt line", "Composer"),
            ("Ctrl+Home / Ctrl+End", "Move to the start or end of the whole prompt; Shift selects", "Composer"),
            ("Ctrl+C", "Stop the active turn and pause its queue; twice while idle quits", "Global"),
            ("Ctrl+P / Ctrl+K", "Open the unified command palette", "Global"),
            ("Ctrl+L", "Open the 1-step model picker", "Global"),
            ("Alt+V / Ctrl+X v", "Cycle reasoning effort without a modal", "Global"),
            ("Ctrl+O", "Browse all workspace sessions", "Global"),
            ("Ctrl+R", "Search and recall a prior prompt", "Composer"),
            ("Ctrl+T", "Expand or collapse live tool output", "Global"),
            ("Alt+↑", "Recall the newest queued prompt", "Composer"),
            ("Alt+E", "Choose the reasoning effort", "Global"),
            ("Ctrl+N", "Start a new session", "Global"),
            ("F2", "Search the activity timeline and captured output", "Global"),
            ("F3", "Search loaded conversation history", "Global"),
            ("F4 / Alt+I", "Inspect agents, jobs, and terminals", "Global"),
            ("F5", "Manage queued prompts and attachments", "Global"),
            ("F6", "Expand the latest notice or error", "Global"),
            ("F7", "Inspect active context sources", "Global"),
            ("F8", "Show or hide the context sidebar", "Global"),
            ("F9", "Choose a team workflow", "Global"),
            ("Ctrl+D", "Review current file changes", "Global"),
            ("Ctrl+F", "Find text in the current transcript", "Transcript"),
            ("Alt+C", "Copy the latest fenced code block", "Transcript"),
            ("Shift+F7", "Focus or leave the scrollable context rail", "Global"),
            ("? / F1", "Search this keyboard reference", "Global"),
            ("Ctrl+X <key>", "Leader chords (m models, t themes, d diff, s sessions, l timeline, f fork, u undo, e export, k palette, n new, v reasoning, b sidebar, w work, a activity, q queue, ? help)", "Global"),
            ("Ctrl+]", "Jump to the latest transcript and tool output", "Transcript"),
            ("Mouse drag", "Select and copy transcript text", "Transcript"),
            ("Page Up / Down", "Read older or newer output", "Transcript"),
            ("Ctrl+Home", "Load older persisted history", "History"),
            ("U / J", "Reorder queued follow-up prompts", "Queue"),
            ("D", "Remove a queued prompt or attachment", "Queue"),
            ("E", "Edit the selected waiting prompt", "Queue"),
            ("R", "Resume waiting prompts", "Queue"),
            ("X", "Discard all waiting prompts and attachments", "Queue"),
        ]
        ordered = sorted(
            enumerate(shortcuts),
            key=lambda item: (
                item[1][2] != focus_name,
                item[1][2] != "Global",
                item[0],
            ),
        )
        rows = [
            (f"shortcut:{index}", f"{keys:<16} {action}", context)
            for index, (keys, action, context) in ordered
        ]
        await self.push_screen_wait(
            KeyboardHelpScreen(
                f"Keyboard help · {focus_name}",
                rows,
                "Type to search keys or actions · Esc close",
            )
        )

    @work(exclusive=True, group="palette")
    async def action_palette(self) -> None:
        if isinstance(self.screen, ModalScreen):
            return
        ui_actions: list[PaletteItem] = [
            PaletteItem(
                id="__ui_action__:review_changes",
                label="Review file changes",
                category="Actions",
                detail="Open interactive Git diff review",
                shortcut=self._leader_keys.shortcut_for("diff") or "Ctrl+D",
                keywords=("/diff", "diff", "git", "changes"),
                action_kind="ui_action",
            ),
            PaletteItem(
                id="__ui_action__:find_in_transcript",
                label="Find in transcript",
                category="Actions",
                detail="Search and highlight messages in the current conversation",
                shortcut="Ctrl+F",
                keywords=("find", "search", "transcript"),
                action_kind="ui_action",
            ),
            PaletteItem(
                id="__ui_action__:message_timeline",
                label="Message timeline",
                category="Actions",
                detail="Jump to turns, fork, restore prompts/checkpoints, or export",
                shortcut=self._leader_keys.shortcut_for("timeline") or "Ctrl+X l",
                keywords=("/timeline", "timeline", "turns", "rewind"),
                action_kind="ui_action",
            ),
            PaletteItem(
                id="__ui_action__:work_ledger",
                label="Inspector / Work ledger",
                category="Actions",
                detail="Inspect delegated agents, jobs, and terminals",
                shortcut=self._leader_keys.shortcut_for("work_ledger") or "F4",
                keywords=("/work", "work", "jobs", "terminals", "subagents"),
                action_kind="ui_action",
            ),
            PaletteItem(
                id="__ui_action__:activity_history",
                label="Activity history",
                category="Actions",
                detail="Search tool runs, thoughts, and captured output",
                shortcut=self._leader_keys.shortcut_for("activity") or "F2",
                keywords=("activity", "tools", "logs", "f2"),
                action_kind="ui_action",
            ),
            PaletteItem(
                id="__ui_action__:conversation_history",
                label="Conversation history",
                category="Sessions",
                detail="Browse and search persisted session messages",
                shortcut="F3",
                keywords=("history", "messages", "f3"),
                action_kind="ui_action",
            ),
            PaletteItem(
                id="__ui_action__:context_visibility",
                label="Context & token budget",
                category="Tools",
                detail="Inspect active context sources and token budget",
                shortcut="F7",
                keywords=("/context", "context", "tokens"),
                action_kind="ui_action",
            ),
            PaletteItem(
                id="__ui_action__:edit_prompt_external",
                label="Edit prompt in $EDITOR",
                category="Actions",
                detail="Compose or edit the current draft in your external editor",
                shortcut="Ctrl+E",
                keywords=("editor", "vim", "draft"),
                action_kind="ui_action",
            ),
            PaletteItem(
                id="__ui_action__:copy_latest_code",
                label="Copy latest code block",
                category="Actions",
                detail="Copy the most recent fenced code block to clipboard",
                shortcut="Alt+C",
                keywords=("copy", "code", "clipboard"),
                action_kind="ui_action",
            ),
            PaletteItem(
                id="__ui_action__:sessions",
                label="Switch / manage sessions",
                category="Sessions",
                detail="Resume, rename, fork, delete, or branch sessions",
                shortcut=self._leader_keys.shortcut_for("sessions") or "Ctrl+O",
                keywords=("/sessions", "sessions", "switch"),
                action_kind="ui_action",
            ),
            PaletteItem(
                id="__ui_action__:resume_session",
                label="Resume recent chat (last 3)",
                category="Sessions",
                detail="Pick up right where you left off from the last 3 chats in this repo",
                keywords=("/resume", "resume", "recent"),
                action_kind="ui_action",
            ),
            PaletteItem(
                id="__ui_action__:fork_session",
                label="Fork current session",
                category="Sessions",
                detail="Branch the active conversation into a new session",
                shortcut=self._leader_keys.shortcut_for("fork") or "Ctrl+X f",
                keywords=("/fork", "fork", "branch"),
                action_kind="ui_action",
            ),
            PaletteItem(
                id="__ui_action__:export_session",
                label="Export session",
                category="Sessions",
                detail="Export the active conversation to Markdown",
                shortcut=self._leader_keys.shortcut_for("export") or "Ctrl+X e",
                keywords=("/export", "export", "markdown", "json"),
                action_kind="ui_action",
            ),
            PaletteItem(
                id="__ui_action__:toggle_context_rail",
                label="Toggle sidebar",
                category="Actions",
                detail="Show or hide the workspace context rail",
                shortcut=self._leader_keys.shortcut_for("toggle_sidebar") or "F8",
                keywords=("sidebar", "rail", "panel"),
                action_kind="ui_action",
            ),
            PaletteItem(
                id="__ui_action__:toggle_mode",
                label="Switch Build / Plan mode",
                category="Agents",
                detail="Toggle between Build and Plan agent modes",
                shortcut="Ctrl+B",
                keywords=("/mode", "mode", "build", "plan"),
                action_kind="ui_action",
            ),
            PaletteItem(
                id="__ui_action__:model_setup",
                label="Switch model (1-step)",
                category="Models",
                detail="Flat picker across Favorites, Recent, Popular Coding, and Local models",
                shortcut=self._leader_keys.shortcut_for("models") or "Ctrl+L",
                keywords=("/model", "model", "models", "popular coding models"),
                action_kind="ui_action",
            ),
            PaletteItem(
                id="__ui_action__:cycle_reasoning",
                label="Cycle reasoning effort",
                category="Models",
                detail="Step through supported reasoning effort levels with instant toast",
                shortcut=self._leader_keys.shortcut_for("cycle_reasoning") or "Alt+V",
                keywords=("/reasoning", "reasoning", "variant", "cycle"),
                action_kind="ui_action",
            ),
            PaletteItem(
                id="__ui_action__:theme_setup",
                label="Switch interface theme",
                category="Themes",
                detail="Live-preview built-in, auto, and custom JSON themes",
                shortcut=self._leader_keys.shortcut_for("themes") or "Ctrl+X t",
                keywords=("/theme", "theme", "dark", "light", "color"),
                action_kind="ui_action",
            ),
            PaletteItem(
                id="__ui_action__:mcp",
                label="Connect MCP server",
                category="Tools",
                detail="1-click popular MCP presets, Claude/Cursor import, or custom server",
                keywords=("/mcp", "mcp", "server"),
                action_kind="ui_action",
            ),
            PaletteItem(
                id="__ui_action__:skills",
                label="Skills & Claude skills",
                category="Tools",
                detail="Search, activate, or import SKILL.md and Claude skills",
                shortcut="Ctrl+G",
                keywords=("/skills", "skills", "skill"),
                action_kind="ui_action",
            ),
            PaletteItem(
                id="__ui_action__:queue_manager",
                label="Manage prompt queue",
                category="Actions",
                detail="Reorder, edit, or remove queued prompts and attachments",
                shortcut=self._leader_keys.shortcut_for("queue") or "F5",
                keywords=("/queue", "queue", "steer"),
                action_kind="ui_action",
            ),
            PaletteItem(
                id="__ui_action__:team_setup",
                label="Team workflows",
                category="Agents",
                detail="Launch multi-agent Build, Review, or Investigate workflows",
                shortcut="F9",
                keywords=("/team", "team", "agents"),
                action_kind="ui_action",
            ),
            PaletteItem(
                id="__ui_action__:update_noah",
                label="Update Noah Code",
                category="Actions",
                detail="Check for a newer Noah Code release or install an available update",
                keywords=("/update", "/upgrade", "update", "upgrade", "version", "release"),
                action_kind="ui_action",
            ),
        ]

        # Domain quick-jump entries: Sessions, Models, Themes, Agents, Tools.
        session_items: list[PaletteItem] = []
        with contextlib.suppress(Exception):
            current_sid = self.host.meta.session_id if self.host.meta else ""
            for meta in self.host.list_session_metas()[:6]:
                if meta.session_id == current_sid:
                    continue
                session_items.append(
                    PaletteItem(
                        id=f"session:{meta.session_id}",
                        label=meta.title or meta.session_id[:8],
                        category="Sessions",
                        detail=f"Switch to {meta.session_id[:8]} · {meta.mode} · {meta.model}",
                        keywords=("session", meta.session_id, meta.title or ""),
                        action_kind="session",
                        payload=meta.session_id,
                    )
                )

        model_items: list[PaletteItem] = []
        with contextlib.suppress(Exception):
            quick_entries = build_quick_model_entries(
                favorite_keys=self.host.config.ui.favorite_models,
                recent_keys=self.host.config.ui.recent_models,
                active_model=self.host.meta.model if self.host.meta else self.host.config.model,
            )
            for entry in quick_entries[:8]:
                model_items.append(
                    PaletteItem(
                        id=f"model:{entry.key}",
                        label=entry.label,
                        category="Models",
                        detail=f"{entry.provider_label or entry.provider} · {entry.tag}".strip(" ·"),
                        keywords=("model", entry.provider, entry.model_id),
                        action_kind="model",
                        payload=entry,
                    )
                )

        theme_items: list[PaletteItem] = [
            PaletteItem(
                id=f"theme:{AUTO_THEME_NAME}",
                label="Auto (Terminal)",
                category="Themes",
                detail="Follow terminal dark/light polarity",
                keywords=("theme", "auto"),
                action_kind="theme",
                payload=AUTO_THEME_NAME,
            ),
            *(
                PaletteItem(
                    id=f"theme:{pal.name}",
                    label=pal.label,
                    category="Themes",
                    detail=pal.description,
                    keywords=("theme", pal.name, "light" if pal.is_light else "dark"),
                    action_kind="theme",
                    payload=pal.name,
                )
                for pal in available_themes().values()
            ),
        ]

        agent_items: list[PaletteItem] = [
            PaletteItem(
                id=f"agent:{agent_name}",
                label=f"@{agent_name}",
                category="Agents",
                detail=agent_desc,
                keywords=("agent", agent_name),
                action_kind="agent",
                payload=agent_name,
            )
            for agent_name, agent_desc in self._mention_agent_candidates()[:8]
        ]

        tool_items: list[PaletteItem] = []
        with contextlib.suppress(Exception):
            for info in self.host.list_mcp_infos()[:6]:
                srv_name = str(getattr(info, "name", "") or "")
                if not srv_name:
                    continue
                connected = srv_name in getattr(self.host, "_mcp_attached", set())
                tool_items.append(
                    PaletteItem(
                        id=f"mcp:{srv_name}",
                        label=f"MCP: {srv_name}",
                        category="Tools",
                        detail="Connected" if connected else "Connect MCP server",
                        keywords=("mcp", "tool", srv_name),
                        action_kind="mcp",
                        payload=srv_name,
                    )
                )

        unified = build_unified_palette_items(
            commands=self._base_commands,
            ui_actions=ui_actions,
            sessions=session_items,
            models=model_items,
            themes=theme_items,
            agents=agent_items,
            tools=tool_items,
            recent_ids=list(reversed(self._recent_commands)),
            leader=self._leader_keys,
        )
        chosen = await self.push_screen_wait(CommandPaletteModal(unified))
        if chosen is None:
            return
        with contextlib.suppress(ValueError):
            self._recent_commands.remove(chosen.id)
        self._recent_commands.append(chosen.id)
        if chosen.action_kind == "ui_action" or chosen.id.startswith("__ui_action__:"):
            action_name = chosen.id.removeprefix("__ui_action__:")
            method = getattr(self, f"action_{action_name}", None)
            if callable(method):
                result = method()
                if inspect.isawaitable(result):
                    await result
            return
        if chosen.action_kind == "session" and isinstance(chosen.payload, str):
            try:
                switched = await self.host.switch_session(chosen.payload)
                self._show_notice(
                    f"Switched to session {switched.session_id[:8]} · {switched.title}",
                    temporary=True,
                )
            except Exception as exc:  # noqa: BLE001
                self._show_notice(f"Could not switch session: {exc}", kind="error", temporary=True)
            return
        if chosen.action_kind == "model" and isinstance(chosen.payload, ModelPickerEntry):
            await self._apply_quick_model_entry(chosen.payload)
            return
        if chosen.action_kind == "theme" and isinstance(chosen.payload, str):
            await self._save_and_apply_theme(chosen.payload)
            return
        if chosen.action_kind == "agent" and isinstance(chosen.payload, str):
            composer = self.query_one("#composer", ComposerTextArea)
            insertion = f"@{chosen.payload} "
            self._skip_suggestion_text = (composer.text + insertion) if composer.text else insertion
            composer.replace(insertion, *composer.selection, maintain_selection_offset=False)
            composer.focus()
            return
        if chosen.action_kind == "mcp" and isinstance(chosen.payload, str):
            self._run_host_command(f"/mcp connect {chosen.payload}")
            return
        self._replace_composer_draft(_command_insertion(chosen.id))
        self._submit_command_choice(chosen.id)

    @work(exclusive=True, group="prompt-history")
    async def action_prompt_history(self) -> None:
        """Recall a prior prompt into the composer without sending it."""

        if isinstance(self.screen, ModalScreen):
            return
        prompts = self._collect_prompt_history()
        if not prompts:
            self._show_notice("No prior prompts to recall", temporary=True)
            return
        rows = [
            (
                prompt,
                _truncate_middle(" ".join(prompt.split()), 76),
                f"{len(prompt.splitlines())} lines" if "\n" in prompt else "",
            )
            for prompt in prompts
        ]
        choice = await self.push_screen_wait(
            FilteredPicker("Prompt history", rows, "Type to search · Enter recall · Esc keep draft")
        )
        if choice is not None:
            self._replace_composer_draft(choice)

    @work(exclusive=True, group="skills")
    async def action_skills(self) -> None:
        """Open the dedicated searchable skill palette."""

        if not self._agent_ready:
            return
        try:
            infos = self.host.list_skill_infos()
            diag_conflicts: list[Any] = []
            diag_notices: list[str] = []
            diag_fn = getattr(self.host, "skill_diagnostics", None)
            if callable(diag_fn):
                with contextlib.suppress(Exception):
                    raw_diag = diag_fn()
                    if raw_diag is not None and not _is_mock_object(raw_diag):
                        raw_c = getattr(raw_diag, "conflicts", ()) or ()
                        raw_n = getattr(raw_diag, "notices", ()) or ()
                        if isinstance(raw_c, (list, tuple)):
                            diag_conflicts = [c for c in raw_c if not _is_mock_object(c)]
                        if isinstance(raw_n, (list, tuple)):
                            diag_notices = [
                                str(n) for n in raw_n if isinstance(n, str) and n.strip()
                            ]
            conflict_names = {
                str(getattr(item, "name", "") or "").lower()
                for item in diag_conflicts
                if getattr(item, "name", "")
            }
            conflict_names.update(
                str(getattr(item, "registry_name", "") or "").lower()
                for item in diag_conflicts
                if getattr(item, "registry_name", "")
            )
            rows: list[tuple[str, str, str]] = [
                (
                    "__add_skill__",
                    "+ Add skill from folder",
                    "Import a Codex/Claude SKILL.md directory",
                )
            ]
            diag_detail_map: dict[str, tuple[str, str]] = {}
            for idx, conflict in enumerate(diag_conflicts):
                cname = str(getattr(conflict, "name", "skill") or "skill")
                cmsg = str(getattr(conflict, "message", "") or "name conflict")
                csrc = str(getattr(conflict, "source", "") or "")
                row_id = f"__skill_conflict__:{idx}"
                desc = f"conflict · {cmsg}" + (f" · {csrc}" if csrc else "")
                rows.append((row_id, f"! Conflict: {cname}", desc))
                diag_detail_map[row_id] = (f"Skill conflict ({cname}): {cmsg}", desc)
            for idx, notice in enumerate(diag_notices):
                row_id = f"__skill_notice__:{idx}"
                rows.append((row_id, "⚠ Skill notice", notice))
                diag_detail_map[row_id] = (f"Skill notice: {notice}", notice)
            for info in infos:
                label = f"${info.name}" if info.document_skill else info.name
                state = "active" if info.active else "available"
                source_text = str(getattr(info, "source", "") or "")
                source_lower = source_text.lower()
                origin_badge = ""
                if ".claude" in source_lower or "claude" in source_lower:
                    origin_badge = " · Claude skill"
                elif ".codex" in source_lower:
                    origin_badge = " · Codex skill"
                elif ".cursor" in source_lower:
                    origin_badge = " · Cursor skill"
                elif ".agents" in source_lower:
                    origin_badge = " · Portable skill"
                conflict_badge = (
                    " · [conflict]"
                    if (
                        info.name.lower() in conflict_names
                        or info.registry_name.lower() in conflict_names
                    )
                    else ""
                )
                rows.append(
                    (
                        f"skill:{info.registry_name}",
                        label,
                        f"{state}{origin_badge}{conflict_badge} · {info.description} · {source_text}",
                    )
                )
            title_badges: list[str] = []
            if diag_conflicts:
                n = len(diag_conflicts)
                title_badges.append(f"{n} conflict{'s' if n != 1 else ''}")
            if diag_notices:
                n = len(diag_notices)
                title_badges.append(f"{n} notice{'s' if n != 1 else ''}")
            picker_title = (
                f"Skills · {' · '.join(title_badges)}" if title_badges else "Skills"
            )
            choice = await self.push_screen_wait(
                FilteredPicker(
                    picker_title,
                    rows,
                    "Type to search (try 'claude') · Enter use · Add imports SKILL.md folders · Esc close",
                )
            )
            if not choice:
                return
            if choice in diag_detail_map:
                banner_msg, full_detail = diag_detail_map[choice]
                self._show_notice(
                    banner_msg,
                    kind="update",
                    temporary=True,
                    detail=full_detail,
                )
                return
            if choice == "__add_skill__":
                source = await self.push_screen_wait(
                    TextPromptModal(
                        "Add skill folder",
                        "~/path/to/skill",
                        "Folder must contain SKILL.md · copied to ~/.agents/skills",
                    )
                )
                if not source:
                    return
                info = await asyncio.to_thread(self.host.add_skill_from_path, source)
                self._append_entry(
                    TranscriptEntry("STATUS", f"Added ${info.name} from {info.source}")
                )
            else:
                registry_name = choice.removeprefix("skill:")
                info = next(item for item in infos if item.registry_name == registry_name)
                if not info.document_skill:
                    self._append_entry(
                        TranscriptEntry(
                            "STATUS",
                            f"{info.name} is {'active' if info.active else 'available'} as a tool skill",
                        )
                    )
                    return
            composer = self.query_one("#composer", ComposerTextArea)
            composer.replace(f"${info.name} ", *composer.selection, maintain_selection_offset=False)
            composer.focus()
        except Exception as exc:  # noqa: BLE001
            self._append_entry(TranscriptEntry("ERROR", f"Could not add or use skill: {exc}"))

    @work(exclusive=True, group="mcp")
    async def action_mcp(self) -> None:
        """Open the MCP palette with 1-click presets, external import, and STDIO/HTTP setup."""

        if not self._agent_ready:
            return
        try:
            infos = self.host.list_mcp_infos()
            presets = _resolve_mcp_presets(self.host)
            importable: list[Any] = []
            importable_fn = getattr(self.host, "list_importable_mcp_servers", None)
            if callable(importable_fn):
                with contextlib.suppress(Exception):
                    raw_imp = await asyncio.to_thread(importable_fn)
                    if isinstance(raw_imp, (list, tuple)) and all(
                        not _is_mock_object(item) for item in raw_imp
                    ):
                        importable = list(raw_imp)
            elif not _is_mock_object(self.host):
                with contextlib.suppress(ImportError, AttributeError, Exception):
                    from noah_code import mcp_setup as _mcp_mod

                    disc_fn = getattr(
                        _mcp_mod,
                        "list_importable_mcp_servers",
                        getattr(_mcp_mod, "discover_external_mcp_servers", None),
                    )
                    if callable(disc_fn):
                        raw_disc = await asyncio.to_thread(disc_fn, self.host.workspace.root)
                        if isinstance(raw_disc, (list, tuple)):
                            importable = list(raw_disc)

            rows: list[tuple[str, str, str]] = [
                (
                    "__mcp_presets__",
                    "★ Quick-connect popular MCP server",
                    "1-click setup · Context7, Playwright, Filesystem, Fetch, Linear, Sentry & more",
                ),
            ]
            if importable:
                rows.append(
                    (
                        "__mcp_import__",
                        "⇄ Import MCPs from Claude / Cursor",
                        f"Import & connect {len(importable)} server(s) from Claude Code / Desktop / Cursor",
                    )
                )
            rows.extend(
                [
                    (
                        "__add_smart__",
                        "+ Add server (command or URL)",
                        "Paste an npx/uvx command or https:// MCP endpoint",
                    ),
                    ("__add_stdio__", "+ Add STDIO server", "Local command or package runner"),
                    ("__add_http__", "+ Add HTTP server", "Streamable HTTP endpoint"),
                ]
            )
            health_map: dict[str, dict[str, Any]] = {}
            health_fn = getattr(self.host, "mcp_server_health", None)
            if callable(health_fn):
                with contextlib.suppress(Exception):
                    raw_health = health_fn()
                    if isinstance(raw_health, dict) and not _is_mock_object(raw_health):
                        health_map = {
                            str(k): v
                            for k, v in raw_health.items()
                            if isinstance(v, dict) and not _is_mock_object(v)
                        }
            for info in infos:
                state = "connected" if info.name in self.host._mcp_attached else "available"
                health = health_map.get(info.name)
                health_parts: list[str] = []
                if isinstance(health, dict):
                    t_err = int(health.get("tool_errors", 0) or 0)
                    r_err = int(health.get("result_errors", 0) or 0)
                    x_err = int(health.get("transport_errors", 0) or 0)
                    calls = int(health.get("calls", 0) or 0)
                    health_parts.append(f"tool_errors={t_err}")
                    health_parts.append(f"transport_errors={x_err}")
                    if r_err:
                        health_parts.append(f"result_errors={r_err}")
                    if calls:
                        health_parts.append(f"calls={calls}")
                health_suffix = f" · {' · '.join(health_parts)}" if health_parts else ""
                rows.append(
                    (
                        f"mcp:{info.name}",
                        info.name,
                        f"{state}{health_suffix} · {info.transport} · {info.target} · {info.source}",
                    )
                )
            choice = await self.push_screen_wait(
                FilteredPicker(
                    "MCP servers",
                    rows,
                    "Type to search · Enter connect · ★ 1-click presets · Esc close",
                )
            )
            if not choice:
                return
            if choice.startswith("mcp:"):
                status = await self.host.connect_mcp_server(choice.removeprefix("mcp:"))
            elif choice == "__mcp_presets__":
                preset_rows: list[tuple[str, str, str]] = []
                preset_by_key: dict[str, Any] = {}
                for preset in presets:
                    pkey = str(getattr(preset, "key", getattr(preset, "name", "")))
                    if not pkey:
                        continue
                    preset_by_key[pkey] = preset
                    plabel = str(getattr(preset, "label", getattr(preset, "title", pkey)))
                    pdesc = str(getattr(preset, "description", ""))
                    ptransport = str(getattr(preset, "transport", "stdio"))
                    penv = getattr(preset, "env_var", getattr(preset, "required_env", None))
                    penv_str = str(penv).strip() if isinstance(penv, str) and penv.strip() else ""
                    if pkey in self.host._mcp_attached:
                        pstate = "connected"
                    elif penv_str and not os.environ.get(penv_str):
                        pstate = f"needs {penv_str}"
                    else:
                        pstate = "ready"
                    preset_rows.append(
                        (
                            f"preset:{pkey}",
                            plabel,
                            f"{pstate} · {ptransport} · {pdesc}",
                        )
                    )
                preset_choice = await self.push_screen_wait(
                    FilteredPicker(
                        "Popular MCP servers",
                        preset_rows,
                        "Type to filter · Enter 1-click connect · Esc cancel",
                    )
                )
                if not preset_choice:
                    return
                selected_key = preset_choice.removeprefix("preset:")
                chosen_preset = preset_by_key.get(selected_key)
                if chosen_preset is None:
                    return
                plabel = str(getattr(chosen_preset, "label", selected_key))
                ptransport = str(getattr(chosen_preset, "transport", "stdio"))
                penv = getattr(
                    chosen_preset, "env_var", getattr(chosen_preset, "required_env", None)
                )
                penv_name = str(penv).strip() if isinstance(penv, str) and penv.strip() else None
                env_val: str | None = None
                if penv_name and not os.environ.get(penv_name):
                    env_val = await self.push_screen_wait(
                        TextPromptModal(
                            f"{plabel} · {penv_name}",
                            f"Paste {penv_name}",
                            "Masked while typing · passed only to this MCP server",
                            password=True,
                        )
                    )
                    if not env_val:
                        return
                connect_preset_fn = getattr(self.host, "connect_mcp_preset", None)
                if callable(connect_preset_fn) and (
                    not _is_mock_object(connect_preset_fn)
                    or inspect.iscoroutinefunction(connect_preset_fn)
                ):
                    try:
                        call_out = connect_preset_fn(selected_key, env_value=env_val)
                    except TypeError:
                        call_out = (
                            connect_preset_fn(selected_key, env_val)
                            if env_val is not None
                            else connect_preset_fn(selected_key)
                        )
                    status = await call_out if inspect.isawaitable(call_out) else str(call_out)
                else:
                    ptarget = str(
                        getattr(chosen_preset, "target", getattr(chosen_preset, "url", "")) or ""
                    )
                    if not ptarget and getattr(chosen_preset, "command", None):
                        pargs = list(getattr(chosen_preset, "args", ()) or ())
                        ptarget = " ".join([str(chosen_preset.command), *(str(a) for a in pargs)])
                    if env_val and penv_name:
                        os.environ[penv_name] = env_val
                    fallback_kind = (
                        "http" if ptransport in {"http", "streamable-http"} else "stdio"
                    )
                    status = await self.host.add_mcp_server(
                        fallback_kind, selected_key, ptarget
                    )
            elif choice == "__mcp_import__":
                import_fn = getattr(self.host, "import_external_mcp_servers", None)
                if callable(import_fn) and (
                    not _is_mock_object(import_fn) or inspect.iscoroutinefunction(import_fn)
                ):
                    imp_res = import_fn()
                    status = await imp_res if inspect.isawaitable(imp_res) else str(imp_res)
                else:
                    status = "External MCP import is unavailable"
            elif choice == "__add_smart__":
                name = await self.push_screen_wait(
                    TextPromptModal(
                        "Server name",
                        "my-mcp",
                        "Letters, numbers, dots, underscores, and hyphens",
                    )
                )
                if not name:
                    return
                target = await self.push_screen_wait(
                    TextPromptModal(
                        "Command or URL",
                        "npx -y @upstash/context7-mcp  or  https://example.com/mcp",
                        "Auto-detects STDIO command vs Streamable HTTP endpoint",
                    )
                )
                if not target:
                    return
                detected_kind = (
                    "http"
                    if target.strip().lower().startswith(("http://", "https://"))
                    else "stdio"
                )
                status = await self.host.add_mcp_server(detected_kind, name, target)
            else:
                kind = "stdio" if choice == "__add_stdio__" else "http"
                name = await self.push_screen_wait(
                    TextPromptModal(
                        "Server name",
                        "github",
                        "Letters, numbers, dots, underscores, and hyphens",
                    )
                )
                if not name:
                    return
                target = await self.push_screen_wait(
                    TextPromptModal(
                        "STDIO command" if kind == "stdio" else "HTTP endpoint",
                        "npx -y @modelcontextprotocol/server-name"
                        if kind == "stdio"
                        else "https://example.com/mcp",
                        "Arguments are parsed safely; use environment variables for secrets"
                        if kind == "stdio"
                        else "Streamable HTTP · use config files for auth headers",
                    )
                )
                if not target:
                    return
                status = await self.host.add_mcp_server(kind, name, target)
            role = "ERROR" if "failed:" in status else "STATUS"
            self._append_entry(TranscriptEntry(role, status))
        except Exception as exc:  # noqa: BLE001
            self._append_entry(TranscriptEntry("ERROR", f"MCP setup failed: {exc}"))

    @work(exclusive=True, group="providers")
    async def action_providers(self) -> None:
        """Open searchable, secret-free model-provider setup."""

        from noah_code.providers import provider_status

        if not await self._ensure_permission_mode():
            return
        try:
            infos = await asyncio.to_thread(self.host.list_provider_infos)
            rows = []
            ordered_infos = sorted(
                infos,
                key=lambda info: (not info.active, not info.configured, info.label.lower()),
            )
            for info in ordered_infos:
                state = provider_status(info)
                rows.append(
                    (
                        f"provider:{info.key}",
                        info.label,
                        f"{state} · {info.description} · {info.model_hint}",
                    )
                )
            rows.append(
                (
                    "provider:custom",
                    "+ Custom OpenAI-compatible",
                    "Self-hosted gateway, proxy, vLLM, LM Studio, or another compatible API",
                )
            )
            choice = await self.push_screen_wait(
                FilteredPicker(
                    "Model providers",
                    rows,
                    "Type to search · Enter configure · credentials never appear in model lists",
                )
            )
            if not choice:
                return
            provider = choice.removeprefix("provider:")
            if provider == "antigravity":
                await self._select_google_account(infos)
                return
            if provider == "custom":
                alias = await self.push_screen_wait(
                    TextPromptModal(
                        "Provider alias",
                        "my-gateway",
                        "A short name used with /model and --model",
                    )
                )
                if not alias:
                    return
                base_url = await self.push_screen_wait(
                    TextPromptModal(
                        "API base URL",
                        "http://localhost:8000/v1",
                        "Absolute http:// or https:// URL",
                    )
                )
                if not base_url:
                    return
                api_key_env = await self.push_screen_wait(
                    TextPromptModal(
                        "API key environment variable",
                        "MY_GATEWAY_API_KEY",
                        "Enter - if the local endpoint does not require authentication",
                    )
                )
                if not api_key_env:
                    return
                model = await self._pick_provider_model(
                    "custom",
                    "Endpoint models",
                    "my-model",
                    base_url=base_url,
                    api_key_env=None if api_key_env == "-" else api_key_env,
                )
                if not model:
                    return
                reasoning_effort = await self._pick_reasoning_effort("Provider setup · Reasoning")
                if reasoning_effort is None:
                    return
                status = await self.host.configure_provider(
                    "custom",
                    model,
                    alias=alias,
                    base_url=base_url,
                    api_key_env=None if api_key_env == "-" else api_key_env,
                    reasoning_effort=reasoning_effort,
                )
            else:
                info = next(item for item in infos if item.key == provider)
                if provider == "codex" and not await self.push_screen_wait(CodexLoginScreen(self.host)):
                    return
                model = await self._pick_provider_model(
                    provider, f"{info.label} models", info.model_hint
                )
                if not model:
                    return
                reasoning_effort = await self._pick_reasoning_effort("Provider setup · Reasoning")
                if reasoning_effort is None:
                    return
                status = await self.host.configure_provider(
                    provider,
                    model,
                    reasoning_effort=reasoning_effort,
                )
            if self._session_has_prompt:
                self._append_entry(TranscriptEntry("STATUS", status))
            else:
                self._pre_prompt_status = "Provider configured · starting agent"
                self._show_notice("Provider configured", temporary=True)
            self.update_chrome(force=True)
            self._retry_startup_after_setup()
        except Exception as exc:  # noqa: BLE001
            message = f"Provider setup failed: {exc}"
            if self._session_has_prompt:
                self._append_entry(TranscriptEntry("ERROR", message))
            else:
                self._pre_prompt_status = "Provider setup failed"
                self._show_notice(message, kind="error")

    async def _pick_provider_model(
        self,
        provider: str,
        title: str,
        manual_hint: str,
        *,
        base_url: str | None = None,
        api_key_env: str | None = None,
    ) -> str | None:
        """Select discovered models while retaining access to unlisted model IDs."""

        from noah_code.provider_discovery import discover_models

        self._show_notice("Loading available models…", temporary=True)
        result = await discover_models(provider, base_url=base_url, api_key_env=api_key_env)
        if result.models:
            meta_model = getattr(self.host.meta, "model", None) if self.host.meta else None
            active_raw = str(
                meta_model if isinstance(meta_model, str) and meta_model else self.host.config.model or ""
            ).strip()
            active_ids: set[str] = set()
            if active_raw:
                try:
                    from noah_code.providers import provider_preset

                    prefix = provider_preset(provider).prefix
                except KeyError:
                    prefix = provider
                if active_raw.startswith(f"{prefix}/"):
                    active_ids.add(active_raw.removeprefix(f"{prefix}/"))
                    active_ids.add(active_raw)
                elif "/" not in active_raw or provider == "custom":
                    active_ids.add(active_raw)
            rows = [
                (
                    f"model:{model.id}",
                    model.id,
                    f"active · {model.description}"
                    if model.id in active_ids and not model.description.startswith("active · ")
                    else model.description,
                )
                for model in result.models
            ]
            rows.append(
                ("__manual__", "Enter a model ID manually", "Use a new, private, or unlisted model")
            )
            picker_hint = (
                "Filter: openai/, anthropic/, coder, claude, gpt, qwen, deepseek, gemini, grok, glm · Enter select"
                if provider == "openrouter"
                else result.message
            )
            choice = await self.push_screen_wait(FilteredPicker(title, rows, picker_hint))
            if not choice:
                return None
            if choice != "__manual__":
                return choice.removeprefix("model:")
        return await self.push_screen_wait(
            TextPromptModal(f"{title} · Model ID", manual_hint, result.message)
        )

    async def _pick_reasoning_effort(self, title: str) -> str | None:
        """Choose a portable LiteLLM reasoning effort or leave it provider-controlled."""

        rows: list[tuple[str, str, str]] = [
            (
                "effort:default",
                "Provider default",
                "Recommended · omit the parameter and let the selected model decide",
            ),
            ("effort:none", "None", "Disable reasoning when the model supports it"),
            ("effort:minimal", "Minimal", "Lowest non-zero reasoning budget"),
            ("effort:low", "Low", "Faster and more token-efficient"),
            ("effort:medium", "Medium", "Balanced reasoning budget"),
            ("effort:high", "High", "More reasoning for difficult coding tasks"),
            ("effort:xhigh", "Extra high", "Maximum effort on models that support xhigh"),
        ]
        current = getattr(self.host.meta, "reasoning_effort", None)
        if not isinstance(current, str):
            current = self.host.config.reasoning_effort
        rows.sort(key=lambda row: row[0] != f"effort:{current}")
        choice = await self.push_screen_wait(
            FilteredPicker(
                title,
                rows,
                "Type to search · support depends on the provider and model",
            )
        )
        return choice.removeprefix("effort:") if choice else None

    @work(exclusive=True, group="reasoning-setup")
    async def action_reasoning_setup(self) -> None:
        """Switch reasoning effort without repeating provider or credential setup."""

        if isinstance(self.screen, ModalScreen):
            return
        if not self._agent_ready:
            self._show_notice("Choose a model before setting reasoning effort", temporary=True)
            return
        if self.ui.busy:
            self._show_notice(
                "Finish or cancel the active turn before changing reasoning effort",
                temporary=True,
            )
            return
        try:
            effort = await self._pick_reasoning_effort("Reasoning effort")
            if effort is None:
                return
            await self.host.handle_line(f"/reasoning {effort}")
            self.update_chrome(force=True)
        except Exception as exc:  # noqa: BLE001
            self._append_entry(TranscriptEntry("ERROR", f"Reasoning setup failed: {exc}"))

    @work(exclusive=True, group="reasoning-setup")
    async def action_cycle_reasoning(self) -> None:
        """Cycle the active model's reasoning effort in one keypress with instant toast feedback."""

        if isinstance(self.screen, ModalScreen):
            return
        if not self._agent_ready:
            self._show_notice("Choose a model before setting reasoning effort", temporary=True)
            return
        if self.ui.busy:
            self._show_notice(
                "Finish or cancel the active turn before changing reasoning effort",
                temporary=True,
            )
            return
        try:
            cycle_fn = getattr(self.host, "cycle_reasoning_effort_async", None)
            if callable(cycle_fn) and inspect.iscoroutinefunction(cycle_fn):
                result = await cycle_fn()
                toast = str(getattr(result, "toast", "") or f"Reasoning effort: {result.effort}")
            else:
                from noah_code.model_catalog import resolve_model_capabilities

                active_model = self.host.meta.model if self.host.meta else self.host.config.model
                current = (
                    self.host.meta.reasoning_effort
                    if self.host.meta
                    else self.host.config.reasoning_effort
                )
                caps = resolve_model_capabilities(str(active_model or ""))
                supported = (
                    ["default", *(e for e in caps.supported_reasoning_efforts if e != "default")]
                    if caps.supported_reasoning_efforts
                    else None
                )
                result = cycle_reasoning_effort(current, supported)
                await self.host.handle_line(f"/reasoning {result.effort}")
                if self.host.meta is not None:
                    self.host.meta.reasoning_effort = result.effort
                toast = result.toast
            self._show_notice(toast, temporary=True)
            self.update_chrome(force=True)
        except Exception as exc:  # noqa: BLE001
            self._show_notice(f"Reasoning cycle failed: {exc}", kind="error", temporary=True)

    def _preview_theme_live(self, theme_name: str) -> None:
        with contextlib.suppress(Exception):
            self.apply_theme(theme_name)

    @work(exclusive=True, group="theme-setup")
    async def action_theme_setup(self) -> None:
        """Choose, live-preview, apply, and persist a semantic Noah color palette."""

        original_theme = self._theme_name
        try:
            selected = await self.push_screen_wait(
                ThemePickerModal(
                    current_theme=original_theme,
                    on_preview=self._preview_theme_live,
                )
            )
            if not selected:
                if self._theme_name != original_theme:
                    self.apply_theme(original_theme)
                return
            await self._save_and_apply_theme(selected)
        except Exception as exc:  # noqa: BLE001
            if self._theme_name != original_theme:
                with contextlib.suppress(Exception):
                    self.apply_theme(original_theme)
            message = f"Theme setup failed: {exc}"
            if self._session_has_prompt:
                self._append_entry(TranscriptEntry("ERROR", message))
            else:
                self._show_notice(message, kind="error")

    async def _save_and_apply_theme(self, selected: str) -> None:
        path = await asyncio.to_thread(save_user_theme, selected)
        self.apply_theme(selected)
        resolved = self.theme_palette
        label = f"auto ({resolved.name})" if selected.strip().lower() == AUTO_THEME_NAME else resolved.name
        message = f"Theme set to {label} · saved in {path}"
        if self._session_has_prompt:
            self._append_entry(TranscriptEntry("STATUS", message))
        else:
            self._pre_prompt_status = "Ready for your first prompt"
            self._show_notice(message, temporary=True)

    @work(exclusive=True, group="theme-setup")
    async def _apply_theme_command(self, selected: str) -> None:
        try:
            await self._save_and_apply_theme(selected)
        except Exception as exc:  # noqa: BLE001
            self._show_notice(f"Theme setup failed: {exc}", kind="error")

    async def _ensure_permission_mode(self) -> bool:
        """Save an explicit first-run choice before any agent startup."""

        if not self._permission_setup_required:
            return True
        if self._permission_setup_open or isinstance(self.screen, ModalScreen):
            return False
        self._permission_setup_open = True
        self._set_agent_state(AgentDisplayState.SETUP_REQUIRED)
        self._pre_prompt_status = "Choose a permission mode to finish setup"
        self.ui.set_busy(False)
        self.update_chrome(force=True)
        try:
            choice = await self.push_screen_wait(
                FilteredPicker(
                    "First-time setup · Permission mode",
                    [(mode.key, mode.label, mode.description) for mode in PERMISSION_MODES],
                    "Saved as your default · Enter select · Esc decide later",
                )
            )
            if not choice:
                self._pending_submit = None
                self._pre_prompt_status = "Permission setup needed · open /model to continue"
                self.update_chrome(force=True)
                return False
            status = await self.host.configure_permission_mode(choice)
        except Exception as exc:  # noqa: BLE001
            self._pending_submit = None
            self._pre_prompt_status = "Permission setup failed · open /model to retry"
            self._show_notice(f"Permission setup failed: {exc}", kind="error")
            self.update_chrome(force=True)
            return False
        finally:
            self._permission_setup_open = False
        self._permission_setup_required = False
        self._show_notice(status, temporary=True)
        return True

    @work(group="permission-setup")
    async def action_permission_setup(self) -> None:
        """Finish permissions, then continue provider setup or start the agent."""

        if not await self._ensure_permission_mode():
            return
        if self._onboarding_required:
            self.action_onboarding()
        else:
            self._retry_startup_after_setup()

    async def _try_auto_select_ready_provider(self, *, start_after: bool = True) -> bool:
        """Auto-apply a ready env/auth provider when only the implicit default model is active."""

        if self._auto_provider_applied:
            return False
        from noah_code.config import user_default_model
        from noah_code.providers import detect_ready_provider_default

        meta_model = getattr(self.host.meta, "model", None) if self.host.meta else None
        active_model = str(
            meta_model if isinstance(meta_model, str) and meta_model else self.host.config.model or ""
        ).strip()
        if active_model != "gpt-4o-mini":
            return False
        if user_default_model() is not None:
            return False
        detected = await asyncio.to_thread(detect_ready_provider_default)
        if detected is None:
            return False
        provider_key, model_route, source = detected
        try:
            await self.host.configure_provider(
                provider_key,
                model_route,
                reasoning_effort="default",
            )
        except Exception:  # noqa: BLE001 - fall back to interactive model picker
            return False
        self._auto_provider_applied = True
        self._onboarding_required = False
        self.host.config.model = model_route
        self.host.config.reasoning_effort = "default"
        self._pre_prompt_status = f"Using {model_route} · starting agent"
        self._show_notice(
            f"Using {model_route} (from {source}) · Ctrl+L switch model",
            temporary=True,
        )
        self.update_chrome(force=True)
        if start_after:
            self._retry_startup_after_setup()
        return True

    @work(exclusive=True, group="onboarding")
    async def action_onboarding(self, reason: str = "") -> None:
        """Auto-select a ready env/auth provider or open the quick model picker directly."""

        if not await self._ensure_permission_mode():
            return
        if await self._try_auto_select_ready_provider(start_after=True):
            return
        try:
            infos = list(await asyncio.to_thread(self.host.list_provider_infos))
            title = f"Choose a Model · {reason}" if reason else "Choose a Model · First-time Setup"
            configured = await self._open_quick_model_picker(infos, title=title)
        except Exception as exc:  # noqa: BLE001
            configured = False
            self._show_notice(f"Model setup failed: {exc}", kind="error")
        if configured:
            return
        self._pending_submit = None
        self._set_agent_state(AgentDisplayState.SETUP_REQUIRED)
        self._pre_prompt_status = "Setup needed · press ? for help or open /model"
        self.update_chrome(force=True)

    def _toggle_favorite_model(self, entry: ModelPickerEntry, is_favorite: bool) -> None:
        favorites = list(self.host.config.ui.favorite_models)
        if is_favorite:
            if entry.key not in favorites:
                favorites.insert(0, entry.key)
        else:
            favorites = [key for key in favorites if key != entry.key]
        self.host.config.ui.favorite_models = favorites
        self.run_worker(
            self._persist_favorite_models(favorites),
            name="persist-favorite-models",
            group="model-prefs",
            exclusive=True,
        )

    async def _persist_favorite_models(self, favorites: list[str]) -> None:
        with contextlib.suppress(Exception):
            await asyncio.to_thread(save_user_favorite_models, favorites)

    async def _record_recent_model(self, model_key: str) -> None:
        recent = [key for key in self.host.config.ui.recent_models if key != model_key]
        recent.insert(0, model_key)
        self.host.config.ui.recent_models = recent[:12]
        with contextlib.suppress(Exception):
            await asyncio.to_thread(save_user_recent_models, self.host.config.ui.recent_models)

    async def _select_google_account(self, infos: list[Any]) -> bool:
        return await self._apply_quick_model_entry(
            ModelPickerEntry(model_id="auto", provider="antigravity", display_name="Google AI Account"),
            infos,
        )

    async def _apply_quick_model_entry(
        self,
        entry: ModelPickerEntry,
        infos: list[Any] | None = None,
    ) -> bool:
        from noah_code.providers import _credentials_ready, provider_preset

        if entry.provider == "__setup__" and entry.model_id == "__provider_wizard__":
            return await self._run_provider_model_wizard(infos)

        info_by_key = {str(getattr(item, "key", "")): item for item in (infos or ())}
        preset = provider_preset(entry.provider)
        info = info_by_key.get(entry.provider)
        provider_label = str(getattr(info, "label", "") or entry.provider_label or preset.label)
        is_configured = (
            bool(info.configured)
            if info is not None
            else (entry.configured or _credentials_ready(preset))
        )
        credential_result = None
        if entry.provider == "antigravity":
            if not is_configured:
                self._show_notice("Install Antigravity CLI, then run agy acp --login", kind="error")
                return False
            if not await self.push_screen_wait(
                ConfirmationModal(
                    "Use Google AI Account?",
                    "Antigravity runs in this workspace with its own tools and permissions. "
                    "Sign in first with agy acp --login. This saves antigravity/auto as your default.",
                    "Use Antigravity",
                )
            ):
                return False
        if entry.provider == "codex" and not is_configured and not await self.push_screen_wait(
            CodexLoginScreen(self.host)
        ):
            return False
        if preset.api_key_env is not None and not is_configured:
            api_key = await self.push_screen_wait(
                TextPromptModal(
                    f"Model setup · {provider_label} API key",
                    f"Paste {preset.api_key_env}",
                    "Masked while typing · saved to ~/.local/share/noah-code/auth.json",
                    password=True,
                )
            )
            if not api_key:
                return False
            credential_result = await self.host.set_provider_api_key(entry.provider, api_key)

        current_effort = (
            str(getattr(self.host.meta, "reasoning_effort", "") or "")
            if self.host.meta is not None
            else str(self.host.config.reasoning_effort or "default")
        ) or "default"
        status = await self.host.configure_provider(
            entry.provider,
            entry.model_id,
            reasoning_effort=current_effort,
        )
        await self._record_recent_model(entry.key)
        if credential_result and getattr(credential_result, "message", ""):
            status = f"{status}\n{credential_result.message}."
        self._show_notice(f"Switched model to {entry.label} ({provider_label})", temporary=True)
        if self._session_has_prompt:
            self._append_entry(TranscriptEntry("STATUS", status))
        else:
            self._pre_prompt_status = "Model configured · starting agent"
        self.update_chrome(force=True)
        self._retry_startup_after_setup()
        return True

    async def _open_quick_model_picker(
        self,
        infos: list[Any],
        *,
        title: str = "Switch Model",
    ) -> bool:
        meta_model = getattr(self.host.meta, "model", None) if self.host.meta else None
        active_raw = str(
            meta_model if isinstance(meta_model, str) and meta_model else self.host.config.model or ""
        ).strip()
        configured_providers: set[str] | None = (
            {str(getattr(info, "key", "")).lower() for info in infos if getattr(info, "configured", False)}
            if infos
            else None
        )
        codex_ready = "codex" in configured_providers if configured_providers is not None else False
        ollama_ready = "ollama" in configured_providers if configured_providers is not None else False
        local_models: list[ModelPickerEntry] = [
            ModelPickerEntry(
                model_id="gpt-5.3-codex",
                provider="codex",
                provider_label="Codex / ChatGPT account",
                display_name="gpt-5.3-codex (ChatGPT account)",
                context_tokens=400_000,
                supports_reasoning=True,
                tag="Sign in with ChatGPT · no API key needed",
                configured=codex_ready,
                active=active_raw in {"codex/gpt-5.3-codex", "codex:gpt-5.3-codex"},
                section="Configured/Local",
                local=True,
            ),
            ModelPickerEntry(
                model_id="auto",
                provider="antigravity",
                provider_label="Google AI Account",
                display_name="Google AI Account (Antigravity)",
                tag="Gemini · Antigravity CLI via ACP · agy acp --login",
                configured="antigravity" in (configured_providers or set()),
                active=active_raw == "antigravity/auto",
                section="Configured/Local",
                local=True,
            ),
            ModelPickerEntry(
                model_id="qwen3-coder",
                provider="ollama",
                provider_label="Ollama (local)",
                display_name="qwen3-coder (local Ollama)",
                context_tokens=262_144,
                supports_reasoning=False,
                tag="Local models via Ollama · no API key needed",
                configured=ollama_ready,
                active=active_raw in {"ollama/qwen3-coder", "ollama:qwen3-coder"},
                section="Configured/Local",
                local=True,
            ),
            ModelPickerEntry(
                model_id="__provider_wizard__",
                provider="__setup__",
                provider_label="Setup",
                display_name="+ Configure provider / API key wizard…",
                supports_reasoning=False,
                tag="Add provider, Codex login, Ollama, Azure, Bedrock, custom API",
                configured=True,
                section="Configured/Local",
                local=True,
            ),
        ]
        entries = build_quick_model_entries(
            favorite_keys=self.host.config.ui.favorite_models,
            recent_keys=self.host.config.ui.recent_models,
            configured_providers=configured_providers,
            active_model=active_raw,
            local_models=local_models,
        )
        chosen = await self.push_screen_wait(
            QuickModelPickerModal(
                entries,
                title=title,
                on_toggle_favorite=self._toggle_favorite_model,
            )
        )
        if chosen is None:
            return False
        return await self._apply_quick_model_entry(chosen, infos=infos)

    @work(exclusive=True, group="model-setup")
    async def action_model_setup(self) -> None:
        """Open the streamlined 1-step flat model picker (with on-demand provider wizard)."""

        if isinstance(self.screen, ModalScreen):
            return
        if not await self._ensure_permission_mode():
            return
        if self.ui.busy and self._agent_ready:
            self._show_notice(
                "Finish or cancel the active turn before changing models",
                temporary=True,
            )
            return
        try:
            infos = list(await asyncio.to_thread(self.host.list_provider_infos))
            await self._open_quick_model_picker(infos)
        except Exception as exc:  # noqa: BLE001
            message = f"Model setup failed: {exc}"
            if self._session_has_prompt:
                self._append_entry(TranscriptEntry("ERROR", message))
            else:
                self._pre_prompt_status = "Model setup failed · open /model to retry"
                self._show_notice(message, kind="error")

    async def _run_provider_model_wizard(self, infos: list[Any] | None = None) -> bool:
        """Full provider, API-key/Codex login, model, and reasoning wizard."""

        from noah_code.providers import provider_preset, provider_status

        if infos is None:
            infos = list(await asyncio.to_thread(self.host.list_provider_infos))
        quick_infos = [
            info
            for info in infos
            if info.key not in {"azure", "bedrock"}
            and (provider_preset(info.key).api_key_env is not None or info.key in {"codex", "ollama", "antigravity"})
        ]
        ordered_infos = sorted(
            quick_infos,
            key=lambda info: (not info.active, not info.configured, info.label.lower()),
        )
        rows = []
        for info in ordered_infos:
            state = provider_status(info)
            rows.append(
                (
                    f"provider:{info.key}",
                    info.label,
                    f"{state} · {info.description}",
                )
            )
        rows.append(
            (
                "__coding_models__",
                "★ Popular coding models (quick pick)",
                "Claude 5.5/4.6, GPT-5.3 Codex/6.1, OpenRouter, Qwen3 Coder, DeepSeek V4, Gemini 4/3.8, Grok, Devstral, GLM, Kimi",
            )
        )
        rows.append(
            (
                "__advanced__",
                "Advanced provider setup",
                "Azure, Bedrock, Ollama endpoints, and custom OpenAI-compatible APIs",
            )
        )
        choice = await self.push_screen_wait(
            FilteredPicker(
                "Model setup · 1 of 4 · Provider",
                rows,
                "Type to search · Enter select · Esc cancel",
            )
        )
        if not choice:
            return False
        if choice == "__coding_models__":
            return await self._open_quick_model_picker(list(infos))
        if choice == "__advanced__":
            self.action_providers()
            return False

        provider = choice.removeprefix("provider:")
        if provider == "antigravity":
            return await self._select_google_account(infos)
        info = next(item for item in infos if item.key == provider)
        preset = provider_preset(provider)
        credential_result = None
        if provider == "codex" and not await self.push_screen_wait(CodexLoginScreen(self.host)):
            return False
        if preset.api_key_env is not None and not info.configured:
            api_key = await self.push_screen_wait(
                TextPromptModal(
                    f"Model setup · 2 of 4 · {info.label} API key",
                    f"Paste {preset.api_key_env}",
                    "Masked while typing · saved to ~/.local/share/noah-code/auth.json",
                    password=True,
                )
            )
            if not api_key:
                return False
            credential_result = await self.host.set_provider_api_key(provider, api_key)

        model = await self._pick_provider_model(
            provider,
            f"Model setup · {'3 of 4' if credential_result else '2 of 3'} · Model",
            info.model_hint,
        )
        if not model:
            if credential_result:
                if self._session_has_prompt:
                    self._append_entry(TranscriptEntry("STATUS", credential_result.message))
                else:
                    self._show_notice(credential_result.message, temporary=True)
            return False
        reasoning_effort = await self._pick_reasoning_effort(
            f"Model setup · {'4 of 4' if credential_result else '3 of 3'} · Reasoning"
        )
        if reasoning_effort is None:
            return False
        status = await self.host.configure_provider(
            provider,
            model,
            reasoning_effort=reasoning_effort,
        )
        await self._record_recent_model(f"{provider}:{model}")
        if credential_result:
            status = f"{status}\n{credential_result.message}."
        if self._session_has_prompt:
            self._append_entry(TranscriptEntry("STATUS", status))
        else:
            self._pre_prompt_status = "Model configured · starting agent"
            self._show_notice("Model configured · starting Noah", temporary=True)
        self.update_chrome(force=True)
        self._retry_startup_after_setup()
        return True

    @work(exclusive=True, group="model-setup")
    async def action_coding_models(self) -> None:
        """Open the one-step flat coding models quick picker directly."""

        if isinstance(self.screen, ModalScreen):
            return
        if not await self._ensure_permission_mode():
            return
        if self.ui.busy and self._agent_ready:
            self._show_notice(
                "Finish or cancel the active turn before changing models",
                temporary=True,
            )
            return
        try:
            infos = list(await asyncio.to_thread(self.host.list_provider_infos))
            await self._open_quick_model_picker(infos)
        except Exception as exc:  # noqa: BLE001
            message = f"Model setup failed: {exc}"
            if self._session_has_prompt:
                self._append_entry(TranscriptEntry("ERROR", message))
            else:
                self._pre_prompt_status = "Model setup failed · open /model to retry"
                self._show_notice(message, kind="error")

    async def _pick_quick_coding_model(self, infos: list[Any]) -> None:
        """Select a mainstream coding model across providers without typing model IDs."""

        from noah_code.model_catalog import quick_pick_coding_models
        from noah_code.providers import _credentials_ready, provider_preset

        meta_model = getattr(self.host.meta, "model", None) if self.host.meta else None
        active_raw = str(
            meta_model if isinstance(meta_model, str) and meta_model else self.host.config.model or ""
        ).strip()
        info_by_key = {str(getattr(item, "key", "")): item for item in infos}
        rows: list[tuple[str, str, str]] = []
        seen_row_ids: set[str] = set()
        for spec in quick_pick_coding_models():
            row_id = f"quick:{spec.provider}:{spec.model_id}"
            if row_id in seen_row_ids:
                continue
            seen_row_ids.add(row_id)
            preset = provider_preset(spec.provider)
            info = info_by_key.get(spec.provider)
            provider_label = str(getattr(info, "label", "") or preset.label)
            is_configured = (
                bool(info.configured) if info is not None else _credentials_ready(preset)
            )
            full_route = f"{preset.prefix}/{spec.model_id}"
            is_active = active_raw in {full_route, spec.model_id}
            ready_state = (
                "active"
                if is_active
                else "ready"
                if is_configured
                else "sign-in needed"
                if spec.provider == "codex"
                else "key needed"
            )
            rows.append(
                (
                    row_id,
                    f"{spec.model_id}  [{provider_label}]",
                    f"{ready_state} · {spec.tag} · {spec.context_tokens:,} ctx",
                )
            )
        choice = await self.push_screen_wait(
            FilteredPicker(
                "Popular coding models · quick pick",
                rows,
                "Type claude, gpt, codex, openrouter, qwen, deepseek, gemini, grok, glm · Enter select · Esc cancel",
            )
        )
        if not choice or not choice.startswith("quick:"):
            return
        _, chosen_provider, chosen_model_id = choice.split(":", 2)
        preset = provider_preset(chosen_provider)
        info = info_by_key.get(chosen_provider)
        provider_label = str(getattr(info, "label", "") or preset.label)
        is_configured = bool(info.configured) if info is not None else _credentials_ready(preset)
        credential_result = None
        if chosen_provider == "codex" and not await self.push_screen_wait(
            CodexLoginScreen(self.host)
        ):
            return
        if preset.api_key_env is not None and not is_configured:
            api_key = await self.push_screen_wait(
                TextPromptModal(
                    f"Quick model setup · {provider_label} API key",
                    f"Paste {preset.api_key_env}",
                    "Masked while typing · saved to ~/.local/share/noah-code/auth.json",
                    password=True,
                )
            )
            if not api_key:
                return
            credential_result = await self.host.set_provider_api_key(chosen_provider, api_key)

        reasoning_effort = await self._pick_reasoning_effort(
            f"Quick model setup · {chosen_model_id} · Reasoning"
        )
        if reasoning_effort is None:
            if credential_result and getattr(credential_result, "message", ""):
                if self._session_has_prompt:
                    self._append_entry(TranscriptEntry("STATUS", credential_result.message))
                else:
                    self._show_notice(credential_result.message, temporary=True)
            return
        status = await self.host.configure_provider(
            chosen_provider,
            chosen_model_id,
            reasoning_effort=reasoning_effort,
        )
        if credential_result and getattr(credential_result, "message", ""):
            status = f"{status}\n{credential_result.message}."
        if self._session_has_prompt:
            self._append_entry(TranscriptEntry("STATUS", status))
        else:
            self._pre_prompt_status = "Model configured · starting agent"
            self._show_notice("Model configured · starting Noah", temporary=True)
        self.update_chrome(force=True)
        self._retry_startup_after_setup()

    def _retry_startup_after_setup(self) -> None:
        """Retry startup after credentials are configured from a failed shell."""

        self._onboarding_required = False
        if self._permission_setup_required:
            self.action_permission_setup()
            return
        if self._agent_ready or any(
            worker.group == "startup" and not worker.is_finished for worker in self.workers
        ):
            self.call_after_refresh(self._flush_pending_update_modal)
            return
        self._set_agent_state(AgentDisplayState.STARTING)
        self.ui.set_busy(True)
        self._start_host()

    def _session_lock_badge(self, session_id: str, active_id: str | None) -> str:
        """Return ``locked by pid@host`` when another process holds ``session_id``'s lock."""

        if active_id and session_id == active_id:
            return ""
        for target in (self.host, getattr(self.host, "store", None)):
            if target is None or _is_mock_object(target):
                fn = getattr(target, "session_lock_owner_label", None) if target is not None else None
                # Allow explicitly configured MagicMock return values that are real strings.
                if not callable(fn):
                    continue
            else:
                fn = getattr(target, "session_lock_owner_label", None)
                if not callable(fn):
                    continue
            with contextlib.suppress(Exception):
                try:
                    raw = fn(session_id, check_active=True)
                except TypeError:
                    raw = fn(session_id)
                if isinstance(raw, str) and raw.strip():
                    return f"locked by {raw.strip()}"
        return ""

    @work(exclusive=True, group="sessions")
    async def action_sessions(self) -> None:
        if not self._agent_ready:
            return
        if self.ui.busy:
            # Switching mid-turn would run the live turn against closed
            # storage and detach its journal.
            self._append_entry(
                TranscriptEntry(
                    "STATUS",
                    "A turn is running; cancel it (Ctrl+C) before switching sessions",
                )
            )
            return
        try:
            session_picker_cls = getattr(_modals_module, "SessionPickerScreen", None)
            if session_picker_cls is not None:
                sig = inspect.signature(session_picker_cls)
                params = [
                    p
                    for p in sig.parameters.values()
                    if p.kind
                    in (
                        inspect.Parameter.POSITIONAL_ONLY,
                        inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    )
                ]
                kwargs: dict[str, Any] = {}
                if "sessions" in sig.parameters:
                    kwargs["sessions"] = await asyncio.to_thread(self.host.list_session_metas)
                if params and params[0].name == "host":
                    picker = session_picker_cls(self.host, **kwargs)
                elif "host" in sig.parameters:
                    sessions = kwargs.pop("sessions", None) or await asyncio.to_thread(
                        self.host.list_session_metas
                    )
                    rows = [
                        (
                            session.session_id,
                            session.title if session.title != "untitled" else session.session_id[:8],
                            (
                                f"{session.worktree_name} · {session.mode} · {session.model}"
                                if session.worktree_name
                                else f"{session.mode} · {session.model}"
                            ),
                        )
                        for session in sessions
                    ]
                    picker = session_picker_cls(
                        "Sessions",
                        rows,
                        "↑/↓ select · Enter resume · Esc close",
                        host=self.host,
                        **kwargs,
                    )
                else:
                    picker = session_picker_cls(self.host)
                session_id = await self.push_screen_wait(picker)
                if not session_id:
                    self.update_chrome(force=True)
                    return
                current = self.host.meta.session_id if self.host.meta else None
                if isinstance(session_id, str) and session_id != current:
                    await self.host.switch_session(session_id)
                return
            sessions = await asyncio.to_thread(self.host.list_session_metas)
            current = self.host.meta.session_id if self.host.meta else None
            rows = []
            for session in sessions:
                lock_badge = await asyncio.to_thread(
                    self._session_lock_badge, session.session_id, current
                )
                desc_parts = [
                    p
                    for p in (
                        "current" if session.session_id == current else "",
                        lock_badge,
                        session.worktree_name,
                        session.mode,
                        session.model,
                    )
                    if p
                ]
                rows.append(
                    (
                        session.session_id,
                        session.title if session.title != "untitled" else session.session_id[:8],
                        " · ".join(desc_parts),
                    )
                )
            session_id = await self.push_screen_wait(
                FilteredPicker("Sessions", rows, "↑/↓ select · Enter resume · Esc close")
            )
            if not session_id:
                return
            await self.host.switch_session(session_id)
        except Exception as exc:  # noqa: BLE001
            from noah_code.host import _friendly_agent_error

            msg = _friendly_agent_error(exc)
            self._show_notice(msg, kind="error", temporary=True)
            self._append_entry(TranscriptEntry("ERROR", msg))

    @work(exclusive=True, group="sessions")
    async def action_continue_session(self) -> None:
        """Choose any of the ten most recently updated workspace sessions."""

        if not self._agent_ready:
            return
        if self.ui.busy:
            self._show_notice(
                "Cancel the running turn before continuing another session",
                temporary=True,
            )
            return
        try:
            sessions = list(await asyncio.to_thread(self.host.list_session_metas))[:10]
            if not sessions:
                self._show_notice("No previous sessions for this workspace", temporary=True)
                return
            rows = []
            current = self.host.meta.session_id if self.host.meta else ""
            for session in sessions:
                title = (
                    session.title
                    if session.title and session.title != "untitled"
                    else session.session_id[:8]
                )
                state = "current" if session.session_id == current else _relative_age(session.updated_at)
                lock_badge = await asyncio.to_thread(
                    self._session_lock_badge, session.session_id, current
                )
                lock_part = f" · {lock_badge}" if lock_badge else ""
                workspace = f" · {session.worktree_name}" if session.worktree_name else ""
                rows.append(
                    (
                        session.session_id,
                        title,
                        f"{state}{lock_part} · {session.mode} · {session.model}{workspace} · {session.session_id[:8]}",
                    )
                )
            session_id = await self.push_screen_wait(
                FilteredPicker(
                    "Continue session · latest 10",
                    rows,
                    "Type to search · ↑/↓ choose · Enter resume · Esc close",
                )
            )
            if not session_id:
                return
            if session_id == current:
                self._show_notice("Already using that session", temporary=True)
                return
            await self.host.switch_session(session_id)
            self._show_notice(f"Continued session {session_id[:8]}", temporary=True)
        except Exception as exc:  # noqa: BLE001
            self._append_entry(TranscriptEntry("ERROR", f"Could not continue session: {exc}"))

    async def _load_recent_resume_items(self) -> list[dict[str, Any]]:
        recent_fn = getattr(self.host, "recent_repo_sessions", None)
        raw_sessions: list[Any] | None = None
        if callable(recent_fn):
            with contextlib.suppress(Exception):
                try:
                    sig = inspect.signature(recent_fn)
                    call_res = (
                        await asyncio.to_thread(recent_fn, limit=3)
                        if "limit" in sig.parameters
                        else await asyncio.to_thread(recent_fn)
                    )
                except (TypeError, ValueError):
                    call_res = await asyncio.to_thread(recent_fn)
                if inspect.isawaitable(call_res):
                    call_res = await call_res
                if isinstance(call_res, (list, tuple)) and all(
                    not _is_mock_object(item) for item in call_res
                ):
                    raw_sessions = list(call_res)[:3]
        if raw_sessions is None:
            raw_sessions = list(await asyncio.to_thread(self.host.list_session_metas))[:3]

        normalized: list[dict[str, Any]] = []
        store = getattr(self.host, "store", None)
        can_read_store = store is not None and not _is_mock_object(store)
        for item in raw_sessions[:3]:
            meta_obj: Any = None
            preview_raw: Any = ""
            if isinstance(item, tuple) and len(item) == 2:
                meta_obj, preview_raw = item
            elif isinstance(item, dict):
                sid = str(item.get("session_id", "") or "")
                if not sid:
                    continue
                raw_title = str(item.get("title", "") or "")
                title = raw_title if raw_title and raw_title != "untitled" else sid[:8]
                updated_raw = item.get("updated_at", 0.0)
                updated_at = float(updated_raw) if isinstance(updated_raw, (int, float)) else 0.0
                mode = str(item.get("mode", "build") or "build")
                model = str(item.get("model", "") or "")
                wt_raw = item.get("worktree_name", "")
                worktree_name = str(wt_raw) if isinstance(wt_raw, str) and wt_raw else ""
                preview_raw = (
                    item.get("preview")
                    or item.get("message_preview")
                    or item.get("last_message")
                    or ""
                )
                preview = _truncate_middle(" ".join(str(preview_raw or "").split()), 56)
                normalized.append(
                    {
                        "session_id": sid,
                        "title": title,
                        "updated_at": updated_at,
                        "mode": mode,
                        "model": model,
                        "worktree_name": worktree_name,
                        "preview": preview,
                    }
                )
                continue
            else:
                nested_meta = getattr(item, "meta", None)
                if nested_meta is not None and not _is_mock_object(nested_meta):
                    meta_obj = nested_meta
                else:
                    meta_obj = item
                preview_raw = (
                    getattr(item, "preview", None)
                    or getattr(item, "message_preview", None)
                    or getattr(item, "last_message", None)
                    or ""
                )
            if _is_mock_object(preview_raw):
                preview_raw = ""
            sid = str(getattr(meta_obj, "session_id", "") or "")
            if not sid:
                continue
            raw_title = str(getattr(meta_obj, "title", "") or "")
            title = raw_title if raw_title and raw_title != "untitled" else sid[:8]
            updated_raw = getattr(meta_obj, "updated_at", 0.0)
            updated_at = float(updated_raw) if isinstance(updated_raw, (int, float)) else 0.0
            mode = str(getattr(meta_obj, "mode", "build") or "build")
            model = str(getattr(meta_obj, "model", "") or "")
            wt_raw = getattr(meta_obj, "worktree_name", "")
            worktree_name = str(wt_raw) if isinstance(wt_raw, str) and wt_raw else ""
            preview = _truncate_middle(" ".join(str(preview_raw or "").split()), 56)
            load_event_page_fn = getattr(store, "load_event_page", None) if can_read_store else None
            if not preview and callable(load_event_page_fn):
                with contextlib.suppress(Exception):
                    events_page = await asyncio.to_thread(load_event_page_fn, sid, limit=12)
                    for rec in reversed(events_page):
                        if rec.event_type in {"Task", "Message", "AgentMessage", "AssistantEvent"}:
                            body = str(
                                rec.payload.get("prompt") or rec.payload.get("content") or ""
                            ).strip()
                            if body:
                                preview = _truncate_middle(" ".join(body.split()), 56)
                                break
            normalized.append(
                {
                    "session_id": sid,
                    "title": title,
                    "updated_at": updated_at,
                    "mode": mode,
                    "model": model,
                    "worktree_name": worktree_name,
                    "preview": preview,
                }
            )
        return normalized

    @work(exclusive=True, group="sessions")
    async def action_resume_session(self, target: str = "") -> None:
        """Open the last-3-chats repo resume picker or jump directly to 1..3 / ID."""

        if not self._agent_ready:
            return
        if self.ui.busy:
            self._show_notice(
                "Cancel the running turn before resuming another chat",
                temporary=True,
            )
            return
        try:
            items = await self._load_recent_resume_items()
            arg = target.strip()
            if arg:
                chosen_item: dict[str, Any] | None = None
                if arg in {"1", "2", "3"}:
                    idx = int(arg) - 1
                    if 0 <= idx < len(items):
                        chosen_item = items[idx]
                if chosen_item is None:
                    chosen_item = next(
                        (
                            it
                            for it in items
                            if it["session_id"] == arg or it["session_id"].startswith(arg)
                        ),
                        None,
                    )
                if chosen_item is None:
                    all_metas = list(await asyncio.to_thread(self.host.list_session_metas))
                    matched_meta = next(
                        (
                            m
                            for m in all_metas
                            if str(m.session_id) == arg or str(m.session_id).startswith(arg)
                        ),
                        None,
                    )
                    if matched_meta is not None:
                        m_title = (
                            str(matched_meta.title)
                            if getattr(matched_meta, "title", "")
                            and matched_meta.title != "untitled"
                            else str(matched_meta.session_id)[:8]
                        )
                        chosen_item = {
                            "session_id": str(matched_meta.session_id),
                            "title": m_title,
                        }
                if chosen_item is not None:
                    await self.host.switch_session(chosen_item["session_id"])
                    with contextlib.suppress(Exception):
                        self.query_one("#conversation", RichLog).scroll_end(animate=False)
                    self.query_one("#composer", ComposerTextArea).focus()
                    self._show_notice(f"Resumed · {chosen_item['title']}", temporary=True)
                    return
                if not _is_mock_object(self.host):
                    await self.host.handle_line(f"/resume {arg}")
                    return
                self._show_notice(f"No matching chat for '{arg}'", kind="error", temporary=True)
                return

            if not items:
                self._show_notice("No previous chats for this repository", temporary=True)
                return
            current = self.host.meta.session_id if self.host.meta else ""
            rows: list[tuple[str, str, str]] = []
            for idx, item in enumerate(items, start=1):
                age = (
                    "current"
                    if item["session_id"] == current
                    else (
                        _relative_age(item["updated_at"])
                        if item["updated_at"] > 0
                        else "recent"
                    )
                )
                lock_badge = await asyncio.to_thread(
                    self._session_lock_badge, item["session_id"], current
                )
                lock_part = f" · {lock_badge}" if lock_badge else ""
                workspace = f" · {item['worktree_name']}" if item["worktree_name"] else ""
                if item["preview"]:
                    subtitle = (
                        f'{age}{lock_part} · "{item["preview"]}" · {item["mode"]} · '
                        f"{item['model']}{workspace}"
                    )
                else:
                    subtitle = (
                        f"{age}{lock_part} · {item['mode']} · {item['model']}{workspace} · "
                        f"{item['session_id'][:8]}"
                    )
                rows.append((item["session_id"], f"{idx}. {item['title']}", subtitle))

            session_id = await self.push_screen_wait(
                ResumeSessionPicker(
                    "Resume chat · last 3 in this repo",
                    rows,
                    "Enter or 1–3 to pick up right where you left off · Esc close",
                )
            )
            if not session_id:
                return
            chosen_title = next(
                (it["title"] for it in items if it["session_id"] == session_id),
                session_id[:8],
            )
            await self.host.switch_session(session_id)
            with contextlib.suppress(Exception):
                self.query_one("#conversation", RichLog).scroll_end(animate=False)
            self.query_one("#composer", ComposerTextArea).focus()
            self._show_notice(f"Resumed · {chosen_title}", temporary=True)
        except Exception as exc:  # noqa: BLE001
            from noah_code.host import _friendly_agent_error

            msg = _friendly_agent_error(exc)
            self._show_notice(msg, kind="error", temporary=True)
            self._append_entry(TranscriptEntry("ERROR", f"Could not resume chat: {msg}"))

    @work(exclusive=True, group="sessions")
    async def action_new_session(self) -> None:
        if not self._agent_ready:
            return
        if self.ui.busy:
            self._append_entry(
                TranscriptEntry(
                    "STATUS",
                    "A turn is running; cancel it (Ctrl+C) before starting a new session",
                )
            )
            return
        await self.host.start_new_session()

    def _session_changed(self) -> None:
        current_session_id = self.host.meta.session_id if self.host.meta else None
        was_uninitialized = self._session_id is None
        active_startup_turn = was_uninitialized and (
            self._turn_task is not None
            or self._pending_submit is not None
            or self._session_has_prompt
        )
        changed_session = self._session_id is not None and current_session_id != self._session_id
        self._session_id = current_session_id
        self._agent_ready = True
        self._base_commands = _build_base_commands(self.host._custom_commands)
        self._rail_dirty = True
        if active_startup_turn:
            self._refresh_repository_snapshot()
            self.update_chrome(force=True)
            return
        self._session_has_prompt = False
        self._pre_prompt_status = "Ready for your first prompt"
        self._config_commands = None
        self._timeline_history.clear()
        self._thinking_timeline = None
        self._refresh_repository_snapshot()
        if not changed_session:
            self._load_recent_history()
            self.update_chrome(force=True)
            return
        self._reset_transient_turn_widgets()
        self._history_index = None
        self._history_prompts = []
        self._history_stash = ""
        self._find_matches = []
        self._find_index = -1
        with contextlib.suppress(Exception):
            self.query_one("#transcript-find-bar", Horizontal).display = False
        self._activity_history.clear()
        self._last_thought = ""
        self._unread_count = 0
        self._activity_expanded = False
        self._checkpoint_pending = False
        self.query_one("#activity-output", RichLog).clear()
        self._set_agent_state(AgentDisplayState.READY)
        self._transcript_entries.clear()
        self._transcript_event_ids.clear()
        self._transcript_line_counts.clear()
        self.query_one("#conversation", RichLog).clear()
        self.query_one("#conversation", RichLog).styles.display = "none"
        self.query_one("#welcome", Static).styles.display = "block"
        self._refresh_welcome(force=True)
        if self._available_update is not None:
            self._show_notice(
                f"Update available  {self._available_update.current} → "
                f"{self._available_update.latest}  ·  run noah update, then restart",
                kind="update",
                temporary=True,
                detail=(
                    "Run `noah update`, then restart Noah Code. If installed with another "
                    "package manager, upgrade the `noah-code` package with that manager."
                ),
            )
        self._load_recent_history()
        self.update_chrome(force=True)

    def action_activity_history(self, activity_id: str | None = None) -> None:
        self.push_screen(
            ActivityHistoryScreen(
                list(self._timeline_history),
                initial_activity_id=activity_id,
            )
        )

    def _jump_to_timeline_turn(self, prompt_text: str, turn_index: int) -> bool:
        """Scroll #conversation to the transcript entry corresponding to a user turn."""

        if not self._transcript_entries:
            return False
        self._reveal_transcript()
        log = self.query_one("#conversation", SelectableRichLog)
        counts = self._transcript_line_counts
        if len(counts) != len(self._transcript_entries) or sum(counts) < len(log.lines):
            self._recount_transcript_rows()
            counts = self._transcript_line_counts
        if len(counts) != len(self._transcript_entries):
            counts = [1] * len(self._transcript_entries)
        evicted = max(sum(counts) - len(log.lines), 0) if log.lines else 0

        user_positions: list[tuple[int, str]] = []
        offset = 0
        for entry, count in zip(self._transcript_entries, counts, strict=False):
            row = max(offset - evicted, 0)
            offset += count
            if entry.role == "YOU":
                user_positions.append((row, entry.text.strip()))

        target_row: int | None = None
        needle = prompt_text.strip()
        if needle:
            for row, text in user_positions:
                if text == needle:
                    target_row = row
                    break
        if target_row is None and 1 <= turn_index <= len(user_positions):
            target_row = user_positions[turn_index - 1][0]
        if target_row is None:
            return False
        log.scroll_to(y=target_row, animate=False, force=True)
        return True

    @work(exclusive=True, group="message-timeline")
    async def action_message_timeline(self) -> None:
        """Open interactive message-level timeline (jump, fork, prompt/checkpoint restore, export)."""

        if isinstance(self.screen, ModalScreen):
            return
        action: TimelineAction | None = await self.push_screen_wait(TimelineScreen(self.host))
        if action is None:
            return
        if action.kind == "jump":
            turn_idx = action.entry.turn_index if action.entry is not None else 0
            if self._jump_to_timeline_turn(action.prompt, turn_idx):
                self._show_notice(f"Jumped to turn #{turn_idx}", temporary=True)
            else:
                self._show_notice("Turn is not currently loaded in transcript", temporary=True)
            return
        if action.kind == "restore_prompt":
            if action.prompt:
                self._replace_composer_draft(action.prompt)
                self._show_notice("Loaded turn prompt into composer", temporary=True)
            return
        if action.kind == "fork":
            if self.ui.busy:
                self._show_notice("Finish or cancel the active turn before forking", temporary=True)
                return
            try:
                turn_num = action.entry.turn_index if action.entry is not None else None
                if turn_num is not None:
                    forked = await self.host.fork_session_at(turn=turn_num)
                elif action.insertion_order is not None:
                    forked = await self.host.fork_session_at(
                        before_event_order=action.insertion_order
                    )
                else:
                    forked = await self.host.fork_session_at()
            except Exception as exc:  # noqa: BLE001
                self._show_notice(f"Fork failed: {exc}", kind="error", temporary=True)
                return
            self._show_notice(
                f"Forked session {forked.session_id[:8]} · {forked.title}",
                temporary=True,
            )
            self.update_chrome(force=True)
            return
        if action.kind == "restore_checkpoint":
            if not action.checkpoint_ref:
                self._show_notice("Selected turn has no linked checkpoint", temporary=True)
                return
            if self.ui.busy:
                self._show_notice(
                    "Finish or cancel the active turn before restoring a checkpoint",
                    temporary=True,
                )
                return
            confirmed = await self.push_screen_wait(
                ConfirmationModal(
                    "Restore Git checkpoint?",
                    f"Restore worktree to checkpoint {action.checkpoint_ref}?\nHEAD will not move.",
                    "Restore checkpoint",
                )
            )
            if not confirmed:
                self._show_notice("Checkpoint restore cancelled", temporary=True)
                return
            try:
                result = await self.host.restore_checkpoint_async(action.checkpoint_ref)
            except Exception as exc:  # noqa: BLE001
                self._show_notice(f"Checkpoint restore failed: {exc}", kind="error", temporary=True)
                return
            msg = str(getattr(result, "message", result))
            self._append_entry(TranscriptEntry("STATUS", msg))
            self._show_notice(msg, temporary=True)
            self._refresh_repository_snapshot()
            self._schedule_workspace_index_refresh(force=True)
            return
        if action.kind == "export_markdown":
            await self._export_session_to_file("md")

    @work(exclusive=True, group="fork-session")
    async def action_fork_session(self) -> None:
        """Fork the current session at HEAD and switch into the forked copy."""

        if isinstance(self.screen, ModalScreen):
            return
        if self.ui.busy:
            self._show_notice("Finish or cancel the active turn before forking", temporary=True)
            return
        try:
            forked = await self.host.fork_session_at()
        except Exception as exc:  # noqa: BLE001
            self._show_notice(f"Fork failed: {exc}", kind="error", temporary=True)
            return
        self._show_notice(
            f"Forked session {forked.session_id[:8]} · {forked.title}",
            temporary=True,
        )
        self.update_chrome(force=True)

    @work(exclusive=True, group="export-session")
    async def action_export_session(self) -> None:
        """Export the current session to a Markdown file under .noah-code/exports/."""

        if isinstance(self.screen, ModalScreen):
            return
        await self._export_session_to_file("md")

    async def _export_session_to_file(self, fmt: str = "md") -> None:
        sid = self.host.meta.session_id[:8] if self.host.meta else "session"
        ext = "json" if fmt.strip().lower() == "json" else "md"
        default_rel = f".noah-code/exports/session-{sid}.{ext}"
        try:
            _content, written = await self.host.export_session(fmt, default_rel)
        except Exception as exc:  # noqa: BLE001
            self._show_notice(f"Export failed: {exc}", kind="error", temporary=True)
            return
        location = str(written) if written is not None else default_rel
        self._show_notice(f"Exported session to {location}", temporary=True)
        if self._session_has_prompt:
            self._append_entry(TranscriptEntry("STATUS", f"exported session ({ext}) to {location}"))

    def action_context_visibility(self) -> None:
        self.push_screen(ContextVisibilityScreen(self.host))

    def action_focus_context_rail(self) -> None:
        if not self.screen.has_class("wide"):
            self.action_context_visibility()
            return
        rail = self.query_one("#context-rail", VerticalScroll)
        if self.focused is rail:
            self.query_one("#composer", ComposerTextArea).focus()
        else:
            rail.focus()

    def action_work_ledger(self) -> None:
        if isinstance(self.screen, WorkLedgerScreen):
            return
        self.push_screen(WorkLedgerScreen(self.host))

    @work(exclusive=True, group="team-setup")
    async def action_team_setup(self) -> None:
        if isinstance(self.screen, ModalScreen):
            return
        composer = self.query_one("#composer", ComposerTextArea)
        draft = composer.text.strip()
        mode = self.host.agent.mode if self._agent_ready else self.host.config.mode
        selected = await self.push_screen_wait(TeamLauncherScreen(mode=mode))
        if selected:
            objective = draft if not draft.startswith("/") else ""
            self._replace_composer_draft(f"/team {selected} {objective}")
            self.close_suggestions()
        composer.focus()

    def action_queue_manager(self) -> None:
        self.push_screen(QueueManagerScreen(self.host))

    @work(exclusive=True, group="undo-confirmation")
    async def action_confirm_undo(self) -> None:
        preview = _undo_preview(self.host)
        use_checkpoint = False
        if preview.startswith("There is no reversible"):
            self._show_notice("Nothing to undo", kind="error", temporary=True, detail=preview)
            return
        if "full undo is unavailable" in preview:
            has_checkpoint_fn = getattr(self.host, "has_git_checkpoint", None)
            if callable(has_checkpoint_fn) and has_checkpoint_fn() is True:
                use_checkpoint = True
            else:
                self._show_notice(
                    "Undo unavailable because the turn used shell mutations",
                    kind="error",
                    temporary=True,
                    detail=preview,
                )
                return
        if use_checkpoint:
            preview_fn = getattr(self.host, "checkpoint_undo_preview", None)
            cp_preview = preview_fn() if callable(preview_fn) else None
            modal_body = (
                cp_preview if isinstance(cp_preview, str) and cp_preview.strip() else preview
            )
            confirmed = await self.push_screen_wait(
                ConfirmationModal("Restore Git checkpoint?", modal_body, "Restore checkpoint")
            )
        else:
            confirmed = await self.push_screen_wait(
                ConfirmationModal("Undo last turn?", preview, "Undo turn")
            )
        if not confirmed:
            self._show_notice("Undo cancelled", temporary=True)
            return
        try:
            if use_checkpoint:
                status = await self.host.undo_last_turn_async(use_checkpoint=True)
            else:
                status = await self.host.undo_last_turn_async()
        except Exception as exc:  # noqa: BLE001
            self._append_entry(TranscriptEntry("ERROR", f"Undo failed: {exc}"))
            self._last_notice_title = "Undo error"
            self._last_notice_detail = str(exc)
        else:
            self._append_entry(TranscriptEntry("STATUS", status))
            self._refresh_repository_snapshot()

    def action_find_in_transcript(self) -> None:
        """Show the inline transcript search bar and focus its query field."""

        if isinstance(self.screen, ModalScreen):
            return
        bar = self.query_one("#transcript-find-bar", Horizontal)
        find_input = self.query_one("#transcript-find-input", TranscriptFindInput)
        bar.display = True
        find_input.focus()
        if find_input.value:
            find_input.action_select_all()
            self._recompute_find_matches(find_input.value)
        else:
            self.query_one("#transcript-find-count", Static).update("")

    @on(Input.Changed, "#transcript-find-input")
    def _on_transcript_find_changed(self, event: Input.Changed) -> None:
        self._recompute_find_matches(event.value)

    def _recompute_find_matches(self, query: str) -> None:
        count_widget = self.query_one("#transcript-find-count", Static)
        log = self.query_one("#conversation", SelectableRichLog)
        cleaned_query = query.strip()
        self._find_query = cleaned_query
        needle = cleaned_query.casefold()
        if not needle:
            self._find_matches = []
            self._find_index = -1
            log.clear_search_highlight()
            count_widget.update("")
            return
        if self._transcript_entries:
            self._reveal_transcript()
        counts = self._transcript_line_counts
        if len(counts) != len(self._transcript_entries) or sum(counts) < len(log.lines):
            self._recount_transcript_rows()
            counts = self._transcript_line_counts
        if len(counts) != len(self._transcript_entries):
            counts = [1] * len(self._transcript_entries)
        evicted = max(sum(counts) - len(log.lines), 0) if log.lines else 0
        matches: list[int] = []
        offset = 0
        for entry, count in zip(self._transcript_entries, counts, strict=False):
            raw_start = offset - evicted
            raw_end = raw_start + count
            offset += count
            has_entry_hit = (
                needle in entry.text.casefold()
                or needle in entry.diff_path.casefold()
                or needle in entry.edit_diff.casefold()
                or any(
                    needle in path.casefold() or needle in diff_text.casefold()
                    for path, diff_text, _, _ in entry.edit_diffs
                )
            )
            if not has_entry_hit:
                continue
            start = max(raw_start, 0)
            end = min(raw_end, len(log.lines))
            row_hits = [r for r in range(start, end) if needle in log.lines[r].text.casefold()]
            if row_hits:
                matches.extend(row_hits)
            else:
                matches.append(start)
        self._find_matches = matches
        if not matches:
            self._find_index = -1
            log.set_search_highlight(cleaned_query, active_row=-1)
            count_widget.update(Text("No matches", style=self.theme_palette.error))
            return
        self._find_index = 0
        self._jump_to_find_match()

    def step_transcript_find(self, delta: int) -> None:
        if not self._find_matches:
            find_input = self.query_one("#transcript-find-input", TranscriptFindInput)
            if find_input.value.strip():
                self._recompute_find_matches(find_input.value)
            return
        self._find_index = (self._find_index + delta) % len(self._find_matches)
        self._jump_to_find_match()

    def _jump_to_find_match(self) -> None:
        if not self._find_matches or self._find_index < 0:
            return
        target_row = self._find_matches[self._find_index]
        count_widget = self.query_one("#transcript-find-count", Static)
        count_widget.update(
            Text(
                f"{self._find_index + 1} of {len(self._find_matches)}",
                style=self.theme_palette.accent,
            )
        )
        log = self.query_one("#conversation", SelectableRichLog)
        log.set_search_highlight(self._find_query, active_row=target_row)
        log.scroll_to(y=max(target_row, 0), animate=False, force=True)

    def close_transcript_find(self) -> None:
        bar = self.query_one_optional("#transcript-find-bar", Horizontal)
        if bar is not None:
            bar.display = False
        self._find_matches = []
        self._find_index = -1
        self._find_query = ""
        with contextlib.suppress(Exception):
            self.query_one("#conversation", SelectableRichLog).clear_search_highlight()
        with contextlib.suppress(Exception):
            self.query_one("#composer", ComposerTextArea).focus()

    def action_conversation_history(self) -> None:
        self.push_screen(ConversationHistoryScreen(self.host))

    def action_scroll_live(self) -> None:
        self.query_one("#conversation", RichLog).scroll_end(animate=False)
        self._unread_count = 0
        with contextlib.suppress(Exception):
            self.query_one("#activity-output", RichLog).scroll_end(animate=False)
        self._activity_unread_lines = 0
        self._activity_title_signature = None
        self._update_activity_title()
        self.update_chrome(force=True)

    def _detach_and_exit(self, *, notify: bool = False, return_code: int = 0) -> None:
        """Detach from a remote daemon session without cancelling active turns, then exit."""

        if notify:
            self._show_notice(
                "Detached from daemon session (still running in background).",
                temporary=True,
            )
        detach = getattr(self.host, "detach", None)
        if callable(detach):
            try:
                result = detach()
            except Exception:  # noqa: BLE001 - best-effort detach on exit
                result = None
            if inspect.isawaitable(result):
                async def _finish_detach(awaitable: Any) -> None:
                    try:
                        await awaitable
                    except Exception:  # noqa: BLE001
                        pass
                    finally:
                        self.exit(return_code=return_code)

                try:
                    loop = asyncio.get_running_loop()
                except RuntimeError:
                    with contextlib.suppress(Exception):
                        asyncio.run(_finish_detach(result))
                    return

                loop.create_task(_finish_detach(result))
                return
        self.exit(return_code=return_code)

    def action_detach(self) -> None:
        """Detach from a remote daemon session while leaving active turns running."""

        if not self._is_remote_host():
            self._show_notice(
                "/detach requires daemon mode (run `noah` without --local).",
                temporary=True,
            )
            return
        self._detach_and_exit(notify=True)

    def action_quit_app(self) -> None:
        if self._is_remote_host():
            self._detach_and_exit()
            return
        self.host.cancel_active_turn()
        self.exit()

    def _emit_osc52(self, text: str) -> None:
        """Write the terminal OSC 52 sequence (mirrors Textual's App behavior)."""

        import base64

        if self._driver is None:
            return
        base64_text = base64.b64encode(text.encode("utf-8")).decode("utf-8")
        self._driver.write(f"\x1b]52;c;{base64_text}\a")

    def copy_to_clipboard(self, text: str) -> None:
        """Copy to the native OS clipboard without blocking the UI.

        Native helpers are preferred because sending OSC 52 as well can make
        some terminals visibly flicker. Rapid copies are coalesced, which also
        prevents an older, slower helper from overwriting a newer copy.
        """

        if not text:
            return
        self._clipboard = text
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            if (
                not write_os_clipboard(text)
                and len(text.encode("utf-8", errors="replace")) <= OSC_52_MAX_BYTES
            ):
                self._emit_osc52(text)
            return
        self._pending_native_clipboard = text
        if self._native_clipboard_task is None or self._native_clipboard_task.done():
            self._native_clipboard_task = loop.create_task(self._drain_native_clipboard())

    async def _drain_native_clipboard(self) -> None:
        """Write the newest queued copy, serially, with OSC 52 as fallback."""

        while self._pending_native_clipboard is not None:
            text = self._pending_native_clipboard
            self._pending_native_clipboard = None
            copied = await asyncio.to_thread(write_os_clipboard, text)
            if (
                not copied
                and self._pending_native_clipboard is None
                and self._clipboard == text
                and len(text.encode("utf-8", errors="replace")) <= OSC_52_MAX_BYTES
            ):
                self._emit_osc52(text)

    def _recount_transcript_rows(self) -> bool:
        """Rebuild entry→row counts by rendering offline.

        RichLog defers writes made before the first layout, so the row delta
        captured at write time can under-count. Mirror ``RichLog.write``'s
        width logic to recover exact counts without disturbing scroll state.
        """

        try:
            log = self.query_one("#conversation", SelectableRichLog)
            width = log.scrollable_content_region.width
            if width <= 0:
                return False
            palette = self.theme_palette
            min_width = log.min_width
            theme_name = palette.name
            console = self.app.console
            base_options = console.options
            counts: list[int] = []
            for entry in self._transcript_entries:
                cache_key = (
                    entry.role,
                    entry.text,
                    entry.meta_key,
                    width,
                    min_width,
                    theme_name,
                )
                cached = self._row_count_cache.get(cache_key)
                if cached is not None:
                    self._row_count_cache.move_to_end(cache_key)
                    counts.append(cached)
                    continue
                renderable = _role_renderable(entry, palette)
                segments = console.render(
                    renderable,
                    base_options.update_width(max(width, min_width)),
                )
                row_count = sum(1 for _ in Segment.split_lines(segments))
                self._cache_entry_row_count(entry, width, min_width, theme_name, row_count)
                counts.append(row_count)
        except Exception:  # noqa: BLE001 - counting is best-effort
            return False
        self._transcript_line_counts = counts
        return True

    def _conversation_selection_text(self, selection: Selection) -> str | None:
        """Pristine source text behind a mouse selection over the transcript.

        Rendered strips mangle copies: padding indents every line, soft wraps
        become hard newlines, and Markdown turns into its rendered form. The
        app keeps the untouched entry text, so map the selected row range back
        to entries and copy those instead. Any entry whose rows intersect the
        selection is copied whole.
        """

        try:
            log = self.query_one("#conversation", SelectableRichLog)
        except Exception:  # noqa: BLE001 - screen may be tearing down
            return None
        counts = self._transcript_line_counts
        # Fewer counted rows than live rows means writes were deferred before
        # layout; recover the table before mapping anything.
        if len(counts) != len(self._transcript_entries) or sum(counts) < len(log.lines):
            if not self._recount_transcript_rows():
                return None
            counts = self._transcript_line_counts
        is_select_all = selection.start is None and selection.end is None
        if is_select_all:
            first_row, last_row = 0, max(len(log.lines) - 1, 0)
        else:
            points = [point for point in (selection.start, selection.end) if point is not None]
            if not points or selection.start == selection.end:
                # A click without a drag selects nothing copyable.
                return None
            ys = [point.y for point in points]
            first_row, last_row = min(ys), max(ys)
        # Rows evicted by max_lines shift live rows toward the front.
        evicted = max(sum(counts) - len(log.lines), 0)
        touched: list[tuple[TranscriptEntry, int, int]] = []
        offset = 0
        for entry, count in zip(self._transcript_entries, counts, strict=False):
            start = offset - evicted
            end = start + count
            offset += count
            if end <= first_row:
                continue
            if start > last_row:
                break
            touched.append((entry, start, count))
        if not touched:
            return None
        if len(touched) == 1 and not is_select_all:
            single_entry, entry_start, entry_row_count = touched[0]
            if (
                single_entry.role == "NOAH"
                and single_entry.markdown
                and first_row > entry_start
                and (last_row - first_row + 1) < entry_row_count - 1
            ):
                slice_start = max(first_row, 0)
                slice_end = min(last_row + 1, len(log.lines))
                code_match = _match_fenced_code_selection(
                    single_entry.text,
                    log.lines[slice_start:slice_end],
                )
                if code_match is not None:
                    return code_match
        return "\n".join(entry.text for entry, _, _ in touched)

    def action_copy_code_id(self, block_id: str) -> None:
        """Copy a registered fenced code block by ID."""

        getter = getattr(_modals_module, "get_registered_code_block", None)
        code = getter(block_id) if callable(getter) else None
        if isinstance(code, str) and code:
            self.copy_to_clipboard(code)
            self._show_notice("Copied code block to clipboard", temporary=True)
            return
        self._show_notice("Code block is no longer available", temporary=True)

    def action_copy_latest_code(self) -> None:
        """Copy the most recent fenced code block from Noah's replies."""

        for entry in reversed(self._transcript_entries):
            if entry.role != "NOAH":
                continue
            blocks = _extract_fenced_code_blocks(entry.text)
            if blocks:
                self.copy_to_clipboard(blocks[-1])
                self._show_notice("Copied latest code block", temporary=True)
                return
        self._show_notice("No fenced code block to copy", temporary=True)

    @work(exclusive=True, group="open-file-ref")
    async def action_open_file_id(self, ref_id: str) -> None:
        """Open a registered path:line reference in DiffReviewScreen or $EDITOR."""

        getter = getattr(_modals_module, "get_registered_file_ref", None)
        ref = getter(ref_id) if callable(getter) else None
        if ref is None:
            self._show_notice("File reference is no longer available", temporary=True)
            return
        if isinstance(ref, tuple):
            raw_path = str(ref[0])
            raw_line = ref[1] if len(ref) > 1 else None
        else:
            raw_path = str(getattr(ref, "path", ref))
            raw_line = getattr(ref, "line", None)
        line_num = int(raw_line) if isinstance(raw_line, int) and raw_line > 0 else None

        root = Path(self.host.workspace.root).resolve()
        resolved = _resolve(root, raw_path)
        if resolved is None:
            self._show_notice("Cannot open file outside workspace or missing", temporary=True)
            return
        rel_posix = resolved.relative_to(root).as_posix()
        modified_paths = (
            set(self._repository_snapshot.paths)
            if self._repository_snapshot is not None
            else set()
        )
        if (rel_posix in modified_paths or raw_path in modified_paths) and self._agent_ready:
            try:
                review = await self.host.diff_review()
                screen = DiffReviewScreen(self.host, review)
                matched = next(
                    (
                        item
                        for item in getattr(review, "files", ())
                        if item.path in {rel_posix, raw_path}
                    ),
                    None,
                )
                if matched is not None:
                    screen._selected_key = matched.key
                self.push_screen(screen)
                return
            except Exception:  # noqa: BLE001
                pass

        raw_editor = (
            (os.environ.get("VISUAL") or "").strip()
            or (os.environ.get("EDITOR") or "").strip()
            or "vi"
        )
        try:
            editor = shlex.split(raw_editor) or ["vi"]
        except ValueError:
            editor = [raw_editor]
        exe = Path(editor[0]).name.lower()
        cmd = list(editor)
        if line_num is not None and exe in {"code", "code-insiders", "cursor", "windsurf"}:
            cmd.extend(["--goto", f"{resolved}:{line_num}"])
        elif line_num is not None and exe == "zed":
            cmd.append(f"{resolved}:{line_num}")
        elif line_num is not None and exe in {"vi", "vim", "nvim", "nano"}:
            cmd.extend([f"+{line_num}", str(resolved)])
        else:
            cmd.append(str(resolved))
        try:
            self._run_external_editor(cmd)
        except Exception as exc:  # noqa: BLE001
            self._show_notice(f"Could not open editor: {exc}", kind="error", temporary=True)

    def _mouse_selection_text(self) -> str | None:
        """Combined selection text across widgets, transcript-aware.

        Other selectable panes (diff review, activity output) still extract
        from their rendered strips; only the transcript gets source fidelity.
        """

        parts: list[str] = []
        conversation = None
        with contextlib.suppress(Exception):
            conversation = self.query_one("#conversation", SelectableRichLog)
        for widget, selection in self.screen.selections.items():
            if widget is conversation:
                part = self._conversation_selection_text(selection)
            elif widget.is_attached:
                extracted = getattr(widget, "get_selection", None)
                result = extracted(selection) if callable(extracted) else None
                part = result[0] if isinstance(result, tuple) else None
            else:
                part = None
            if part and part.strip():
                parts.append(part)
        if not parts:
            return None
        return "\n".join(parts)

    def on_mouse_down(self, _event: events.MouseDown) -> None:
        self._recent_mouse_selection = None

    def _consume_recent_mouse_selection(self) -> str | None:
        recent = self._recent_mouse_selection
        self._recent_mouse_selection = None
        if recent is None:
            return None
        captured_at, text = recent
        if not text.strip() or time.monotonic() - captured_at > 5.0:
            return None
        return text

    def on_text_selected(self, _event: events.TextSelected) -> None:
        """Copy completed Textual selections and clear them without a notice redraw."""

        selected = self._mouse_selection_text() or self.screen.get_selected_text() or ""
        if selected.strip():
            self._recent_mouse_selection = (time.monotonic(), selected)
            self.copy_to_clipboard(selected)
        self.screen.clear_selection()

    @staticmethod
    def _copied_notice(text: str) -> str:
        lines = len(text.splitlines()) or 1
        return f"Copied {lines} {'line' if lines == 1 else 'lines'}"

    def action_copy_selection(self) -> None:
        """Copy selected text, or the latest Noah reply when nothing is selected."""

        focused = self.focused
        if isinstance(focused, (Input, TextArea)):
            # Keyboard selections inside editable fields are invisible to
            # screen.get_selected_text(), which only sees mouse drags.
            field_selection = focused.selected_text
            if field_selection:
                self._recent_mouse_selection = None
                self.copy_to_clipboard(field_selection)
                return
        selected = self._mouse_selection_text()
        if not selected:
            selected = self.screen.get_selected_text() or ""
        if selected.strip():
            self._recent_mouse_selection = None
            self.copy_to_clipboard(selected)
            self._show_notice(self._copied_notice(selected), temporary=True)
            return
        if recent := self._consume_recent_mouse_selection():
            self.copy_to_clipboard(recent)
            self._show_notice(self._copied_notice(recent), temporary=True)
            return
        latest_reply = next(
            (entry.text for entry in reversed(self._transcript_entries) if entry.role == "NOAH"),
            "",
        )
        if latest_reply:
            self.copy_to_clipboard(latest_reply)
            self._show_notice("Copied latest Noah reply", temporary=True)
            return
        self._show_notice("Select text or wait for a Noah reply to copy", temporary=True)

    def action_select_focused_text(self) -> None:
        focused = self.focused
        if isinstance(focused, (Input, TextArea)):
            focused.action_select_all()

    def action_paste_clipboard(self) -> None:
        """Paste the native clipboard into the currently focused editable field."""

        target = self.focused
        if not isinstance(target, (Input, TextArea)):
            return
        self.run_worker(
            self._paste_native_clipboard(target),
            name="native clipboard paste",
            group="clipboard-paste",
            exclusive=True,
        )

    async def _paste_native_clipboard(self, target: Input | TextArea) -> None:
        original = target.text if isinstance(target, TextArea) else target.value
        selection, session_id = target.selection, self._session_id
        if self._native_clipboard_task is not None:
            await asyncio.shield(self._native_clipboard_task)
        pasted = await asyncio.to_thread(read_os_clipboard)
        if not pasted and getattr(target, "id", None) == "composer" and isinstance(target, TextArea):
            image_path = await asyncio.to_thread(read_os_clipboard_image)
            if image_path is not None and target.is_attached:
                current = target.text
                if (
                    self.focused is not target
                    or self._session_id != session_id
                    or current != original
                    or target.selection != selection
                ):
                    self._show_notice("Paste cancelled because the input changed", temporary=True)
                    return
                try:
                    self.host.attach_context_path(str(image_path))
                except (PermissionError, ValueError, OSError) as exc:
                    self._show_notice(f"Could not attach clipboard image: {exc}", kind="error", temporary=True)
                    return
                self._show_notice("Attached clipboard image", temporary=True)
                self.update_chrome()
                return
        if pasted is None:
            pasted = self.clipboard
        if pasted and target.is_attached:
            current = target.text if isinstance(target, TextArea) else target.value
            if (
                self.focused is not target or self._session_id != session_id
                or current != original or target.selection != selection
            ):
                self._show_notice("Paste cancelled because the input changed", temporary=True)
                return
            handled = target._on_paste(events.Paste(pasted))  # noqa: SLF001
            if inspect.isawaitable(handled):
                await handled

    def action_cancel_or_quit(self) -> None:
        # Ctrl+C follows terminal muscle memory: copy an active mouse selection;
        # otherwise retain Noah's cancel / double-press-to-quit behavior.
        focused = self.focused
        has_field_selection = isinstance(focused, (Input, TextArea)) and bool(focused.selected_text)
        active_mouse = self._mouse_selection_text() or self.screen.get_selected_text() or ""
        if has_field_selection or active_mouse.strip():
            self.action_copy_selection()
            return
        if recent := self._consume_recent_mouse_selection():
            self.copy_to_clipboard(recent)
            self._show_notice(self._copied_notice(recent), temporary=True)
            return
        active_local_turn = (
            self.ui.busy and self._turn_task is not None and not self._turn_task.done()
        )
        active_remote_turn = self._host_is_busy() or (self._is_remote_host() and self.ui.busy)
        if active_local_turn or active_remote_turn:
            # The host renders the "turn cancelled" status entry itself when
            # the turn task unwinds; the app only triggers the cancellation.
            self._set_agent_state(AgentDisplayState.CANCELLING)
            self.update_chrome(force=True)
            cancel_fn: Any = self.host.cancel_active_turn
            cancelled = cancel_fn()
            if inspect.isawaitable(cancelled):
                async def _finish_cancel(awaitable: Any) -> None:
                    with contextlib.suppress(Exception):
                        await awaitable

                with contextlib.suppress(RuntimeError):
                    asyncio.get_running_loop().create_task(_finish_cancel(cancelled))
            self._interrupt_count = 0
            return
        if isinstance(self.screen, (ApprovalModal, QuestionModal)):
            self.screen.dismiss(None)
            self._interrupt_count = 0
            return
        self._interrupt_count += 1
        if self._interrupt_count >= 2:
            self.action_quit_app()
        else:
            self._append_entry(TranscriptEntry("STATUS", "Press Ctrl+C again to quit"))

    def action_toggle_mode(self) -> None:
        if not self._agent_ready or self.ui.busy:
            return
        target = "plan" if self.host.agent.mode == "build" else "build"
        self._toggle_mode(target)

    def action_toggle_activity_output(self) -> None:
        """Open, expand, or collapse the current tool's captured output drawer."""

        activity_id = self._active_activity_id
        if not activity_id or activity_id not in self._activities:
            return
        live = self.query_one("#live-activity", Vertical)
        if live.display:
            self._activity_expanded = not self._activity_expanded
        else:
            live.display = True
        self._resize_activity_output()
        self._update_activity_title()

    def action_recall_queued_prompt(self) -> None:
        recall = getattr(self.host, "recall_queued_steer", None)
        item = recall() if callable(recall) else None
        if item is None:
            return
        self._replace_composer_draft(str(item.text))
        self.update_chrome(force=True)

    @work(exclusive=True, group="mode-switch")
    async def _toggle_mode(self, target: str) -> None:
        self.ui.set_busy(True)
        try:
            await self.host.handle_line(f"/mode {target}")
        except Exception as exc:  # noqa: BLE001
            self._append_entry(TranscriptEntry("ERROR", f"Could not switch mode: {exc}"))
        finally:
            self.ui.set_busy(False)
            self.update_chrome(force=True)
            self.query_one("#composer", ComposerTextArea).focus()
            self.call_after_refresh(self._resume_waiting_queue)

    def _steer_queued_label(self) -> str:
        queue = getattr(self.host, "steer_queue", None)
        if queue is None:
            return ""
        count = queue.snapshot().get("count") or 0
        state = "paused" if getattr(self.host, "queue_paused", False) is True else "queued"
        return f"{state} · {count}" if count else ""

    def _submit_while_busy(self, composer: ComposerTextArea, text: str) -> None:
        slash = parse_slash(text)
        if slash:
            name = slash[0]
            if name == "work" and not slash[1].strip():
                composer.text = ""
                self.close_suggestions()
                self.action_work_ledger()
                return
            if name == "team" and not slash[1].strip():
                composer.text = ""
                self.close_suggestions()
                self.action_team_setup()
                return
            if name == "queue" and not slash[1].strip():
                composer.text = ""
                self.close_suggestions()
                self.action_queue_manager()
                return
            if name == "timeline":
                composer.text = ""
                self.close_suggestions()
                self.action_message_timeline()
                return
            if name == "stash":
                composer.text = ""
                self.close_suggestions()
                self._handle_tui_stash_command(composer, slash[1])
                return
            if name == "context":
                composer.text = ""
                self.close_suggestions()
                self.action_context_visibility()
                return
            if name == "resume":
                composer.text = ""
                self.close_suggestions()
                self.action_resume_session(slash[1])
                return
            if name in SAFE_SLASH_WHILE_BUSY or name in {"attach", "team"}:
                composer.text = ""
                self.close_suggestions()
                self._append_entry(TranscriptEntry("YOU", text))
                self._run_host_command(text)
                return
            if name == "detach":
                composer.text = ""
                self.close_suggestions()
                self.action_detach()
                return
            if name in {"exit", "quit"}:
                composer.text = ""
                self.close_suggestions()
                self.action_quit_app()
                return
            self.close_suggestions()
            self._append_entry(
                TranscriptEntry("STATUS", f"/{name} is blocked while a turn is running")
            )
            return
        self._enqueue_composer(composer, text)

    def _enqueue_composer(self, composer: ComposerTextArea, text: str) -> bool:
        try:
            self.host.enqueue_steer(text)
        except Exception as exc:  # noqa: BLE001
            self._show_notice(f"Could not queue prompt: {exc}", kind="error", temporary=True)
            return False
        composer.text = ""
        self.close_suggestions()
        self._append_entry(TranscriptEntry("YOU", text))
        self.update_chrome(force=True)
        return True

    @work(group="host-cmd")
    async def _run_host_command(self, text: str) -> None:
        try:
            action = await self.host.handle_line(text)
            if action == "exit":
                self.exit()
        except Exception as exc:  # noqa: BLE001
            self._append_entry(TranscriptEntry("ERROR", str(exc)))
        finally:
            self._refresh_repository_snapshot()

    def _handle_tui_stash_command(self, composer: ComposerTextArea, raw_args: str) -> None:
        """Execute /stash directly against the workspace PromptStashStore and live composer."""

        parts = raw_args.strip().split(None, 1) if raw_args.strip() else []
        verb = parts[0].lower() if parts else "list"
        rest = parts[1].strip() if len(parts) > 1 else ""
        store = self._prompt_stash
        try:
            if verb in {"list", "ls"}:
                listing = store.format_list()
                self._append_entry(TranscriptEntry("COMMAND", listing))
                return
            if verb == "push":
                body = rest
                if not body:
                    self._show_notice("Usage: /stash push <text>", kind="error", temporary=True)
                    return
                pushed = store.push(body)
                self._show_notice(
                    f"Stashed prompt [{pushed.stash_id}] ({pushed.line_count} lines)",
                    temporary=True,
                )
                return
            if verb == "pop":
                popped = store.pop(rest or 0)
                if popped is None:
                    self._show_notice("Prompt stash is empty", temporary=True)
                    return
                self._replace_composer_draft(popped.text)
                self._show_notice(f"Popped stashed prompt [{popped.stash_id}]", temporary=True)
                return
            if verb == "apply":
                applied = store.apply(rest or 0)
                if applied is None:
                    self._show_notice("Prompt stash is empty", temporary=True)
                    return
                self._replace_composer_draft(applied.text)
                self._show_notice(f"Applied stashed prompt [{applied.stash_id}]", temporary=True)
                return
            if verb == "drop":
                dropped = store.drop(rest or 0)
                if dropped is None:
                    self._show_notice("No matching stashed prompt", temporary=True)
                    return
                self._show_notice(f"Dropped stashed prompt [{dropped.stash_id}]", temporary=True)
                return
            if verb == "clear":
                count = store.clear()
                self._show_notice(f"Cleared {count} stashed prompt(s)", temporary=True)
                return
            self._show_notice(
                "Usage: /stash [push TEXT | pop [ID] | list | apply [ID] | drop [ID] | clear]",
                kind="error",
                temporary=True,
            )
        except Exception as exc:  # noqa: BLE001
            self._show_notice(f"Stash failed: {exc}", kind="error", temporary=True)

    def action_submit(self) -> None:
        if isinstance(self.screen, (ApprovalModal, QuestionModal)):
            return
        composer = self.query_one("#composer", ComposerTextArea)
        raw_composer_text = composer.text
        if not raw_composer_text.strip():
            return
        text = self._paste_chips.expand_and_clear(raw_composer_text).strip()
        if self._input_context_signature is not None:
            self._update_input_context()
        if not text:
            return
        self._history_index = None
        self._history_prompts = []
        self._history_stash = ""
        slash = parse_slash(text)
        if slash:
            insertion = f"/{slash[0]}"
            for command in self._base_commands:
                candidate = _command_insertion(command.invocation)
                candidate_slash = parse_slash(candidate)
                if candidate_slash and candidate_slash[0] == slash[0]:
                    insertion = candidate
                    break
            with contextlib.suppress(ValueError):
                self._recent_commands.remove(insertion)
            self._recent_commands.append(insertion)
        if self.ui.busy and self._agent_ready:
            self._submit_while_busy(composer, text)
            return
        if text in {"/team", "/work"}:
            composer.text = ""
            self.close_suggestions()
            if text == "/team":
                self.action_team_setup()
            else:
                self.action_work_ledger()
            return
        if self._agent_ready and text == "/skills":
            composer.text = ""
            self.close_suggestions()
            self.action_skills()
            return
        if self._agent_ready and text == "/mcp":
            composer.text = ""
            self.close_suggestions()
            self.action_mcp()
            return
        if text == "/providers":
            composer.text = ""
            self.close_suggestions()
            self.action_providers()
            return
        if text == "/model":
            composer.text = ""
            self.close_suggestions()
            self.action_model_setup()
            return
        if text == "/theme":
            composer.text = ""
            self.close_suggestions()
            self.action_theme_setup()
            return
        if text.startswith("/theme "):
            composer.text = ""
            self.close_suggestions()
            self._apply_theme_command(text.removeprefix("/theme ").strip())
            return
        if self._agent_ready and text == "/reasoning":
            composer.text = ""
            self.close_suggestions()
            self.action_reasoning_setup()
            return
        if self._agent_ready and slash is not None and slash[0] == "reasoning" and slash[1].strip().lower() == "cycle":
            composer.text = ""
            self.close_suggestions()
            self.action_cycle_reasoning()
            return
        if slash is not None and slash[0] == "stash":
            composer.text = ""
            self.close_suggestions()
            self._handle_tui_stash_command(composer, slash[1])
            return
        if text == "/queue":
            composer.text = ""
            self.close_suggestions()
            self.action_queue_manager()
            return
        if text == "/timeline":
            composer.text = ""
            self.close_suggestions()
            self.action_message_timeline()
            return
        if text == "/context":
            composer.text = ""
            self.close_suggestions()
            self.action_context_visibility()
            return
        if text == "/continue":
            composer.text = ""
            self.close_suggestions()
            self.action_continue_session()
            return
        if text == "/resume":
            composer.text = ""
            self.close_suggestions()
            self.action_resume_session()
            return
        if slash is not None and slash[0] == "resume" and slash[1].strip():
            composer.text = ""
            self.close_suggestions()
            self.action_resume_session(slash[1].strip())
            return
        if self._agent_ready and text == "/undo":
            composer.text = ""
            self.close_suggestions()
            self.action_confirm_undo()
            return
        if slash is not None and slash[0] in {"update", "upgrade"}:
            composer.text = ""
            self.close_suggestions()
            self.action_update_noah()
            return
        if slash is not None and slash[0] == "detach":
            composer.text = ""
            self.close_suggestions()
            self.action_detach()
            return
        if text in {"/exit", "/quit"}:
            composer.text = ""
            self.close_suggestions()
            self.action_quit_app()
            return
        if self._pending_submit is not None:
            return
        if slash is None and getattr(self.host, "queue_paused", False) is True:
            if self._enqueue_composer(composer, text):
                self._show_notice("Queued and paused · F5 to edit or resume", temporary=True)
            return
        composer.text = ""
        self.close_suggestions()
        self._append_entry(TranscriptEntry("YOU", text))
        self._interrupt_count = 0
        if not self._agent_ready:
            self._pending_submit = text
            self._set_agent_state(AgentDisplayState.QUEUED)
            self.update_chrome(force=True)
            if self._permission_setup_required:
                self.action_permission_setup()
            elif self._onboarding_required:
                self._show_notice(
                    "Queued until a model is configured · run /model or Ctrl+L",
                    temporary=True,
                )
            elif not any(
                worker.group == "startup" and worker.is_running for worker in self.workers
            ):
                self._retry_startup_after_setup()
            return
        if slash is None:
            self._set_agent_state(AgentDisplayState.THINKING)
        self._run_turn(text)

    @work(exclusive=True, group="review-open")
    async def action_review_changes(self) -> None:
        if not self._agent_ready:
            self._show_notice("Noah is still starting…", temporary=True)
            return
        if any(
            isinstance(screen, (DiffReviewScreen, ApprovalModal, QuestionModal))
            for screen in self.screen_stack
        ):
            return
        try:
            review = await self.host.diff_review()
        except Exception as exc:  # noqa: BLE001
            self._show_notice(f"Review unavailable: {exc}", kind="error", temporary=True)
            return
        self.push_screen(DiffReviewScreen(self.host, review))

    def _resume_waiting_queue(self) -> None:
        if (
            not self.ui.busy
            and (self._turn_task is None or self._turn_task.done())
            and not self.host.queue_paused
            and self.host.steer_queue.items()
        ):
            self.ui.set_busy(True)
            self._run_turn("/queue resume")

    @work(exclusive=True, group="turn")
    async def _run_turn(self, text: str) -> None:
        self._turn_task = asyncio.current_task()
        slash = parse_slash(text)
        team_request = slash is not None and slash[0] == "team" and bool(slash[1].strip())
        queue_resume = slash is not None and slash[0] == "queue" and slash[1].strip() == "resume"
        attach_turn = slash is not None and slash[0] == "attach" and bool(slash[1].strip())
        custom_turn = (
            slash is not None
            and slash[0] in getattr(self.host, "_custom_commands", {})
        )
        is_agent_turn = (
            slash is None or team_request or queue_resume or attach_turn or custom_turn
        )
        if is_agent_turn:
            self._subagent_roster.clear()
            self._subagent_logged_queued.clear()
            self._update_subagent_strip()
        started_at = time.monotonic()
        if is_agent_turn:
            self._turn_started_at = started_at
        turn_timeline = self._timeline_begin(
            "Team request" if team_request else "Turn started",
            "turn",
            detail=" ".join(text.split())[:500],
        )
        journal = getattr(getattr(self.host, "agent", None), "journal", None)
        latest = getattr(journal, "latest_turn", None)
        before_turn = latest() if callable(latest) else None
        before_turn_id = getattr(before_turn, "turn_id", None)
        before_files: dict[str, tuple[object, ...]] | None = None
        outcome = "complete"
        try:
            if is_agent_turn:
                self.ui.set_busy(True)
                self.host._active_turn = self._turn_task
                with contextlib.suppress(Exception):
                    before_files = await self.host.agent.git.change_fingerprints()
            action = await self.host.handle_line(text)
            if (team_request or queue_resume or attach_turn) and action == "handled":
                # Validation and paused-queue requests do not execute a turn.
                # In particular, last_result may still describe an older run.
                is_agent_turn = False
                outcome = "handled"
            if is_agent_turn:
                status = str(getattr(getattr(self.host, "last_result", None), "status", ""))
                outcome = {
                    "completed": "complete",
                    "needs_input": "needs_input",
                    "failed": "failed",
                    "cancelled": "cancelled",
                }.get(status, outcome)
            if action == "exit":
                self.action_quit_app()
        except asyncio.CancelledError:
            outcome = "cancelled"
            raise
        except Exception as exc:  # noqa: BLE001
            outcome = "failed"
            self._set_agent_state(AgentDisplayState.ERROR, "Turn failed")
            self._last_notice_title = "Turn error"
            self._last_notice_detail = str(exc)
            self._append_entry(TranscriptEntry("ERROR", str(exc)))
        finally:
            try:
                self._finish_thinking_timeline(state="error" if outcome == "failed" else "complete")
                self._timeline_finish(
                    turn_timeline,
                    state=(
                        "waiting" if outcome == "needs_input"
                        else "error" if outcome == "failed" else "complete"
                    ),
                    result=outcome,
                )
                detaching_remote = self._is_remote_host() and bool(
                    getattr(self.host, "_detached", False)
                )
                if is_agent_turn and not detaching_remote:
                    self.ui.set_busy(True)
                    self.host._active_turn = self._turn_task
                    if self._agent_state == AgentDisplayState.ERROR:
                        outcome = "failed"
                    latest_turn = latest() if callable(latest) else None
                    paths: set[str] = set()
                    if latest_turn is not None and latest_turn.turn_id != before_turn_id:
                        paths.update(str(mutation.path) for mutation in latest_turn.mutations)
                    journal_paths = paths.copy()
                    if before_files is not None:
                        try:
                            after_files = await self.host.agent.git.change_fingerprints()
                            root = Path(self.host.workspace.root)
                            paths.update(
                                str(root / key.split(":", 1)[1])
                                for key in before_files.keys() | after_files.keys()
                                if before_files.get(key) != after_files.get(key)
                            )
                        except Exception:  # noqa: BLE001
                            pass
                    changed_files = len(paths)
                    ledger = getattr(getattr(self.host.agent, "ws", None), "_verification", None)
                    records = await ledger.snapshot() if isinstance(ledger, CheckLedger) else []
                    checks = _recorded_checks_text(records, compact=True)
                    undo_available = False
                    if journal_paths and paths <= journal_paths:
                        try:
                            validate_undo = getattr(journal, "validate_undo", None)
                            if callable(validate_undo):
                                await asyncio.to_thread(validate_undo)
                                undo_available = True
                        except Exception:  # noqa: BLE001
                            pass
                    duration = time.monotonic() - started_at
                    outcome_prefix = {
                        "complete": "",
                        "failed": "Turn failed",
                        "cancelled": "Turn cancelled",
                        "needs_input": "Input needed",
                    }[outcome]
                    receipt_parts: list[str] = []
                    if outcome_prefix:
                        receipt_parts.append(outcome_prefix)
                    receipt_parts.append(f"{duration:.1f}s")
                    if changed_files:
                        receipt_parts.append(
                            f"{changed_files} file{'s' if changed_files != 1 else ''} changed"
                        )
                    if checks:
                        receipt_parts.append(checks)
                    if changed_files:
                        receipt_parts.append("/diff")
                        receipt_parts.append("/undo" if undo_available else "undo unavailable")
                    receipt = " · ".join(receipt_parts)
                    if self._checkpoint_pending:
                        receipt = f"◆ {receipt}"
                        self._checkpoint_pending = False
                    self._append_entry(TranscriptEntry("RECEIPT", receipt))
            finally:
                self._reset_transient_turn_widgets(
                    state="error" if outcome in {"failed", "cancelled"} else "complete"
                )
                if is_agent_turn or team_request:
                    if self.host._active_turn is self._turn_task:
                        self.host._active_turn = None
                    self.ui.set_busy(False)
                elif text.strip() == "/queue resume":
                    self.ui.set_busy(False)
                self._turn_task = None
                if self._agent_state not in {
                    AgentDisplayState.WAITING_INPUT,
                    AgentDisplayState.WAITING,
                    AgentDisplayState.ERROR,
                }:
                    self._set_agent_state(AgentDisplayState.READY)
                self._rail_dirty = True
                self.update_chrome()
                self._refresh_repository_snapshot()
                self.query_one("#composer", ComposerTextArea).focus()
                if is_agent_turn and outcome == "complete":
                    self.call_after_refresh(self._resume_waiting_queue)
                self.call_after_refresh(self._flush_pending_update_modal)
