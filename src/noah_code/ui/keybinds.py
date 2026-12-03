"""macOS/tmux-friendly Ctrl+X leader chord keybind controller."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Literal

LeaderStatus = Literal["ignored", "armed", "dispatched", "cancelled", "unknown"]

DEFAULT_LEADER_KEY = "ctrl+x"
DEFAULT_LEADER_TIMEOUT_SECONDS = 2.0

_TEXTUAL_KEY_ALIASES: dict[str, str] = {
    "question_mark": "?",
    "slash": "/",
    "comma": ",",
    "full_stop": ".",
    "period": ".",
    "minus": "-",
    "plus": "+",
    "equals_sign": "=",
    "semicolon": ";",
    "colon": ":",
    "space": "space",
    "escape": "escape",
    "esc": "escape",
}


@dataclass(frozen=True)
class LeaderBinding:
    """One second-key action bound under the leader chord."""

    key: str
    action: str
    label: str
    category: str = "Navigation"


DEFAULT_LEADER_BINDINGS: tuple[LeaderBinding, ...] = (
    LeaderBinding("m", "models", "Switch model", "Models"),
    LeaderBinding("t", "themes", "Switch theme", "Appearance"),
    LeaderBinding("d", "diff", "Review diff", "Git"),
    LeaderBinding("s", "sessions", "Sessions", "Sessions"),
    LeaderBinding("l", "timeline", "Timeline", "Navigation"),
    LeaderBinding("f", "fork", "Fork session", "Sessions"),
    LeaderBinding("u", "undo", "Undo last turn", "Git"),
    LeaderBinding("e", "export", "Export session", "Sessions"),
    LeaderBinding("k", "palette", "Command palette", "Navigation"),
    LeaderBinding("n", "new_session", "New session", "Sessions"),
    LeaderBinding("v", "cycle_reasoning", "Cycle reasoning variant", "Models"),
    LeaderBinding("b", "toggle_sidebar", "Toggle sidebar", "View"),
    LeaderBinding("w", "work_ledger", "Work ledger", "Workspace"),
    LeaderBinding("a", "activity", "Activity history", "Workspace"),
    LeaderBinding("q", "queue", "Prompt queue", "Workspace"),
    LeaderBinding("?", "help", "Keyboard help", "Help"),
)


@dataclass(frozen=True)
class LeaderDispatchResult:
    """Outcome of feeding one keypress into ``LeaderKeyController``."""

    status: LeaderStatus
    consumed: bool
    action: str | None = None
    binding: LeaderBinding | None = None
    hint: str = ""
    chord: str = ""


def normalize_key_spec(key: str) -> str:
    """Normalize a key name such as ``Ctrl+X``, ``^x``, or ``question_mark``."""

    raw = key.strip()
    if not raw:
        return ""
    if raw.startswith("^") and len(raw) == 2:
        return f"ctrl+{raw[1].lower()}"
    lowered = raw.lower()
    if lowered in _TEXTUAL_KEY_ALIASES:
        return _TEXTUAL_KEY_ALIASES[lowered]
    return lowered


def format_key_label(key: str) -> str:
    """Format a normalized key specification for human-readable UI hints."""

    norm = normalize_key_spec(key)
    if not norm:
        return ""
    if "+" in norm:
        parts = [part for part in norm.split("+") if part]
        formatted: list[str] = []
        for idx, part in enumerate(parts):
            if part in {"ctrl", "alt", "shift", "meta", "super"}:
                formatted.append(part.capitalize())
            elif idx == len(parts) - 1 and len(part) == 1:
                formatted.append(part.upper())
            else:
                formatted.append(part.capitalize())
        return "+".join(formatted)
    return norm


def _extract_chord_key(spec: str, *, leader_key: str) -> str:
    tokens = [tok for tok in spec.strip().split() if tok]
    if not tokens:
        return ""
    if len(tokens) >= 2 and normalize_key_spec(tokens[0]) == leader_key:
        return normalize_key_spec(tokens[-1])
    return normalize_key_spec(tokens[-1])


def merge_leader_bindings(
    base: Mapping[str, LeaderBinding] | None = None,
    overrides: Mapping[str, str | None] | None = None,
    *,
    leader_key: str = DEFAULT_LEADER_KEY,
) -> tuple[str, dict[str, LeaderBinding]]:
    """Merge user keybind overrides onto the default leader chord table.

    Supports:
    - ``{"leader": "ctrl+a"}`` to change the leader key
    - Action-keyed overrides: ``{"models": "p"}`` or ``{"diff": "ctrl+x g"}``
    - Key-keyed overrides: ``{"g": "diff"}`` or ``{"r": "redo"}``
    - Unbinding: ``{"q": None}``, ``{"queue": ""}``, or ``{"queue": "unbind"}``
    """

    resolved_leader = normalize_key_spec(leader_key) or DEFAULT_LEADER_KEY
    bindings: dict[str, LeaderBinding] = (
        dict(base)
        if base is not None
        else {binding.key: binding for binding in DEFAULT_LEADER_BINDINGS}
    )
    if not overrides:
        return resolved_leader, bindings

    # Apply leader override first so chord specs like "ctrl+a m" parse accurately.
    raw_leader = overrides.get("leader")
    if isinstance(raw_leader, str) and raw_leader.strip():
        candidate_leader = normalize_key_spec(raw_leader)
        if candidate_leader:
            resolved_leader = candidate_leader

    known_actions: dict[str, LeaderBinding] = {
        binding.action: binding for binding in bindings.values()
    }

    for raw_key, raw_value in overrides.items():
        if not isinstance(raw_key, str):
            continue
        k = raw_key.strip()
        if not k or k.lower() == "leader":
            continue
        k_lower = k.lower()

        unbind = raw_value is None or (
            isinstance(raw_value, str) and raw_value.strip().lower() in {"", "none", "unbind", "off"}
        )

        if k_lower in known_actions:
            # Action-keyed override: e.g. {"models": "p"} or {"queue": None}
            template = known_actions[k_lower]
            for existing_key in [bk for bk, bv in bindings.items() if bv.action == k_lower]:
                bindings.pop(existing_key, None)
            if unbind or not isinstance(raw_value, str):
                continue
            new_chord_key = _extract_chord_key(raw_value, leader_key=resolved_leader)
            if not new_chord_key:
                continue
            updated = LeaderBinding(
                key=new_chord_key,
                action=template.action,
                label=template.label,
                category=template.category,
            )
            bindings[new_chord_key] = updated
            known_actions[template.action] = updated
            continue

        # Key-keyed override: e.g. {"g": "diff"} or {"d": None}
        chord_key = _extract_chord_key(k, leader_key=resolved_leader)
        if not chord_key:
            continue
        if unbind or not isinstance(raw_value, str):
            bindings.pop(chord_key, None)
            continue
        action_name = raw_value.strip().lower()
        if not action_name:
            bindings.pop(chord_key, None)
            continue
        existing_meta = known_actions.get(action_name)
        label = (
            existing_meta.label
            if existing_meta is not None
            else action_name.replace("_", " ").title()
        )
        category = existing_meta.category if existing_meta is not None else "Custom"
        updated = LeaderBinding(
            key=chord_key,
            action=action_name,
            label=label,
            category=category,
        )
        bindings[chord_key] = updated
        known_actions[action_name] = updated

    return resolved_leader, bindings


class LeaderKeyController:
    """State machine for two-key leader chords (default ``Ctrl+X <key>``)."""

    def __init__(
        self,
        *,
        leader_key: str = DEFAULT_LEADER_KEY,
        bindings: Mapping[str, LeaderBinding] | None = None,
        user_overrides: Mapping[str, str | None] | None = None,
        timeout_seconds: float = DEFAULT_LEADER_TIMEOUT_SECONDS,
        clock: Callable[[], float] | None = None,
        on_action: Callable[[str], None] | None = None,
    ) -> None:
        resolved_leader, merged = merge_leader_bindings(
            bindings,
            user_overrides,
            leader_key=leader_key,
        )
        self._leader_key = resolved_leader
        self._bindings: dict[str, LeaderBinding] = merged
        self._timeout_seconds = max(0.0, float(timeout_seconds))
        self._clock: Callable[[], float] = clock or time.monotonic
        self._on_action = on_action
        self._pending = False
        self._armed_at = 0.0

    @property
    def leader_key(self) -> str:
        return self._leader_key

    @property
    def leader_display(self) -> str:
        return format_key_label(self._leader_key)

    @property
    def timeout_seconds(self) -> float:
        return self._timeout_seconds

    @property
    def is_pending(self) -> bool:
        if not self._pending:
            return False
        if self._timeout_seconds > 0 and (self._clock() - self._armed_at) > self._timeout_seconds:
            self._pending = False
            return False
        return True

    def check_timeout(self) -> bool:
        """Expire a pending chord if it exceeded ``timeout_seconds``.

        Returns ``True`` when an active chord just timed out.
        """

        if not self._pending:
            return False
        if self._timeout_seconds > 0 and (self._clock() - self._armed_at) > self._timeout_seconds:
            self._pending = False
            return True
        return False

    def cancel(self) -> bool:
        """Cancel a pending leader chord; returns ``True`` if one was active."""

        was_pending = self._pending
        self._pending = False
        return was_pending

    def bindings_list(self) -> list[LeaderBinding]:
        return list(self._bindings.values())

    def binding_for_action(self, action: str) -> LeaderBinding | None:
        target = action.strip().lower()
        for binding in self._bindings.values():
            if binding.action == target:
                return binding
        return None

    def shortcut_for(self, action: str) -> str:
        """Return display chord like ``Ctrl+X d`` for ``action``, or ``""``."""

        binding = self.binding_for_action(action)
        if binding is None:
            return ""
        return f"{self.leader_display} {binding.key}"

    def pending_hint(self, *, max_width: int | None = None) -> str:
        """Return status-bar hint text while waiting for the second chord key."""

        prefix = f"{self.leader_display} …"
        priority_actions = (
            ("models", "models"),
            ("themes", "themes"),
            ("diff", "diff"),
            ("sessions", "sessions"),
            ("palette", "palette"),
            ("cycle_reasoning", "variant"),
            ("help", "help"),
        )
        segments: list[str] = []
        for action, short_label in priority_actions:
            binding = self.binding_for_action(action)
            if binding is not None:
                segments.append(f"{binding.key} {short_label}")
        segments.append("Esc cancel")

        if max_width is None:
            return f"{prefix}  {' · '.join(segments)}"

        if max_width <= len(prefix) + 2:
            return prefix

        built = f"{prefix} "
        for idx, segment in enumerate(segments):
            sep = " " if idx == 0 else " · "
            candidate = f"{built}{sep}{segment}"
            if len(candidate) > max_width:
                break
            built = candidate
        return built.strip()

    def _resolve_incoming_chord_key(self, key: str, character: str | None) -> str:
        norm = normalize_key_spec(key)
        if norm in self._bindings:
            return norm
        if character and len(character) == 1 and not character.isspace():
            char_norm = character.lower()
            if char_norm in self._bindings:
                return char_norm
            return char_norm
        return norm

    def handle_key(
        self,
        key: str,
        character: str | None = None,
    ) -> LeaderDispatchResult:
        """Feed one Textual key event into the leader chord state machine."""

        self.check_timeout()
        norm_key = normalize_key_spec(key)

        if not self._pending:
            if norm_key == self._leader_key:
                self._pending = True
                self._armed_at = self._clock()
                return LeaderDispatchResult(
                    status="armed",
                    consumed=True,
                    hint=self.pending_hint(),
                    chord=self.leader_display,
                )
            return LeaderDispatchResult(status="ignored", consumed=False)

        # Pending chord: Esc or Ctrl+G cancels cleanly.
        if norm_key in {"escape", "ctrl+g"}:
            self._pending = False
            return LeaderDispatchResult(status="cancelled", consumed=True, hint="")

        chord_key = self._resolve_incoming_chord_key(key, character)
        self._pending = False
        chord_label = f"{self.leader_display} {chord_key}".strip()

        binding = self._bindings.get(chord_key)
        if binding is None:
            return LeaderDispatchResult(
                status="unknown",
                consumed=True,
                hint=f"Unknown chord: {chord_label}",
                chord=chord_label,
            )

        if self._on_action is not None:
            self._on_action(binding.action)
        return LeaderDispatchResult(
            status="dispatched",
            consumed=True,
            action=binding.action,
            binding=binding,
            hint="",
            chord=chord_label,
        )
