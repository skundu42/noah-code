"""Composer large-paste chip management and persistent per-workspace prompt stash."""

from __future__ import annotations

import contextlib
import json
import os
import re
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_PASTE_MIN_LINES = 6
DEFAULT_PASTE_MIN_CHARS = 500
DEFAULT_STASH_MAX_ITEMS = 50


def _count_lines(text: str) -> int:
    if not text:
        return 0
    return len(text.splitlines())


def _make_preview(text: str, *, limit: int = 64) -> str:
    for line in text.splitlines():
        compact = " ".join(line.split())
        if compact:
            if len(compact) <= limit:
                return compact
            return compact[: max(limit - 1, 1)].rstrip() + "…"
    compact_all = " ".join(text.split())
    if len(compact_all) <= limit:
        return compact_all
    return compact_all[: max(limit - 1, 1)].rstrip() + "…"


@dataclass(frozen=True)
class PasteChip:
    """A collapsed large paste represented by an inline token inside the composer."""

    chip_id: int
    token: str
    content: str
    line_count: int
    char_count: int
    preview: str
    created_at: float


class PasteChipManager:
    """Collapse large multiline pastes into compact tokens and expand them losslessly on submit."""

    def __init__(
        self,
        *,
        min_lines: int = DEFAULT_PASTE_MIN_LINES,
        min_chars: int = DEFAULT_PASTE_MIN_CHARS,
    ) -> None:
        if min_lines < 1:
            raise ValueError("min_lines must be >= 1")
        if min_chars < 1:
            raise ValueError("min_chars must be >= 1")
        self.min_lines = int(min_lines)
        self.min_chars = int(min_chars)
        self._next_id = 0
        self._chips: dict[int, PasteChip] = {}

    def __len__(self) -> int:
        return len(self._chips)

    def __bool__(self) -> bool:
        return bool(self._chips)

    def should_collapse(self, text: str) -> bool:
        """Return True when ``text`` meets the line-count or character-count threshold."""

        if not text:
            return False
        return _count_lines(text) >= self.min_lines or len(text) >= self.min_chars

    def add_paste(self, text: str) -> PasteChip:
        """Register ``text`` as a paste chip and return the created chip."""

        self._next_id += 1
        chip_id = self._next_id
        line_count = _count_lines(text)
        unit = "line" if line_count == 1 else "lines"
        token = f"[Pasted text #{chip_id} · {line_count} {unit}]"
        chip = PasteChip(
            chip_id=chip_id,
            token=token,
            content=text,
            line_count=line_count,
            char_count=len(text),
            preview=_make_preview(text),
            created_at=time.time(),
        )
        self._chips[chip_id] = chip
        return chip

    def collapse_paste(self, text: str) -> tuple[str, PasteChip | None]:
        """Collapse ``text`` into a token if large, otherwise return ``(text, None)``."""

        if not self.should_collapse(text):
            return text, None
        chip = self.add_paste(text)
        return chip.token, chip

    ingest_paste = collapse_paste

    def expand(self, composer_text: str) -> str:
        """Losslessly expand every registered paste-chip token in ``composer_text`` in one pass."""

        if not composer_text or not self._chips:
            return composer_text
        token_map = {chip.token: chip.content for chip in self._chips.values()}
        pattern = re.compile("|".join(re.escape(token) for token in token_map))
        return pattern.sub(lambda match: token_map[match.group(0)], composer_text)

    def expand_and_clear(self, composer_text: str) -> str:
        """Expand all chip tokens losslessly and reset stored chips for the next draft."""

        expanded = self.expand(composer_text)
        self.clear()
        return expanded

    def _resolve_id(self, chip_id_or_token: int | str) -> int | None:
        if isinstance(chip_id_or_token, int):
            return chip_id_or_token if chip_id_or_token in self._chips else None
        raw = str(chip_id_or_token or "").strip()
        if not raw:
            return None
        for cid, chip in self._chips.items():
            if chip.token == raw:
                return cid
        cleaned = raw.lstrip("#")
        if cleaned.isdigit():
            parsed = int(cleaned)
            if parsed in self._chips:
                return parsed
        return None

    def inspect(self, chip_id_or_token: int | str) -> PasteChip | None:
        """Return the :class:`PasteChip` matching an ID or token, or ``None``."""

        cid = self._resolve_id(chip_id_or_token)
        return self._chips.get(cid) if cid is not None else None

    def delete(self, chip_id_or_token: int | str) -> PasteChip | None:
        """Remove a chip by ID or token and return the removed chip, or ``None``."""

        cid = self._resolve_id(chip_id_or_token)
        if cid is None:
            return None
        return self._chips.pop(cid, None)

    def delete_from_text(
        self,
        composer_text: str,
        chip_id_or_token: int | str,
    ) -> tuple[str, PasteChip | None]:
        """Remove a chip and strip its placeholder token from ``composer_text``."""

        removed = self.delete(chip_id_or_token)
        if removed is None:
            return composer_text, None
        return composer_text.replace(removed.token, ""), removed

    def list_chips(self, composer_text: str | None = None) -> list[PasteChip]:
        """List registered chips (optionally filtered to those present in ``composer_text``)."""

        ordered = sorted(self._chips.values(), key=lambda chip: chip.chip_id)
        if composer_text is None:
            return ordered
        return [chip for chip in ordered if chip.token in composer_text]

    def prune_unused(self, composer_text: str) -> int:
        """Remove chips whose tokens are no longer referenced in ``composer_text``."""

        stale = [cid for cid, chip in self._chips.items() if chip.token not in composer_text]
        for cid in stale:
            self._chips.pop(cid, None)
        return len(stale)

    def clear(self) -> None:
        """Clear all registered paste chips and reset numbering."""

        self._chips.clear()
        self._next_id = 0


@dataclass(frozen=True)
class StashEntry:
    """One persisted prompt draft on the workspace ``/stash`` stack."""

    stash_id: str
    text: str
    label: str
    created_at: float
    line_count: int
    char_count: int
    preview: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "stash_id": self.stash_id,
            "text": self.text,
            "label": self.label,
            "created_at": self.created_at,
            "line_count": self.line_count,
            "char_count": self.char_count,
            "preview": self.preview,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> StashEntry | None:
        text = raw.get("text")
        if not isinstance(text, str) or not text:
            return None
        stash_id = str(raw.get("stash_id") or uuid.uuid4().hex[:8])
        label = str(raw.get("label") or "")
        raw_created = raw.get("created_at", 0.0)
        try:
            created_at = float(raw_created)
        except (TypeError, ValueError):
            created_at = 0.0
        line_count = _count_lines(text)
        char_count = len(text)
        preview = str(raw.get("preview") or _make_preview(text))
        return cls(
            stash_id=stash_id,
            text=text,
            label=label,
            created_at=created_at,
            line_count=line_count,
            char_count=char_count,
            preview=preview,
        )


class PromptStashStore:
    """Persistent JSON-backed LIFO ``/stash`` stack per workspace."""

    def __init__(
        self,
        workspace_or_path: Path,
        *,
        max_items: int = DEFAULT_STASH_MAX_ITEMS,
        state_path: Path | None = None,
    ) -> None:
        if max_items < 1:
            raise ValueError("max_items must be >= 1")
        self.max_items = int(max_items)
        if state_path is not None:
            self.path = state_path.expanduser().resolve()
        else:
            candidate = workspace_or_path.expanduser().resolve()
            if candidate.suffix.lower() == ".json":
                self.path = candidate
            else:
                self.path = candidate / ".noah-code" / "prompt_stash.json"

    def _read_entries(self) -> list[StashEntry]:
        if not self.path.is_file():
            return []
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        items_raw: Any
        if isinstance(raw, dict):
            items_raw = raw.get("items", [])
        elif isinstance(raw, list):
            items_raw = raw
        else:
            return []
        if not isinstance(items_raw, list):
            return []
        entries: list[StashEntry] = []
        for item in items_raw:
            if not isinstance(item, dict):
                continue
            parsed = StashEntry.from_dict(item)
            if parsed is not None:
                entries.append(parsed)
        return entries[: self.max_items]

    def _write_entries(self, entries: list[StashEntry]) -> None:
        bounded = entries[: self.max_items]
        payload = json.dumps(
            {"version": 1, "items": [entry.to_dict() for entry in bounded]},
            indent=2,
            ensure_ascii=False,
        )
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with contextlib.suppress(OSError):
            self.path.parent.chmod(0o700)
        fd, temp_name = tempfile.mkstemp(prefix=f".{self.path.name}.", dir=self.path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.chmod(temp_name, 0o600)
            os.replace(temp_name, self.path)
        finally:
            Path(temp_name).unlink(missing_ok=True)

    @staticmethod
    def _find_index(entries: list[StashEntry], index_or_id: int | str) -> int | None:
        if not entries:
            return None
        if isinstance(index_or_id, int):
            if 0 <= index_or_id < len(entries):
                return index_or_id
            return None
        raw = str(index_or_id or "").strip()
        if not raw:
            return 0
        for idx, entry in enumerate(entries):
            if entry.stash_id == raw:
                return idx
        if raw.isdigit():
            idx = int(raw)
            if 0 <= idx < len(entries):
                return idx
        matches = [idx for idx, entry in enumerate(entries) if entry.stash_id.startswith(raw)]
        if len(matches) == 1:
            return matches[0]
        return None

    def push(self, text: str, *, label: str = "") -> StashEntry:
        """Push a non-empty draft onto the top of the stash stack."""

        if not text or not text.strip():
            raise ValueError("cannot stash empty prompt")
        clean_label = " ".join(str(label or "").split())[:80]
        entry = StashEntry(
            stash_id=uuid.uuid4().hex[:8],
            text=text,
            label=clean_label,
            created_at=time.time(),
            line_count=_count_lines(text),
            char_count=len(text),
            preview=_make_preview(text),
        )
        entries = [entry, *self._read_entries()][: self.max_items]
        self._write_entries(entries)
        return entry

    def list(self) -> list[StashEntry]:
        """Return stashed entries, most recent first."""

        return self._read_entries()

    def apply(self, index_or_id: int | str = 0) -> StashEntry | None:
        """Read a stashed entry without removing it from the stack."""

        entries = self._read_entries()
        idx = self._find_index(entries, index_or_id)
        return entries[idx] if idx is not None else None

    def pop(self, index_or_id: int | str = 0) -> StashEntry | None:
        """Remove and return a stashed entry (defaults to the top of the stack)."""

        entries = self._read_entries()
        idx = self._find_index(entries, index_or_id)
        if idx is None:
            return None
        entry = entries.pop(idx)
        self._write_entries(entries)
        return entry

    def drop(self, index_or_id: int | str = 0) -> StashEntry | None:
        """Drop a stashed entry by index or ID and return it (or ``None`` if absent)."""

        return self.pop(index_or_id)

    def clear(self) -> int:
        """Remove all stashed drafts and return the number cleared."""

        entries = self._read_entries()
        count = len(entries)
        if count > 0 or self.path.is_file():
            self._write_entries([])
        return count

    def format_list(self) -> str:
        """Format stashed prompts as a concise multi-line summary."""

        entries = self.list()
        if not entries:
            return "Prompt stash is empty."
        lines: list[str] = []
        for idx, entry in enumerate(entries):
            unit = "line" if entry.line_count == 1 else "lines"
            tag = f" ({entry.label})" if entry.label else ""
            lines.append(
                f"stash@{{{idx}}} [{entry.stash_id}] · {entry.line_count} {unit}{tag}: {entry.preview}"
            )
        return "\n".join(lines)
