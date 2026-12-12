"""Permission-gated workspace tools wrapping ShellTools."""

from __future__ import annotations

import asyncio
import contextlib
import difflib
import fnmatch
import gc
import hashlib
import io
import os
import re
import shlex
import shutil
import signal
import stat
import sys
import tempfile
import time
import uuid
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import replace
from functools import lru_cache, wraps
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal, SupportsIndex, cast

from nooa import Skill, hidden, spec
from nooa.runtime.cell_deadline import CellDeadline, deadline_cancel, run_with_deadline
from nooa.tools import BashSession
from nooa.tools.shell_tools import (
    FileWrite,
    Match,
    ShellResult,
    ShellTools,
    StreamDone,
    StreamEvent,
    is_pure_search_command,
)

from noah_code.approvals import ApprovalBroker
from noah_code.credentials import scrubbed_env_var_names, scrubbed_subprocess_env
from noah_code.permissions import (
    PermissionCategory,
    PermissionDecision,
    PermissionEngine,
    is_secret_path,
)
from noah_code.snapshots import SnapshotJournal
from noah_code.syntax_validation import validate_source_postimage
from noah_code.tool_output import ToolOutputStore
from noah_code.verification import CheckLedger
from noah_code.workspace import Workspace

if TYPE_CHECKING:
    from noah_code.runtime_state import RuntimeStateStore

# Module-level aliases: inside the class body the tool methods named ``list``
# would shadow builtins.list in parameter annotations.
InspectTargets = list[str]
PatchChanges = list[dict[str, str | None]]
_MAX_STREAM_CAPTURE_CHARS = 4_000_000


def _accept_legacy_pattern[F: Callable[..., Awaitable[Any]]](method: F) -> F:
    """Accept pat= from older compact prompts without advertising a second API."""
    @wraps(method)
    async def invoke(*args: Any, **kwargs: Any) -> Any:
        if "pat" in kwargs:
            if "pattern" in kwargs:
                raise TypeError("Pass only one of pattern= and pat=")
            kwargs["pattern"] = kwargs.pop("pat")
        return await method(*args, **kwargs)

    return cast(F, invoke)


def _capture_startup_umask() -> int:
    umask = os.umask(0o077)
    os.umask(umask)
    return umask


_STARTUP_UMASK = _capture_startup_umask()


class WorkspaceMatch(Match):
    """A NOOA edit anchor with familiar read/search compatibility aliases."""

    @property
    def content(self) -> str:
        """Alias used by common file-reading APIs."""

        return self.text

    @property
    def file(self) -> str:
        """Alias used by common search-result APIs."""

        return self.path

    @property
    def lineno(self) -> int:
        return self.start

    @property
    def line_number(self) -> int:
        return self.start

    @property
    def line(self) -> str:
        return self.text.splitlines()[0] if self.text else ""

    def splitlines(self, keepends: bool = False) -> list[str]:
        """Delegate ordinary string inspection to the anchor text."""

        return self.text.splitlines(keepends=keepends)

    def split(self, sep: str | None = None, maxsplit: int = -1) -> list[str]:
        return self.text.split(sep, maxsplit)

    def rsplit(self, sep: str | None = None, maxsplit: int = -1) -> list[str]:
        return self.text.rsplit(sep, maxsplit)

    def strip(self, chars: str | None = None) -> str:
        return self.text.strip(chars)

    def lstrip(self, chars: str | None = None) -> str:
        return self.text.lstrip(chars)

    def rstrip(self, chars: str | None = None) -> str:
        return self.text.rstrip(chars)

    def startswith(
        self,
        prefix: str | tuple[str, ...],
        start: SupportsIndex | None = None,
        end: SupportsIndex | None = None,
    ) -> bool:
        return self.text.startswith(prefix, start, end)

    def endswith(
        self,
        suffix: str | tuple[str, ...],
        start: SupportsIndex | None = None,
        end: SupportsIndex | None = None,
    ) -> bool:
        return self.text.endswith(suffix, start, end)

    def replace(self, old: str, new: str, count: int = -1) -> str:
        return self.text.replace(old, new, count)

    def find(
        self,
        sub: str,
        start: SupportsIndex | None = None,
        end: SupportsIndex | None = None,
    ) -> int:
        return self.text.find(sub, start, end)

    def rfind(
        self,
        sub: str,
        start: SupportsIndex | None = None,
        end: SupportsIndex | None = None,
    ) -> int:
        return self.text.rfind(sub, start, end)

    def lower(self) -> str:
        return self.text.lower()

    def upper(self) -> str:
        return self.text.upper()

    def count(
        self,
        sub: str,
        start: SupportsIndex | None = None,
        end: SupportsIndex | None = None,
    ) -> int:
        return self.text.count(sub, start, end)

    def __contains__(self, item: str) -> bool:
        return item in self.text


class WorkspaceText(str):
    """Bounded text with the same familiar aliases as an edit anchor."""

    @property
    def text(self) -> str:
        return str(self)

    @property
    def content(self) -> str:
        return str(self)


class SearchResult(ShellResult):
    """Search output with string helpers that also behaves like a match sequence."""

    def __len__(self) -> int:
        return len(self.matches or [])

    def __iter__(self):  # noqa: ANN204 - mirrors the underlying match iterator
        return iter(self.matches or [])

    def __getitem__(self, key: int | slice) -> WorkspaceMatch | list[WorkspaceMatch]:
        return (self.matches or [])[key]


_IGNORED_LIST_DIRS = frozenset(
    {
        ".git",
        ".build",
        ".hg",
        ".svn",
        ".venv",
        "venv",
        "node_modules",
        "dist",
        "build",
        "__pycache__",
        ".tox",
        ".mypy_cache",
        ".ruff_cache",
        ".pytest_cache",
        ".cursor",
    }
)


class WorkspaceMutationCoordinator:
    """One mutation lane shared by a parent agent and all nested agents."""

    def __init__(self) -> None:
        self.lock = asyncio.Lock()
        self.verification: CheckLedger | None = None


def _pattern_keeps_dir(pattern: str, name: str) -> bool:
    return name in pattern.replace("\\", "/").split("/")


@lru_cache(maxsize=128)
def _glob_to_regex(pattern: str) -> re.Pattern[str]:
    """Translate a glob with ``**`` into a regex that works on Python 3.12+."""
    parts: list[str] = []
    index = 0
    length = len(pattern)
    while index < length:
        if pattern.startswith("**", index):
            rest = pattern[index + 2 :]
            if rest.startswith("/"):
                parts.append("(?:.*/)?")
                index += 3
            elif rest == "":
                parts.append(".*")
                index += 2
            else:
                parts.append("[^/]*[^/]*")
                index += 2
            continue
        char = pattern[index]
        if char == "*":
            parts.append("[^/]*")
        elif char == "?":
            parts.append("[^/]")
        elif char == "[":
            end = index + 1
            if end < length and pattern[end] == "!":
                end += 1
            if end < length and pattern[end] == "]":
                end += 1
            end = pattern.find("]", end)
            if end != -1:
                parts.append("(?!/)" + fnmatch.translate(pattern[index : end + 1]))
                parts[-1] = parts[-1].removesuffix(r"\Z")
                index = end + 1
                continue
            parts.append(r"\[")
        else:
            parts.append(re.escape(char))
        index += 1
    return re.compile("^" + "".join(parts) + "$")


def _matches_glob(relative: str, pattern: str) -> bool:
    posix = relative.replace("\\", "/")
    normalized = pattern.replace("\\", "/").removeprefix("./")
    try:
        return _glob_to_regex(normalized).fullmatch(posix) is not None
    except re.error:
        return False


def _normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


_ANSI_CSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
_ANSI_OSC_RE = re.compile(r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)")
_CR_OVERWRITE_RE = re.compile(r"[^\r\n]*\r+(?=[^\r\n])")
_LONE_CR_RE = re.compile(r"\r(?!\n)")


def _clean_shell_text(text: str) -> str:
    """Strip ANSI escape sequences and collapse carriage-return spinner overwrites."""

    if not text or ("\x1b" not in text and "\r" not in text):
        return text
    cleaned = _ANSI_OSC_RE.sub("", _ANSI_CSI_RE.sub("", text))
    if "\r" in cleaned:
        cleaned = _CR_OVERWRITE_RE.sub("", cleaned)
        cleaned = _LONE_CR_RE.sub("", cleaned)
    return cleaned


def _find_rg_executable() -> str | None:
    """Locate ripgrep on PATH (module helper so tests can exercise the fallback)."""

    return shutil.which("rg")


def _common_indent(lines: list[str]) -> str:
    indents = [line[: len(line) - len(line.lstrip(" \t"))] for line in lines if line.strip()]
    if not indents:
        return ""
    prefix = indents[0]
    for indent in indents[1:]:
        limit = min(len(prefix), len(indent))
        pos = 0
        while pos < limit and prefix[pos] == indent[pos]:
            pos += 1
        prefix = prefix[:pos]
        if not prefix:
            break
    return prefix


def _dedent_rstripped(lines: list[str]) -> list[str]:
    prefix = _common_indent(lines)
    plen = len(prefix)
    return [line[plen:].rstrip() if line.strip() else "" for line in lines]


def _reindent_new_lines(
    matched_bodies: list[str],
    old_lines: list[str],
    new_lines: list[str],
) -> list[str]:
    target_indent = _common_indent(matched_bodies)
    old_indent = _common_indent(old_lines)
    if target_indent == old_indent:
        return list(new_lines)
    new_base = _common_indent(new_lines)
    reindented: list[str] = []
    for line in new_lines:
        if not line.strip():
            reindented.append("")
            continue
        if old_indent and line.startswith(old_indent):
            rel = line[len(old_indent) :]
        elif not old_indent:
            rel = line
        elif new_base and line.startswith(new_base):
            rel = line[len(new_base) :]
        else:
            rel = line.lstrip(" \t")
        reindented.append(target_indent + rel)
    return reindented


def _format_edit_excerpt(text: str, *, limit: int = 160) -> str:
    """Return a bounded, escaped single-line excerpt with column markers when clipped."""
    try:
        from nooa.tools import shell_tools as _shell_tools

        excerpt_fn = getattr(_shell_tools, "_replace_diagnostic_excerpt", None)
        if callable(excerpt_fn):
            return str(excerpt_fn(text, 0, len(text), 0, limit))
    except Exception:  # noqa: BLE001 - diagnostic helper must never fail
        pass
    escaped = "".join(
        ch if ch.isprintable() and ch != "\\" else repr(ch)[1:-1] for ch in text
    )
    if len(escaped) <= limit:
        return escaped
    return f"[columns 1-{limit}; clipped] {escaped[: max(1, limit - 30)]} ..."


def _describe_leading_whitespace(line: str) -> str:
    indent = line[: len(line) - len(line.lstrip())]
    if not indent:
        return "no indentation"
    tabs, spaces = indent.count("\t"), indent.count(" ")
    parts = [f"{tabs} tab(s)"] if tabs else []
    if spaces:
        parts.append(f"{spaces} space(s)")
    other = len(indent) - tabs - spaces
    if other:
        parts.append(f"{other} other whitespace char(s)")
    return " + ".join(parts)


def _format_ambiguity_candidates(
    lines: list[str], spans: list[tuple[int, int]], *, max_items: int = 5
) -> str:
    rendered: list[str] = []
    for start_line, end_line in spans[:max_items]:
        raw_line = lines[start_line - 1] if 1 <= start_line <= len(lines) else ""
        excerpt = _format_edit_excerpt(raw_line, limit=120)
        indent_note = _describe_leading_whitespace(raw_line)
        loc = f"L{start_line}" if start_line == end_line else f"L{start_line}-{end_line}"
        rendered.append(f"  - {loc} ({indent_note}): '{excerpt}'")
    if len(spans) > max_items:
        rendered.append(f"  - ... and {len(spans) - max_items} more")
    return "\n".join(rendered)


def _char_spans_to_line_spans(text: str, starts: list[int], length: int) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    for pos in starts:
        start_line = text.count("\n", 0, pos) + 1
        end_line = text.count("\n", 0, pos + max(length - 1, 0)) + 1
        spans.append((start_line, end_line))
    return spans


def _nearest_line_hint(raw_bodies: list[str], old_lines: list[str]) -> str:
    anchor = next((line.strip() for line in old_lines if line.strip()), "")
    if not anchor or len(anchor) < 3:
        return ""
    hits = [
        (idx + 1, idx + 1)
        for idx, body in enumerate(raw_bodies)
        if anchor in body
    ]
    if not hits:
        return ""
    formatted = _format_ambiguity_candidates(raw_bodies, hits, max_items=3)
    return f"\nNearest matching anchor lines:\n{formatted}"


def _format_not_found_diagnostic(
    text: str,
    old: str,
    new: str,
    path_display: str,
    raw_bodies: list[str],
    old_lines: list[str],
    *,
    resolved: Path | None = None,
    for_patch: bool = False,
) -> str:
    """Build bounded whitespace/column diagnostic text for a failed edit preimage."""
    nooa_message = ""
    try:
        from nooa.tools import shell_tools as _shell_tools

        msg_fn = getattr(_shell_tools, "_not_found_replace_message", None)
        if callable(msg_fn):
            nooa_message = str(
                msg_fn(path_display, resolved or Path(path_display), text, old, new)
            )
    except Exception:  # noqa: BLE001 - fall back to local anchor hint
        nooa_message = ""

    if nooa_message:
        if not for_patch:
            return nooa_message
        detail_lines = nooa_message.splitlines()[2:]
        details = "\n".join(detail_lines)
        prefix = f"update preimage must match exactly once in {path_display} (found 0)"
        return f"{prefix}\n{details}" if details else prefix

    hint = _nearest_line_hint(raw_bodies, old_lines)
    if for_patch:
        return f"update preimage must match exactly once in {path_display} (found 0){hint}"
    return (
        f"old text not found in {path_display}. "
        f"It must match exactly once — check whitespace and indentation.{hint}"
    )


def _apply_unique_replacement(
    text: str,
    old: str,
    new: str,
    path_display: str,
    *,
    resolved: Path | None = None,
    for_patch: bool = False,
) -> tuple[str, str]:
    """Apply a unique string edit via a 5-stage fuzzy recovery cascade.

    Stages (each enforces strict uniqueness and never guesses on ambiguity):
    1. Exact substring match.
    2. CRLF/LF line-ending normalized match.
    3. Line-trimmed (trailing whitespace) match.
    4. Indentation-flexible match (dedent to match, preserve target indentation).
       (Plus full line-trimmed fallback preserving target indentation.)
    5. Block-anchor match (exact first & last lines + high middle similarity).
    """

    raw_lines = text.splitlines(keepends=True)
    raw_bodies = [line.rstrip("\r\n") for line in raw_lines]

    def _raise_ambiguous(stage: str, spans: list[tuple[int, int]]) -> None:
        candidates = _format_ambiguity_candidates(raw_bodies, spans)
        count = len(spans)
        if for_patch:
            raise ValueError(
                f"update preimage must match exactly once in {path_display} "
                f"(found {count}, {stage}):\n{candidates}"
            )
        raise ValueError(
            f"old text matched {count} times in {path_display} ({stage}). "
            f"It must match exactly once — add surrounding context to make it unique.\n"
            f"{candidates}"
        )

    # Stage 1: Exact substring match.
    exact_hits: list[int] = []
    cursor = 0
    while True:
        found = text.find(old, cursor)
        if found == -1:
            break
        exact_hits.append(found)
        cursor = found + len(old)
    if len(exact_hits) == 1:
        pos = exact_hits[0]
        return text[:pos] + new + text[pos + len(old) :], "exact"
    if len(exact_hits) > 1:
        _raise_ambiguous("exact", _char_spans_to_line_spans(text, exact_hits, len(old)))

    # Stage 2: CRLF/LF normalized match (preserving raw untouched bytes).
    norm_chars: list[str] = []
    index_map: list[int] = []
    idx = 0
    total_chars = len(text)
    while idx < total_chars:
        if text[idx] == "\r" and idx + 1 < total_chars and text[idx + 1] == "\n":
            norm_chars.append("\n")
            index_map.append(idx)
            idx += 2
        else:
            norm_chars.append(text[idx])
            index_map.append(idx)
            idx += 1
    index_map.append(total_chars)
    norm_text = "".join(norm_chars)
    old_norm = old.replace("\r\n", "\n")

    if norm_text != text or old_norm != old:
        norm_hits: list[int] = []
        cursor = 0
        while True:
            found = norm_text.find(old_norm, cursor)
            if found == -1:
                break
            norm_hits.append(found)
            cursor = found + 1
        if len(norm_hits) == 1:
            pos = norm_hits[0]
            raw_start = index_map[pos]
            raw_end = index_map[pos + len(old_norm)]
            matched_raw = text[raw_start:raw_end]
            replacement = new
            if "\r\n" in matched_raw and "\r\n" not in new and "\n" in new:
                replacement = new.replace("\n", "\r\n")
            elif "\r\n" not in matched_raw and "\r\n" in new:
                replacement = new.replace("\r\n", "\n")
            return text[:raw_start] + replacement + text[raw_end:], "line_ending_normalized"
        if len(norm_hits) > 1:
            _raise_ambiguous(
                "line-ending normalized",
                _char_spans_to_line_spans(norm_text, norm_hits, len(old_norm)),
            )

    # Line-based fuzzy stages (Stages 3–5).
    old_has_trailing_nl = old_norm.endswith("\n")
    old_lines = old_norm[:-1].split("\n") if old_has_trailing_nl else old_norm.split("\n")
    span = len(old_lines)
    has_nonempty = any(line.strip() for line in old_lines)

    def _splice_lines(start_idx: int, end_idx: int, *, reindent: bool) -> str:
        matched_raw_lines = raw_lines[start_idx:end_idx]
        matched_bodies = raw_bodies[start_idx:end_idx]
        matched_raw = "".join(matched_raw_lines)
        eol = "\r\n" if ("\r\n" in matched_raw or "\r\n" in text) else "\n"
        matched_ends_with_nl = bool(
            matched_raw_lines and matched_raw_lines[-1].endswith(("\n", "\r\n"))
        )
        if new == "":
            replacement = ""
        else:
            new_norm = new.replace("\r\n", "\n")
            new_has_trailing_nl = new_norm.endswith("\n")
            new_lines = new_norm[:-1].split("\n") if new_has_trailing_nl else new_norm.split("\n")
            if reindent:
                new_lines = _reindent_new_lines(matched_bodies, old_lines, new_lines)
            replacement = eol.join(new_lines)
            if matched_ends_with_nl or new_has_trailing_nl:
                replacement += eol
        return "".join(raw_lines[:start_idx]) + replacement + "".join(raw_lines[end_idx:])

    if has_nonempty and 0 < span <= len(raw_lines):
        # Stage 3: Line-trimmed match (trailing whitespace ignored, leading indent exact).
        old_rstripped = [line.rstrip() for line in old_lines]
        raw_rstripped = [body.rstrip() for body in raw_bodies]
        trim_hits = [
            pos
            for pos in range(0, len(raw_lines) - span + 1)
            if raw_rstripped[pos : pos + span] == old_rstripped
        ]
        if len(trim_hits) == 1:
            return _splice_lines(trim_hits[0], trim_hits[0] + span, reindent=False), "line_trimmed"
        if len(trim_hits) > 1:
            _raise_ambiguous("line-trimmed", [(p + 1, p + span) for p in trim_hits])

        # Stage 4: Indentation-flexible match (dedent to match, preserve target indentation).
        old_dedented = _dedent_rstripped(old_lines)
        indent_hits = [
            pos
            for pos in range(0, len(raw_lines) - span + 1)
            if _dedent_rstripped(raw_bodies[pos : pos + span]) == old_dedented
        ]
        if len(indent_hits) == 1:
            return (
                _splice_lines(indent_hits[0], indent_hits[0] + span, reindent=True),
                "indentation_flexible",
            )
        if len(indent_hits) > 1:
            _raise_ambiguous("indentation-flexible", [(p + 1, p + span) for p in indent_hits])

        # Stage 3b: Full line-trimmed match (handles minor inner-indent drift safely).
        old_stripped = [line.strip() for line in old_lines]
        raw_stripped = [body.strip() for body in raw_bodies]
        full_trim_hits = [
            pos
            for pos in range(0, len(raw_lines) - span + 1)
            if raw_stripped[pos : pos + span] == old_stripped
        ]
        if len(full_trim_hits) == 1:
            return (
                _splice_lines(full_trim_hits[0], full_trim_hits[0] + span, reindent=True),
                "line_trimmed",
            )
        if len(full_trim_hits) > 1:
            _raise_ambiguous("line-trimmed", [(p + 1, p + span) for p in full_trim_hits])

    # Stage 5: Block-anchor match (exact first & last lines + high middle similarity).
    if span >= 3 and len(raw_lines) >= 3:
        first_anchor = old_lines[0].strip()
        last_anchor = old_lines[-1].strip()
        if first_anchor and last_anchor:
            old_mid = "\n".join(line.strip() for line in old_lines[1:-1])
            min_len = max(3, span - 2)
            max_len = span + 2
            anchor_candidates: list[tuple[int, int, float]] = []
            for start in range(0, len(raw_lines) - 2):
                if raw_bodies[start].strip() != first_anchor:
                    continue
                best_end: int | None = None
                best_ratio = -1.0
                end_lo = start + min_len - 1
                end_hi = min(len(raw_lines) - 1, start + max_len - 1)
                for end in range(end_lo, end_hi + 1):
                    if raw_bodies[end].strip() != last_anchor:
                        continue
                    actual_mid = "\n".join(b.strip() for b in raw_bodies[start + 1 : end])
                    if not old_mid and not actual_mid:
                        ratio = 1.0
                    else:
                        ratio = difflib.SequenceMatcher(None, actual_mid, old_mid).ratio()
                    exact_span_bonus = 1e-6 if (end - start + 1) == span else 0.0
                    if ratio + exact_span_bonus > best_ratio:
                        best_ratio = ratio + exact_span_bonus
                        best_end = end
                if best_end is not None and best_ratio >= 0.65:
                    anchor_candidates.append((start, best_end, best_ratio))
            if len(anchor_candidates) > 1:
                _raise_ambiguous(
                    "block-anchor",
                    [(s + 1, e + 1) for s, e, _r in anchor_candidates],
                )
            if len(anchor_candidates) == 1 and anchor_candidates[0][2] >= 0.70:
                start, end, _ratio = anchor_candidates[0]
                return _splice_lines(start, end + 1, reindent=True), "block_anchor"

    raise ValueError(
        _format_not_found_diagnostic(
            text,
            old,
            new,
            path_display,
            raw_bodies,
            old_lines,
            resolved=resolved,
            for_patch=for_patch,
        )
    )


def _format_lsp_diagnostic_lines(raw: str, *, max_items: int = 8) -> list[str]:
    """Return prioritized, bounded multi-line LSP diagnostics (new errors first)."""

    lines = [line.strip() for line in (raw or "").splitlines() if line.strip()]
    if not lines:
        return []
    first = lines[0]
    if first in {"ok — no diagnostics", "not supported"} or first.startswith("unavailable"):
        return [first]
    new_errors = [line for line in lines if "[new error]" in line]
    errors = [line for line in lines if "[error]" in line and "[new error]" not in line]
    new_warnings = [
        line
        for line in lines
        if "[new warning]" in line and "[new error]" not in line and "[error]" not in line
    ]
    warnings = [
        line
        for line in lines
        if "[warning]" in line
        and "[new error]" not in line
        and "[error]" not in line
        and "[new warning]" not in line
    ]
    others = [
        line
        for line in lines
        if "[new error]" not in line
        and "[error]" not in line
        and "[new warning]" not in line
        and "[warning]" not in line
    ]
    ordered = [*new_errors, *errors, *new_warnings, *warnings, *others]
    shown = ordered[:max_items]
    remaining = len(ordered) - len(shown)
    if remaining > 0:
        shown.append(f"... (+{remaining} more diagnostics)")
    return shown


def _is_noisy_lsp_diagnostic_status(line: str) -> bool:
    return line in {"ok — no diagnostics", "not supported"} or line.startswith("unavailable")


def _build_compact_edit_diff(
    rel_path: str,
    before_bytes: bytes | None,
    after_bytes: bytes | None,
    *,
    max_lines: int = 60,
    max_chars: int = 4_000,
) -> tuple[str, int, int]:
    """Return ``(bounded_unified_diff, added_lines, removed_lines)`` for text files."""

    if is_secret_path(rel_path):
        return "", 0, 0
    if (before_bytes is not None and b"\0" in before_bytes) or (
        after_bytes is not None and b"\0" in after_bytes
    ):
        return "", 0, 0
    before_text = (
        before_bytes.decode("utf-8", errors="replace") if before_bytes is not None else ""
    )
    after_text = (
        after_bytes.decode("utf-8", errors="replace") if after_bytes is not None else ""
    )
    before_lines = before_text.splitlines()
    after_lines = after_text.splitlines()
    diff_lines = list(
        difflib.unified_diff(
            before_lines,
            after_lines,
            fromfile=f"a/{rel_path}" if before_bytes is not None else "/dev/null",
            tofile=f"b/{rel_path}" if after_bytes is not None else "/dev/null",
            lineterm="",
            n=2,
        )
    )
    added = sum(1 for line in diff_lines if line.startswith("+") and not line.startswith("+++"))
    removed = sum(1 for line in diff_lines if line.startswith("-") and not line.startswith("---"))
    if not diff_lines:
        return "", 0, 0
    truncated = False
    if len(diff_lines) > max_lines:
        omitted = len(diff_lines) - max_lines
        diff_lines = [*diff_lines[:max_lines], f"... ({omitted} more diff lines)"]
        truncated = True
    rendered = "\n".join(diff_lines)
    if len(rendered) > max_chars:
        rendered = rendered[: max_chars - 24].rstrip() + "\n... (diff truncated)"
    elif truncated:
        pass
    return rendered, added, removed


class WorkspaceTools(Skill):
    """Read, search, edit, and run commands inside the active workspace.

    All mutating operations go through the permission engine. Prefer
    Match-based ``replace`` over rewriting whole files. Familiar ``list``,
    ``edit``, and ``write`` aliases are available for model compatibility.
    Paths are canonicalized and must remain inside the active workspace.
    """

    def __init__(
        self,
        workspace: Workspace,
        shell: ShellTools,
        engine: PermissionEngine,
        approvals: ApprovalBroker,
        journal: SnapshotJournal,
        *,
        max_output_chars: int = 16_000,
        max_output_lines: int = 250,
        max_search_results: int = 100,
        max_file_results: int = 500,
        max_file_bytes: int = 512_000,
        output_retention_hours: int = 24,
        default_timeout: float = 60.0,
        lsp: Any = None,
        runtime: RuntimeStateStore | None = None,
        coordinator: WorkspaceMutationCoordinator | None = None,
        verification_source: str = "main",
        output_store_root: Path | None = None,
        output_store_max_bytes: int = 2_000_000_000,
        process_tools: Any = None,
        on_deadline_handover: Callable[[dict[str, Any]], Any] | None = None,
        cell_timeout: float | None = None,
    ) -> None:
        super().__init__()
        self._workspace = workspace
        self._shell = shell
        self._engine = engine
        self._approvals = approvals
        self._journal = journal
        self._max_output = max_output_chars
        self._max_output_lines = max_output_lines
        self._max_search_results = max_search_results
        self._max_file_results = max_file_results
        self._max_file_bytes = max_file_bytes
        self._output_store = ToolOutputStore(
            root=output_store_root,
            retention_hours=None if output_store_root is not None else output_retention_hours,
            max_total_bytes=output_store_max_bytes,
        )
        self._default_timeout = default_timeout
        self._on_shell_chunk: Any = None
        self._process_tools: Any = process_tools
        self._on_deadline_handover: Callable[[dict[str, Any]], Any] | None = on_deadline_handover
        self._cell_timeout: float | None = (
            cell_timeout if (cell_timeout is not None and cell_timeout > 0) else None
        )
        self._lsp = lsp
        self._runtime = runtime
        self._coordinator = coordinator or WorkspaceMutationCoordinator()
        if self._coordinator.verification is None:
            self._coordinator.verification = CheckLedger(workspace.root, runtime)
        self._verification = self._coordinator.verification
        self._verification_source = verification_source
        self._mutation_checkpoint_handler: Any = None
        # NOOA 0.0.9 starts BashSession lazily without guarding concurrent
        # callers. Batched inspections can otherwise launch multiple shells
        # and orphan every process except the last one assigned to the session.
        self._shell_start_lock = asyncio.Lock()
        self._base_shell_init_command: str | None = getattr(
            getattr(shell, "session", None), "_init_command", None
        )
        self._scrubbed_shell_vars: set[str] = set()
        self._scrubbed_shell_start_count = 0
        # Every operation on the persistent shell shares one transaction lock.
        # Pinned operations hold it across pin, command, and cwd restoration;
        # streamed commands hold it until their iterator finishes.
        self._file_op_lock = asyncio.Lock()
        # sha256 of raw bytes at read() time, keyed by absolute path. Anchored
        # (Match) edits verify this fingerprint before splicing so a stale
        # anchor fails loudly instead of corrupting a concurrently changed file.
        self._read_fingerprints: dict[str, str] = {}
        self._scoped_instruction_handler: Callable[[str], None] | None = None
        self._surfaced_instruction_dirs: set[Path] = {workspace.root.resolve()}
        self._surfaced_instruction_inodes: set[tuple[int, int]] = set()
        self._recent_edits: deque[dict[str, Any]] = deque(maxlen=64)
        self._edit_seq = 0
        # Live background PIDs intentionally launched inside the persistent shell
        # (e.g. `nohup ... >/log 2>&1 </dev/null &`) that must survive later
        # command timeouts and session close().
        self._preserved_shell_bg_pids: set[int] = set()
        if self._lsp is not None and hasattr(self._lsp, "set_workspace_tools"):
            self._lsp.set_workspace_tools(self)

    def set_efficiency_profile(self, profile: str) -> None:
        """Adjust model-facing output limits for the current session."""

        if profile == "fast":
            self._max_output = 16_000
            self._max_output_lines = 250
        elif profile == "balanced":
            self._max_output = 24_000
            self._max_output_lines = 400
        elif profile == "deep":
            self._max_output = 80_000
            self._max_output_lines = 2_000
        else:
            raise ValueError("profile must be fast, balanced, or deep")

    def set_shell_chunk_handler(self, handler: Any) -> None:
        """Optional callback(stream: str, text: str) for UI streaming."""
        self._on_shell_chunk = handler

    @hidden
    def set_process_tools(self, process_tools: Any) -> None:
        """Attach ProcessTools for automatic background handover on CodeAct cell deadline."""
        self._process_tools = process_tools

    @hidden
    def set_deadline_handover_handler(
        self, handler: Callable[[dict[str, Any]], Any] | None
    ) -> None:
        """Install an optional callback(job_info: dict[str, Any]) for cell-deadline handover."""
        self._on_deadline_handover = handler

    @hidden
    def set_cell_timeout(self, timeout: float | None) -> None:
        """Record the active CodeAct cell timeout budget for deadline-aware handover."""
        self._cell_timeout = timeout if (timeout is not None and timeout > 0) else None

    def set_mutation_checkpoint_handler(self, handler: Any) -> None:
        """Install an async host callback used before untracked shell effects."""

        self._mutation_checkpoint_handler = handler

    @hidden
    def set_scoped_instruction_handler(
        self,
        handler: Callable[[str], None] | None,
        *,
        seen_inodes: set[tuple[int, int]] | None = None,
    ) -> None:
        """Install an optional host callback for newly entered subdirectory instructions."""

        self._scoped_instruction_handler = handler
        if seen_inodes is not None:
            self._surfaced_instruction_inodes.update(seen_inodes)

    def _surface_scoped_instructions(self, target_dir: Path) -> None:
        if self._scoped_instruction_handler is None:
            return
        from noah_code.instructions import discover_scoped_subdir_instructions

        notes = discover_scoped_subdir_instructions(
            self._workspace.root,
            target_dir,
            surfaced_dirs=self._surfaced_instruction_dirs,
            seen_inodes=self._surfaced_instruction_inodes,
        )
        for note in notes:
            with contextlib.suppress(Exception):
                self._scoped_instruction_handler(note)

    async def checkpoint_before_shell(self, command: str) -> None:
        if self._mutation_checkpoint_handler is not None:
            await self._mutation_checkpoint_handler(command)

    @hidden
    @property
    def raw_shell(self) -> ShellTools:
        """Raw shell - host only; not for the model."""
        return self._shell

    async def read(
        self,
        path: Annotated[str, spec(description="File path relative to workspace")],
        lines: Annotated[
            tuple[int, int] | int | None,
            spec(description="Optional first-N count or (start, end) inclusive range"),
        ] = None,
    ) -> WorkspaceMatch | WorkspaceText:
        """Read a file range; oversized reads return a managed preview, not an edit anchor."""
        resolved = await self._authorize_path(path, PermissionCategory.READ, tool="ws_read")
        info = resolved.stat()
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"not a regular file: {self._workspace.relpath(resolved)}")
        if lines is None and info.st_size > self._max_file_bytes:
            display = self._workspace.relpath(resolved)
            raise ValueError(
                f"{display} is {info.st_size} bytes, above the {self._max_file_bytes}-byte "
                "whole-file read limit; re-read a range with lines=(start, end)"
            )
        if isinstance(lines, int):
            if lines < 1:
                raise ValueError("lines must be a positive count")
            lines = (1, lines)
        # Reads run natively on the authorized absolute path: no shell pinning,
        # no whole-file load for ranged reads, and a clean binary-file error.
        try:
            if lines is None:
                data = await asyncio.to_thread(resolved.read_bytes)
                content = _normalize_newlines(data.decode("utf-8"))
                match = WorkspaceMatch(
                    str(resolved), 1, len(content.splitlines()), content, resolved_path=resolved
                )
                self._refresh_read_fingerprint(resolved, data)
            else:
                match, digest = await asyncio.to_thread(
                    self._read_line_range, resolved, lines, info.st_size <= self._journal.blob_limit
                )
                self._remember_fingerprint(resolved, digest)
        except UnicodeDecodeError as exc:
            raise ValueError(
                f"binary or non-UTF-8 file is not readable: "
                f"{self._workspace.relpath(resolved)}"
            ) from exc
        self._surface_scoped_instructions(resolved.parent)
        bounded = self._bound(match.text)
        if bounded != match.text:
            # A head/tail preview is not contiguous file content and therefore
            # must never masquerade as an editable Match anchor.
            return WorkspaceText(f"{match.path}:{match.start}-{match.end}\n{bounded}")
        return match

    @staticmethod
    def _read_line_range(
        resolved: Path, lines: tuple[int, int], fingerprint: bool
    ) -> tuple[WorkspaceMatch, str | None]:
        """Stream the requested range. Hash small files using the same open descriptor."""
        start, end = lines
        if start < 1 or end < start:
            raise ValueError("lines must be a 1-indexed inclusive (start, end) range")
        collected: list[str] = []
        last = 0
        digest = None
        with resolved.open("rb") as raw, io.TextIOWrapper(raw, encoding="utf-8") as stream:
            for lineno, line in enumerate(stream, 1):
                last = lineno
                if lineno >= start:
                    collected.append(line)
                if lineno == end:
                    break
            if fingerprint:
                stream.seek(0)
                digest = hashlib.file_digest(raw, "sha256").hexdigest()
        return WorkspaceMatch(
            str(resolved), start, min(end, last), "".join(collected), resolved_path=resolved
        ), digest

    @_accept_legacy_pattern
    async def search(
        self,
        pattern: Annotated[str, spec(description="Regex or fixed pattern for ripgrep")],
        path: Annotated[str, spec(description="Subdirectory or file to search")] = ".",
        *,
        paths: Annotated[
            str | InspectTargets | None,
            spec(description="Compatibility alias for one or more search paths"),
        ] = None,
        regex: Annotated[
            bool,
            spec(description="Use regex matching; false performs a fixed-string search"),
        ] = True,
        glob: Annotated[
            str | None,
            spec(description="Optional file glob filter (e.g. '*.py', 'src/**/*.ts')"),
        ] = None,
        context_lines: Annotated[
            int,
            spec(description="Optional number of context lines around each match"),
        ] = 0,
        case_sensitive: Annotated[
            bool | None,
            spec(description="True=case-sensitive, False=ignore-case, None=smart-case"),
        ] = None,
        files_only: Annotated[
            bool,
            spec(description="Return only matching file paths"),
        ] = False,
    ) -> SearchResult:
        """Return bounded ripgrep text plus ``.matches`` edit anchors.

        Runs directly without holding the persistent shell lock so concurrent
        searches (including ``ws.inspect(searches=[...])``) execute in parallel,
        with a pure-Python regex fallback when ``rg`` is not installed.
        """
        if context_lines < 0:
            raise ValueError("context_lines must be non-negative")
        context_lines = min(int(context_lines), 20)
        if glob is not None:
            glob = glob.strip()
            if glob:
                self._assert_internal_glob(glob.lstrip("!"))
            else:
                glob = None
        requested = [path] if paths is None else ([paths] if isinstance(paths, str) else paths)
        requested = list(dict.fromkeys(requested))
        if not requested:
            requested = ["."]
        if len(requested) > 8:
            raise ValueError("search accepts at most 8 paths")
        workspace_root = self._workspace.root.resolve()
        resolved_paths = [
            await self._authorize_path(item, PermissionCategory.READ, tool="ws_search")
            for item in requested
        ]
        for item_path in resolved_paths:
            self._surface_scoped_instructions(item_path if item_path.is_dir() else item_path.parent)

        rg_bin = _find_rg_executable()
        if rg_bin is not None:
            result = await self._run_rg_search(
                rg_bin,
                workspace_root,
                resolved_paths,
                pattern=pattern,
                regex=regex,
                glob=glob,
                context_lines=context_lines,
                case_sensitive=case_sensitive,
                files_only=files_only,
            )
        else:
            result = await asyncio.to_thread(
                self._python_search,
                workspace_root,
                resolved_paths,
                pattern=pattern,
                regex=regex,
                glob=glob,
                context_lines=context_lines,
                case_sensitive=case_sensitive,
                files_only=files_only,
            )
        # Both backends filter paths before rendering any matched or context lines.
        bounded = self._cap_shell_result(result)
        return SearchResult(
            stdout=bounded.stdout,
            stderr=bounded.stderr,
            returncode=bounded.returncode,
            matches=bounded.matches,
            timed_out=bounded.timed_out,
        )

    async def _run_rg_search(
        self,
        rg_bin: str,
        workspace_root: Path,
        resolved_paths: list[Path],
        *,
        pattern: str,
        regex: bool,
        glob: str | None,
        context_lines: int,
        case_sensitive: bool | None,
        files_only: bool,
    ) -> ShellResult:
        targets = [
            item.relative_to(workspace_root).as_posix() if item != workspace_root else "."
            for item in resolved_paths
        ]
        args = [rg_bin, "--no-config", "--null", "--no-heading", "--color=never"]
        if files_only:
            args.append("-l")
        else:
            args.extend(["-n", "-H"])
            if context_lines > 0:
                args.extend(["--no-context-separator", "-C", str(context_lines)])
        if case_sensitive is True:
            args.append("-s")
        elif case_sensitive is False or not any(character.isupper() for character in pattern):
            args.append("-i")
        else:
            args.append("-s")
        if not regex:
            args.append("-F")
        if glob is not None:
            args.extend(["--glob", glob])
        args.extend(["--", pattern, *targets])

        process = await asyncio.create_subprocess_exec(
            *args,
            cwd=workspace_root,
            env=scrubbed_subprocess_env(),
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            raw_out, raw_err = await asyncio.wait_for(
                process.communicate(), timeout=self._default_timeout
            )
        except (TimeoutError, asyncio.CancelledError) as exc:
            with contextlib.suppress(ProcessLookupError):
                process.kill()
            await process.communicate()
            if isinstance(exc, asyncio.CancelledError):
                raise
            return ShellResult(
                stdout="", stderr="search timed out", returncode=124, matches=[], timed_out=True
            )

        stdout, matches = await asyncio.to_thread(
            self._parse_rg_output, workspace_root, raw_out,
            files_only=files_only, context_lines=context_lines,
        )
        return ShellResult(
            stdout=stdout,
            stderr=raw_err.decode("utf-8", errors="replace").strip(),
            returncode=process.returncode or (0 if stdout else 1),
            matches=matches,
            timed_out=False,
        )

    def _parse_rg_output(
        self, root: Path, raw: bytes, *, files_only: bool, context_lines: int
    ) -> tuple[str, list[Match]]:
        """Parse NUL-separated paths before formatting display text or harvesting anchors."""
        if files_only:
            paths = (path.decode("utf-8", errors="replace") for path in raw.split(b"\0") if path)
            return "\n".join(path for path in paths if not is_secret_path(path)), []

        # A colon, a dash or even a newline can be part of a filename. Only
        # the separator after the line number distinguishes a hit from context.
        record = re.compile(rb"([^\0]+)\0([0-9]+)([:-])([^\n]*)\n")
        lines: list[str] = []
        hits: dict[str, dict[int, str]] = {}
        positions: list[tuple[str, int]] = []
        previous = ("", 0)
        offset = 0
        while (row := record.match(raw, offset)) is not None:
            offset = row.end()
            path = row[1].decode("utf-8", errors="replace")
            if is_secret_path(path):
                continue
            number = int(row[2])
            sep = row[3].decode("ascii")
            body = row[4].decode("utf-8", errors="replace").removesuffix("\r")
            if context_lines and lines and previous != (path, number - 1):
                lines.append("--")
            previous = (path, number)
            lines.append(f"{path}{sep}{number}{sep}{body}")
            if sep == ":" and len(positions) < self._max_search_results and path.encode() == row[1]:
                hits.setdefault(path, {})[number] = body
                positions.append((path, number))

        # rg adds a newline even for an unterminated final line. Read each
        # matching file once and reject anchors changed since the search.
        anchors: dict[tuple[str, int], Match] = {}
        for path, needed in hits.items():
            try:
                candidate = (root / path).resolve()
                if not candidate.is_relative_to(root) or not candidate.is_file():
                    continue
                if is_secret_path(candidate.relative_to(root)):
                    continue
                with candidate.open(encoding="utf-8") as stream:
                    for number, line in enumerate(stream, 1):
                        if number not in needed:
                            continue
                        if line.removesuffix("\n") == needed.pop(number):
                            anchors[path, number] = WorkspaceMatch(
                                str(candidate), number, number, line, resolved_path=candidate
                            )
                        if not needed:
                            break
            except (OSError, UnicodeDecodeError):
                continue
        return "\n".join(lines), [anchors[key] for key in positions if key in anchors]

    def _python_search(
        self,
        workspace_root: Path,
        resolved_paths: list[Path],
        *,
        pattern: str,
        regex: bool,
        glob: str | None,
        context_lines: int,
        case_sensitive: bool | None,
        files_only: bool,
    ) -> ShellResult:
        flags = 0
        if case_sensitive is False or (
            case_sensitive is None and not any(ch.isupper() for ch in pattern)
        ):
            flags = re.IGNORECASE
        expr = pattern if regex else re.escape(pattern)
        try:
            compiled = re.compile(expr, flags)
        except re.error as exc:
            return ShellResult(
                stdout="",
                stderr=f"invalid search pattern: {exc}",
                returncode=2,
                matches=[],
            )

        negate_glob = False
        glob_pattern = glob
        if glob_pattern and glob_pattern.startswith("!"):
            negate_glob = True
            glob_pattern = glob_pattern[1:]

        def _matches_search_glob(rel_posix: str) -> bool:
            if not glob_pattern:
                return True
            matched = (
                _matches_glob(rel_posix, glob_pattern)
                if "/" in glob_pattern
                else (
                    fnmatch.fnmatch(Path(rel_posix).name, glob_pattern)
                    or _matches_glob(rel_posix, glob_pattern)
                )
            )
            return not matched if negate_glob else matched

        candidate_files: list[tuple[str, Path]] = []
        seen_paths: set[Path] = set()
        for root in resolved_paths:
            if root.is_file():
                try:
                    rel_posix = root.relative_to(workspace_root).as_posix()
                except ValueError:
                    continue
                if (
                    root not in seen_paths
                    and not is_secret_path(rel_posix)
                    and _matches_search_glob(rel_posix)
                ):
                    seen_paths.add(root)
                    candidate_files.append((rel_posix, root))
                continue
            for dirpath, dirnames, filenames in os.walk(
                root, onerror=lambda _err: None, followlinks=False
            ):
                dirnames[:] = sorted(
                    name for name in dirnames if name not in _IGNORED_LIST_DIRS
                )
                directory = Path(dirpath)
                for name in sorted(filenames):
                    item = directory / name
                    rel_posix = item.relative_to(workspace_root).as_posix()
                    if not _matches_search_glob(rel_posix):
                        continue
                    try:
                        if item.is_symlink() or not item.is_file():
                            continue
                        resolved = item.resolve()
                        if resolved in seen_paths or not resolved.is_relative_to(workspace_root):
                            continue
                        rel_posix = resolved.relative_to(workspace_root).as_posix()
                    except (OSError, ValueError):
                        continue
                    if is_secret_path(rel_posix):
                        continue
                    seen_paths.add(resolved)
                    candidate_files.append((rel_posix, resolved))

        out_lines: list[str] = []
        matches: list[Match] = []
        max_file_bytes = max(self._max_file_bytes, 2_000_000)

        for rel_posix, resolved in candidate_files:
            try:
                if resolved.stat().st_size > max_file_bytes:
                    continue
                raw = resolved.read_bytes()
            except OSError:
                continue
            if b"\0" in raw[:8192]:
                continue
            text = raw.decode("utf-8", errors="replace")
            file_lines = text.splitlines(keepends=True)
            hits = (
                idx
                for idx, line in enumerate(file_lines)
                if compiled.search(line.rstrip("\r\n")) is not None
            )
            if files_only:
                if next(hits, None) is not None:
                    out_lines.append(rel_posix)
                continue
            hit_indices = list(hits)
            if not hit_indices:
                continue

            if context_lines > 0:
                intervals: list[tuple[int, int]] = []
                for idx in hit_indices:
                    lo = max(0, idx - context_lines)
                    hi = min(len(file_lines) - 1, idx + context_lines)
                    if intervals and lo <= intervals[-1][1] + 1:
                        intervals[-1] = (intervals[-1][0], max(intervals[-1][1], hi))
                    else:
                        intervals.append((lo, hi))
                hit_set = set(hit_indices)
                for block_i, (lo, hi) in enumerate(intervals):
                    if block_i > 0:
                        out_lines.append("--")
                    for idx in range(lo, hi + 1):
                        body = file_lines[idx].rstrip("\r\n")
                        sep = ":" if idx in hit_set else "-"
                        out_lines.append(f"{rel_posix}{sep}{idx + 1}{sep}{body}")
            else:
                for idx in hit_indices:
                    body = file_lines[idx].rstrip("\r\n")
                    out_lines.append(f"{rel_posix}:{idx + 1}:{body}")

            for idx in hit_indices:
                if len(matches) < self._max_search_results:
                    matches.append(
                        WorkspaceMatch(
                            str(resolved),
                            idx + 1,
                            idx + 1,
                            file_lines[idx],
                            resolved_path=resolved,
                        )
                    )

        stdout = "\n".join(out_lines)
        return ShellResult(
            stdout=stdout,
            stderr="",
            returncode=0 if out_lines else 1,
            matches=matches,
            timed_out=False,
        )

    @_accept_legacy_pattern
    async def list_files(
        self,
        pattern: Annotated[str, spec(description="Glob pattern")] = "**/*",
        path: Annotated[str, spec(description="Subdirectory")] = ".",
    ) -> list[str]:
        """List files under path matching a glob (deterministic, no shell)."""
        self._assert_internal_glob(pattern)
        root = await self._authorize_path(path, PermissionCategory.READ, tool="ws_list")
        self._surface_scoped_instructions(root if root.is_dir() else root.parent)
        return await asyncio.to_thread(self._list_files, root, pattern)

    def _list_files(self, root: Path, pattern: str) -> list[str]:
        matches: list[str] = []
        for dirpath, dirnames, filenames in os.walk(
            root,
            onerror=lambda _error: None,
            followlinks=False,
        ):
            dirnames[:] = sorted(
                name
                for name in dirnames
                if _pattern_keeps_dir(pattern, name) or name not in _IGNORED_LIST_DIRS
            )
            directory = Path(dirpath)
            prefix = directory.relative_to(root).as_posix()
            for name in sorted(filenames):
                relative = name if prefix == "." else f"{prefix}/{name}"
                if not _matches_glob(relative, pattern):
                    continue
                candidate = directory / name
                try:
                    if candidate.is_symlink() or not candidate.is_file():
                        continue
                    workspace_rel = candidate.resolve().relative_to(self._workspace.root).as_posix()
                except (OSError, ValueError):
                    continue
                if is_secret_path(workspace_rel):
                    continue
                if len(matches) == self._max_file_results:
                    return [*sorted(matches), f"...[truncated at {self._max_file_results}]"]
                matches.append(workspace_rel)
        return sorted(matches)

    @_accept_legacy_pattern
    async def list(
        self,
        pattern: Annotated[str, spec(description="Glob pattern")] = "**/*",
        path: Annotated[str, spec(description="Subdirectory")] = ".",
    ) -> list[str]:
        """Compatibility alias for list_files()."""

        return await self.list_files(pattern=pattern, path=path)

    async def read_output(
        self,
        output_id: Annotated[str, spec(description="Managed output id from a truncated result")],
        lines: Annotated[
            tuple[int, int],
            spec(description="1-indexed inclusive line range to retrieve"),
        ],
    ) -> WorkspaceText:
        """Read a focused slice of a previously truncated full tool result."""

        text = await asyncio.to_thread(self._output_store.read, output_id, lines)
        return WorkspaceText(self._bound(text))

    async def inspect(
        self,
        searches: Annotated[
            str | InspectTargets | None,
            spec(description="Regex/fixed searches to run concurrently"),
        ] = None,
        files: Annotated[
            str | InspectTargets | None,
            spec(description="Workspace files to read concurrently"),
        ] = None,
        symbols: Annotated[
            bool,
            spec(description="Also return class/function/type declarations"),
        ] = False,
    ) -> WorkspaceText:
        """Batch focused repository searches and reads into one compact result."""

        queries = [searches] if isinstance(searches, str) else list(dict.fromkeys(searches or []))
        paths = [files] if isinstance(files, str) else list(dict.fromkeys(files or []))
        if len(queries) > 8 or len(paths) > 8:
            raise ValueError("inspect accepts at most 8 searches and 8 files")
        if not queries and not paths and not symbols:
            raise ValueError("inspect requires searches, files, or symbols=True")

        labels: list[tuple[str, str]] = []
        operations: list[Awaitable[SearchResult | WorkspaceMatch | WorkspaceText]] = []
        for query in queries:
            labels.append(("search", query))
            operations.append(self.search(query))
        for path in paths:
            labels.append(("file", path))
            operations.append(self.read(path, lines=(1, 300)))
        if symbols:
            labels.append(("symbols", "definitions"))
            operations.append(
                self.search(r"^(?:class|def|async def|interface|type|enum|struct)\s+", ".")
            )

        results = await asyncio.gather(*operations, return_exceptions=True)
        sections: list[str] = []
        for (kind, label), result in zip(labels, results, strict=True):
            sections.append(f"## {kind}: {label}")
            if isinstance(result, Exception):
                sections.append(f"error: {type(result).__name__}: {result}")
            elif isinstance(result, ShellResult):
                sections.append(result.stdout or result.stderr or "(no matches)")
            elif isinstance(result, Match):
                sections.append(f"{result.path}:{result.start}-{result.end}\n{result.text}")
            else:
                sections.append(str(result))
        return WorkspaceText(self._bound("\n\n".join(sections)))

    async def replace(
        self,
        match: Annotated[Any, spec(description="Match from read()/search() or path string")],
        new_text: Annotated[str, spec(description="Replacement text for Match form, old text for path form")],
        new: Annotated[str | None, spec(description="Path-form replacement")] = None,
    ) -> FileWrite:
        """Edit via Match anchor (preferred) or unique string replacement."""
        async with self._coordinator.lock:
            return await self._replace_locked(match, new_text, new)

    async def _replace_locked(self, match: Any, new_text: str, new: str | None) -> FileWrite:
        if not isinstance(new_text, str) or (new is not None and not isinstance(new, str)):
            raise TypeError(
                "replacement text must be a string; use replace(match, new_text) "
                "or replace(path, old_text, new_text)"
            )
        if isinstance(match, Match):
            if new is not None:
                raise ValueError(
                    "replace(match, new_text) accepts two arguments; "
                    "the third argument is only for replace(path, old_text, new_text)"
                )
            resolved = await self._authorize_path(
                match.path, PermissionCategory.EDIT, tool="ws_edit"
            )
            result = self._native_replace_match(resolved, match, new_text)
            self._surface_scoped_instructions(resolved.parent)
            await self._sync_and_attach_diagnostics(resolved, result)
            return result
        if isinstance(match, str):
            if new is None:
                raise ValueError(
                    "replace(path, old, new) requires 3 arguments. "
                    "Did you mean replace(match, new_text)?"
                )
            resolved = await self._authorize_path(match, PermissionCategory.EDIT, tool="ws_edit")
            result = self._native_replace_string(resolved, match, new_text, new)
            self._surface_scoped_instructions(resolved.parent)
            await self._sync_and_attach_diagnostics(resolved, result)
            return result
        raise TypeError("replace expects a Match or path string")

    async def edit(
        self,
        path: Annotated[str, spec(description="File path relative to workspace")],
        old: Annotated[str, spec(description="Unique text to replace")],
        new: Annotated[str, spec(description="Replacement text")],
    ) -> FileWrite:
        """Replace one unique string in a file; compatibility alias for replace()."""

        return await self.replace(path, old, new)

    async def write_file(
        self,
        path: Annotated[str, spec(description="File path relative to workspace")],
        content: Annotated[str, spec(description="Full file content")],
    ) -> FileWrite:
        """Create or overwrite a file with content."""
        async with self._coordinator.lock:
            return await self._write_file_locked(path, content)

    async def _write_file_locked(self, path: str, content: str) -> FileWrite:
        if not isinstance(content, str):
            raise TypeError("write_file(path, content) requires the full file content as a string")
        resolved = await self._authorize_path(path, PermissionCategory.EDIT, tool="write_file")
        result = self._commit_file_write(resolved, content.encode("utf-8"), content)
        self._surface_scoped_instructions(resolved.parent)
        await self._sync_and_attach_diagnostics(resolved, result)
        return result

    async def _sync_and_attach_diagnostics(self, resolved: Path, result: FileWrite) -> None:
        if self._lsp is None:
            return
        rel = self._workspace.relpath(resolved)
        post_edit_fn = getattr(self._lsp, "post_edit_diagnostics", None)
        raw_val: Any = ""
        if callable(post_edit_fn) and getattr(self._lsp, "_post_edit_diagnostics", True):
            post_diags: dict[str, Any] = {}
            with contextlib.suppress(Exception):
                post_diags = await post_edit_fn([rel])
            raw_val = post_diags.get(rel) or ""
        else:
            await self._lsp.sync_paths([resolved])
            if callable(post_edit_fn) and not getattr(self._lsp, "_post_edit_diagnostics", True):
                return
            if not hasattr(self._lsp, "diagnostics_for_paths"):
                return
            fallback_diags: dict[str, str] = {}
            with contextlib.suppress(Exception):
                fallback_diags = await asyncio.wait_for(
                    self._lsp.diagnostics_for_paths([rel]),
                    timeout=1.5,
                )
            raw_val = fallback_diags.get(rel) or ""
        raw = "\n".join(raw_val) if isinstance(raw_val, list) else str(raw_val or "")
        diag_lines = _format_lsp_diagnostic_lines(raw, max_items=8)
        if not diag_lines or _is_noisy_lsp_diagnostic_status(diag_lines[0]):
            return
        result.message += "\nDiagnostics:\n" + "\n".join(f"  {line}" for line in diag_lines)

    def _record_edit_diff(
        self,
        resolved: Path,
        before_bytes: bytes | None,
        after_bytes: bytes | None,
        *,
        operation: str,
    ) -> str:
        rel = self._workspace.relpath(resolved)
        diff_text, added, removed = _build_compact_edit_diff(rel, before_bytes, after_bytes)
        if not diff_text and added == 0 and removed == 0:
            return ""
        self._edit_seq += 1
        self._recent_edits.append(
            {
                "seq": self._edit_seq,
                "path": rel,
                "operation": operation,
                "edit_diff": diff_text,
                "added_lines": added,
                "removed_lines": removed,
            }
        )
        return diff_text

    def _commit_file_write(
        self, resolved: Path, data: bytes, content: str, *, mode: int | None = None,
        result: FileWrite | None = None,
    ) -> FileWrite:
        """Validate a complete postimage before opening a journaled mutation."""
        self._validate_source_postimage(resolved, data)
        oversized = self._preimage_exceeds_blob_limit(resolved)
        durable = self._begin_durable_file_operation(resolved)
        mut = self._journal.record_preimage(resolved)
        try:
            written = self._atomic_write_bytes(resolved, data, content, mode=mode)
            self._journal.record_postimage(mut, resolved)
            self._complete_durable_file_operation(durable, resolved)
        except Exception:
            self._journal.discard_mutation(mut)
            self._rollback_durable_file_operation(durable)
            raise
        self._refresh_read_fingerprint(resolved, data)
        result = result or written
        if (not mut.existed_before) or (mut.pre_bytes is not None):
            compact_diff = self._record_edit_diff(
                resolved,
                mut.pre_bytes if mut.existed_before else None,
                data,
                operation="update" if mut.existed_before else "add",
            )
            if compact_diff:
                result.diff = compact_diff
        if oversized:
            result.message += self._durable_skip_note()
        return result

    async def write(
        self,
        path: Annotated[str, spec(description="File path relative to workspace")],
        content: Annotated[str, spec(description="Full file content")],
    ) -> FileWrite:
        """Create or overwrite a file; compatibility alias for write_file()."""

        return await self.write_file(path, content)

    async def apply_patch(
        self,
        changes: Annotated[
            PatchChanges,
            spec(
                description=(
                    "Atomic file changes: path plus exact old text and new text; "
                    "old=null creates, new=null deletes"
                )
            ),
        ],
    ) -> str:
        """Apply one exact, transactional multi-file patch and report diagnostics.

        Each update replaces one unique ``old`` preimage. A create uses
        ``old=None``; a delete uses ``new=None`` and requires ``old`` to equal
        the entire current file. Every target is authorized and preflighted
        before any file changes. A failed commit rolls the whole batch back.
        """
        async with self._coordinator.lock:
            return await self._apply_patch_locked(changes)

    async def _apply_patch_locked(
        self,
        changes: PatchChanges,
        *,
        preauthorized: set[Path] | None = None,
    ) -> str:
        example = 'apply_patch([{"path": "file.py", "old": "exact old text", "new": "new text"}])'
        if not isinstance(changes, list):
            raise TypeError(f"patch changes must be a list of dictionaries; use {example}")
        if not changes:
            raise ValueError("patch requires at least one change")
        if len(changes) > 200:
            raise ValueError("patch accepts at most 200 changes")

        validated_steps: list[dict[str, Any]] = []
        authorized_paths: set[Path] = set(preauthorized or ())
        distinct_paths: set[Path] = set()
        # Resolve and authorize the entire batch before reading preimages.
        for index, raw in enumerate(changes):
            if not isinstance(raw, dict):
                raise TypeError(f"patch change {index + 1} must be a dictionary; use {example}")
            if set(raw) != {"path", "old", "new"}:
                raise ValueError(
                    f"patch change {index + 1} requires exactly path, old, and new keys; "
                    "old=None creates a new file, new=None deletes a whole file. "
                    f"For updates use {example}; write(path, content) overwrites a whole file."
                )
            if not isinstance(raw["path"], str) or not raw["path"].strip():
                raise TypeError(f"patch change {index + 1} requires a nonempty path string")
            path = raw["path"].strip()
            for key in ("old", "new"):
                if raw[key] is not None and not isinstance(raw[key], str):
                    raise TypeError(f"patch {key} must be a string or None for {path}; use {example}")
            resolved = self._workspace.resolve(path)
            if resolved not in authorized_paths:
                resolved = await self._authorize_path(
                    path, PermissionCategory.EDIT, tool="apply_patch"
                )
                authorized_paths.add(resolved)
            distinct_paths.add(resolved)
            if len(distinct_paths) > 50:
                raise ValueError("patch accepts at most 50 files")
            validated_steps.append(
                {
                    "path": path,
                    "resolved": resolved,
                    "old": raw["old"],
                    "new": raw["new"],
                }
            )

        # Fold multiple ordered hunks targeting the same file atomically in memory.
        by_path: dict[Path, dict[str, Any]] = {}
        for step in validated_steps:
            target = cast(Path, step["resolved"])
            path_label = str(step["path"])
            old = step["old"]
            new = step["new"]

            state = by_path.get(target)
            if state is None:
                exists = target.is_file()
                if target.exists() and not exists:
                    raise ValueError(f"patch target is not a file: {path_label}")
                before_bytes = target.read_bytes() if exists else None
                if before_bytes is not None and len(before_bytes) > self._journal.blob_limit:
                    raise ValueError(
                        f"patch target exceeds atomic rollback limit ({self._journal.blob_limit} bytes): "
                        f"{path_label}"
                    )
                if before_bytes is not None and b"\0" in before_bytes:
                    raise ValueError(f"binary patch targets are not supported: {path_label}")
                before = before_bytes.decode("utf-8") if before_bytes is not None else None
                state = {
                    "path": path_label,
                    "resolved": target,
                    "initial_exists": exists,
                    "before": before,
                    "before_bytes": before_bytes,
                    "current": before,
                    "mode": target.stat().st_mode if exists else None,
                }
                by_path[target] = state

            current_text: str | None = state["current"]
            if old is None:
                if current_text is not None:
                    raise ValueError(
                        f"create preimage failed; file already exists: {path_label}. "
                        "Use exact old text for an update, or write(path, content) to overwrite it."
                    )
                if new is None:
                    raise ValueError(f"create requires new content: {path_label}")
                state["current"] = new
            elif current_text is None:
                raise ValueError(f"update preimage failed; file does not exist: {path_label}")
            elif new is None:
                if old != current_text:
                    raise ValueError(
                        f"delete preimage mismatch; old must equal the full file: {path_label}"
                    )
                state["current"] = None
            else:
                if old == "" and current_text != "":
                    raise ValueError(
                        f"update requires nonempty old text in {path_label}; "
                        "use write(path, content) to replace an empty file"
                    )
                if old == "":
                    state["current"] = new
                else:
                    updated_text, _stage = _apply_unique_replacement(
                        current_text, old, new, path_label, resolved=target, for_patch=True
                    )
                    state["current"] = updated_text

        prepared: list[dict[str, Any]] = []
        for item in by_path.values():
            target = cast(Path, item["resolved"])
            initial_exists = bool(item["initial_exists"])
            after: str | None = item["current"]
            if not initial_exists and after is None:
                raise ValueError(
                    f"patch creates and deletes {item['path']} in the same batch"
                )
            if not initial_exists and after is not None:
                operation = "add"
            elif initial_exists and after is None:
                operation = "delete"
            else:
                operation = "update"
            candidate_bytes = after.encode("utf-8") if after is not None else None
            if candidate_bytes is not None:
                self._validate_source_postimage(target, candidate_bytes, before=item["before_bytes"])
            item.update(
                after=after,
                after_bytes=candidate_bytes,
                operation=operation,
            )
            prepared.append(item)

        temporary: dict[Path, Path] = {}
        mutations = []
        durable_operations: list[tuple[str, Path]] = []
        committed: list[dict[str, Any]] = []
        created_dirs: list[Path] = []
        try:
            # Stage every write on the target filesystem before committing.
            for item in prepared:
                target = cast(Path, item["resolved"])
                after_bytes: bytes | None = item["after_bytes"]
                if after_bytes is None:
                    continue
                missing: list[Path] = []
                parent = target.parent
                probe = parent
                while not probe.exists() and probe.is_relative_to(self._workspace.root):
                    missing.append(probe)
                    probe = probe.parent
                parent.mkdir(parents=True, exist_ok=True)
                created_dirs.extend(reversed(missing))
                descriptor, temp_name = tempfile.mkstemp(
                    prefix=f".{target.name}.noah-", dir=parent
                )
                temp_path = Path(temp_name)
                with os.fdopen(descriptor, "wb") as stream:
                    stream.write(after_bytes)
                    stream.flush()
                    os.fsync(stream.fileno())
                if item["mode"] is not None:
                    temp_path.chmod(item["mode"])
                else:
                    # mkstemp creates 0600; a brand-new file should get the
                    # umask-default mode a normal create would produce.
                    temp_path.chmod(self._default_file_mode())
                temporary[target] = temp_path

            # Close the TOCTOU window: every file must still match its preflight bytes.
            for item in prepared:
                target = cast(Path, item["resolved"])
                current = target.read_bytes() if target.exists() else None
                if current != item["before_bytes"]:
                    raise RuntimeError(f"concurrent modification detected: {item['path']}")

            operation_group = uuid.uuid4().hex
            for item in prepared:
                target = cast(Path, item["resolved"])
                durable = self._begin_durable_file_operation(
                    target, operation_group=operation_group
                )
                if durable:
                    durable_operations.append((durable, target))
            for item in prepared:
                mutations.append(self._journal.record_preimage(item["resolved"]))
            for item in prepared:
                target = cast(Path, item["resolved"])
                if item["after_bytes"] is None:
                    target.unlink()
                else:
                    os.replace(temporary.pop(target), target)
                # Record the commit BEFORE fsync: an fsync failure must still
                # roll back the rename/unlink that already happened.
                committed.append(item)
                self._fsync_directory(target.parent)
            for mutation, item in zip(mutations, prepared, strict=True):
                self._journal.record_postimage(mutation, item["resolved"])
            if durable_operations and self._runtime is not None:
                self._runtime.complete_file_operations(durable_operations)
            for item in prepared:
                target = cast(Path, item["resolved"])
                if item["after_bytes"] is None:
                    self._read_fingerprints.pop(str(target), None)
                else:
                    self._refresh_read_fingerprint(target, item["after_bytes"])
                self._record_edit_diff(
                    target,
                    item["before_bytes"],
                    item["after_bytes"],
                    operation=item["operation"],
                )
        except Exception as exc:
            rollback_error: Exception | None = None
            try:
                for item in reversed(committed):
                    SnapshotJournal._write_state(
                        item["resolved"], item["before_bytes"], item["mode"]
                    )
            except Exception as rollback_exc:  # noqa: BLE001
                rollback_error = rollback_exc
            for mutation in mutations:
                self._journal.discard_mutation(mutation)
            for durable, _target in reversed(durable_operations):
                self._rollback_durable_file_operation(durable)
            for directory in reversed(created_dirs):
                with contextlib.suppress(OSError):
                    directory.rmdir()
            if rollback_error is not None:
                raise RuntimeError(
                    f"atomic patch failed and rollback also failed: {exc}; {rollback_error}"
                ) from exc
            raise RuntimeError(f"atomic patch failed; all changes rolled back: {exc}") from exc
        finally:
            for temp_path in temporary.values():
                with contextlib.suppress(FileNotFoundError):
                    temp_path.unlink()

        rows = ["Applied atomic patch:"]
        for item in prepared:
            self._surface_scoped_instructions(cast(Path, item["resolved"]).parent)
        changed_paths: list[str] = []
        deleted_paths: list[str] = []
        for item in prepared:
            before_lines = (item["before"] or "").splitlines()
            after_lines = (item["after"] or "").splitlines()
            delta = list(difflib.ndiff(before_lines, after_lines))
            additions = sum(line.startswith("+ ") for line in delta)
            deletions = sum(line.startswith("- ") for line in delta)
            marker = {"add": "A", "update": "M", "delete": "D"}[item["operation"]]
            rows.append(f"  {marker} {item['path']}  +{additions} -{deletions}")
            if item["after"] is not None:
                changed_paths.append(item["path"])
            else:
                deleted_paths.append(item["path"])
        if self._lsp is not None and (deleted_paths or changed_paths):
            post_edit_fn = getattr(self._lsp, "post_edit_diagnostics", None)
            raw_diagnostics: dict[str, Any] = {}
            if callable(post_edit_fn) and getattr(self._lsp, "_post_edit_diagnostics", True):
                with contextlib.suppress(Exception):
                    if deleted_paths:
                        raw_diagnostics = await post_edit_fn(
                            changed_paths, deleted=deleted_paths
                        )
                    else:
                        raw_diagnostics = await post_edit_fn(changed_paths)
            else:
                await self._lsp.sync_paths([*deleted_paths, *changed_paths])
                if (
                    changed_paths
                    and not (
                        callable(post_edit_fn)
                        and not getattr(self._lsp, "_post_edit_diagnostics", True)
                    )
                    and hasattr(self._lsp, "diagnostics_for_paths")
                ):
                    with contextlib.suppress(Exception):
                        raw_diagnostics = await asyncio.wait_for(
                            self._lsp.diagnostics_for_paths(changed_paths),
                            timeout=1.5,
                        )
            diag_rows: list[str] = []
            for path, raw_val in raw_diagnostics.items():
                text = "\n".join(raw_val) if isinstance(raw_val, list) else str(raw_val or "")
                diag_lines = _format_lsp_diagnostic_lines(text, max_items=8)
                if not diag_lines or _is_noisy_lsp_diagnostic_status(diag_lines[0]):
                    continue
                if len(diag_lines) == 1:
                    diag_rows.append(f"  {path}: {diag_lines[0]}")
                else:
                    diag_rows.append(f"  {path}:")
                    for diag_line in diag_lines:
                        diag_rows.append(f"    {diag_line}")
            if diag_rows:
                rows.append("Diagnostics:")
                rows.extend(diag_rows)
        return "\n".join(rows)

    async def apply_unified_diff(
        self,
        diff_text: Annotated[
            str,
            spec(
                description=(
                    "Unified diff (git ---/+++/@@ hunks) or Codex *** Begin Patch text "
                    "to apply atomically"
                )
            ),
        ],
    ) -> str:
        """Apply a unified diff or Codex patch as one transactional, journaled patch.

        Context lines are verified against current file content; a mismatch
        aborts before any file changes. Supports both git-style unified diffs
        ('--- /dev/null' / '+++ /dev/null') and OpenAI/Codex '*** Begin Patch'
        format ('*** Update File:', '*** Add File:', '*** Delete File:', '*** Move to:').
        """
        from noah_code.tools.diff_tools import (
            materialize_change,
            parse_patch,
        )

        if not isinstance(diff_text, str):
            raise TypeError(
                "apply_unified_diff(diff_text) requires unified diff text as a string; "
                "use apply_patch(changes) for a list of path/old/new dictionaries"
            )
        if not diff_text or not diff_text.strip():
            raise ValueError("diff text is required")
        parsed = parse_patch(diff_text)
        async with self._coordinator.lock:
            changes: list[dict[str, str | None]] = []
            preauthorized: set[Path] = set()
            for file_diff in parsed:
                resolved = await self._authorize_path(
                    file_diff.path, PermissionCategory.EDIT, tool="apply_patch"
                )
                preauthorized.add(resolved)
                current: str | None = None
                if not file_diff.is_create:
                    rel = self._workspace.relpath(resolved)
                    read_decision = self._engine.decide(
                        PermissionCategory.READ, rel, tool="apply_patch"
                    )
                    await self._approvals.require(read_decision)
                    if is_secret_path(rel):
                        raise PermissionError(f"cannot read protected path: {rel}")
                    try:
                        data = resolved.read_bytes()
                    except OSError as exc:
                        raise ValueError(f"cannot read patch target {file_diff.path}: {exc}") from exc
                    if b"\0" in data or len(data) > self._journal.blob_limit:
                        raise ValueError(
                            f"binary or oversized patch targets are not supported: {file_diff.path}"
                        )
                    try:
                        current = data.decode("utf-8")
                    except UnicodeDecodeError as exc:
                        raise ValueError(
                            f"non-UTF-8 patch targets are not supported: {file_diff.path}"
                        ) from exc
                materialized = materialize_change(file_diff, current)
                if materialized.move_to:
                    dest_resolved = await self._authorize_path(
                        materialized.move_to, PermissionCategory.EDIT, tool="apply_patch"
                    )
                    preauthorized.add(dest_resolved)
                    changes.append(
                        {
                            "path": str(resolved),
                            "old": materialized.old,
                            "new": None,
                        }
                    )
                    changes.append(
                        {
                            "path": str(dest_resolved),
                            "old": None,
                            "new": materialized.new,
                        }
                    )
                else:
                    changes.append(
                        {
                            "path": str(resolved),
                            "old": materialized.old,
                            "new": materialized.new,
                        }
                    )
            report = await self._apply_patch_locked(changes, preauthorized=preauthorized)
        return f"Applied unified diff ({len(parsed)} file(s)):\n{report}"

    async def run(
        self,
        command: Annotated[str, spec(description="Shell command")],
        stdin: Annotated[str | None, spec(description="Optional stdin payload")] = None,
        timeout: Annotated[float | None, spec(description="Timeout seconds")] = None,
        read_only: Annotated[bool, spec(description="If true, skip approval for read-only commands")] = False,
    ) -> ShellResult:
        """Run a command in the workspace shell session.

        When ``read_only=True``, the command is treated as a trusted read-only
        command (no model approval required) if ``is_readonly_command`` agrees.
        This is a convenience alias for ``run_trusted_readonly`` that helps
        agents avoid the approval gate for verification commands.
        """
        if read_only:
            if not self._engine.is_readonly_command(command):
                raise PermissionError(f"trusted command is not read-only: {command}")
            await self._approvals.require(self._shell_decision(command))
            return await self.run_trusted_readonly(command, stdin=stdin, timeout=timeout)
        decision = self._shell_decision(command)
        await self._approvals.require(decision)
        return await self._run_authorized(command, stdin=stdin, timeout=timeout)

    def _can_stream_shell(self) -> bool:
        if not hasattr(self._shell, "run_stream") or not callable(self._shell.run_stream):
            return False
        shell_dict = getattr(self._shell, "__dict__", {})
        return not (
            isinstance(self._shell, ShellTools)
            and "run" in shell_dict
            and "run_stream" not in shell_dict
        )

    @staticmethod
    def _active_cell_deadline() -> CellDeadline | None:
        import nooa.runtime.cell_deadline as _cell_deadline

        current_var = getattr(_cell_deadline, "_current", None)
        if current_var is None:
            return None
        state = current_var.get()
        if state is None or state.finished:
            return None
        return cast(CellDeadline, state)

    def _can_handover_to_background(self, *, stdin: str | None) -> bool:
        return self._process_tools is not None and stdin is None

    async def _recover_cancelled_shell(self, stream_iter: Any = None) -> None:
        if stream_iter is not None and hasattr(stream_iter, "aclose"):
            with contextlib.suppress(Exception):
                await stream_iter.aclose()
        session = getattr(self._shell, "session", None)
        if isinstance(session, BashSession) and getattr(session, "_started", False):
            _, pre_pgid = _session_process_and_pgid(session)
            if self._has_live_preserved_shell_bg(session):
                await self._reap_timed_out_process_group(
                    session, pre_pgid=pre_pgid, grace_seconds=0.3
                )
                await self._close_bash_preserving_background(session)
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(session.close(), timeout=3.0)
            else:
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(session.close(), timeout=3.0)
                await self._reap_timed_out_process_group(
                    session, pre_pgid=pre_pgid, grace_seconds=0.3
                )

    async def _record_preserved_shell_bg(self, session: Any, command: str) -> None:
        """Track live background daemons launched by a command that exited cleanly."""
        if os.name == "nt" or not isinstance(session, BashSession):
            return
        self._preserved_shell_bg_pids = {
            pid for pid in self._preserved_shell_bg_pids if _pid_is_alive(pid)
        }
        for raw_pid in getattr(session, "_background_pids", ()):
            pid = int(raw_pid)
            if _pid_is_alive(pid):
                self._preserved_shell_bg_pids.add(pid)
        if not _command_may_spawn_background(command):
            return
        bash_pid, bash_pgid = _session_process_and_pgid(session)
        if bash_pid is None or bash_pgid is None:
            return
        pid_to_pgid, _ = await _snapshot_posix_processes()
        for pid, pgid in pid_to_pgid.items():
            if pgid == bash_pgid and pid != bash_pid and _pid_is_alive(pid):
                self._preserved_shell_bg_pids.add(pid)

    def _has_live_preserved_shell_bg(self, session: Any) -> bool:
        """Return True when any intentionally detached background job shares bash's pgid."""
        if os.name == "nt" or not isinstance(session, BashSession):
            return False
        self._preserved_shell_bg_pids = {
            pid for pid in self._preserved_shell_bg_pids if _pid_is_alive(pid)
        }
        live_bg = {
            int(pid)
            for pid in getattr(session, "_background_pids", ())
            if _pid_is_alive(int(pid))
        }
        candidates = self._preserved_shell_bg_pids | live_bg
        if not candidates:
            return False
        _, bash_pgid = _session_process_and_pgid(session)
        if bash_pgid is None:
            return False
        for pid in candidates:
            with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                if os.getpgid(pid) == bash_pgid:
                    return True
        return False

    @staticmethod
    async def _close_bash_preserving_background(session: BashSession) -> None:
        """Exit only the bash shell (no pgid kill) so preserved background daemons survive."""
        process = getattr(session, "_process", None)
        if process is None or process.returncode is not None:
            return
        if process.stdin is not None and not process.stdin.is_closing():
            with contextlib.suppress(Exception):
                process.stdin.close()
            with contextlib.suppress(TimeoutError, Exception):
                await asyncio.wait_for(process.wait(), timeout=2.0)
        if process.returncode is None:
            with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                os.kill(process.pid, signal.SIGTERM)
            with contextlib.suppress(TimeoutError, Exception):
                await asyncio.wait_for(process.wait(), timeout=1.0)
        if process.returncode is None:
            with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                os.kill(process.pid, signal.SIGKILL)
            with contextlib.suppress(TimeoutError, Exception):
                await asyncio.wait_for(process.wait(), timeout=1.0)

    async def _reap_timed_out_process_group(
        self,
        session: Any,
        *,
        pre_pgid: int | None,
        grace_seconds: float = 0.5,
    ) -> None:
        """Terminate any straggler processes left in bash's process group after a timeout.

        Preserves the live persistent bash shell and any previously recorded
        detached background daemons (plus their descendants), while escalating
        SIGTERM -> SIGKILL on every remaining timed-out subprocess (including
        reparented members of the process group).
        """
        if os.name == "nt":
            return
        live_bash_pid, current_pgid = _session_process_and_pgid(session)
        own_pgid = os.getpgrp()
        target_pgids = {
            pg for pg in (pre_pgid, current_pgid) if pg is not None and pg > 0 and pg != own_pgid
        }
        if not target_pgids:
            return
        pid_to_pgid, children_by_ppid = await _snapshot_posix_processes()
        preserved_roots = {
            pid
            for pid in (
                self._preserved_shell_bg_pids
                | {int(p) for p in getattr(session, "_background_pids", ())}
            )
            if pid != live_bash_pid and _pid_is_alive(pid)
        }
        preserved_tree = _expand_descendants(preserved_roots, children_by_ppid)
        excluded = set(preserved_tree)
        if live_bash_pid is not None:
            excluded.add(live_bash_pid)
        straggler_roots = {
            pid
            for pid, pgid in pid_to_pgid.items()
            if pgid in target_pgids and pid not in excluded
        }
        targets = _expand_descendants(straggler_roots, children_by_ppid) - excluded
        if not targets:
            return
        # Signal whole dead process groups directly when neither bash nor any
        # preserved daemon resides in them; otherwise signal straggler PIDs.
        for pgid in target_pgids:
            has_live_bash = live_bash_pid is not None and pid_to_pgid.get(live_bash_pid) == pgid
            has_preserved = any(pid_to_pgid.get(p) == pgid for p in preserved_tree)
            if not has_live_bash and not has_preserved:
                with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                    os.killpg(pgid, signal.SIGTERM)
        for pid in targets:
            with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                os.kill(pid, signal.SIGTERM)
        deadline = time.monotonic() + max(grace_seconds, 0.05)
        while time.monotonic() < deadline:
            if not any(_pid_is_alive(pid) for pid in targets):
                return
            await asyncio.sleep(0.02)
        # Re-scan once before SIGKILL in case a straggler spawned children during grace.
        pid_to_pgid_after, children_after = await _snapshot_posix_processes()
        preserved_after = _expand_descendants(preserved_roots, children_after)
        excluded_after = set(preserved_after)
        if live_bash_pid is not None:
            excluded_after.add(live_bash_pid)
        more_roots = {
            pid
            for pid, pgid in pid_to_pgid_after.items()
            if pgid in target_pgids and pid not in excluded_after
        }
        kill_targets = (
            {pid for pid in targets if _pid_is_alive(pid)}
            | (_expand_descendants(more_roots, children_after) - excluded_after)
        )
        for pgid in target_pgids:
            has_live_bash = live_bash_pid is not None and pid_to_pgid_after.get(live_bash_pid) == pgid
            has_preserved = any(pid_to_pgid_after.get(p) == pgid for p in preserved_after)
            if not has_live_bash and not has_preserved:
                with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                    os.killpg(pgid, signal.SIGKILL)
        for pid in kill_targets:
            with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                os.kill(pid, signal.SIGKILL)

    async def _launch_handover_job(
        self,
        processes: Any,
        command: str,
        *,
        session_cwd: Any,
        mutating: bool,
    ) -> tuple[str, str]:
        parts = command.split()
        job_name = (parts[0] if parts else "command")[:60]
        launch = getattr(processes, "_launch", None)
        if callable(launch):
            if mutating:
                self._journal.mark_shell_bypass()
            effective_cmd = command
            if isinstance(session_cwd, Path):
                resolved_cwd = session_cwd.resolve()
                if resolved_cwd != self._workspace.root.resolve():
                    effective_cmd = f"cd -- {shlex.quote(str(resolved_cwd))} && {command}"
            if os.name == "nt":
                argv: tuple[str, ...] = ("cmd.exe", "/d", "/s", "/c", effective_cmd)
            else:
                argv = (os.environ.get("SHELL") or "/bin/sh", "-lc", effective_cmd)
            max_runtime = float(getattr(processes, "_max_runtime", 86_400.0))
            job = await launch(
                argv,
                command=command,
                name=job_name,
                runtime=max_runtime,
            )
            return str(job.id), str(job.name)

        start = getattr(processes, "start", None)
        if not callable(start):
            raise RuntimeError("attached process manager has neither _launch nor start")
        started = await start(command, name=job_name)
        text = str(started or "")
        match = re.search(r"\bjob\s+([A-Za-z0-9_-]+)", text)
        job_id = match.group(1) if match else uuid.uuid4().hex[:8]
        return job_id, job_name

    async def _emit_deadline_handover(self, info: dict[str, Any]) -> None:
        handler = self._on_deadline_handover
        if handler is None:
            return
        with contextlib.suppress(Exception):
            outcome = handler(info)
            if asyncio.iscoroutine(outcome) or asyncio.isfuture(outcome):
                await outcome

    async def _handover_command_on_deadline(
        self,
        command: str,
        *,
        deadline: CellDeadline,
        session_cwd: Any,
        mutating: bool,
    ) -> dict[str, Any] | None:
        processes = self._process_tools
        clean_cmd = command.strip()
        if processes is None or not clean_cmd:
            return None
        try:
            job_id, job_name = await self._launch_handover_job(
                processes,
                clean_cmd,
                session_cwd=session_cwd,
                mutating=mutating,
            )
        except Exception as exc:  # noqa: BLE001 - handover failure must not mask timeout
            deadline.note(f"Automatic background handover failed: {exc}.")
            return None

        note = (
            f"Handed off to background job {job_id} ({job_name}); "
            f"inspect with await self.processes.status({job_id!r}) or "
            f"await self.processes.logs({job_id!r}), or stop with "
            f"await self.processes.stop({job_id!r})."
        )
        deadline.note(note)
        info: dict[str, Any] = {
            "job_id": job_id,
            "name": job_name,
            "command": clean_cmd,
            "reason": "cell_deadline",
            "timeout": deadline.timeout,
            "summary": note,
        }
        if self._on_shell_chunk is not None:
            with contextlib.suppress(Exception):
                self._on_shell_chunk(
                    "status",
                    f"[handed off to background job {job_id} ({job_name}) — open /work]\n",
                )
        await self._emit_deadline_handover(info)
        return info

    async def _run_authorized(
        self, command: str, *, stdin: str | None = None,
        timeout: float | None = None, before_run: Any = None,
    ) -> ShellResult:
        """Execute an approved command, optionally checking a host-owned precondition."""
        mutating = not self._engine.is_readonly_command(command)
        if mutating:
            await self.checkpoint_before_shell(command)
        if self._on_shell_chunk is not None:
            with contextlib.suppress(Exception):
                self._on_shell_chunk("status", f"$ {command}\n")
        effective_timeout = timeout or self._default_timeout
        streamed_live = False

        async def _execute_shell() -> ShellResult:
            nonlocal streamed_live
            async with self._mutation_guard(mutating), self._file_op_lock:
                await self._ensure_shell_started()
                if before_run is not None:
                    await before_run()
                session_obj = getattr(self._shell, "session", None)
                _, pre_pgid = _session_process_and_pgid(session_obj)
                session_cwd = getattr(session_obj, "cwd", self._workspace.root)
                check = await self._verification.begin(
                    command, source=self._verification_source, cwd=session_cwd
                )
                result: ShellResult | None = None
                returncode: int | None = None
                stream_iter: Any = None
                try:
                    stream_iter = (
                        self._shell.run_stream(command, timeout=effective_timeout)
                        if stdin is None and self._can_stream_shell()
                        else None
                    )
                    if stream_iter is not None and hasattr(stream_iter, "__aiter__"):
                        streamed_live = True
                        stdout_parts: list[str] = []
                        stderr_parts: list[str] = []
                        stdout_chars = 0
                        stderr_chars = 0
                        timed_out = False
                        async for event in stream_iter:
                            if isinstance(event, StreamDone) or getattr(event, "kind", "") == "done":
                                returncode = int(event.returncode)
                                timed_out = bool(getattr(event, "timed_out", False))
                                continue
                            kind = getattr(event, "kind", "stdout")
                            text = getattr(event, "text", "")
                            if kind == "stderr":
                                if stderr_chars < _MAX_STREAM_CAPTURE_CHARS:
                                    piece = text[: _MAX_STREAM_CAPTURE_CHARS - stderr_chars]
                                    stderr_parts.append(piece)
                                    stderr_chars += len(piece)
                            elif stdout_chars < _MAX_STREAM_CAPTURE_CHARS:
                                piece = text[: _MAX_STREAM_CAPTURE_CHARS - stdout_chars]
                                stdout_parts.append(piece)
                                stdout_chars += len(piece)
                            if self._on_shell_chunk is not None and text:
                                with contextlib.suppress(Exception):
                                    self._on_shell_chunk(kind, text)
                        if hasattr(self._shell, "session") and isinstance(
                            getattr(self._shell.session, "cwd", None), Path
                        ):
                            self._shell.cwd = self._shell.session.cwd.resolve()
                        stdout_text = "".join(stdout_parts).strip()
                        stderr_text = "".join(stderr_parts).strip()
                        matches = None
                        if is_pure_search_command(command) and hasattr(
                            self._shell, "_harvest_matches"
                        ):
                            matches = await self._shell._harvest_matches(command, stdout_text)
                        if returncode is None:
                            returncode = 0
                        result = ShellResult(
                            stdout=stdout_text,
                            stderr=stderr_text,
                            returncode=returncode,
                            matches=matches,
                            timed_out=timed_out,
                            timeout_seconds=effective_timeout,
                        )
                    else:
                        result = await self._shell.run(
                            command,
                            stdin=stdin,
                            timeout=effective_timeout,
                        )
                        returncode = result.returncode
                    if result is not None:
                        if result.timed_out:
                            await self._reap_timed_out_process_group(
                                getattr(self._shell, "session", None),
                                pre_pgid=pre_pgid,
                            )
                        elif result.returncode == 0:
                            await self._record_preserved_shell_bg(
                                getattr(self._shell, "session", None),
                                command,
                            )
                except asyncio.CancelledError:
                    await self._recover_cancelled_shell(stream_iter)
                    deadline = deadline_cancel()
                    if deadline is not None and self._can_handover_to_background(stdin=stdin):
                        await self._handover_command_on_deadline(
                            command,
                            deadline=deadline,
                            session_cwd=session_cwd,
                            mutating=mutating,
                        )
                    raise
                finally:
                    await self._verification.finish(
                        check, result.returncode if result is not None else returncode
                    )
                    if hasattr(self._shell, "session") and isinstance(
                        getattr(self._shell.session, "cwd", None), Path
                    ):
                        self._shell.cwd = self._shell.session.cwd.resolve()
                    clean_verification = (
                        check is not None
                        and check.returncode is not None
                        and check.start_revision is not None
                        and check.end_revision == check.start_revision
                    )
                    if mutating and not clean_verification:
                        self._journal.mark_shell_bypass()
                        self._read_fingerprints.clear()
                self._absolutize_harvested_matches(result)
                return result

        if (
            self._active_cell_deadline() is None
            and self._cell_timeout is not None
            and self._can_handover_to_background(stdin=stdin)
            and effective_timeout > self._cell_timeout
        ):
            result = await run_with_deadline(_execute_shell(), self._cell_timeout)
        else:
            result = await _execute_shell()

        if self._on_shell_chunk is not None:
            with contextlib.suppress(Exception):
                if not streamed_live:
                    if result.stdout:
                        self._on_shell_chunk("stdout", result.stdout)
                    if result.stderr:
                        self._on_shell_chunk("stderr", result.stderr)
                self._on_shell_chunk("status", f"[exit {result.returncode}]\n")
        return self._cap_shell_result(result)

    async def run_stream(
        self,
        command: Annotated[str, spec(description="Shell command")],
        timeout: Annotated[float | None, spec(description="Timeout seconds")] = None,
    ) -> AsyncIterator[StreamEvent | StreamDone]:
        """Stream command output; same permission rules as run()."""
        decision = self._shell_decision(command)
        await self._approvals.require(decision)
        mutating = not self._engine.is_readonly_command(command)
        if mutating:
            await self.checkpoint_before_shell(command)
        if self._on_shell_chunk is not None:
            with contextlib.suppress(Exception):
                self._on_shell_chunk("status", f"$ {command}\n")
        async with self._mutation_guard(mutating), self._file_op_lock:
            await self._ensure_shell_started()
            _, pre_pgid = _session_process_and_pgid(getattr(self._shell, "session", None))
            check = await self._verification.begin(
                command, source=self._verification_source, cwd=self._shell.session.cwd
            )
            returncode = None
            timed_out = False
            try:
                async for event in self._shell.run_stream(
                    command, timeout=timeout or self._default_timeout
                ):
                    if isinstance(event, StreamDone):
                        returncode = event.returncode
                        timed_out = bool(getattr(event, "timed_out", False))
                    if self._on_shell_chunk is not None and hasattr(event, "kind"):
                        with contextlib.suppress(Exception):
                            self._on_shell_chunk(
                                getattr(event, "kind", "stdout"), getattr(event, "text", "")
                            )
                    yield event
            finally:
                if timed_out:
                    await self._reap_timed_out_process_group(
                        getattr(self._shell, "session", None),
                        pre_pgid=pre_pgid,
                    )
                elif returncode == 0:
                    await self._record_preserved_shell_bg(
                        getattr(self._shell, "session", None),
                        command,
                    )
                await self._verification.finish(check, returncode)
                # NOOA updates BashSession.cwd after a streamed command but
                # currently leaves ShellTools.cwd stale.
                self._shell.cwd = self._shell.session.cwd.resolve()
                clean_verification = (
                    check is not None
                    and check.returncode is not None
                    and check.start_revision is not None
                    and check.end_revision == check.start_revision
                )
                if mutating and not clean_verification:
                    self._journal.mark_shell_bypass()
                    self._read_fingerprints.clear()

    def _shell_decision(self, command: str, *, tool: str = "ws_run") -> PermissionDecision:
        decision = self._engine.decide(PermissionCategory.BASH, command, tool=tool)
        if decision.denied or not self._engine.is_uncertain_shell(command):
            return decision
        # Shell syntax is too ambiguous to auto-approve safely. Interactive
        # sessions may still approve the exact command once.
        action: Literal["allow", "ask", "deny"] = (
            "deny" if self._engine.auto_approve else "ask"
        )
        reason = (
            "compound/uncertain shell commands cannot be auto-approved"
            if action == "deny"
            else "compound/uncertain shell command requires approval"
        )
        return replace(
            decision,
            action=action,
            reason=reason,
        )

    @contextlib.asynccontextmanager
    async def _mutation_guard(self, enabled: bool):  # noqa: ANN202
        if not enabled:
            yield
            return
        async with self._coordinator.lock:
            yield

    def _begin_durable_file_operation(
        self, path: Path, *, operation_group: str = ""
    ) -> str:
        if self._runtime is None:
            return ""
        if self._preimage_exceeds_blob_limit(path):
            # The durable store would absorb the whole file into SQLite. Skip
            # the durable preimage; the in-memory journal still records a
            # hash-only mutation so concurrent modification is detected.
            return ""
        return self._runtime.begin_file_operation(path, operation_group=operation_group)

    def _preimage_exceeds_blob_limit(self, path: Path) -> bool:
        if self._runtime is None:
            return False
        try:
            return path.is_file() and path.stat().st_size > self._journal.blob_limit
        except OSError:
            return False

    def _durable_skip_note(self) -> str:
        return (
            f" (durable rollback skipped: preimage exceeds "
            f"{self._journal.blob_limit} bytes)"
        )

    def _complete_durable_file_operation(self, operation_id: str, path: Path) -> None:
        if operation_id and self._runtime is not None:
            self._runtime.complete_file_operation(operation_id, path)

    def _rollback_durable_file_operation(self, operation_id: str) -> None:
        if operation_id and self._runtime is not None:
            self._runtime.rollback_file_operation(operation_id)

    @hidden
    async def run_trusted_readonly(
        self, command: str, *, stdin: str | None = None, timeout: float | None = None
    ) -> ShellResult:
        """Run a host-constructed, strictly read-only command without a model approval."""
        if not self._engine.is_readonly_command(command):
            raise PermissionError(f"trusted command is not read-only: {command}")
        try:
            tokens = shlex.split(command)
        except ValueError as exc:
            raise PermissionError(f"trusted command is not read-only: {command}") from exc
        if any(is_secret_path(token) or is_secret_path(Path(token).name) for token in tokens):
            raise PermissionError(f"trusted command targets a secret path: {command}")
        effective_timeout = self._default_timeout if timeout is None else timeout

        async def _execute_readonly() -> ShellResult:
            async with self._pinned_shell_cwd():
                _, pre_pgid = _session_process_and_pgid(getattr(self._shell, "session", None))
                try:
                    result = await self._shell.run(
                        command, stdin=stdin, timeout=effective_timeout
                    )
                    if result.timed_out:
                        await self._reap_timed_out_process_group(
                            getattr(self._shell, "session", None),
                            pre_pgid=pre_pgid,
                        )
                    return result
                except asyncio.CancelledError:
                    await self._recover_cancelled_shell()
                    deadline = deadline_cancel()
                    if deadline is not None and self._can_handover_to_background(stdin=stdin):
                        await self._handover_command_on_deadline(
                            command,
                            deadline=deadline,
                            session_cwd=self._workspace.root,
                            mutating=False,
                        )
                    raise

        if (
            self._active_cell_deadline() is None
            and self._cell_timeout is not None
            and self._can_handover_to_background(stdin=stdin)
            and effective_timeout > self._cell_timeout
        ):
            result = await run_with_deadline(_execute_readonly(), self._cell_timeout)
        else:
            result = await _execute_readonly()
        return self._cap_shell_result(result)

    async def checks(self) -> str:
        """Inspect shared verification results; stale checks need to be rerun."""
        records = await self._verification.snapshot()
        if not records:
            return "No verification commands recorded."
        return self._bound("\n".join(
            f"{record['state']} · {record['command']} · source={record['source']} "
            f"· cwd={record.get('cwd') or 'unknown'} · exit={record['returncode']}"
            for record in records
        ))

    async def _ensure_shell_started(self) -> None:
        """Single-flight NOOA's lazy persistent-shell startup with scrubbed env."""
        async with self._shell_start_lock:
            session = self._shell.session
            if isinstance(session, BashSession):
                secret_vars = sorted(
                    name
                    for name in scrubbed_env_var_names()
                    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name)
                )
                unset_cmd = f"unset -v {' '.join(secret_vars)}" if secret_vars else ""
                base_init = self._base_shell_init_command
                session._init_command = (
                    f"{unset_cmd}\n{base_init}" if (unset_cmd and base_init) else (unset_cmd or base_init)
                )
                was_started = session._started
                await session.start()
                if not was_started:
                    self._scrubbed_shell_start_count = session._start_count
                    self._scrubbed_shell_vars = set(secret_vars)
                else:
                    missing = (
                        set(secret_vars)
                        if self._scrubbed_shell_start_count != session._start_count
                        else (set(secret_vars) - self._scrubbed_shell_vars)
                    )
                    if missing:
                        await session.run(
                            f"unset -v {' '.join(sorted(missing))}", timeout=5.0
                        )
                        self._scrubbed_shell_start_count = session._start_count
                        self._scrubbed_shell_vars.update(missing)
                return
            if hasattr(session, "env"):
                session.env = {k: v for k, v in os.environ.items() if k not in scrubbed_env_var_names()}
            await session.start()

    @contextlib.asynccontextmanager
    async def _pinned_shell_cwd(self):
        """Temporarily pin delegated operations to the canonical workspace root.

        NOOA keeps both a Python-side cwd and a live persistent-shell cwd.
        Pinning both keeps a model-driven ``cd`` from redirecting authorized
        file operations, trusted Git commands, or repository searches. Restore
        the prior cwd afterward so user shell state retains its documented
        persistence.
        """

        async with self._file_op_lock:
            await self._ensure_shell_started()
            original = self._shell.session.cwd.resolve()
            self._shell.cwd = original
            workspace_root = self._workspace.root
            if original != workspace_root:
                pin = await self._shell.run(
                    f"cd -- {shlex.quote(str(workspace_root))}",
                    timeout=min(self._default_timeout, 5.0),
                )
                if pin.returncode != 0:
                    raise RuntimeError(f"cannot pin shell cwd to workspace: {pin.stderr.strip()}")
            primary_error: BaseException | None = None
            try:
                yield
            except BaseException as exc:
                primary_error = exc
                raise
            finally:
                if original != workspace_root:
                    restore_error: BaseException | None = None
                    message = ""
                    try:
                        restored = await self._shell.run(
                            f"cd -- {shlex.quote(str(original))}",
                            timeout=min(self._default_timeout, 5.0),
                        )
                        if restored.returncode != 0:
                            detail = restored.stderr.strip() or restored.stdout.strip()
                            message = f"cannot restore shell cwd to {original}"
                            if detail:
                                message += f": {detail}"
                    except BaseException as exc:
                        if primary_error is None and not isinstance(exc, Exception):
                            raise
                        restore_error = exc
                        message = f"cannot restore shell cwd to {original}: {exc}"
                    if message:
                        if primary_error is not None:
                            primary_error.add_note(message)
                        else:
                            raise RuntimeError(message) from restore_error

    def _record_read_fingerprint(self, resolved: Path) -> None:
        self._remember_fingerprint(resolved, self._hash_path(resolved))

    def _remember_fingerprint(self, resolved: Path, digest: str | None) -> None:
        if digest is None:
            self._read_fingerprints.pop(str(resolved), None)
            return
        while len(self._read_fingerprints) > 512:
            # Bound the table by evicting the oldest entry, not by clearing
            # everything (which would needlessly invalidate fresh anchors).
            oldest = next(iter(self._read_fingerprints))
            del self._read_fingerprints[oldest]
        self._read_fingerprints[str(resolved)] = digest

    def _refresh_read_fingerprint(self, resolved: Path, data: bytes | None = None) -> None:
        if data is not None:
            digest = hashlib.sha256(data).hexdigest() if len(data) <= self._journal.blob_limit else None
            self._remember_fingerprint(resolved, digest)
            return
        try:
            size = resolved.stat().st_size
        except OSError:
            self._read_fingerprints.pop(str(resolved), None)
            return
        if size <= self._journal.blob_limit:
            self._record_read_fingerprint(resolved)
        else:
            self._read_fingerprints.pop(str(resolved), None)

    @staticmethod
    def _hash_path(path: Path) -> str | None:
        try:
            with path.open("rb") as stream:
                return hashlib.file_digest(stream, "sha256").hexdigest()
        except OSError:
            return None

    def _native_replace_string(
        self, resolved: Path, path_display: str, old: str, new: str
    ) -> FileWrite:
        """Unique-string splice on raw bytes with an atomic commit.

        The upstream string form read_text()+write_text()s the whole file,
        silently converting CRLF files to LF and leaving a truncated file
        if the process dies mid-write. This decodes without newline
        translation, requires exactly one occurrence, and commits via
        temp+fsync+rename.
        """

        data = resolved.read_bytes()
        if b"\0" in data:
            raise ValueError("binary files are not editable via replace()")
        if not old:
            if not (data == b"" and str(resolved) in self._read_fingerprints):
                raise ValueError(
                    "replace(path, old_text, new_text) requires nonempty old_text; "
                    "use write(path, content) to replace an empty file"
                )
            mode = resolved.stat().st_mode & 0o7777
            result = FileWrite(
                path=path_display,
                message=f"Edited {path_display}",
                diff=f"--- a/{path_display}\n+++ b/{path_display}",
                new_text=new,
            )
            return self._commit_file_write(
                resolved, new.encode("utf-8"), new, mode=mode, result=result
            )
        codec = "utf-8"
        try:
            text = data.decode(codec)
        except UnicodeDecodeError:
            codec = "latin-1"  # byte-lossless fallback for legacy encodings
            text = data.decode(codec)
        new_content, _stage = _apply_unique_replacement(
            text, old, new, path_display, resolved=resolved, for_patch=False
        )
        mode = resolved.stat().st_mode & 0o7777
        result = FileWrite(
            path=path_display,
            message=f"Edited {path_display}",
            diff=f"--- a/{path_display}\n+++ b/{path_display}",
            new_text=new,
        )
        return self._commit_file_write(
            resolved, new_content.encode(codec), new_content, mode=mode, result=result
        )

    def _native_replace_match(
        self, resolved: Path, match: Match, new_text: str
    ) -> FileWrite:
        """Byte-preserving anchored splice with an atomic commit.

        Unlike the upstream shell splice this never re-encodes or newline-
        normalizes untouched regions: bytes are decoded losslessly, only the
        anchor lines change, and the result lands via temp+fsync+rename.
        """

        expected = self._read_fingerprints.get(str(resolved))
        try:
            data = resolved.read_bytes()
        except FileNotFoundError as exc:
            raise ValueError(f"stale edit anchor: {match.path} no longer exists") from exc
        if expected is not None and hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(
                f"stale edit anchor: {self._workspace.relpath(resolved)} changed "
                "since read(); call read() again to refresh the Match"
            )
        if b"\0" in data:
            raise ValueError("binary files are not editable via replace()")
        codec = "utf-8"
        try:
            text = data.decode(codec)
        except UnicodeDecodeError:
            codec = "latin-1"  # byte-lossless fallback for legacy encodings
            text = data.decode(codec)
        all_lines = text.splitlines(keepends=True)
        total = len(all_lines)
        start = int(match.start)
        end = int(match.end)
        if total == 0 and start == 1 and end == 0 and match.text == "":
            mode = resolved.stat().st_mode & 0o7777
            diff = f"--- a/{match.path}\n+++ b/{match.path}\n@@ -0,0 +1 @@\n"
            result = FileWrite(
                path=match.path,
                message=f"Edited {match.path} (populated empty file)",
                diff=diff,
                new_text=new_text,
            )
            return self._commit_file_write(
                resolved, new_text.encode(codec), new_text, mode=mode, result=result
            )
        if not 1 <= start <= end <= total:
            raise ValueError(
                f"stale edit anchor: {self._workspace.relpath(resolved)} has {total} lines "
                f"but the anchor requests {start}-{end}; "
                "call read() again to refresh the Match"
            )
        removed = all_lines[start - 1 : end]
        if _normalize_newlines("".join(removed)) != _normalize_newlines(match.text):
            raise ValueError(
                f"stale edit anchor: {self._workspace.relpath(resolved)} changed; "
                "call read() again to refresh the Match"
            )
        replacement = new_text
        if replacement and not replacement.endswith("\n") and end < total:
            eol = "\r\n" if removed and removed[-1].endswith("\r\n") else "\n"
            replacement += eol
        new_content = "".join(all_lines[: start - 1]) + replacement + "".join(all_lines[end:])
        mode = resolved.stat().st_mode & 0o7777
        diff = f"--- a/{match.path}\n+++ b/{match.path}\n"
        diff += f"@@ -{start},{end - start + 1} @@\n"
        result = FileWrite(
            path=match.path,
            message=f"Edited {match.path} (replaced lines {start}-{end})",
            diff=diff,
            new_text=replacement,
        )
        return self._commit_file_write(
            resolved, new_content.encode(codec), new_content, mode=mode, result=result
        )

    def _validate_source_postimage(
        self, resolved: Path, data: bytes, *, before: bytes | None = None
    ) -> None:
        """Validate source postimages before writing without executing user code."""
        validate_source_postimage(
            resolved,
            data,
            display=self._workspace.relpath(resolved),
            before=before,
        )

    def _atomic_write_bytes(
        self,
        resolved: Path,
        data: bytes,
        display_source: str,
        *,
        mode: int | None = None,
    ) -> FileWrite:
        """Atomically create/overwrite a file without newline translation."""

        resolved.parent.mkdir(parents=True, exist_ok=True)
        if mode is None and resolved.exists():
            mode = resolved.stat().st_mode & 0o7777
        descriptor, temp_name = tempfile.mkstemp(prefix=f".{resolved.name}.noah-", dir=resolved.parent)
        try:
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            if mode is not None:
                os.chmod(temp_name, mode)
            else:
                # mkstemp creates 0600; a brand-new file should get the
                # umask-default mode a normal create would produce.
                os.chmod(temp_name, self._default_file_mode())
            os.replace(temp_name, resolved)
            self._fsync_directory(resolved.parent)
        finally:
            Path(temp_name).unlink(missing_ok=True)
        line_count = (
            display_source.count("\n") + (1 if display_source and not display_source.endswith("\n") else 0)
        )
        display = self._workspace.relpath(resolved)
        return FileWrite(
            path=str(resolved),
            message=f"Created {display} ({line_count} lines)",
            new_text=display_source,
        )

    @staticmethod
    def _default_file_mode() -> int:
        """0666 minus the process umask, without calling ``os.umask`` at runtime."""

        umask = _STARTUP_UMASK
        try:
            with open("/proc/self/status", encoding="ascii", errors="replace") as status_file:
                for line in status_file:
                    if line.startswith("Umask:"):
                        umask = int(line.split(":", 1)[1].strip(), 8)
                        break
        except (OSError, ValueError):
            pass
        return 0o666 & ~umask

    @staticmethod
    def _fsync_directory(path: Path) -> None:
        """Make a completed rename durable across sudden power loss."""

        if os.name == "nt":
            return
        descriptor = os.open(path, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)

    def _absolutize_harvested_matches(self, result: ShellResult) -> None:
        """Pin grep-harvested anchors to their absolute harvest-time paths.

        NOOA attaches Match anchors whose ``path`` is relative to the shell's
        cwd when the search ran. After a model-driven ``cd`` such an anchor
        would later resolve against the workspace root and edit the wrong
        file, so rewrite it against the cwd known at harvest time.
        """

        matches = result.matches
        if not matches:
            return
        base = Path(self._shell.cwd).resolve()
        rewritten: list[Match] = []
        for match in matches:
            candidate = Path(match.path)
            if not candidate.is_absolute():
                candidate = (base / candidate).resolve()
            rewritten.append(
                WorkspaceMatch(
                    str(candidate), match.start, match.end, match.text, resolved_path=candidate
                )
            )
        result.matches = rewritten

    def _cap_shell_result(self, result: ShellResult) -> ShellResult:
        raw_stdout = _clean_shell_text(result.stdout)
        raw_stderr = _clean_shell_text(result.stderr)
        stdout = self._bound(raw_stdout)
        stderr = self._bound(raw_stderr)
        matches = result.matches
        if matches and len(matches) > self._max_search_results:
            matches = matches[: self._max_search_results]
        if stdout == result.stdout and stderr == result.stderr and matches is result.matches:
            return result
        return ShellResult(
            stdout=stdout,
            stderr=stderr,
            returncode=result.returncode,
            matches=matches,
            timed_out=result.timed_out,
        )

    def _bound(self, text: str) -> str:
        return self._output_store.bound(
            text,
            max_chars=self._max_output,
            max_lines=self._max_output_lines,
        ).text

    @staticmethod
    def _assert_internal_glob(pattern: str) -> None:
        candidate = Path(pattern)
        if candidate.is_absolute() or ".." in candidate.parts:
            raise ValueError("glob pattern must stay inside the workspace")

    async def _authorize_path(self, path: str, category: str, *, tool: str = "") -> Path:
        resolved = self._workspace.resolve(path)
        rel = str(resolved.relative_to(self._workspace.root))
        decision = self._engine.decide(category, rel, tool=tool)
        await self._approvals.require(decision)
        return resolved

    @hidden
    async def close(self) -> None:
        # NOOA 0.0.9 waits for its persistent shell but can leave asyncio's
        # subprocess transport open on Linux until after the test/app loop exits.
        session = self._shell.session
        process = getattr(session, "_process", None)
        try:
            if (
                isinstance(session, BashSession)
                and process is not None
                and process.returncode is None
                and self._has_live_preserved_shell_bg(session)
            ):
                # Exit bash cleanly via EOF without signaling its process group
                # so intentionally detached daemons (e.g. `nohup ... &`) survive.
                await self._close_bash_preserving_background(session)
            await self._shell.close()
        finally:
            transport = getattr(process, "_transport", None)
            if transport is not None:
                with contextlib.suppress(Exception):
                    transport.close()
                # Closing a subprocess transport schedules each pipe's
                # connection_lost callback, followed by the parent transport's
                # finalizer. Give that callback chain time to complete while
                # its event loop is still alive.
                for _ in range(3):
                    await asyncio.sleep(0)
                    if getattr(transport, "_finished", True):
                        break
            # NOOA's timeout recovery creates a short-lived helper subprocess
            # that can remain in a transport/protocol cycle on CPython 3.12
            # Linux. Collect it before pytest or the app closes this loop.
            if sys.platform.startswith("linux") and sys.version_info < (3, 13):
                gc.collect()
            await asyncio.sleep(0)


_DETACHED_BG_COMMAND_RE = re.compile(
    r"\b(?:nohup|setsid|disown)\b|(?<![&<>|])&(?!&|>)"
)


def _command_may_spawn_background(command: str) -> bool:
    return _DETACHED_BG_COMMAND_RE.search(command) is not None


def _pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _session_process_and_pgid(session: Any) -> tuple[int | None, int | None]:
    if os.name == "nt" or not isinstance(session, BashSession):
        return None, None
    process = getattr(session, "_process", None)
    if process is None or process.returncode is not None:
        return None, None
    pid = int(process.pid)
    try:
        pgid = os.getpgid(pid)
    except (ProcessLookupError, PermissionError, OSError):
        return pid, None
    return pid, pgid


def _expand_descendants(
    roots: set[int], children_by_ppid: dict[int, set[int]]
) -> set[int]:
    expanded = set(roots)
    stack = list(roots)
    while stack:
        current = stack.pop()
        for child in children_by_ppid.get(current, ()):
            if child not in expanded:
                expanded.add(child)
                stack.append(child)
    return expanded


async def _snapshot_posix_processes() -> tuple[dict[int, int], dict[int, set[int]]]:
    """Return ``(pid -> pgid, ppid -> {child_pids})`` on POSIX systems."""
    if os.name == "nt":
        return {}, {}
    pid_to_pgid: dict[int, int] = {}
    children_by_ppid: dict[int, set[int]] = {}
    if sys.platform == "linux":
        try:
            for entry in Path("/proc").iterdir():
                if not entry.name.isdecimal():
                    continue
                try:
                    fields = (entry / "stat").read_text().rsplit(")", 1)[1].split()
                    pid = int(entry.name)
                    ppid = int(fields[1])
                    pgid = int(fields[2])
                except (OSError, IndexError, ValueError):
                    continue
                pid_to_pgid[pid] = pgid
                children_by_ppid.setdefault(ppid, set()).add(pid)
            return pid_to_pgid, children_by_ppid
        except OSError:
            return {}, {}
    proc: asyncio.subprocess.Process | None = None
    try:
        proc = await asyncio.create_subprocess_exec(
            "ps",
            "-eo",
            "pid=,ppid=,pgid=",
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        try:
            stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=2.0)
        except TimeoutError:
            with contextlib.suppress(ProcessLookupError, OSError):
                proc.kill()
            with contextlib.suppress(Exception):
                await proc.communicate()
            return {}, {}
        if proc.returncode != 0:
            return {}, {}
        for line in stdout.decode("utf-8", errors="replace").splitlines():
            parts = line.split()
            if len(parts) < 3:
                continue
            try:
                pid, ppid, pgid = int(parts[0]), int(parts[1]), int(parts[2])
            except ValueError:
                continue
            pid_to_pgid[pid] = pgid
            children_by_ppid.setdefault(ppid, set()).add(pid)
        return pid_to_pgid, children_by_ppid
    except (OSError, ValueError):
        return {}, {}
    finally:
        if proc is not None:
            transport = getattr(proc, "_transport", None)
            if transport is not None:
                with contextlib.suppress(Exception):
                    transport.close()
