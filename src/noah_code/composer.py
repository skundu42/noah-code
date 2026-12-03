"""Expand composer @mentions into text and NOOA image attachments."""

from __future__ import annotations

import asyncio
import fnmatch
import os
import re
import stat
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from noah_code.permissions import is_secret_path

CLIPBOARD_IMAGE_PREFIX = "noah-clipboard-"

IMAGE_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
}

_MENTION = re.compile(r'(?<![\w/])@(?:"([^"\r\n]+)"|([A-Za-z0-9_./-]+))')
_MAX_INLINE_CHARS = 8_000
_MAX_FILES = 8
_MAX_INDEX_FILES = 50_000
_GIT_INDEX_TIMEOUT_SECONDS = 3.0

# Live @mention completion queries the workspace on every keystroke, so the
# file index is cached per root and refreshed asynchronously off the UI thread.
_SUGGESTION_CACHE_TTL = 5.0
_EXCLUDED_DIRS = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".venv",
        "venv",
        "node_modules",
        "dist",
        "build",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".tox",
        ".nox",
        ".next",
        ".nuxt",
        "target",
        "coverage",
        "htmlcov",
    }
)

MentionKind = Literal["file", "agent", "symbol"]


@dataclass(frozen=True)
class FuzzyMatch:
    """Fuzzy subsequence match score and matched character indices in ``text``."""

    score: float
    indices: tuple[int, ...]


@dataclass(frozen=True)
class WorkspaceSymbol:
    """One workspace symbol candidate returned by a symbol provider callback."""

    name: str
    kind: str = "symbol"
    path: str = ""
    line: int | None = None


@dataclass(frozen=True)
class MentionSuggestion:
    """Structured ``@`` completion candidate for files, agents, or symbols."""

    kind: MentionKind
    insertion: str
    label: str
    description: str
    score: float = 0.0
    matched_indices: tuple[int, ...] = ()
    hint: str = ""


@dataclass(frozen=True)
class WorkspaceIndexSnapshot:
    """Cached workspace file list and git-modified paths for one root."""

    root: Path
    files: tuple[str, ...]
    git_modified: frozenset[str] = frozenset()
    refreshed_at: float = 0.0
    source: Literal["git", "walk"] = "walk"


@dataclass
class ExpandedTurn:
    """User text plus any vision attachments for the next NOOA turn."""

    text: str
    images: list[Any] = field(default_factory=list)
    paths: list[Path] = field(default_factory=list)


_index_cache_lock = threading.Lock()
_index_cache: dict[Path, WorkspaceIndexSnapshot] = {}
_inflight_refreshes: dict[tuple[int, Path], asyncio.Task[WorkspaceIndexSnapshot]] = {}


def clear_workspace_index_cache(workspace: Path | None = None) -> None:
    """Clear cached workspace indices (all roots or a single workspace)."""

    with _index_cache_lock:
        if workspace is None:
            _index_cache.clear()
        else:
            _index_cache.pop(workspace.resolve(), None)


def fuzzy_match(query: str, text: str) -> FuzzyMatch | None:
    """Match ``query`` as a case-insensitive subsequence of ``text``.

    Returns a ``FuzzyMatch(score, indices)`` where ``indices`` are strictly
    increasing character offsets into ``text``, or ``None`` if no subsequence
    exists. Prefers contiguous runs, path/word boundaries, camelCase borders,
    and basename alignments (e.g. ``tapp`` -> ``src/noah_code/ui/textual_app.py``).
    """

    if not query:
        return FuzzyMatch(score=0.0, indices=())
    if not text or len(query) > len(text):
        return None

    q = query.lower()
    t = text.lower()

    # Fast C-level subsequence precheck rejects non-matches immediately.
    pos = 0
    for ch in q:
        pos = t.find(ch, pos)
        if pos == -1:
            return None
        pos += 1

    n = len(q)
    m = len(t)
    basename_start = text.rfind("/") + 1

    # Fallback greedy pass for very long strings to keep worst-case latency tiny.
    if n > 64 or m > 512:
        matched: list[int] = []
        cursor = 0
        score = 0.0
        prev = -2
        for qi, ch in enumerate(q):
            idx = t.find(ch, cursor)
            if idx == -1:
                return None
            matched.append(idx)
            score += 14.0 if idx == prev + 1 else 2.0
            if text[idx] == query[qi]:
                score += 1.5
            if idx >= basename_start:
                score += 4.0
            prev = idx
            cursor = idx + 1
        return FuzzyMatch(score=score - 0.05 * m, indices=tuple(matched))

    char_bonus = [0.0] * m
    for j in range(m):
        bonus = 1.0
        if j == 0:
            bonus += 16.0
        elif j == basename_start and basename_start > 0:
            bonus += 15.0
        else:
            prev_ch = text[j - 1]
            curr_ch = text[j]
            if prev_ch in "/\\_-. :" or (prev_ch.islower() and curr_ch.isupper()):
                bonus += 12.0
        if j >= basename_start:
            bonus += 4.0
        char_bonus[j] = bonus

    neg_inf = float("-inf")
    gap_penalty = 0.35
    prev_dp = [neg_inf] * m
    parents: list[list[int]] = [[-1] * m for _ in range(n)]

    q0 = q[0]
    raw_q0 = query[0]
    for j in range(m):
        if t[j] == q0:
            exact = 1.5 if text[j] == raw_q0 else 0.0
            prev_dp[j] = char_bonus[j] + exact - 0.08 * j

    for i in range(1, n):
        curr_dp = [neg_inf] * m
        q_ch = q[i]
        raw_q_ch = query[i]
        best_gap_val = neg_inf
        best_gap_k = -1
        row_parents = parents[i]

        for j in range(i, m):
            if j >= 2:
                k_prev = j - 2
                prev_score = prev_dp[k_prev]
                if prev_score > neg_inf:
                    adjusted = prev_score + gap_penalty * k_prev
                    if adjusted > best_gap_val:
                        best_gap_val = adjusted
                        best_gap_k = k_prev

            if t[j] != q_ch:
                continue

            best_score = neg_inf
            best_parent = -1

            consec_prev = prev_dp[j - 1]
            if consec_prev > neg_inf:
                best_score = consec_prev + 14.0
                best_parent = j - 1

            if best_gap_k != -1:
                gap_score = best_gap_val - gap_penalty * (j - 1)
                if gap_score > best_score:
                    best_score = gap_score
                    best_parent = best_gap_k

            if best_parent != -1:
                exact = 1.5 if text[j] == raw_q_ch else 0.0
                curr_dp[j] = best_score + char_bonus[j] + exact
                row_parents[j] = best_parent

        prev_dp = curr_dp

    end_idx = -1
    best_final = neg_inf
    for j in range(n - 1, m):
        if prev_dp[j] > best_final:
            best_final = prev_dp[j]
            end_idx = j

    if end_idx == -1:
        return None

    indices = [0] * n
    curr_j = end_idx
    for i in range(n - 1, -1, -1):
        indices[i] = curr_j
        curr_j = parents[i][curr_j]

    score = best_final
    if t == q:
        score += 50.0
    elif t.startswith(q):
        score += 30.0
    if basename_start > 0:
        base_lower = t[basename_start:]
        if base_lower == q:
            score += 40.0
        elif base_lower.startswith(q):
            score += 20.0
    score -= 0.05 * m
    return FuzzyMatch(score=score, indices=tuple(indices))


def _has_git_marker(root: Path) -> bool:
    current = root
    while True:
        if (current / ".git").exists():
            return True
        parent = current.parent
        if parent == current:
            return False
        current = parent


def _is_eligible_workspace_file(root: Path, rel_posix: str) -> bool:
    if not rel_posix:
        return False
    candidate = root / rel_posix
    if is_secret_path(candidate):
        return False
    try:
        st = candidate.lstat()
    except OSError:
        return False
    if stat.S_ISLNK(st.st_mode):
        return _resolve(root, rel_posix) is not None
    return stat.S_ISREG(st.st_mode)


def _parse_git_modified_porcelain_z(payload: bytes) -> frozenset[str]:
    if not payload:
        return frozenset()
    entries = payload.split(b"\x00")
    modified: set[str] = set()
    idx = 0
    while idx < len(entries):
        raw = entries[idx]
        idx += 1
        if len(raw) < 4:
            continue
        status = raw[:2].decode("utf-8", errors="replace")
        path_text = raw[3:].decode("utf-8", errors="surrogateescape")
        if path_text:
            modified.add(path_text.replace("\\", "/"))
        # Renames/copies emit an extra NUL-separated original path token.
        if ("R" in status or "C" in status) and idx < len(entries):
            idx += 1
    return frozenset(modified)


def _scan_workspace_git(root: Path) -> tuple[tuple[str, ...], frozenset[str]] | None:
    if not _has_git_marker(root):
        return None
    try:
        ls_proc = subprocess.run(
            ["git", "-C", str(root), "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
            capture_output=True,
            timeout=_GIT_INDEX_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None

    if ls_proc.returncode != 0:
        return None

    raw_paths = ls_proc.stdout.split(b"\x00")
    seen: set[str] = set()
    files: list[str] = []
    for raw in raw_paths:
        if not raw:
            continue
        rel = raw.decode("utf-8", errors="surrogateescape").replace("\\", "/")
        if rel in seen:
            continue
        if not _is_eligible_workspace_file(root, rel):
            continue
        seen.add(rel)
        files.append(rel)
        if len(files) >= _MAX_INDEX_FILES:
            break
    files.sort()

    git_modified: frozenset[str] = frozenset()
    try:
        status_proc = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain=v1", "-z", "--untracked-files=all"],
            capture_output=True,
            timeout=_GIT_INDEX_TIMEOUT_SECONDS,
            check=False,
        )
        if status_proc.returncode == 0:
            git_modified = _parse_git_modified_porcelain_z(status_proc.stdout)
    except (OSError, subprocess.SubprocessError):
        git_modified = frozenset()

    return tuple(files), git_modified


@dataclass(frozen=True)
class _GitIgnoreRule:
    pattern: str
    negated: bool
    dir_only: bool
    anchored: bool


def _load_gitignore_rules(root: Path) -> tuple[_GitIgnoreRule, ...]:
    gitignore = root / ".gitignore"
    try:
        if not gitignore.is_file():
            return ()
        lines = gitignore.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ()

    rules: list[_GitIgnoreRule] = []
    for raw_line in lines:
        line = raw_line.rstrip("\r\n")
        if not line or line.startswith("#"):
            continue
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        negated = line.startswith("!")
        if negated:
            line = line[1:]
        if not line:
            continue
        dir_only = line.endswith("/")
        if dir_only:
            line = line.rstrip("/")
        if not line:
            continue
        anchored = line.startswith("/") or "/" in line
        pattern = line.lstrip("/")
        rules.append(
            _GitIgnoreRule(
                pattern=pattern,
                negated=negated,
                dir_only=dir_only,
                anchored=anchored,
            )
        )
    return tuple(rules)


def _matches_gitignore_rule(rule: _GitIgnoreRule, rel_posix: str, name: str, *, is_dir: bool) -> bool:
    if rule.dir_only and not is_dir:
        # Also ignore children inside an ignored directory prefix.
        prefix = rule.pattern.rstrip("/")
        if "/" in prefix:
            return rel_posix.startswith(f"{prefix}/")
        return any(fnmatch.fnmatch(part, prefix) for part in rel_posix.split("/")[:-1])

    if rule.anchored:
        if fnmatch.fnmatch(rel_posix, rule.pattern):
            return True
        return is_dir and fnmatch.fnmatch(f"{rel_posix}/", f"{rule.pattern}/")

    if fnmatch.fnmatch(name, rule.pattern) or fnmatch.fnmatch(rel_posix, rule.pattern):
        return True
    return rule.pattern.startswith("**/") and fnmatch.fnmatch(rel_posix, rule.pattern[3:])


def _is_gitignored(
    rules: tuple[_GitIgnoreRule, ...],
    rel_posix: str,
    name: str,
    *,
    is_dir: bool,
) -> bool:
    if not rules:
        return False
    ignored = False
    for rule in rules:
        if _matches_gitignore_rule(rule, rel_posix, name, is_dir=is_dir):
            ignored = not rule.negated
    return ignored


def _walk_workspace_files_fast(root: Path) -> tuple[str, ...]:
    """Fast pruned ``os.scandir`` fallback when outside a git repository.

    Respects ``.gitignore`` and prunes common cache/vendor trees while keeping
    useful dot-directories such as ``.github/``, ``.noah-code/``, and
    ``.claude/`` discoverable. Never invokes ``os.walk``.
    """

    rules = _load_gitignore_rules(root)
    files: list[str] = []
    stack: list[tuple[Path, str]] = [(root, "")]

    while stack and len(files) < _MAX_INDEX_FILES:
        current_dir, rel_prefix = stack.pop()
        try:
            with os.scandir(current_dir) as entries:
                dir_entries = sorted(entries, key=lambda entry: entry.name)
        except OSError:
            continue

        subdirs: list[tuple[Path, str]] = []
        for entry in dir_entries:
            name = entry.name
            rel_posix = f"{rel_prefix}/{name}" if rel_prefix else name
            try:
                is_symlink = entry.is_symlink()
                is_dir = entry.is_dir(follow_symlinks=False)
            except OSError:
                continue

            if is_dir:
                if name in _EXCLUDED_DIRS:
                    continue
                if _is_gitignored(rules, rel_posix, name, is_dir=True):
                    continue
                subdirs.append((Path(entry.path), rel_posix))
                continue

            if _is_gitignored(rules, rel_posix, name, is_dir=False):
                continue

            entry_path = Path(entry.path)
            if is_secret_path(entry_path):
                continue

            if is_symlink:
                if _resolve(root, rel_posix) is None:
                    continue
            else:
                try:
                    if not entry.is_file(follow_symlinks=False):
                        continue
                except OSError:
                    continue

            files.append(rel_posix)
            if len(files) >= _MAX_INDEX_FILES:
                break

        for subdir in reversed(subdirs):
            stack.append(subdir)

    files.sort()
    return tuple(files)


def _scan_workspace_index(root: Path) -> WorkspaceIndexSnapshot:
    now = time.monotonic()
    git_result = _scan_workspace_git(root)
    if git_result is not None:
        files, git_modified = git_result
        return WorkspaceIndexSnapshot(
            root=root,
            files=files,
            git_modified=git_modified,
            refreshed_at=now,
            source="git",
        )
    files = _walk_workspace_files_fast(root)
    return WorkspaceIndexSnapshot(
        root=root,
        files=files,
        git_modified=frozenset(),
        refreshed_at=now,
        source="walk",
    )


def get_cached_workspace_index(workspace: Path) -> WorkspaceIndexSnapshot | None:
    """Return the cached workspace index immediately without touching disk."""

    root = workspace.resolve()
    with _index_cache_lock:
        return _index_cache.get(root)


def is_workspace_index_stale(workspace: Path) -> bool:
    """Return True if the cached workspace index is missing or past TTL."""

    cached = get_cached_workspace_index(workspace)
    if cached is None:
        return True
    return (time.monotonic() - cached.refreshed_at) >= _SUGGESTION_CACHE_TTL


async def refresh_workspace_index_async(
    workspace: Path,
    *,
    force: bool = False,
) -> WorkspaceIndexSnapshot:
    """Refresh the workspace file index off the UI thread via ``asyncio.to_thread``."""

    root = workspace.resolve()
    now = time.monotonic()
    if not force:
        cached = get_cached_workspace_index(root)
        if cached is not None and (now - cached.refreshed_at) < _SUGGESTION_CACHE_TTL:
            return cached

    loop = asyncio.get_running_loop()
    inflight_key = (id(loop), root)
    existing = _inflight_refreshes.get(inflight_key)
    if existing is not None and not existing.done():
        return await existing

    async def _run() -> WorkspaceIndexSnapshot:
        snapshot = await asyncio.to_thread(_scan_workspace_index, root)
        with _index_cache_lock:
            _index_cache[root] = snapshot
        return snapshot

    def _cleanup(_done: asyncio.Task[WorkspaceIndexSnapshot]) -> None:
        _inflight_refreshes.pop(inflight_key, None)

    task: asyncio.Task[WorkspaceIndexSnapshot] = loop.create_task(_run())
    _inflight_refreshes[inflight_key] = task
    task.add_done_callback(_cleanup)
    return await task


def schedule_workspace_index_refresh(
    workspace: Path,
    *,
    force: bool = False,
    on_ready: Callable[[WorkspaceIndexSnapshot], None] | None = None,
) -> asyncio.Task[WorkspaceIndexSnapshot] | None:
    """Schedule a non-blocking background refresh on the active event loop."""

    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return None

    task = loop.create_task(refresh_workspace_index_async(workspace, force=force))
    if on_ready is not None:

        def _notify(done: asyncio.Task[WorkspaceIndexSnapshot]) -> None:
            if done.cancelled():
                return
            try:
                snapshot = done.result()
            except Exception:  # noqa: BLE001
                return
            on_ready(snapshot)

        task.add_done_callback(_notify)
    return task


def _workspace_index_sync(root: Path) -> WorkspaceIndexSnapshot:
    now = time.monotonic()
    with _index_cache_lock:
        cached = _index_cache.get(root)
        if cached is not None and (now - cached.refreshed_at) < _SUGGESTION_CACHE_TTL:
            return cached
    snapshot = _scan_workspace_index(root)
    with _index_cache_lock:
        _index_cache[root] = snapshot
    return snapshot


def _shift_indices(indices: tuple[int, ...], offset: int) -> tuple[int, ...]:
    if not indices or offset == 0:
        return indices
    return tuple(idx + offset for idx in indices)


def _normalize_agent_entry(item: str | tuple[str, str]) -> tuple[str, str]:
    if isinstance(item, tuple):
        return item[0].strip().lstrip("@"), item[1].strip()
    return item.strip().lstrip("@"), "Delegate to agent"


def _normalize_symbol_entry(item: WorkspaceSymbol | tuple[str, str] | str) -> WorkspaceSymbol:
    if isinstance(item, WorkspaceSymbol):
        return item
    if isinstance(item, tuple):
        name, detail = item[0].strip(), item[1].strip()
        return WorkspaceSymbol(name=name, kind=detail or "symbol")
    return WorkspaceSymbol(name=str(item).strip(), kind="symbol")


def _insertion_prefix_offset(insertion: str, target: str) -> int:
    idx = insertion.find(target)
    return idx if idx >= 0 else 0


def ranked_mention_suggestions(
    workspace: Path,
    prefix: str,
    *,
    limit: int = 8,
    agents: Sequence[str | tuple[str, str]] | None = None,
    symbol_provider: Callable[[str], Sequence[WorkspaceSymbol | tuple[str, str] | str]] | None = None,
    recent_files: Sequence[str] | None = None,
    git_modified: Collection[str] | None = None,
    non_blocking: bool = False,
) -> list[MentionSuggestion]:
    """Return ranked ``@`` suggestions for files, agents, and ``@sym:`` symbols.

    When ``non_blocking=True``, returns immediately from the warm cache (and
    schedules an async background refresh when stale) with zero blocking I/O on
    the UI thread.
    """

    raw = prefix.strip()
    if not raw.startswith("@") or limit <= 0:
        return []

    body = raw[1:].removeprefix('"')
    lowered = body.lower()

    # 1. Workspace symbol mode: @sym:<query> or @symbol:<query>
    if lowered.startswith(("sym:", "symbol:")):
        colon_idx = body.find(":")
        sym_prefix = body[: colon_idx + 1]
        sym_query = body[colon_idx + 1 :].strip()
        if symbol_provider is None:
            return []
        try:
            raw_symbols = list(symbol_provider(sym_query))
        except Exception:  # noqa: BLE001
            return []
        scored_symbols: list[MentionSuggestion] = []
        seen_symbols: set[tuple[str, str, int | None]] = set()
        for entry in raw_symbols:
            sym = _normalize_symbol_entry(entry)
            if not sym.name:
                continue
            dedupe_key = (sym.name, sym.path, sym.line)
            if dedupe_key in seen_symbols:
                continue
            seen_symbols.add(dedupe_key)
            match = fuzzy_match(sym_query, sym.name)
            if match is None:
                continue
            insertion = (
                f"@{sym_prefix}{sym.name}"
                if re.fullmatch(r"[A-Za-z0-9_.:/-]+", sym.name)
                else f'@{sym_prefix}"{sym.name}"'
            )
            offset = _insertion_prefix_offset(insertion, sym.name)
            location = (
                f"{sym.path}:{sym.line}"
                if sym.path and sym.line is not None
                else sym.path
            )
            description = f"{sym.kind} · {location}" if location else sym.kind
            scored_symbols.append(
                MentionSuggestion(
                    kind="symbol",
                    insertion=insertion,
                    label=sym.name,
                    description=description,
                    score=match.score,
                    matched_indices=_shift_indices(match.indices, offset),
                    hint=location or sym.kind,
                )
            )
        scored_symbols.sort(key=lambda item: (-item.score, item.label.lower()))
        return scored_symbols[:limit]

    query = body.removeprefix("./")
    root = workspace.resolve()

    if non_blocking:
        snapshot = get_cached_workspace_index(root)
        if snapshot is None or (time.monotonic() - snapshot.refreshed_at) >= _SUGGESTION_CACHE_TTL:
            schedule_workspace_index_refresh(root)
        files = snapshot.files if snapshot is not None else ()
        cached_modified = snapshot.git_modified if snapshot is not None else frozenset()
    else:
        snapshot = _workspace_index_sync(root)
        files = snapshot.files
        cached_modified = snapshot.git_modified

    modified_set: set[str] = set(cached_modified)
    if git_modified:
        for path_str in git_modified:
            modified_set.add(path_str.replace("\\", "/").removeprefix("./"))

    recent_ranks: dict[str, int] = {}
    if recent_files:
        for idx, path_str in enumerate(recent_files):
            norm = path_str.replace("\\", "/").removeprefix("./")
            if norm and norm not in recent_ranks:
                recent_ranks[norm] = idx

    candidates: list[MentionSuggestion] = []

    # 2. Agent mentions (only when query does not look like a path containing "/")
    if agents and "/" not in query:
        seen_agents: set[str] = set()
        for raw_agent in agents:
            agent_name, agent_desc = _normalize_agent_entry(raw_agent)
            if not agent_name or agent_name.lower() in seen_agents:
                continue
            seen_agents.add(agent_name.lower())
            match = fuzzy_match(query, agent_name)
            if match is None:
                continue
            insertion = f"@{agent_name}"
            agent_score = match.score + (16.0 if query else 12.0)
            candidates.append(
                MentionSuggestion(
                    kind="agent",
                    insertion=insertion,
                    label=agent_name,
                    description=agent_desc or "Delegate to agent",
                    score=agent_score,
                    matched_indices=_shift_indices(match.indices, 1),
                    hint="agent",
                )
            )

    # 3. Workspace file mentions
    for rel in files:
        match = fuzzy_match(query, rel)
        if match is None:
            continue

        score = match.score
        basename = rel.rsplit("/", 1)[-1]
        if query and "/" not in query:
            base_match = fuzzy_match(query, basename)
            if base_match is not None:
                score += 18.0

        is_mod = rel in modified_set
        recency_rank = recent_ranks.get(rel)
        if is_mod:
            score += 22.0
        if recency_rank is not None:
            score += max(10.0, 26.0 - recency_rank * 2.0)

        hint_parts: list[str] = []
        if is_mod:
            hint_parts.append("modified")
        if recency_rank is not None:
            hint_parts.append("recent")
        hint = " · ".join(hint_parts)
        description = f"Attach workspace file · {hint}" if hint else "Attach workspace file"

        insertion = mention_text(rel)
        offset = _insertion_prefix_offset(insertion, rel)
        candidates.append(
            MentionSuggestion(
                kind="file",
                insertion=insertion,
                label=rel,
                description=description,
                score=score,
                matched_indices=_shift_indices(match.indices, offset),
                hint=hint,
            )
        )

    candidates.sort(key=lambda item: (-item.score, item.label.lower()))
    return candidates[:limit]


async def mention_suggestions_async(
    workspace: Path,
    prefix: str,
    *,
    limit: int = 8,
    agents: Sequence[str | tuple[str, str]] | None = None,
    symbol_provider: Callable[[str], Sequence[WorkspaceSymbol | tuple[str, str] | str]] | None = None,
    recent_files: Sequence[str] | None = None,
    git_modified: Collection[str] | None = None,
) -> list[MentionSuggestion]:
    """Async helper that ensures a fresh workspace index off the UI thread."""

    if is_workspace_index_stale(workspace):
        await refresh_workspace_index_async(workspace)
    return ranked_mention_suggestions(
        workspace,
        prefix,
        limit=limit,
        agents=agents,
        symbol_provider=symbol_provider,
        recent_files=recent_files,
        git_modified=git_modified,
        non_blocking=True,
    )


def mention_suggestions(
    workspace: Path,
    prefix: str,
    *,
    limit: int = 8,
    recent_files: Sequence[str] | None = None,
    git_modified: Collection[str] | None = None,
    non_blocking: bool = False,
) -> list[str]:
    """Return workspace-relative paths matching a live ``@`` prefix."""

    matches = ranked_mention_suggestions(
        workspace,
        prefix,
        limit=limit,
        recent_files=recent_files,
        git_modified=git_modified,
        non_blocking=non_blocking,
    )
    return [item.label for item in matches if item.kind == "file"]


def mention_text(path: str) -> str:
    """Quote workspace paths that contain spaces or non-ASCII characters."""

    return f"@{path}" if re.fullmatch(r"[A-Za-z0-9_./-]+", path) else f'@"{path}"'


def validate_attachment(
    raw: str | Path,
    workspace: Path,
    *,
    engine: Any | None = None,
    max_file_bytes: int = 512_000,
) -> Path:
    """Validate one explicit ``/attach`` path against workspace and secret rules."""

    root = workspace.resolve()
    resolved = _resolve(root, str(raw))
    if resolved is None:
        raise ValueError(f"cannot attach path outside workspace, secret, or missing: {raw}")
    relative = _display(root, resolved)
    if engine is not None:
        decision = engine.decide("read", relative, tool="attach")
        if not decision.allowed:
            raise PermissionError(f"attachment denied for {relative}: {decision.reason}")
    try:
        stat_result = resolved.stat()
    except OSError as exc:
        raise ValueError(f"cannot read attachment {relative}: {exc}") from exc
    if resolved.suffix.lower() in IMAGE_TYPES and stat_result.st_size > max_file_bytes:
        raise ValueError(
            f"image attachment {relative} exceeds max_file_bytes ({stat_result.st_size} > {max_file_bytes})"
        )
    return resolved


def expand_turn(
    text: str,
    workspace: Path,
    *,
    attach_paths: list[Path] | None = None,
    engine: Any | None = None,
    max_file_bytes: int = 512_000,
) -> ExpandedTurn:
    """Inline ``@path`` text files and attach mentioned images via ``nooa.Image``."""

    root = workspace.resolve()
    mentioned = [match.group(1) or match.group(2) for match in _MENTION.finditer(text)]
    extras = [Path(path) for path in attach_paths or []]
    sections: list[str] = []
    images: list[Any] = []
    paths: list[Path] = []
    seen: set[str] = set()

    for raw in [*mentioned, *[str(path) for path in extras]]:
        if len(paths) >= _MAX_FILES:
            break
        resolved = _resolve(root, raw)
        if resolved is None:
            continue
        key = str(resolved)
        if key in seen:
            continue
        relative = _display(root, resolved)
        if engine is not None and not engine.decide("read", relative, tool="attach").allowed:
            continue
        suffix = resolved.suffix.lower()
        if suffix in IMAGE_TYPES:
            try:
                size = resolved.stat().st_size
                if size > max_file_bytes:
                    seen.add(key)
                    sections.append(
                        f"Skipped image `{relative}` (exceeds max_file_bytes={max_file_bytes})."
                    )
                    continue
                from nooa.media import Image

                images.append(Image.from_file(resolved))
            except OSError:
                continue
            seen.add(key)
            paths.append(resolved)
            sections.append(f"Attached image `{relative}`. Call `show(image)` on pending media.")
            continue
        try:
            with resolved.open(encoding="utf-8", errors="replace") as handle:
                body = handle.read(_MAX_INLINE_CHARS + 1)
        except OSError:
            continue
        seen.add(key)
        paths.append(resolved)
        if len(body) > _MAX_INLINE_CHARS:
            body = body[:_MAX_INLINE_CHARS] + "\n...(truncated)..."
        sections.append(f"### {relative}\n```\n{body}\n```")

    if not sections:
        return ExpandedTurn(text=text)
    notice = "Attached files from @mentions:\n\n" + "\n\n".join(sections)
    return ExpandedTurn(text=f"{text.rstrip()}\n\n{notice}", images=images, paths=paths)


def _is_clipboard_temp_image(candidate: Path, resolved: Path) -> bool:
    """Allow only 0600 current-user clipboard image tempfiles in system temp."""

    if not candidate.is_absolute() or ".." in candidate.parts:
        return False
    if candidate.name != resolved.name or not resolved.name.startswith(CLIPBOARD_IMAGE_PREFIX):
        return False
    if resolved.suffix.lower() not in IMAGE_TYPES:
        return False
    try:
        temp_root = Path(tempfile.gettempdir()).resolve()
        if resolved.parent != temp_root or candidate.parent.resolve() != temp_root:
            return False
        leaf_stat = candidate.lstat()
    except OSError:
        return False
    if not stat.S_ISREG(leaf_stat.st_mode):
        return False
    if os.name != "nt" and (leaf_stat.st_mode & 0o777) != 0o600:
        return False
    return not (hasattr(os, "getuid") and leaf_stat.st_uid != os.getuid())


def _resolve(root: Path, raw: str) -> Path | None:
    candidate = Path(raw).expanduser()
    try:
        path = (candidate if candidate.is_absolute() else root / candidate).resolve()
    except (OSError, RuntimeError, ValueError):
        return None
    try:
        path.relative_to(root)
    except ValueError:
        if not _is_clipboard_temp_image(candidate, path):
            return None
    if not path.is_file() or is_secret_path(candidate) or is_secret_path(path):
        return None
    return path


def _display(root: Path, path: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.name
