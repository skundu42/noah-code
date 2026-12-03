"""Unified-diff and Codex patch parsing with atomic application via ``apply_patch``.

Models fine-tuned on ``apply_patch``/unified-diff formats emit patches as
text (either standard git/unified ``---``/``+++``/``@@`` diffs or OpenAI/Codex
``*** Begin Patch`` / ``*** Update File:`` / ``*** Add File:`` /
``*** Delete File:`` blocks). Parsing is pure (string in, structured changes
out, no filesystem access); materializing compares against current file
content with whitespace-tolerant recovery and strict ambiguity guards; applying
routes through :meth:`WorkspaceTools.apply_patch` so diffs inherit
authorization, TOCTOU re-verification, journaling, and rollback.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_HUNK_HEADER = re.compile(r"^@@+ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@+(?: ?(.*))?$")
_NO_EOL = "\\ No newline at end of file"
_CODEX_BEGIN = "*** Begin Patch"
_CODEX_END = "*** End Patch"
_CODEX_ADD = "*** Add File: "
_CODEX_DELETE = "*** Delete File: "
_CODEX_UPDATE = "*** Update File: "
_CODEX_MOVE = "*** Move to: "
_CODEX_EOF = "*** End of File"
_METADATA_PREFIXES = (
    "index ",
    "old mode ",
    "new mode ",
    "new file mode ",
    "deleted file mode ",
    "similarity index ",
    "dissimilarity index ",
    "rename from ",
    "rename to ",
    "copy from ",
    "copy to ",
    "Binary files ",
    "GIT binary patch",
)


@dataclass
class Hunk:
    """One ``@@`` hunk; line bodies carry no trailing newlines."""

    old_start: int  # 1-indexed, or 0 when unspecified (Codex bare @@ hunks)
    entries: list[str] = field(default_factory=list)
    old_count: int | None = None
    new_count: int | None = None
    old_no_eol: bool = False
    new_no_eol: bool = False
    context_anchor: str | None = None
    eof: bool = False
    has_line_hint: bool = True

    @property
    def before(self) -> list[str]:
        return [entry[1:] for entry in self.entries if entry[0] in {" ", "-"}]

    @property
    def after(self) -> list[str]:
        return [entry[1:] for entry in self.entries if entry[0] in {" ", "+"}]


@dataclass(frozen=True)
class FileDiff:
    """One file's section of a unified diff or Codex patch."""

    path: str
    is_create: bool
    is_delete: bool
    hunks: list[Hunk]
    old_no_eol: bool = False
    new_no_eol: bool = False
    move_to: str | None = None


@dataclass(frozen=True)
class DiffChange:
    """Materialized preimage/postimage ready for ``apply_patch``."""

    path: str
    old: str | None
    new: str | None
    operation: str  # add | update | delete
    move_to: str | None = None


def _strip_prefix(raw: str) -> str:
    path = raw.split("\t", 1)[0].strip()
    if path.startswith('"') and path.endswith('"'):
        path = path[1:-1]
    parts = path.split("/", 1)
    if len(parts) == 2 and parts[0] in {"a", "b"}:
        return parts[1]
    return path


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


def _reindent_block(
    matched_lines: list[str],
    before_lines: list[str],
    after_lines: list[str],
) -> list[str]:
    target_indent = _common_indent(matched_lines)
    old_indent = _common_indent(before_lines)
    if target_indent == old_indent:
        return list(after_lines)
    after_base = _common_indent(after_lines)
    reindented: list[str] = []
    for line in after_lines:
        if not line.strip():
            reindented.append("")
            continue
        if old_indent and line.startswith(old_indent):
            rel = line[len(old_indent) :]
        elif not old_indent:
            rel = line
        elif after_base and line.startswith(after_base):
            rel = line[len(after_base) :]
        else:
            rel = line.lstrip(" \t")
        reindented.append(target_indent + rel)
    return reindented


def _format_candidate_lines(body: list[str], starts: list[int], span: int) -> str:
    items: list[str] = []
    for start in starts[:5]:
        snippet = body[start].strip() if 0 <= start < len(body) else ""
        if len(snippet) > 80:
            snippet = snippet[:79] + "…"
        end_line = start + span
        loc = f"L{start + 1}" if span <= 1 else f"L{start + 1}-{end_line}"
        items.append(f"  - {loc}: {snippet!r}")
    if len(starts) > 5:
        items.append(f"  - ... and {len(starts) - 5} more")
    return "\n".join(items)


def _is_codex_patch(text: str) -> bool:
    for line in text.replace("\r\n", "\n").split("\n"):
        stripped = line.strip()
        if not stripped:
            continue
        return stripped == _CODEX_BEGIN
    return False


def parse_codex_patch(patch_text: str) -> list[FileDiff]:
    """Parse an OpenAI/Codex ``*** Begin Patch`` document into :class:`FileDiff` sections."""

    text = patch_text.replace("\r\n", "\n")
    lines = text.split("\n")
    total = len(lines)
    index = 0
    while index < total and not lines[index].strip():
        index += 1
    if index >= total or lines[index].strip() != _CODEX_BEGIN:
        raise ValueError("Codex patch must begin with '*** Begin Patch'")
    index += 1

    files: list[FileDiff] = []
    saw_end = False

    def _is_directive(line: str) -> bool:
        return (
            line.strip() == _CODEX_END
            or line.startswith(_CODEX_ADD)
            or line.startswith(_CODEX_DELETE)
            or line.startswith(_CODEX_UPDATE)
        )

    while index < total:
        line = lines[index]
        stripped = line.strip()
        if not stripped:
            index += 1
            continue
        if stripped == _CODEX_END:
            saw_end = True
            index += 1
            break
        if line.startswith(_CODEX_ADD):
            path = line[len(_CODEX_ADD) :].strip()
            if not path:
                raise ValueError("Codex Add File directive lacks a file path")
            index += 1
            entries: list[str] = []
            while index < total and not _is_directive(lines[index]):
                entry = lines[index]
                if entry.startswith("+"):
                    entries.append(entry)
                elif entry == "":
                    # Trailing blank line before next directive or end.
                    if index + 1 < total and _is_directive(lines[index + 1]):
                        index += 1
                        break
                    raise ValueError(
                        f"Codex Add File lines must start with '+' in {path}"
                    )
                else:
                    raise ValueError(
                        f"Codex Add File lines must start with '+' in {path}, got: {entry[:80]!r}"
                    )
                index += 1
            hunks = [Hunk(old_start=0, entries=entries, has_line_hint=False)] if entries else []
            files.append(FileDiff(path=path, is_create=True, is_delete=False, hunks=hunks))
            continue

        if line.startswith(_CODEX_DELETE):
            path = line[len(_CODEX_DELETE) :].strip()
            if not path:
                raise ValueError("Codex Delete File directive lacks a file path")
            index += 1
            files.append(FileDiff(path=path, is_create=False, is_delete=True, hunks=[]))
            continue

        if line.startswith(_CODEX_UPDATE):
            path = line[len(_CODEX_UPDATE) :].strip()
            if not path:
                raise ValueError("Codex Update File directive lacks a file path")
            index += 1
            move_to: str | None = None
            if index < total and lines[index].startswith(_CODEX_MOVE):
                move_to = lines[index][len(_CODEX_MOVE) :].strip()
                if not move_to:
                    raise ValueError(f"Codex Move to directive lacks a target path for {path}")
                index += 1

            hunks = []
            while index < total and not _is_directive(lines[index]):
                entry = lines[index]
                if entry.strip() == _CODEX_EOF:
                    if not hunks:
                        raise ValueError(f"unexpected '{_CODEX_EOF}' before any hunk in {path}")
                    hunks[-1].eof = True
                    index += 1
                    continue
                if entry.startswith("@@"):
                    std = _HUNK_HEADER.match(entry)
                    if std is not None:
                        old_start = int(std.group(1))
                        old_count = (
                            int(std.group(2))
                            if std.group(2) is not None
                            else (1 if old_start > 0 else 0)
                        )
                        new_start = int(std.group(3))
                        new_count = (
                            int(std.group(4))
                            if std.group(4) is not None
                            else (1 if new_start > 0 else 0)
                        )
                        anchor = (std.group(5) or "").strip() or None
                        hunks.append(
                            Hunk(
                                old_start=old_start,
                                old_count=old_count,
                                new_count=new_count,
                                context_anchor=anchor,
                                has_line_hint=True,
                            )
                        )
                    else:
                        anchor_text = entry[2:].strip()
                        if anchor_text.endswith("@@"):
                            anchor_text = anchor_text[:-2].strip()
                        hunks.append(
                            Hunk(
                                old_start=0,
                                context_anchor=anchor_text or None,
                                has_line_hint=False,
                            )
                        )
                    index += 1
                    continue
                if entry.startswith(_NO_EOL):
                    if hunks and hunks[-1].entries:
                        prev = hunks[-1].entries[-1][0]
                        if prev in {" ", "-"}:
                            hunks[-1].old_no_eol = True
                        if prev in {" ", "+"}:
                            hunks[-1].new_no_eol = True
                    index += 1
                    continue
                if entry == "":
                    # Blank line between files/directives vs empty context line inside hunk.
                    next_line = lines[index + 1] if index + 1 < total else ""
                    if (
                        not hunks
                        or _is_directive(next_line)
                        or next_line.startswith("@@")
                        or next_line.strip() == _CODEX_EOF
                    ):
                        index += 1
                        continue
                    hunks[-1].entries.append(" ")
                    index += 1
                    continue
                if entry[0] in {" ", "+", "-"}:
                    if not hunks:
                        hunks.append(Hunk(old_start=0, has_line_hint=False))
                    hunks[-1].entries.append(entry)
                    index += 1
                    continue
                raise ValueError(
                    f"unexpected line inside Codex Update File for {path}: {entry[:80]!r}"
                )

            if not hunks and move_to is None:
                raise ValueError(f"no hunks found for {path}")
            files.append(
                FileDiff(
                    path=path,
                    is_create=False,
                    is_delete=False,
                    hunks=hunks,
                    old_no_eol=hunks[-1].old_no_eol if hunks else False,
                    new_no_eol=hunks[-1].new_no_eol if hunks else False,
                    move_to=move_to,
                )
            )
            continue

        raise ValueError(f"unexpected Codex patch directive: {line[:80]!r}")

    if not saw_end:
        raise ValueError("Codex patch must end with '*** End Patch'")
    if not files:
        raise ValueError("no file sections found in patch")
    return files


def parse_patch(patch_text: str) -> list[FileDiff]:
    """Parse either an OpenAI/Codex patch or a standard unified diff."""

    if _is_codex_patch(patch_text):
        return parse_codex_patch(patch_text)
    return parse_unified_diff(patch_text)


def parse_unified_diff(diff_text: str) -> list[FileDiff]:
    """Parse a unified diff (or Codex ``*** Begin Patch``) into :class:`FileDiff` sections."""

    if _is_codex_patch(diff_text):
        return parse_codex_patch(diff_text)

    text = diff_text.replace("\r\n", "\n")
    lines = text.split("\n")
    while lines and lines[-1] == "":
        lines.pop()

    files: list[FileDiff] = []
    index = 0
    total = len(lines)
    while index < total:
        line = lines[index]
        if not line.strip():
            index += 1
            continue
        if line.startswith("diff --git ") or line.startswith(_METADATA_PREFIXES):
            index += 1
            continue
        if not line.startswith("--- "):
            raise ValueError(
                f"expected '--- ' file header, got: {line[:80]!r}"
            )
        if index + 1 >= total or not lines[index + 1].startswith("+++ "):
            raise ValueError("unified diff requires matching '+++ ' after '--- ' header")
        old_raw = line[4:]
        new_raw = lines[index + 1][4:]
        index += 2

        old_path = _strip_prefix(old_raw)
        new_path = _strip_prefix(new_raw)
        is_create = old_path == "/dev/null"
        is_delete = new_path == "/dev/null"
        target = new_path if not is_delete else old_path
        if target in {"", "/dev/null"}:
            raise ValueError("diff header lacks a usable file path")

        hunks: list[Hunk] = []
        seen_old = 0
        seen_new = 0
        while index < total:
            entry = lines[index]
            header = _HUNK_HEADER.match(entry)
            if header is not None:
                old_start = int(header.group(1))
                old_count = (
                    int(header.group(2))
                    if header.group(2) is not None
                    else (1 if old_start > 0 else 0)
                )
                new_start = int(header.group(3))
                new_count = (
                    int(header.group(4))
                    if header.group(4) is not None
                    else (1 if new_start > 0 else 0)
                )
                anchor = (header.group(5) or "").strip() or None
                hunks.append(
                    Hunk(
                        old_start=old_start,
                        old_count=old_count,
                        new_count=new_count,
                        context_anchor=anchor,
                        has_line_hint=True,
                    )
                )
                seen_old = 0
                seen_new = 0
                index += 1
                continue
            if entry.startswith("@@"):
                raise ValueError(f"malformed hunk header: {entry[:80]!r}")
            if entry.startswith(_NO_EOL):
                if hunks and hunks[-1].entries:
                    previous = hunks[-1].entries[-1][0]
                    if previous in {" ", "-"}:
                        hunks[-1].old_no_eol = True
                    if previous in {" ", "+"}:
                        hunks[-1].new_no_eol = True
                index += 1
                continue
            if entry == "":
                current_hunk = hunks[-1] if hunks else None
                next_line = lines[index + 1] if index + 1 < total else ""
                separator_ahead = next_line.startswith("diff --git ") or (
                    next_line.startswith("--- ")
                    and index + 2 < total
                    and lines[index + 2].startswith("+++ ")
                )
                if _HUNK_HEADER.match(next_line):
                    index += 1
                    continue
                needs_context = (
                    current_hunk is not None
                    and current_hunk.old_count is not None
                    and current_hunk.new_count is not None
                    and seen_old < current_hunk.old_count
                    and seen_new < current_hunk.new_count
                    and not separator_ahead
                )
                if not needs_context:
                    break
                entry = " "
            # A '-x' line that is immediately followed by '+++' is the next
            # file's header, not a removal (standard unified-diff heuristic).
            if (
                entry.startswith("--- ")
                and index + 1 < total
                and lines[index + 1].startswith("+++ ")
            ):
                break
            if hunks and entry[0] in {" ", "+", "-"}:
                hunks[-1].entries.append(entry)
                if entry[0] in {" ", "-"}:
                    seen_old += 1
                if entry[0] in {" ", "+"}:
                    seen_new += 1
                index += 1
                continue
            break

        if not hunks and not (is_create or is_delete):
            raise ValueError(f"no hunks found for {target}")
        files.append(
            FileDiff(
                path=target,
                is_create=is_create,
                is_delete=is_delete,
                hunks=hunks,
                old_no_eol=hunks[-1].old_no_eol if hunks else False,
                new_no_eol=hunks[-1].new_no_eol if hunks else False,
            )
        )
    if not files:
        raise ValueError("no file sections found in diff")
    return files


def _split_body(text: str) -> tuple[list[str], bool]:
    """Return (line-bodies without EOLs, ends_with_newline)."""

    if text == "":
        return [], False
    if text.endswith("\n"):
        return text[:-1].split("\n"), True
    return text.split("\n"), False


def _find_anchor_line(body: list[str], anchor: str, start: int = 0) -> int | None:
    target = anchor.strip()
    if not target:
        return None
    for idx in range(max(start, 0), len(body)):
        if body[idx].strip() == target:
            return idx
    for idx in range(max(start, 0), len(body)):
        if target in body[idx]:
            return idx
    if start > 0:
        for idx in range(0, min(start, len(body))):
            if body[idx].strip() == target:
                return idx
        for idx in range(0, min(start, len(body))):
            if target in body[idx]:
                return idx
    return None


def _locate_with_mode(
    body: list[str],
    block: list[str],
    hint: int,
    *,
    has_line_hint: bool = True,
    context_anchor: str | None = None,
    eof: bool = False,
    min_start: int = 0,
) -> tuple[int, str]:
    """Find ``block`` in ``body`` with whitespace-tolerant recovery and ambiguity guard.

    Returns ``(start_index, match_mode)`` where ``match_mode`` is one of
    ``"exact"``, ``"rstrip"``, ``"indent"``, or ``"strip"``.
    """

    span = len(block)
    if span == 0:
        if eof:
            return len(body), "exact"
        if context_anchor:
            insert_anchor = _find_anchor_line(body, context_anchor, start=min_start)
            if insert_anchor is not None:
                return insert_anchor + 1, "exact"
        return min(max(hint, 0), len(body)), "exact"

    max_start = len(body) - span
    if max_start < 0:
        preview = " ".join(block[:2])[:60]
        raise ValueError(
            f"diff context does not match file content near line {hint + 1}: {preview!r}"
        )

    anchor_idx: int | None = None
    if context_anchor and not has_line_hint:
        anchor_idx = _find_anchor_line(body, context_anchor, start=min_start)

    search_floor = 0
    if anchor_idx is not None:
        search_floor = anchor_idx
    elif not has_line_hint and min_start > 0:
        search_floor = min_start

    # Pass 1: Exact match.
    if eof and body[max_start : max_start + span] == block:
        return max_start, "exact"

    if has_line_hint:
        center = min(max(hint, 0), max_start)
        first_line = block[0]
        max_offset = min(max(center, max_start - center) + 1, 8192)
        for offset in range(0, max_offset):
            for probe in (center + offset, center - offset):
                if probe < 0 or probe > max_start:
                    continue
                if body[probe] == first_line and body[probe : probe + span] == block:
                    return probe, "exact"
    else:
        exact_scoped = [
            pos
            for pos in range(search_floor, max_start + 1)
            if body[pos] == block[0] and body[pos : pos + span] == block
        ]
        if len(exact_scoped) == 1:
            return exact_scoped[0], "exact"
        if len(exact_scoped) > 1:
            candidates = _format_candidate_lines(body, exact_scoped, span)
            raise ValueError(
                f"ambiguous diff hunk matched {len(exact_scoped)} locations; "
                f"add surrounding context to disambiguate:\n{candidates}"
            )
        if search_floor > 0:
            exact_full = [
                pos
                for pos in range(0, max_start + 1)
                if body[pos] == block[0] and body[pos : pos + span] == block
            ]
            if len(exact_full) == 1:
                return exact_full[0], "exact"
            if len(exact_full) > 1:
                candidates = _format_candidate_lines(body, exact_full, span)
                raise ValueError(
                    f"ambiguous diff hunk matched {len(exact_full)} locations; "
                    f"add surrounding context to disambiguate:\n{candidates}"
                )

    # Fuzzy stages: ALWAYS enforce strict uniqueness (ambiguity guard).
    block_rstripped = [line.rstrip() for line in block]
    block_dedented = _dedent_rstripped(block)
    block_stripped = [line.strip() for line in block]

    def _scan_unique(mode: str, predicate) -> int | None:
        if eof and predicate(max_start):
            return max_start
        hits = [pos for pos in range(search_floor, max_start + 1) if predicate(pos)]
        if not hits and search_floor > 0:
            hits = [pos for pos in range(0, max_start + 1) if predicate(pos)]
        if len(hits) == 1:
            return hits[0]
        if len(hits) > 1:
            candidates = _format_candidate_lines(body, hits, span)
            raise ValueError(
                f"ambiguous diff hunk ({mode} match) matched {len(hits)} locations; "
                f"add surrounding context to disambiguate:\n{candidates}"
            )
        return None

    # Pass 2: Trailing-whitespace trimmed match.
    body_rstripped = [line.rstrip() for line in body]
    pos = _scan_unique(
        "line-trimmed",
        lambda idx: body_rstripped[idx : idx + span] == block_rstripped,
    )
    if pos is not None:
        return pos, "rstrip"

    # Pass 3: Indentation-flexible (dedented) match.
    pos = _scan_unique(
        "indentation-flexible",
        lambda idx: _dedent_rstripped(body[idx : idx + span]) == block_dedented,
    )
    if pos is not None:
        return pos, "indent"

    # Pass 4: Full line-trimmed match (require at least one non-empty line to avoid matching blank regions).
    if any(block_stripped):
        body_stripped = [line.strip() for line in body]
        pos = _scan_unique(
            "whitespace-trimmed",
            lambda idx: body_stripped[idx : idx + span] == block_stripped,
        )
        if pos is not None:
            return pos, "strip"

    preview = " ".join(block[:2])[:60]
    raise ValueError(
        f"diff context does not match file content near line {hint + 1}: {preview!r}"
    )


def _locate(body: list[str], block: list[str], hint: int) -> int:
    """Find ``block`` in ``body``, searching outward from the hinted index."""

    start, _mode = _locate_with_mode(body, block, hint, has_line_hint=True)
    return start


def materialize_change(file_diff: FileDiff, current: str | None) -> DiffChange:
    """Compute exact preimage/postimage text against the current content."""

    if file_diff.is_create:
        if current is not None:
            raise ValueError(
                f"create preimage failed; file already exists: {file_diff.path}"
            )
        added: list[str] = []
        for hunk in file_diff.hunks:
            if hunk.before:
                raise ValueError(f"create diff must not expect existing lines: {file_diff.path}")
            added.extend(hunk.after)
        if not added:
            return DiffChange(path=file_diff.path, old=None, new="", operation="add")
        text = "\n".join(added)
        if not file_diff.hunks[-1].new_no_eol:
            text += "\n"
        return DiffChange(path=file_diff.path, old=None, new=text, operation="add")

    if current is None:
        raise ValueError(
            f"cannot patch missing file {file_diff.path!r}; "
            "create semantics require '--- /dev/null'"
        )

    line_sep = "\r\n" if "\r\n" in current else "\n"
    current_norm = current.replace("\r\n", "\n")

    if file_diff.is_delete:
        if file_diff.hunks:
            remaining, _ = _split_body(current_norm)
            for hunk in sorted(file_diff.hunks, key=lambda item: item.old_start, reverse=True):
                if hunk.after:
                    raise ValueError(f"delete diff cannot add lines: {file_diff.path}")
                before_block = hunk.before
                start, _mode = _locate_with_mode(
                    remaining,
                    before_block,
                    hunk.old_start - 1,
                    has_line_hint=hunk.has_line_hint,
                    context_anchor=hunk.context_anchor,
                    eof=hunk.eof,
                )
                del remaining[start : start + len(before_block)]
            if remaining:
                raise ValueError(
                    f"delete diff does not cover full file content: {file_diff.path}"
                )
        return DiffChange(path=file_diff.path, old=current, new=None, operation="delete")

    body, had_trailing_newline = _split_body(current_norm)
    ends_with_newline = had_trailing_newline

    # Locate all hunks against the original preimage first so orderless Codex
    # hunks and multi-hunk unified diffs compose cleanly without index drift.
    located: list[tuple[int, int, Hunk, list[str], str]] = []
    min_start = 0
    for hunk in file_diff.hunks:
        before_block = hunk.before
        hint = hunk.old_start - 1 if hunk.has_line_hint and hunk.old_start > 0 else min_start
        start, mode = _locate_with_mode(
            body,
            before_block,
            hint,
            has_line_hint=hunk.has_line_hint,
            context_anchor=hunk.context_anchor,
            eof=hunk.eof,
            min_start=min_start if not hunk.has_line_hint else 0,
        )
        end = start + len(before_block)
        if not hunk.has_line_hint:
            min_start = end
        located.append((start, end, hunk, before_block, mode))

    # Verify located hunks do not overlap.
    ordered_asc = sorted(located, key=lambda item: (item[0], item[1]))
    for prev, nxt in zip(ordered_asc, ordered_asc[1:], strict=False):
        if nxt[0] < prev[1]:
            raise ValueError(
                f"overlapping diff hunks in {file_diff.path} near line {nxt[0] + 1}"
            )

    # Apply bottom-up so earlier line indices remain stable.
    pre_total = len(body)
    for start, end, hunk, before_block, mode in reversed(ordered_asc):
        if mode == "exact":
            after_block = hunk.after
        else:
            matched_slice = body[start:end]
            reindented_after = (
                _reindent_block(matched_slice, before_block, hunk.after)
                if mode in {"indent", "strip"} and before_block
                else hunk.after
            )
            after_block = []
            src_idx = 0
            after_idx = 0
            for entry in hunk.entries:
                tag = entry[0]
                if tag == " ":
                    # Preserve untouched context lines verbatim from the target file.
                    if src_idx < len(matched_slice):
                        after_block.append(matched_slice[src_idx])
                    else:
                        after_block.append(reindented_after[after_idx])
                    src_idx += 1
                    after_idx += 1
                elif tag == "-":
                    src_idx += 1
                elif tag == "+":
                    after_block.append(reindented_after[after_idx])
                    after_idx += 1
        body[start:end] = after_block
        if end == pre_total:
            if hunk.new_no_eol:
                ends_with_newline = False
            elif hunk.old_no_eol or current_norm == "":
                ends_with_newline = True

    patched = line_sep.join(body)
    if body and ends_with_newline:
        patched += line_sep
    return DiffChange(
        path=file_diff.path,
        old=current,
        new=patched,
        operation="update",
        move_to=file_diff.move_to,
    )
