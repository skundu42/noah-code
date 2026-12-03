"""Observed check results tied to the workspace revision they actually checked."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import re
import shlex
import stat
import subprocess
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from noah_code.redaction import safe_error_message

if TYPE_CHECKING:
    from noah_code.runtime_state import RuntimeStateStore

logger = logging.getLogger(__name__)

# Kept independent of workspace_tools, whose coordinator owns this ledger.
_IGNORED_DIRS = frozenset(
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
        "target",
        ".next",
        ".nuxt",
        ".turbo",
        ".gradle",
        ".nox",
        "htmlcov",
        "test-results",
        "playwright-report",
        "__pycache__",
        ".tox",
        ".mypy_cache",
        ".ruff_cache",
        ".pytest_cache",
        ".cursor",
    }
)

_ENV_ASSIGNMENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=.*")
_STANDALONE_CHECKS = frozenset(
    {
        "pytest",
        "unittest",
        "mypy",
        "pyright",
        "tsc",
        "jest",
        "vitest",
        "tox",
        "nox",
        "eslint",
    }
)
_SUBCOMMAND_RUNNERS = frozenset({"npm", "pnpm", "yarn", "bun", "cargo", "go", "make"})
_CHECK_SUBCOMMANDS = frozenset(
    {"test", "check", "lint", "build", "typecheck", "clippy", "vet"}
)
_NARROW_FILTER_FLAGS = frozenset(
    {
        "-k",
        "-m",
        "--lf",
        "--last-failed",
        "--sw",
        "--stepwise",
        "-t",
        "--testNamePattern",
        "--testPathPattern",
        "--grep",
        "-g",
        "--filter",
    }
)
_NON_NARROWING_VALUE_FLAGS = frozenset(
    {
        "-c",
        "--config",
        "--config-file",
        "-n",
        "--numprocesses",
        "--maxfail",
        "--tb",
        "--cov",
        "--cov-report",
        "--cov-config",
        "--color",
        "--durations",
        "-o",
        "--override-ini",
        "--rootdir",
        "--basetemp",
        "--import-mode",
        "--junitxml",
        "--log-cli-level",
    }
)
_SUITE_WIDE_TARGETS = frozenset(
    {"", ".", "./", "...", "./...", "tests", "./tests", "test", "./test", "src", "./src"}
)
_COMPOUND_OPERATORS = frozenset({"&&", ";"})


def _is_ignored_artifact_name(name: str) -> bool:
    return name in {".coverage", "coverage.xml"} or name.startswith(".coverage.")


def _unwrap_single_check_tokens(raw_tokens: list[str]) -> list[str] | None:
    tokens = list(raw_tokens)
    while tokens and _ENV_ASSIGNMENT_RE.fullmatch(tokens[0]):
        tokens.pop(0)
    if not tokens:
        return None
    runner = Path(tokens[0]).name
    if runner == "uv" and tokens[1:2] == ["run"]:
        tokens = tokens[2:]
        while tokens and tokens[0] in {
            "--no-sync",
            "--locked",
            "--frozen",
            "--offline",
            "-q",
            "--quiet",
        }:
            tokens.pop(0)
    elif runner in {"poetry", "pdm", "hatch"} and tokens[1:2] == ["run"]:
        tokens = tokens[2:]
        while tokens and tokens[0] in {"-q", "--quiet"}:
            tokens.pop(0)
    elif runner == "npx":
        tokens = tokens[1:]
        while tokens and tokens[0] in {"--no-install", "--no", "-q", "--quiet", "-y", "--yes"}:
            tokens.pop(0)
    elif runner == "bunx":
        tokens = tokens[1:]
        while tokens and tokens[0] in {"--bun", "--no-install", "-q", "--quiet", "-y", "--yes"}:
            tokens.pop(0)
    if tokens and re.fullmatch(r"python(?:3(?:\.\d+)?)?", Path(tokens[0]).name):
        tokens = tokens[1:]
        # Interpreter switches with no operand may precede -m. Do not skip
        # arbitrary options: -c, -W, and -X can consume the following token.
        while tokens and re.fullmatch(r"-[BIEsSPOubq]+", tokens[0]):
            tokens.pop(0)
        if tokens[:1] != ["-m"]:
            return None
        tokens = tokens[1:]
    if not tokens or any(
        token.split("=", 1)[0]
        in {
            "--help",
            "-h",
            "--version",
            "-V",
            "--collect-only",
            "--co",
        }
        for token in tokens
    ):
        return None
    return tokens


def _label_for_tokens(tokens: list[str]) -> str | None:
    if not tokens:
        return None
    executable = Path(tokens[0]).name
    if executable in _STANDALONE_CHECKS:
        return executable
    if executable == "ruff":
        if tokens[1:2] == ["check"]:
            return "ruff"
        if tokens[1:2] == ["format"] and "--check" in tokens[2:]:
            return "ruff format"
        return None
    if executable == "biome" and len(tokens) >= 2 and tokens[1] in {"check", "lint", "ci"}:
        return f"biome {tokens[1]}"
    if executable == "golangci-lint" and tokens[1:2] == ["run"]:
        return "golangci-lint"
    if executable in {"gradle", "gradlew"}:
        for arg in tokens[1:]:
            if arg.startswith("-"):
                continue
            task = arg.rsplit(":", 1)[-1]
            if task in {"test", "check"}:
                return f"gradle {task}"
            return None
        return None
    if executable == "deno":
        if tokens[1:2] == ["test"]:
            return "deno test"
        return None
    if executable in _SUBCOMMAND_RUNNERS:
        arguments = tokens[1:]
        if arguments[:1] == ["run"]:
            arguments = arguments[1:]
        if arguments and arguments[0] in _CHECK_SUBCOMMANDS:
            return f"{executable} {arguments[0]}"
    return None


def _split_check_segments(command: str) -> tuple[list[list[str]], list[str]] | None:
    """Split a single or compound (``&&`` / ``;``) verification command safely."""

    if any(char in command for char in "\n\r`$"):
        return None
    try:
        lexer = shlex.shlex(command, posix=True, punctuation_chars=True)
        lexer.whitespace_split = True
        tokens = list(lexer)
    except ValueError:
        return None
    if not tokens:
        return None

    segments: list[list[str]] = []
    operators: list[str] = []
    current: list[str] = []
    for token in tokens:
        if token in _COMPOUND_OPERATORS:
            if not current:
                return None
            segments.append(current)
            operators.append(token)
            current = []
            continue
        if set(token) <= set(";|&<>()"):
            return None
        current.append(token)
    if not current:
        return None
    segments.append(current)

    unwrapped: list[list[str]] = []
    for segment in segments:
        cleaned = _unwrap_single_check_tokens(segment)
        if not cleaned:
            return None
        unwrapped.append(cleaned)
    return unwrapped, operators


def _unwrap_check_tokens(command: str) -> list[str] | None:
    """Parse check tokens for a single or compound (``&&`` / ``;``) verification command."""

    parsed = _split_check_segments(command)
    if parsed is None:
        return None
    segments, operators = parsed
    if len(segments) == 1:
        return segments[0]
    # Every segment in a compound command must be a recognized verification check
    # so trailing commands like `pytest; true` cannot mask check exit status.
    if any(_label_for_tokens(segment) is None for segment in segments):
        return None
    flattened: list[str] = []
    for index, segment in enumerate(segments):
        if index > 0:
            flattened.append(operators[index - 1])
        flattened.extend(segment)
    return flattened


def check_label(command: str) -> str | None:
    """Recognize a single or compound check command whose exit status is attributable."""
    parsed = _split_check_segments(command)
    if parsed is None:
        return None
    segments, operators = parsed
    labels: list[str] = []
    for segment in segments:
        label = _label_for_tokens(segment)
        if label is None:
            return None
        labels.append(label)
    if len(labels) == 1:
        return labels[0]
    unique_labels = list(dict.fromkeys(labels))
    if len(unique_labels) == 1:
        return unique_labels[0]
    joiner = "; " if ";" in operators else " && "
    return joiner.join(unique_labels)


def _is_suite_wide_tokens(tokens: list[str]) -> bool:
    if not tokens:
        return False
    executable = Path(tokens[0]).name
    args = list(tokens[1:])
    _strip_first = {
        "ruff": {"check", "format"},
        "biome": {"check", "lint", "ci"},
        "golangci-lint": {"run"},
        "deno": {"test"},
        "vitest": {"run"},
    }
    if executable in _strip_first and args and args[0] in _strip_first[executable]:
        args = args[1:]
    elif executable in {"gradle", "gradlew"}:
        rest: list[str] = []
        consumed_task = False
        for arg in args:
            if not consumed_task and not arg.startswith("-"):
                if ":" in arg:
                    return False
                consumed_task = True
                continue
            rest.append(arg)
        args = rest
    elif executable in _SUBCOMMAND_RUNNERS:
        if args[:1] == ["run"]:
            args = args[1:]
        if args and args[0] in _CHECK_SUBCOMMANDS:
            args = args[1:]
    elif executable == "unittest" and args[:1] == ["discover"]:
        idx = 1
        while idx < len(args):
            tok = args[idx]
            flag = tok.split("=", 1)[0]
            if flag == "-k":
                return False
            if flag in {"-s", "--start-directory"}:
                val = (
                    tok.split("=", 1)[1]
                    if "=" in tok
                    else (args[idx + 1] if idx + 1 < len(args) else "")
                )
                if val.rstrip("/") not in _SUITE_WIDE_TARGETS:
                    return False
                idx += 1 if "=" in tok else 2
                continue
            if flag in {"-p", "--pattern"}:
                val = (
                    tok.split("=", 1)[1]
                    if "=" in tok
                    else (args[idx + 1] if idx + 1 < len(args) else "")
                )
                if "*" not in val and "?" not in val:
                    return False
                idx += 1 if "=" in tok else 2
                continue
            if flag in {"-t", "--top-level-directory"}:
                idx += 1 if "=" in tok else 2
                continue
            if not tok.startswith("-") and tok.rstrip("/") not in _SUITE_WIDE_TARGETS:
                return False
            idx += 1
        return True

    idx = 0
    while idx < len(args):
        tok = args[idx]
        if tok == "--":
            idx += 1
            while idx < len(args):
                pos = args[idx]
                if "::" in pos or pos.rstrip("/") not in _SUITE_WIDE_TARGETS:
                    return False
                idx += 1
            break
        flag = tok.split("=", 1)[0]
        if flag in _NARROW_FILTER_FLAGS:
            return False
        if flag in _NON_NARROWING_VALUE_FLAGS and "=" not in tok:
            idx += 2
            continue
        if tok.startswith("-"):
            idx += 1
            continue
        if "::" in tok or tok.rstrip("/") not in _SUITE_WIDE_TARGETS:
            return False
        idx += 1
    return True


def _is_suite_wide_check(command: str) -> bool:
    """Return True when a check command covers the suite rather than a narrow filter/path."""
    parsed = _split_check_segments(command)
    if parsed is None:
        return False
    segments, _operators = parsed
    return all(
        _label_for_tokens(segment) is not None and _is_suite_wide_tokens(segment)
        for segment in segments
    )


def _verified_label_scopes(command: str) -> dict[str, bool]:
    """Map each guaranteed-passing label in ``command`` to whether it was suite-wide."""
    parsed = _split_check_segments(command)
    if parsed is None:
        return {}
    segments, operators = parsed
    scopes: dict[str, bool] = {}
    # For `&&` chains, exit code 0 proves every segment succeeded.
    # For `;` chains, exit code 0 only guarantees the final segment succeeded.
    guaranteed = segments if ";" not in operators else segments[-1:]
    for segment in guaranteed:
        label = _label_for_tokens(segment)
        if label is not None:
            scopes[label] = scopes.get(label, False) or _is_suite_wide_tokens(segment)
    combined = check_label(command)
    if combined is not None:
        scopes[combined] = scopes.get(combined, False) or _is_suite_wide_check(command)
    return scopes


def _resolve_local_git_dir(root: Path) -> Path | None:
    git_entry = root / ".git"
    try:
        info = git_entry.lstat()
    except OSError:
        return None
    if stat.S_ISDIR(info.st_mode):
        return git_entry
    if stat.S_ISREG(info.st_mode):
        try:
            text = git_entry.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            return None
        if text.startswith("gitdir:"):
            raw = text[len("gitdir:") :].strip()
            candidate = Path(raw)
            if not candidate.is_absolute():
                candidate = (root / candidate).resolve()
            if candidate.is_dir():
                return candidate
    return None


def _hash_git_head_and_index(digest: Any, git_dir: Path) -> None:
    common_dir = git_dir
    commondir_file = git_dir / "commondir"
    if commondir_file.is_file():
        try:
            rel_common = commondir_file.read_text(encoding="utf-8", errors="replace").strip()
            if rel_common:
                candidate = Path(rel_common)
                common_dir = candidate if candidate.is_absolute() else (git_dir / candidate).resolve()
        except OSError:
            pass

    head_path = git_dir / "HEAD"
    try:
        head_raw = head_path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        head_raw = "missing-head"
    digest.update(b"HEAD\0")
    digest.update(head_raw.encode("utf-8", errors="surrogateescape"))
    digest.update(b"\0")

    if head_raw.startswith("ref:"):
        ref_rel = head_raw[len("ref:") :].strip()
        ref_value = "missing-ref"
        for base in (git_dir, common_dir):
            ref_file = base / ref_rel
            if ref_file.is_file():
                try:
                    ref_value = ref_file.read_text(encoding="utf-8", errors="replace").strip()
                    break
                except OSError:
                    pass
        digest.update(b"REF\0")
        digest.update(ref_value.encode("utf-8", errors="surrogateescape"))
        digest.update(b"\0")
        packed = common_dir / "packed-refs"
        try:
            pstat = packed.lstat()
            packed_entry: Any = (pstat.st_size, pstat.st_mtime_ns, pstat.st_ino)
        except OSError:
            packed_entry = "no-packed-refs"
        digest.update(repr(packed_entry).encode("utf-8"))
        digest.update(b"\0")

    index_path = git_dir / "index"
    try:
        istat = index_path.lstat()
        index_entry: Any = (
            "index",
            istat.st_size,
            istat.st_mtime_ns,
            istat.st_ctime_ns,
            istat.st_ino,
        )
    except OSError:
        index_entry = ("index", "missing")
    digest.update(repr(index_entry).encode("utf-8"))
    digest.update(b"\0")


@dataclass
class CheckRecord:
    command: str
    label: str
    source: str
    started_at: float
    start_revision: str | None
    cwd: str | None = None
    returncode: int | None = None
    finished_at: float | None = None
    end_revision: str | None = None


class CheckLedger:
    """A bounded ledger shared by every agent operating on one checkout."""

    _unwrap_check_tokens = staticmethod(_unwrap_check_tokens)

    def __init__(self, root: Path, runtime: RuntimeStateStore | None = None) -> None:
        self.root = root.resolve()
        self.runtime = runtime
        self._lock = asyncio.Lock()
        self._records: deque[CheckRecord] = deque(maxlen=512)
        if runtime is not None:
            try:
                for row in runtime.get_state("verification_checks", [])[-512:]:
                    record = CheckRecord(**row)
                    if (
                        not all(
                            isinstance(value, str)
                            for value in (record.command, record.label, record.source)
                        )
                        or (record.cwd is not None and not isinstance(record.cwd, str))
                        or not isinstance(record.started_at, (int, float))
                        or (
                            record.finished_at is not None
                            and not isinstance(record.finished_at, (int, float))
                        )
                        or (
                            record.returncode is not None and not isinstance(record.returncode, int)
                        )
                        or any(
                            value is not None and not isinstance(value, str)
                            for value in (record.start_revision, record.end_revision)
                        )
                    ):
                        raise ValueError("invalid verification record")
                    record.command = safe_error_message(record.command, limit=4000)
                    record.source = safe_error_message(record.source, limit=256)
                    if record.finished_at is None:
                        record.finished_at = time.time()
                        record.returncode = None
                    self._records.append(record)
            except Exception as exc:  # Stored evidence must never prevent running tools.
                self._records.clear()
                logger.warning("Could not load verification checks (%s)", type(exc).__name__)

    def _hash_paths(self, digest: Any, paths: set[str], *, repository: bool) -> bool:
        for relative in sorted(paths):
            path = self.root / relative
            if Path(relative).is_absolute() or ".." in Path(relative).parts:
                return False
            if self.runtime is not None and path.is_relative_to(self.runtime.session_path):
                continue
            # lstat on a leaf still follows its parents; reject symlinked parents first.
            parent = self.root
            for component in Path(relative).parts[:-1]:
                parent /= component
                if parent.is_symlink():
                    return False
            try:
                metadata = path.lstat()
            except FileNotFoundError:
                entry: Any = (relative, "missing")
            else:
                if stat.S_ISDIR(metadata.st_mode) and repository:
                    # Gitlinks (submodules) appear as directory entries in git output.
                    entry = (
                        relative,
                        "gitlink",
                        metadata.st_mode,
                        metadata.st_mtime_ns,
                        metadata.st_ino,
                    )
                elif (
                    stat.S_ISFIFO(metadata.st_mode)
                    or stat.S_ISSOCK(metadata.st_mode)
                    or stat.S_ISCHR(metadata.st_mode)
                    or stat.S_ISBLK(metadata.st_mode)
                ):
                    # Special files cannot hold workspace source edits; skip them.
                    continue
                elif not (stat.S_ISREG(metadata.st_mode) or stat.S_ISLNK(metadata.st_mode)):
                    return False
                else:
                    entry = (
                        relative,
                        metadata.st_mode,
                        metadata.st_size,
                        metadata.st_mtime_ns,
                        metadata.st_ctime_ns,
                        metadata.st_dev,
                        metadata.st_ino,
                        metadata.st_uid,
                        metadata.st_gid,
                        os.readlink(path) if stat.S_ISLNK(metadata.st_mode) else None,
                    )
            digest.update(repr(entry).encode("utf-8", errors="surrogateescape"))
            digest.update(b"\0")
        return True

    def _fingerprint_git_fast(self, git_dir: Path, env: dict[str, str]) -> str | None:
        """O(dirty_files) fingerprint using git index/HEAD + ``git status --porcelain``."""

        status_proc = subprocess.run(
            ["git", "status", "--porcelain=v1", "-z", "--untracked-files=normal"],
            cwd=self.root,
            env=env,
            capture_output=True,
            timeout=5,
            check=False,
        )
        if status_proc.returncode != 0:
            return None

        digest = hashlib.sha256()
        digest.update(b"git-fast-v1\0")
        _hash_git_head_and_index(digest, git_dir)

        tracked_statuses: list[tuple[str, str]] = []
        dirty_paths: set[str] = set()
        tokens = status_proc.stdout.split(b"\0")
        idx = 0
        total = len(tokens)
        while idx < total:
            raw_row = tokens[idx]
            idx += 1
            if not raw_row:
                continue
            if len(raw_row) < 4 or raw_row[2:3] != b" ":
                return None
            status_xy = raw_row[:2].decode("ascii", errors="replace")
            relative = os.fsdecode(raw_row[3:])

            if status_xy == "??":
                rel_clean = relative.rstrip("/")
                if not rel_clean:
                    continue
                rel_path = Path(rel_clean)
                if rel_path.is_absolute() or ".." in rel_path.parts:
                    return None
                if any(part in _IGNORED_DIRS for part in rel_path.parts):
                    continue
                candidate = self.root / rel_clean
                if self.runtime is not None and candidate.is_relative_to(self.runtime.session_path):
                    continue
                try:
                    cinfo = candidate.lstat()
                except FileNotFoundError:
                    continue
                if stat.S_ISLNK(cinfo.st_mode):
                    if not _is_ignored_artifact_name(rel_path.name):
                        dirty_paths.add(rel_clean)
                elif stat.S_ISDIR(cinfo.st_mode):
                    for directory, dirs, files in os.walk(
                        candidate, followlinks=False, onerror=_raise
                    ):
                        folder = Path(directory)
                        dirs[:] = [
                            name
                            for name in dirs
                            if name not in _IGNORED_DIRS
                            and not (
                                self.runtime is not None
                                and (folder / name).is_relative_to(self.runtime.session_path)
                            )
                        ]
                        for name in dirs[:]:
                            if (folder / name).is_symlink():
                                files.append(name)
                                dirs.remove(name)
                        for name in files:
                            if _is_ignored_artifact_name(name):
                                continue
                            dirty_paths.add(str((folder / name).relative_to(self.root)))
                else:
                    if not _is_ignored_artifact_name(rel_path.name):
                        dirty_paths.add(rel_clean)
                continue

            tracked_statuses.append((status_xy, relative))
            dirty_paths.add(relative)
            if (
                (status_xy[0] in {"R", "C"} or status_xy[1] in {"R", "C"})
                and idx < total
                and tokens[idx]
            ):
                orig = os.fsdecode(tokens[idx])
                idx += 1
                tracked_statuses.append((f"{status_xy}:orig", orig))
                dirty_paths.add(orig)

        for status_xy, relative in sorted(tracked_statuses):
            digest.update(
                repr(("status", status_xy, relative)).encode("utf-8", errors="surrogateescape")
            )
            digest.update(b"\0")

        if not self._hash_paths(digest, dirty_paths, repository=True):
            return None
        return digest.hexdigest()

    def _fingerprint(self) -> str | None:
        # Metadata, not content hashes; ignored untracked files are outside
        # this evidence scope. Add content hashing if metadata-preserving edits matter.
        try:
            env = {**os.environ, "GIT_OPTIONAL_LOCKS": "0"}
            local_git_dir = _resolve_local_git_dir(self.root)
            if local_git_dir is not None:
                return self._fingerprint_git_fast(local_git_dir, env)

            repository = False
            for parent in self.root.parents:
                try:
                    (parent / ".git").lstat()
                except FileNotFoundError:
                    continue
                repository = True
                break
            if repository:
                listed = subprocess.run(
                    ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-t", "-z"],
                    cwd=self.root,
                    env=env,
                    capture_output=True,
                    timeout=5,
                    check=False,
                )
                if listed.returncode:
                    return None
                paths = set()
                for listed_row in listed.stdout.split(b"\0"):
                    if not listed_row:
                        continue
                    if len(listed_row) < 3 or listed_row[1:2] != b" ":
                        return None
                    relative = os.fsdecode(listed_row[2:])
                    # -t distinguishes untracked outputs (?) from index entries.
                    # Always include tracked files, even under generated dirs.
                    if listed_row[:1] == b"?":
                        rel_path = Path(relative)
                        if (
                            any(part in _IGNORED_DIRS for part in rel_path.parts[:-1])
                            or _is_ignored_artifact_name(rel_path.name)
                        ):
                            continue
                    paths.add(relative)
            else:
                paths = set()
                for directory, dirs, files in os.walk(self.root, followlinks=False, onerror=_raise):
                    folder = Path(directory)
                    dirs[:] = [
                        name
                        for name in dirs
                        if name not in _IGNORED_DIRS
                        and not (
                            self.runtime is not None
                            and (folder / name).is_relative_to(self.runtime.session_path)
                        )
                    ]
                    for name in dirs[:]:
                        if (folder / name).is_symlink():
                            files.append(name)
                            dirs.remove(name)
                    paths.update(
                        str((folder / name).relative_to(self.root))
                        for name in files
                        if not _is_ignored_artifact_name(name)
                    )
            digest = hashlib.sha256()
            if not self._hash_paths(digest, paths, repository=repository):
                return None
            return digest.hexdigest()
        except (OSError, subprocess.SubprocessError):
            return None

    def _persist(self) -> None:
        if self.runtime is not None:
            try:
                self.runtime.set_state(
                    "verification_checks", [asdict(row) for row in self._records]
                )
            except Exception as exc:  # Keep in-memory evidence even when storage is unavailable.
                logger.warning("Could not persist verification checks (%s)", type(exc).__name__)

    async def begin(
        self,
        command: str,
        *,
        source: str = "main",
        cwd: Path | None = None,
    ) -> CheckRecord | None:
        label = check_label(command)
        if label is None:
            return None
        async with self._lock:
            record = CheckRecord(
                safe_error_message(command, limit=4000),
                label,
                safe_error_message(source, limit=256),
                time.time(),
                await asyncio.to_thread(self._fingerprint),
                cwd=str(cwd) if cwd is not None else None,
            )
            self._records.append(record)
            await asyncio.to_thread(self._persist)
            return record

    async def finish(self, record: CheckRecord | None, returncode: int | None) -> None:
        if record is None:
            return
        async with self._lock:
            if record.finished_at is not None:
                return
            record.end_revision = await asyncio.to_thread(self._fingerprint)
            record.returncode = returncode
            record.finished_at = time.time()
            await asyncio.to_thread(self._persist)

    async def snapshot(self, *, since: float = 0) -> list[dict[str, Any]]:
        async with self._lock:
            records = [record for record in self._records if record.started_at >= since]
            if not records:
                return []
            current = await asyncio.to_thread(self._fingerprint)
            rows = []
            for record in records:
                if record.finished_at is None:
                    state = "running"
                elif record.returncode is None:
                    state = "incomplete"
                elif None in (record.start_revision, record.end_revision, current):
                    state = "unknown"
                elif record.start_revision != record.end_revision or record.end_revision != current:
                    state = "stale"
                else:
                    state = "passed" if record.returncode == 0 else "failed"
                rows.append({**asdict(record), "state": state})
            return rows

    async def revision(self) -> str | None:
        """Return current workspace metadata evidence, or None when unavailable."""
        async with self._lock:
            return await asyncio.to_thread(self._fingerprint)

    async def completion_blockers(self, since: float = 0) -> list[dict[str, Any]]:
        """Latest observed check per command/cwd since an epoch timestamp.

        A successful rerun supersedes that command's previous failure, and a
        subsequent suite-wide pass (or a pass after a CLI/collection error)
        for the same ``(label, cwd)`` clears earlier narrow or mistyped checks.
        Missing checks create no blocker; failed, stale, incomplete, unknown,
        and active checks do.
        """
        latest: dict[tuple[str, str | None], dict[str, Any]] = {}
        for row in await self.snapshot(since=since):
            key = (row["command"], row["cwd"])
            latest[key] = row
            if row["state"] == "passed":
                scopes = _verified_label_scopes(row["command"])
                superseded = [
                    prev_key
                    for prev_key, prev_row in latest.items()
                    if prev_key != key
                    and prev_row["label"] in scopes
                    and prev_row["cwd"] == row["cwd"]
                    and (
                        (
                            scopes[prev_row["label"]]
                            and prev_row["state"] in {"failed", "stale", "incomplete"}
                        )
                        or (
                            prev_row["state"] in {"failed", "stale"}
                            and prev_row.get("returncode") in {2, 4, 5}
                        )
                    )
                ]
                for prev_key in superseded:
                    del latest[prev_key]
        return [row for row in latest.values() if row["state"] != "passed"]


def _raise(error: OSError) -> None:
    raise error
