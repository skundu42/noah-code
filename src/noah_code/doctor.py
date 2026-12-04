"""Fast, parallel, self-healing environment diagnostics for ``noah doctor``."""

from __future__ import annotations

import ctypes.util
import importlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import time
from collections.abc import Callable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from noah_code import __version__

CheckStatus = Literal["ok", "warn", "fail"]

_MIN_PYTHON = (3, 12)
_MAX_PYTHON_EXCLUSIVE = (3, 14)
_MIN_LANDLOCK_KERNEL = (5, 13)
_GIT_TIMEOUT_SECONDS = 1.5
_GH_FAST_TIMEOUT_SECONDS = 1.0
_GH_DEEP_TIMEOUT_SECONDS = 3.0


@dataclass(frozen=True)
class DoctorCheck:
    """Result of one diagnostic check."""

    name: str
    status: CheckStatus
    summary: str
    detail: str | None = None
    fix: str | None = None
    duration_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "name": self.name,
            "status": self.status,
            "summary": self.summary,
            "duration_ms": round(self.duration_ms, 2),
        }
        if self.detail is not None:
            payload["detail"] = self.detail
        if self.fix is not None:
            payload["fix"] = self.fix
        return payload


@dataclass(frozen=True)
class DoctorReport:
    """Aggregated result of ``run_doctor``."""

    workspace: Path
    version: str
    checks: tuple[DoctorCheck, ...]
    duration_ms: float
    deep: bool = False
    strict: bool = False

    @property
    def ok(self) -> bool:
        return not any(check.status == "fail" for check in self.checks)

    @property
    def exit_code(self) -> int:
        return 0 if self.ok else 1

    @property
    def counts(self) -> dict[str, int]:
        return {
            "ok": sum(1 for check in self.checks if check.status == "ok"),
            "warn": sum(1 for check in self.checks if check.status == "warn"),
            "fail": sum(1 for check in self.checks if check.status == "fail"),
        }

    def check_by_name(self, name: str) -> DoctorCheck | None:
        for check in self.checks:
            if check.name == name:
                return check
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "exit_code": self.exit_code,
            "version": self.version,
            "workspace": str(self.workspace),
            "deep": self.deep,
            "strict": self.strict,
            "duration_ms": round(self.duration_ms, 2),
            "counts": self.counts,
            "checks": [check.to_dict() for check in self.checks],
        }


def _check_python() -> DoctorCheck:
    t0 = time.perf_counter()
    major, minor, micro = sys.version_info[:3]
    version_str = f"{major}.{minor}.{micro}"
    if _MIN_PYTHON <= (major, minor) < _MAX_PYTHON_EXCLUSIVE:
        return DoctorCheck(
            name="python",
            status="ok",
            summary=f"Python {version_str} ({sys.executable})",
            duration_ms=(time.perf_counter() - t0) * 1000,
        )
    return DoctorCheck(
        name="python",
        status="fail",
        summary=f"Python {version_str} is unsupported (requires >=3.12,<3.14)",
        detail=sys.executable,
        fix="Install Python 3.12 or 3.13 (e.g. `uv python install 3.12`) and reinstall noah-code.",
        duration_ms=(time.perf_counter() - t0) * 1000,
    )


def _check_install() -> DoctorCheck:
    t0 = time.perf_counter()
    from noah_code.updates import detect_install_method, find_uv

    uv_path = find_uv()
    method = detect_install_method(uv_path)
    uv_summary = f"uv={uv_path}" if uv_path is not None else "uv not found"
    if method == "uv tool" and uv_path is None:
        return DoctorCheck(
            name="install",
            status="warn",
            summary=f"noah-code {__version__} ({method}); {uv_summary}",
            fix="Install uv or set NOAH_CODE_UV so `noah update` can locate uv.",
            duration_ms=(time.perf_counter() - t0) * 1000,
        )
    return DoctorCheck(
        name="install",
        status="ok",
        summary=f"noah-code {__version__} ({method}); {uv_summary}",
        duration_ms=(time.perf_counter() - t0) * 1000,
    )


def _check_workspace(workspace: Path | str) -> tuple[DoctorCheck, Path | None]:
    t0 = time.perf_counter()
    from noah_code.workspace import WorkspaceError, open_workspace

    try:
        opened = open_workspace(workspace)
    except WorkspaceError as exc:
        return (
            DoctorCheck(
                name="workspace",
                status="fail",
                summary=str(exc),
                fix="Run `noah doctor` inside an existing directory or pass a valid workspace path.",
                duration_ms=(time.perf_counter() - t0) * 1000,
            ),
            None,
        )
    return (
        DoctorCheck(
            name="workspace",
            status="ok",
            summary=str(opened.root),
            duration_ms=(time.perf_counter() - t0) * 1000,
        ),
        opened.root,
    )


def _check_git(workspace_root: Path | None) -> DoctorCheck:
    t0 = time.perf_counter()
    git_bin = shutil.which("git")
    if git_bin is None:
        fix = (
            "xcode-select --install"
            if sys.platform == "darwin"
            else "Install git via your OS package manager (e.g. `apt install git`)."
        )
        return DoctorCheck(
            name="git",
            status="warn",
            summary="git not found (checkpoints, undo snapshots, and diff review unavailable)",
            fix=fix,
            duration_ms=(time.perf_counter() - t0) * 1000,
        )

    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    try:
        version_proc = subprocess.run(
            [git_bin, "--version"],
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            env=env,
            timeout=_GIT_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return DoctorCheck(
            name="git",
            status="warn",
            summary=f"git check failed: {exc}",
            fix="Verify that `git --version` succeeds in your shell.",
            duration_ms=(time.perf_counter() - t0) * 1000,
        )

    git_version = (version_proc.stdout or version_proc.stderr or "git").strip().splitlines()[0]
    if version_proc.returncode != 0:
        return DoctorCheck(
            name="git",
            status="warn",
            summary=f"git returned exit code {version_proc.returncode}",
            detail=git_version,
            fix="Verify your git installation (`git --version`).",
            duration_ms=(time.perf_counter() - t0) * 1000,
        )

    if workspace_root is None:
        return DoctorCheck(
            name="git",
            status="ok",
            summary=f"{git_version} (workspace skipped)",
            duration_ms=(time.perf_counter() - t0) * 1000,
        )

    try:
        repo_proc = subprocess.run(
            [git_bin, "-C", str(workspace_root), "rev-parse", "--is-inside-work-tree", "--abbrev-ref", "HEAD"],
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            env=env,
            timeout=_GIT_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return DoctorCheck(
            name="git",
            status="warn",
            summary=f"{git_version}; repository probe timed out",
            duration_ms=(time.perf_counter() - t0) * 1000,
        )

    lines = [line.strip() for line in repo_proc.stdout.splitlines() if line.strip()]
    if repo_proc.returncode == 0 and lines and lines[0] == "true":
        branch = lines[1] if len(lines) > 1 else "HEAD"
        return DoctorCheck(
            name="git",
            status="ok",
            summary=f"{git_version}; git repo (branch: {branch})",
            duration_ms=(time.perf_counter() - t0) * 1000,
        )

    # Freshly `git init`'d repos with no commits fail `--abbrev-ref HEAD`; re-check work tree alone.
    try:
        tree_proc = subprocess.run(
            [git_bin, "-C", str(workspace_root), "rev-parse", "--is-inside-work-tree"],
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            env=env,
            timeout=_GIT_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        tree_proc = None

    if tree_proc is not None and tree_proc.returncode == 0 and tree_proc.stdout.strip() == "true":
        return DoctorCheck(
            name="git",
            status="ok",
            summary=f"{git_version}; git repo (unborn branch)",
            duration_ms=(time.perf_counter() - t0) * 1000,
        )

    return DoctorCheck(
        name="git",
        status="warn",
        summary=f"{git_version}; workspace is not a git repository",
        detail="Checkpoints, undo snapshots, and diff review require git.",
        fix=f"git -C {workspace_root} init",
        duration_ms=(time.perf_counter() - t0) * 1000,
    )


def _ripgrep_install_hint() -> str:
    if sys.platform == "darwin":
        return "brew install ripgrep"
    if sys.platform.startswith("linux"):
        return "apt install ripgrep  # or dnf install ripgrep / cargo install ripgrep"
    return "Install ripgrep: https://github.com/BurntSushi/ripgrep#installation"


def _check_ripgrep() -> DoctorCheck:
    t0 = time.perf_counter()
    rg_path = shutil.which("rg")
    if rg_path is not None:
        return DoctorCheck(
            name="ripgrep",
            status="ok",
            summary=f"found ({rg_path})",
            duration_ms=(time.perf_counter() - t0) * 1000,
        )
    return DoctorCheck(
        name="ripgrep",
        status="warn",
        summary="rg (ripgrep) not found; workspace search falls back to slower Python grep",
        fix=_ripgrep_install_hint(),
        duration_ms=(time.perf_counter() - t0) * 1000,
    )


def _parse_kernel_version(release: str) -> tuple[int, int] | None:
    match = re.match(r"^(\d+)\.(\d+)", release.strip())
    if not match:
        return None
    return (int(match.group(1)), int(match.group(2)))


def _read_linux_lsm() -> str | None:
    lsm_path = Path("/sys/kernel/security/lsm")
    try:
        return lsm_path.read_text(encoding="utf-8").strip()
    except OSError:
        return None


def _check_sandbox() -> DoctorCheck:
    t0 = time.perf_counter()
    if sys.platform == "darwin":
        lib = ctypes.util.find_library("sandbox")
        if lib:
            return DoctorCheck(
                name="sandbox",
                status="ok",
                summary=f"macOS Seatbelt ready ({lib})",
                duration_ms=(time.perf_counter() - t0) * 1000,
            )
        return DoctorCheck(
            name="sandbox",
            status="fail",
            summary="macOS libsandbox not found",
            fix="Verify macOS system libraries; Seatbelt sandboxing requires libsandbox.",
            duration_ms=(time.perf_counter() - t0) * 1000,
        )

    if sys.platform.startswith("linux"):
        release = platform.release()
        kernel_ver = _parse_kernel_version(release)
        lsm_text = _read_linux_lsm()
        if lsm_text is not None:
            lsms = {token.strip().lower() for token in lsm_text.split(",") if token.strip()}
            if "landlock" in lsms:
                return DoctorCheck(
                    name="sandbox",
                    status="ok",
                    summary=f"Linux Landlock ready (kernel {release})",
                    duration_ms=(time.perf_counter() - t0) * 1000,
                )
            return DoctorCheck(
                name="sandbox",
                status="fail",
                summary=f"Linux Landlock LSM not active (kernel {release})",
                detail=f"active LSMs: {lsm_text or '(none)'}",
                fix="Enable Landlock in your Linux kernel (requires Linux >= 5.13 with lsm=...,landlock).",
                duration_ms=(time.perf_counter() - t0) * 1000,
            )
        if kernel_ver is not None and kernel_ver < _MIN_LANDLOCK_KERNEL:
            return DoctorCheck(
                name="sandbox",
                status="fail",
                summary=f"Linux kernel {release} is older than 5.13 (Landlock unavailable)",
                fix="Upgrade to Linux kernel >= 5.13 with Landlock enabled.",
                duration_ms=(time.perf_counter() - t0) * 1000,
            )
        return DoctorCheck(
            name="sandbox",
            status="warn",
            summary=f"Linux kernel {release}; could not read /sys/kernel/security/lsm",
            fix="Verify Landlock support (`cat /sys/kernel/security/lsm`).",
            duration_ms=(time.perf_counter() - t0) * 1000,
        )

    return DoctorCheck(
        name="sandbox",
        status="warn",
        summary=f"native OS sandbox is not supported on {sys.platform}",
        fix="Noah Code OS sandboxing requires macOS Seatbelt or Linux Landlock.",
        duration_ms=(time.perf_counter() - t0) * 1000,
    )


def _check_auth_file() -> tuple[DoctorCheck, frozenset[str]]:
    """Inspect auth.json existence, JSON validity, and 0600 perms without modifying it."""

    t0 = time.perf_counter()
    from noah_code.credentials import AUTH_FILE_MODE, _has_valid_api_record, auth_file_path

    path = auth_file_path()
    if path.is_symlink() and not path.exists():
        return (
            DoctorCheck(
                name="auth",
                status="fail",
                summary=f"credential path is a broken symlink: {path}",
                fix=f"Remove broken symlink `{path}`.",
                duration_ms=(time.perf_counter() - t0) * 1000,
            ),
            frozenset(),
        )
    if not path.exists():
        return (
            DoctorCheck(
                name="auth",
                status="ok",
                summary="no auth.json yet (using environment variables)",
                detail=str(path),
                duration_ms=(time.perf_counter() - t0) * 1000,
            ),
            frozenset(),
        )
    if not path.is_file():
        return (
            DoctorCheck(
                name="auth",
                status="fail",
                summary=f"credential path is not a regular file: {path}",
                fix=f"Remove or move non-file path `{path}`.",
                duration_ms=(time.perf_counter() - t0) * 1000,
            ),
            frozenset(),
        )
    try:
        file_stat = path.stat()
        raw_text = path.read_text(encoding="utf-8")
        parsed = json.loads(raw_text)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        reason = type(exc).__name__
        return (
            DoctorCheck(
                name="auth",
                status="fail",
                summary=f"cannot read or parse auth.json ({reason})",
                detail=str(path),
                fix=f"Repair or remove malformed credential file: `{path}`",
                duration_ms=(time.perf_counter() - t0) * 1000,
            ),
            frozenset(),
        )

    if not isinstance(parsed, dict):
        return (
            DoctorCheck(
                name="auth",
                status="fail",
                summary="auth.json must contain a JSON object",
                detail=str(path),
                fix=f"Replace or remove malformed credential file: `{path}`",
                duration_ms=(time.perf_counter() - t0) * 1000,
            ),
            frozenset(),
        )

    stored = frozenset(
        provider
        for provider, record in parsed.items()
        if isinstance(provider, str) and _has_valid_api_record(record)
    )

    if os.name == "posix":
        mode = stat.S_IMODE(file_stat.st_mode)
        if mode != AUTH_FILE_MODE:
            return (
                DoctorCheck(
                    name="auth",
                    status="warn",
                    summary=f"mode {mode:04o} should be 0600 ({len(stored)} stored provider(s))",
                    detail=str(path),
                    fix=f"chmod 600 {path}",
                    duration_ms=(time.perf_counter() - t0) * 1000,
                ),
                stored,
            )

    return (
        DoctorCheck(
            name="auth",
            status="ok",
            summary=f"mode 0600 ({len(stored)} stored provider(s))",
            detail=str(path),
            duration_ms=(time.perf_counter() - t0) * 1000,
        ),
        stored,
    )


def _check_config_and_provider(
    workspace_root: Path | None,
    *,
    stored_providers: frozenset[str],
    strict: bool,
) -> tuple[DoctorCheck, DoctorCheck, Any | None]:
    t0 = time.perf_counter()
    if workspace_root is None:
        elapsed = (time.perf_counter() - t0) * 1000
        return (
            DoctorCheck(
                name="config",
                status="warn",
                summary="skipped (workspace check failed)",
                duration_ms=elapsed,
            ),
            DoctorCheck(
                name="provider",
                status="warn",
                summary="skipped (workspace check failed)",
                duration_ms=0.0,
            ),
            None,
        )

    from noah_code.config import ConfigError, config_sources, load_config

    try:
        config = load_config(workspace_root)
        sources = config_sources(workspace_root)
    except ConfigError as exc:
        elapsed = (time.perf_counter() - t0) * 1000
        return (
            DoctorCheck(
                name="config",
                status="fail",
                summary=str(exc),
                fix="Fix invalid settings in your Noah config.toml (`noah config show`).",
                duration_ms=elapsed,
            ),
            DoctorCheck(
                name="provider",
                status="warn",
                summary="skipped (configuration failed to load)",
                duration_ms=0.0,
            ),
            None,
        )

    config_check = DoctorCheck(
        name="config",
        status="ok",
        summary=f"model={config.model}, reasoning={config.reasoning_effort}, ui={config.ui.frontend}",
        detail=(
            f"user={sources['user'] or '(none)'}, "
            f"project={sources['project'] or '(none)'}, "
            f"session_dir={config.session_dir}"
        ),
        duration_ms=(time.perf_counter() - t0) * 1000,
    )

    p0 = time.perf_counter()
    from noah_code.providers import (
        DEFAULT_PROVIDER_MODELS,
        provider_info_for_model,
        ready_providers_from_env_and_auth,
    )

    active = provider_info_for_model(config.model, stored_providers=stored_providers)
    if active is None:
        provider_check = DoctorCheck(
            name="provider",
            status="ok",
            summary=f"custom alias or LiteLLM pass-through ({config.model})",
            duration_ms=(time.perf_counter() - p0) * 1000,
        )
        return config_check, provider_check, config

    if active.configured:
        provider_check = DoctorCheck(
            name="provider",
            status="ok",
            summary=f"{active.label} credentials ready ({config.model})",
            duration_ms=(time.perf_counter() - p0) * 1000,
        )
        return config_check, provider_check, config

    others = [
        (key, source)
        for key, source in ready_providers_from_env_and_auth(stored_providers=stored_providers)
        if key != active.key
    ]
    detail = (
        "Other ready providers: " + ", ".join(f"{key} ({source})" for key, source in others)
        if others
        else None
    )

    if active.key == "ollama":
        fix = "Install and start Ollama, or set OLLAMA_API_BASE"
        if others and (alt_model := DEFAULT_PROVIDER_MODELS.get(others[0][0])):
            fix = f"{fix}; or switch to a ready provider: noah --model {alt_model}"
        provider_check = DoctorCheck(
            name="provider",
            status="warn",
            summary=f"{active.label} not detected for {config.model}",
            detail=detail,
            fix=fix,
            duration_ms=(time.perf_counter() - p0) * 1000,
        )
        return config_check, provider_check, config

    status: CheckStatus = "fail" if strict else "warn"
    if active.key == "codex":
        fix = "Run `noah providers login codex`"
    else:
        fix = f"Export {active.credential_hint} or configure a key inside `noah` (Ctrl+L)"
    if others and (alt_model := DEFAULT_PROVIDER_MODELS.get(others[0][0])):
        fix = f"{fix}, or switch to a ready provider: noah --model {alt_model}"

    provider_check = DoctorCheck(
        name="provider",
        status=status,
        summary=f"{active.label} credentials missing for {config.model} ({active.credential_hint})",
        detail=detail,
        fix=fix,
        duration_ms=(time.perf_counter() - p0) * 1000,
    )
    return config_check, provider_check, config


def _check_textual() -> DoctorCheck:
    t0 = time.perf_counter()
    if importlib.util.find_spec("textual") is None:
        return DoctorCheck(
            name="textual",
            status="fail",
            summary="textual is not installed",
            fix="Reinstall noah-code to restore the textual dependency.",
            duration_ms=(time.perf_counter() - t0) * 1000,
        )
    try:
        version = importlib.metadata.version("textual")
    except importlib.metadata.PackageNotFoundError:
        version = "installed"
    return DoctorCheck(
        name="textual",
        status="ok",
        summary=f"textual {version} available",
        duration_ms=(time.perf_counter() - t0) * 1000,
    )


def _check_github(workspace_root: Path | None, *, deep: bool) -> DoctorCheck:
    t0 = time.perf_counter()
    gh_bin = shutil.which("gh")
    if gh_bin is None:
        return DoctorCheck(
            name="github",
            status="warn",
            summary="gh CLI not installed (PR commands unavailable)",
            fix="Install GitHub CLI (https://cli.github.com) and run: gh auth login",
            duration_ms=(time.perf_counter() - t0) * 1000,
        )

    if not deep and (
        os.environ.get("GH_TOKEN", "").strip() or os.environ.get("GITHUB_TOKEN", "").strip()
    ):
        return DoctorCheck(
            name="github",
            status="ok",
            summary="gh authenticated via environment token",
            duration_ms=(time.perf_counter() - t0) * 1000,
        )

    env = {**os.environ, "GH_PROMPT_DISABLED": "1", "GIT_TERMINAL_PROMPT": "0"}
    cwd = workspace_root if workspace_root is not None else None
    if deep:
        argv = [gh_bin, "auth", "status"]
        timeout = _GH_DEEP_TIMEOUT_SECONDS
        stdout_target: int = subprocess.PIPE
    else:
        # `gh auth token` checks local auth state without a ~500ms GitHub API round-trip;
        # redirect stdout to DEVNULL so the token value is never captured into memory.
        argv = [gh_bin, "auth", "token"]
        timeout = _GH_FAST_TIMEOUT_SECONDS
        stdout_target = subprocess.DEVNULL

    try:
        proc = subprocess.run(
            argv,
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            stdout=stdout_target,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return DoctorCheck(
            name="github",
            status="warn",
            summary=f"gh auth check timed out after {timeout:.1f}s",
            fix="Run `gh auth status` to inspect GitHub CLI authentication.",
            duration_ms=(time.perf_counter() - t0) * 1000,
        )
    except OSError as exc:
        return DoctorCheck(
            name="github",
            status="warn",
            summary=f"gh auth check failed: {exc}",
            fix="Run `gh auth login`",
            duration_ms=(time.perf_counter() - t0) * 1000,
        )

    if proc.returncode == 0:
        label = "gh authenticated (verified)" if deep else "gh authenticated"
        return DoctorCheck(
            name="github",
            status="ok",
            summary=label,
            duration_ms=(time.perf_counter() - t0) * 1000,
        )
    return DoctorCheck(
        name="github",
        status="warn",
        summary="gh not authenticated (PR commands unavailable)",
        fix="Run `gh auth login`",
        duration_ms=(time.perf_counter() - t0) * 1000,
    )


def _field(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _check_daemon(daemon_status_fn: Callable[[], Any] | None) -> DoctorCheck:
    t0 = time.perf_counter()
    probe = daemon_status_fn
    if probe is None:
        try:
            daemon_client: Any = importlib.import_module("noah_code.daemon_client")
        except ImportError:
            daemon_client = None
        probe = getattr(daemon_client, "daemon_status", None)

    if probe is None:
        return DoctorCheck(
            name="daemon",
            status="ok",
            summary="local mode (background daemon client not active)",
            duration_ms=(time.perf_counter() - t0) * 1000,
        )

    try:
        info = probe()
    except Exception as exc:  # noqa: BLE001 - diagnostics must remain resilient
        return DoctorCheck(
            name="daemon",
            status="warn",
            summary=f"daemon status check failed: {exc}",
            fix="Run `noah daemon status` or `noah daemon restart`.",
            duration_ms=(time.perf_counter() - t0) * 1000,
        )

    if info is None:
        return DoctorCheck(
            name="daemon",
            status="ok",
            summary="not running (starts automatically on demand)",
            duration_ms=(time.perf_counter() - t0) * 1000,
        )

    running = bool(_field(info, "running", False))
    pid = _field(info, "pid")
    version = _field(info, "version")
    socket_path = _field(info, "socket_path")
    error = _field(info, "error")
    stale = bool(_field(info, "stale", False))
    detail = str(socket_path) if socket_path else None

    if running:
        if version and str(version) != __version__:
            return DoctorCheck(
                name="daemon",
                status="warn",
                summary=f"running (pid={pid}, version={version}; CLI is {__version__})",
                detail=detail,
                fix="Run `noah daemon restart` to match the installed version.",
                duration_ms=(time.perf_counter() - t0) * 1000,
            )
        return DoctorCheck(
            name="daemon",
            status="ok",
            summary=f"running (pid={pid}, version={version or __version__})",
            detail=detail,
            duration_ms=(time.perf_counter() - t0) * 1000,
        )

    if error or stale:
        reason = str(error) if error else "stale daemon metadata"
        return DoctorCheck(
            name="daemon",
            status="warn",
            summary=f"not running ({reason})",
            detail=detail,
            fix="Run `noah daemon start` (or `noah daemon restart`).",
            duration_ms=(time.perf_counter() - t0) * 1000,
        )

    return DoctorCheck(
        name="daemon",
        status="ok",
        summary="not running (starts automatically on demand)",
        detail=detail,
        duration_ms=(time.perf_counter() - t0) * 1000,
    )


def _check_lsp(
    workspace_root: Path | None,
    loaded_config: Any | None = None,
    *,
    samples: Mapping[str, tuple[int, Path]] | None = None,
) -> DoctorCheck:
    """Fast, zero-subprocess LSP availability check using stdlib-only ``lsp_catalog``."""

    t0 = time.perf_counter()
    if workspace_root is None:
        return DoctorCheck(
            name="lsp",
            status="warn",
            summary="skipped (workspace check failed)",
            duration_ms=(time.perf_counter() - t0) * 1000,
        )

    from noah_code.lsp_catalog import (
        detect_project_root,
        detect_workspace_language_samples,
        install_hint_for_language,
        language_family,
        normalize_language,
        resolve_server_command,
    )

    lsp_cfg = getattr(loaded_config, "lsp", None) if loaded_config is not None else None
    if lsp_cfg is not None and not bool(getattr(lsp_cfg, "enabled", True)):
        return DoctorCheck(
            name="lsp",
            status="ok",
            summary="disabled in configuration",
            duration_ms=(time.perf_counter() - t0) * 1000,
        )

    detected = (
        samples
        if samples is not None
        else detect_workspace_language_samples(workspace_root, max_files=2000)
    )
    if not detected:
        return DoctorCheck(
            name="lsp",
            status="ok",
            summary="no supported source languages detected",
            duration_ms=(time.perf_counter() - t0) * 1000,
        )

    overrides = getattr(lsp_cfg, "servers", None) if lsp_cfg is not None else None
    use_project_binaries = (
        bool(getattr(lsp_cfg, "use_project_binaries", True)) if lsp_cfg is not None else True
    )
    disabled_langs = {
        normalize_language(str(item))
        for item in (getattr(lsp_cfg, "disabled_languages", None) or ())
        if str(item).strip()
    }

    auxiliary_data_langs = frozenset({"json", "jsonc", "yaml", "toml"})
    has_primary_languages = any(
        normalize_language(lang) not in auxiliary_data_langs for lang in detected
    )

    ready: list[str] = []
    missing: list[tuple[str, str]] = []
    disabled_seen: list[str] = []
    seen_families: set[str] = set()

    for language, (_count, sample_file) in detected.items():
        fam = language_family(language)
        if fam in seen_families:
            continue
        seen_families.add(fam)
        canonical = normalize_language(language)
        if canonical in disabled_langs:
            disabled_seen.append(fam)
            continue
        proj_root = detect_project_root(sample_file, workspace_root, language)
        resolved = resolve_server_command(
            language,
            proj_root,
            workspace_root,
            overrides=overrides,
            use_project_binaries=use_project_binaries,
        )
        if resolved is not None:
            exe_name = Path(resolved.command[0]).name
            ready.append(f"{fam} ({exe_name} via {resolved.source})")
        elif not has_primary_languages or canonical not in auxiliary_data_langs:
            hint = install_hint_for_language(language, proj_root)
            missing.append((fam, hint))

    elapsed = (time.perf_counter() - t0) * 1000
    if not missing:
        if not ready:
            return DoctorCheck(
                name="lsp",
                status="ok",
                summary=f"all detected languages disabled ({', '.join(disabled_seen[:6])})",
                duration_ms=elapsed,
            )
        shown = ", ".join(ready[:6])
        extra = f" (+{len(ready) - 6} more)" if len(ready) > 6 else ""
        return DoctorCheck(
            name="lsp",
            status="ok",
            summary=f"{len(ready)} ready: {shown}{extra}",
            duration_ms=elapsed,
        )

    missing_names = [fam for fam, _hint in missing]
    missing_shown = ", ".join(missing_names[:6])
    missing_extra = f" (+{len(missing_names) - 6} more)" if len(missing_names) > 6 else ""
    if ready:
        summary = f"{len(ready)} ready, {len(missing)} missing: {missing_shown}{missing_extra}"
        detail = "ready: " + ", ".join(ready[:8])
    else:
        summary = f"{len(missing)} language server(s) missing: {missing_shown}{missing_extra}"
        detail = None

    fix_parts: list[str] = []
    seen_hints: set[str] = set()
    for fam, hint in missing:
        if not hint or hint in seen_hints:
            continue
        seen_hints.add(hint)
        fix_parts.append(f"{fam}: {hint}")
        if len(fix_parts) >= 4:
            break
    fix = "; ".join(fix_parts) if fix_parts else None

    return DoctorCheck(
        name="lsp",
        status="warn",
        summary=summary,
        detail=detail,
        fix=fix,
        duration_ms=elapsed,
    )


def _check_llm_client(config: Any) -> DoctorCheck:
    t0 = time.perf_counter()
    try:
        from noah_code.llm import get_llm_client

        client = get_llm_client(config.model)
        resolved_model = getattr(client, "model", config.model)
        return DoctorCheck(
            name="llm",
            status="ok",
            summary=f"{type(client).__name__} ready (model={resolved_model})",
            duration_ms=(time.perf_counter() - t0) * 1000,
        )
    except Exception as exc:  # noqa: BLE001 - report clean failure without traceback
        return DoctorCheck(
            name="llm",
            status="fail",
            summary=f"LLM client initialization failed: {exc}",
            fix="Check your model name and provider configuration (`noah providers list`).",
            duration_ms=(time.perf_counter() - t0) * 1000,
        )


def run_doctor(
    workspace: Path,
    *,
    deep: bool = False,
    strict: bool = False,
    daemon_status_fn: Callable[[], Any] | None = None,
) -> DoctorReport:
    """Run parallel environment diagnostics for ``workspace``.

    Default mode avoids importing heavy LLM SDKs (``litellm``/``nooa``) and
    completes in well under 200 ms. Pass ``deep=True`` to also validate
    ``get_llm_client()`` initialization and live GitHub CLI auth status.
    """

    started = time.perf_counter()
    workspace_path = Path(workspace)

    python_check = _check_python()
    auth_check, stored_providers = _check_auth_file()
    workspace_check, workspace_root = _check_workspace(workspace_path)

    with ThreadPoolExecutor(max_workers=7, thread_name_prefix="noah-doctor") as pool:
        install_future: Future[DoctorCheck] = pool.submit(_check_install)
        git_future: Future[DoctorCheck] = pool.submit(_check_git, workspace_root)
        ripgrep_future: Future[DoctorCheck] = pool.submit(_check_ripgrep)
        sandbox_future: Future[DoctorCheck] = pool.submit(_check_sandbox)
        config_future: Future[tuple[DoctorCheck, DoctorCheck, Any | None]] = pool.submit(
            _check_config_and_provider,
            workspace_root,
            stored_providers=stored_providers,
            strict=strict,
        )
        textual_future: Future[DoctorCheck] = pool.submit(_check_textual)
        github_future: Future[DoctorCheck] = pool.submit(
            _check_github, workspace_root, deep=deep
        )
        daemon_future: Future[DoctorCheck] = pool.submit(_check_daemon, daemon_status_fn)
        lsp_samples_future: Future[dict[str, tuple[int, Path]]] | None = None
        if workspace_root is not None:
            from noah_code.lsp_catalog import detect_workspace_language_samples

            lsp_samples_future = pool.submit(
                detect_workspace_language_samples, workspace_root, max_files=2000
            )

        install_check = install_future.result()
        git_check = git_future.result()
        ripgrep_check = ripgrep_future.result()
        sandbox_check = sandbox_future.result()
        config_check, provider_check, loaded_config = config_future.result()
        textual_check = textual_future.result()
        github_check = github_future.result()
        daemon_check = daemon_future.result()
        lsp_samples = lsp_samples_future.result() if lsp_samples_future is not None else None

    lsp_check = _check_lsp(workspace_root, loaded_config, samples=lsp_samples)

    checks: list[DoctorCheck] = [
        python_check,
        install_check,
        workspace_check,
        git_check,
        ripgrep_check,
        sandbox_check,
        auth_check,
        config_check,
        provider_check,
        textual_check,
        github_check,
        daemon_check,
        lsp_check,
    ]

    if deep:
        if loaded_config is not None:
            checks.append(_check_llm_client(loaded_config))
        else:
            checks.append(
                DoctorCheck(
                    name="llm",
                    status="warn",
                    summary="skipped (configuration failed to load)",
                )
            )

    return DoctorReport(
        workspace=workspace_root if workspace_root is not None else workspace_path,
        version=__version__,
        checks=tuple(checks),
        duration_ms=(time.perf_counter() - started) * 1000,
        deep=deep,
        strict=strict,
    )


def format_doctor_report(report: DoctorReport, *, as_json: bool = False) -> str:
    """Render a ``DoctorReport`` as crisp human-readable text or JSON."""

    if as_json:
        return json.dumps(report.to_dict(), indent=2)

    badges: dict[CheckStatus, str] = {
        "ok": " ok ",
        "warn": "warn",
        "fail": "FAIL",
    }
    mode_suffix = " [deep]" if report.deep else ""
    lines = [
        f"Noah Code doctor  v{report.version}{mode_suffix}  ({report.duration_ms:.0f} ms)",
        f"workspace: {report.workspace}",
        "",
    ]
    for check in report.checks:
        badge = badges[check.status]
        lines.append(f"  [{badge}] {check.name:<10}  {check.summary}")
        if check.detail and check.status != "ok":
            lines.append(f"                     {check.detail}")
        if check.fix and check.status != "ok":
            lines.append(f"                     fix: {check.fix}")

    counts = report.counts
    verdict = "ok" if report.ok else "FAIL"
    lines.extend(
        [
            "",
            f"doctor: {verdict} ({counts['ok']} ok, {counts['warn']} warn, {counts['fail']} fail)",
        ]
    )
    return "\n".join(lines)
