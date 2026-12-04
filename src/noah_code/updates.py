"""Version checks and uv-managed self-updates."""

from __future__ import annotations

import contextlib
import http.client
import importlib
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import typing
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from packaging.version import InvalidVersion, Version

from noah_code import __version__

PACKAGE_NAME = "noah-code"
PYPI_METADATA_URL = "https://pypi.org/pypi/noah-code/json"
AUTO_UPDATE_LOCK_STALE_SECONDS = 3600.0
InstallMethod = Literal["uv tool", "pipx", "editable", "pip"]

_SYSTEM_UV_CANDIDATES: tuple[Path, ...] = (
    Path("/opt/homebrew/bin/uv"),
    Path("/usr/local/bin/uv"),
)

_UPGRADE_HINTS: dict[InstallMethod, str] = {
    "uv tool": f"uv tool upgrade --no-build {PACKAGE_NAME}",
    "pipx": f"pipx upgrade {PACKAGE_NAME}",
    "editable": "git pull && uv sync",
    "pip": f"pip install -U {PACKAGE_NAME}",
}


class UpdateError(RuntimeError):
    """An update check or installation could not be completed."""


@dataclass(frozen=True)
class UpdateStatus:
    current: str
    latest: str

    @property
    def available(self) -> bool:
        try:
            return Version(self.latest) > Version(self.current)
        except InvalidVersion as exc:
            raise UpdateError(f"invalid package version returned by index: {exc}") from exc


@dataclass(frozen=True)
class UpgradePlan:
    method: InstallMethod
    can_self_upgrade: bool
    command: str


def _state_path() -> Path:
    root = os.environ.get("XDG_STATE_HOME") or str(Path.home() / ".local" / "state")
    return Path(root).expanduser() / "noah-code" / "update.json"


def _read_state() -> dict[str, object]:
    path = _state_path()
    try:
        value = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def _write_state(state: dict[str, object]) -> None:
    path = _state_path()
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    path.parent.chmod(0o700)
    fd, temporary = tempfile.mkstemp(prefix=".update-", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(state, stream, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        Path(temporary).chmod(0o600)
        os.replace(temporary, path)
    finally:
        with contextlib.suppress(FileNotFoundError):
            Path(temporary).unlink()


def is_update_dismissed(version: str) -> bool:
    """Return True when the user explicitly skipped prompts for ``version``."""

    target = version.strip()
    if not target:
        return False
    dismissed = _read_state().get("dismissed_version")
    if not isinstance(dismissed, str):
        return False
    cleaned = dismissed.strip()
    if not cleaned:
        return False
    if cleaned == target:
        return True
    try:
        return Version(cleaned) == Version(target)
    except InvalidVersion:
        return False


def dismiss_update_version(version: str) -> None:
    """Persist ``dismissed_version`` in update.json while preserving all other state keys."""

    target = version.strip()
    if not target:
        return
    state = _read_state()
    state["dismissed_version"] = target
    _write_state(state)


def _preserve_dismissed_version(
    next_state: dict[str, object],
    prior_state: dict[str, object],
) -> None:
    """Keep any persisted ``dismissed_version`` across periodic update-state refreshes."""

    current = _read_state().get("dismissed_version")
    dismissed = (
        current
        if isinstance(current, str) and current.strip()
        else prior_state.get("dismissed_version")
    )
    if isinstance(dismissed, str) and dismissed.strip():
        next_state["dismissed_version"] = dismissed.strip()


def _lock_path() -> Path:
    return _state_path().parent / "auto-update.lock"


def _acquire_auto_update_lock(
    *, stale_after: float = AUTO_UPDATE_LOCK_STALE_SECONDS
) -> typing.IO[str] | None:
    """Claim the auto-update slot for this process, or None if someone else holds it.

    Guards against two concurrent processes both passing the interval check and
    running `uv tool upgrade` at the same time. A lock older than `stale_after`
    is treated as abandoned and taken over.
    """

    path = _lock_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        path.parent.chmod(0o700)
    except OSError:
        return None
    for _ in range(2):
        try:
            handle = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            try:
                if time.time() - path.stat().st_mtime <= stale_after:
                    return None
            except OSError:
                return None
            with contextlib.suppress(OSError):
                path.unlink()
            continue
        except OSError:
            return None
        return os.fdopen(handle, "w")
    return None


def _release_auto_update_lock(handle: typing.IO[str] | None) -> None:
    if handle is None:
        return
    held_identity: tuple[int, int] | None = None
    with contextlib.suppress(OSError, ValueError):
        stat = os.fstat(handle.fileno())
        held_identity = (stat.st_dev, stat.st_ino)
    with contextlib.suppress(OSError):
        handle.close()
    lock_path = _lock_path()
    with contextlib.suppress(OSError):
        if held_identity is not None:
            current = lock_path.stat()
            if (current.st_dev, current.st_ino) != held_identity:
                return
        lock_path.unlink()


def _env_truthy(name: str) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    return raw not in {"", "0", "false", "no", "off"}


def update_checks_disabled(
    *,
    config: object | None = None,
    check_enabled: bool | None = None,
) -> bool:
    """Return True when update checks are opted out via config, env, or CI."""

    if check_enabled is False:
        return True
    if config is not None:
        updates_cfg = getattr(config, "updates", config)
        if getattr(updates_cfg, "check_enabled", True) is False:
            return True
    if _env_truthy("NOAH_CODE_NO_UPDATE_CHECK"):
        return True
    return _env_truthy("CI")


def find_uv() -> Path | None:
    configured = os.environ.get("NOAH_CODE_UV", "").strip()
    uv_install_dir = os.environ.get("UV_INSTALL_DIR", "").strip()
    xdg_bin_home = os.environ.get("XDG_BIN_HOME", "").strip()
    found = shutil.which("uv")
    candidates: list[Path | None] = [
        Path(configured).expanduser() if configured else None,
        Path(found) if found else None,
        Path(uv_install_dir).expanduser() / "uv" if uv_install_dir else None,
        Path(xdg_bin_home).expanduser() / "uv" if xdg_bin_home else None,
        Path.home() / ".local" / "bin" / "uv",
        Path.home() / ".cargo" / "bin" / "uv",
        *_SYSTEM_UV_CANDIDATES,
    ]
    for candidate in candidates:
        if candidate and candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate.resolve()
    return None


def _prefix_inside(directory: Path) -> bool:
    try:
        Path(sys.prefix).resolve().relative_to(directory.expanduser().resolve())
    except (OSError, ValueError):
        return False
    return True


def is_uv_tool_install(uv: Path | None = None) -> bool:
    uv_tool_dir = os.environ.get("UV_TOOL_DIR", "").strip()
    if uv_tool_dir:
        return _prefix_inside(Path(uv_tool_dir))
    executable = uv or find_uv()
    if executable is None:
        return False
    try:
        result = subprocess.run(
            [str(executable), "tool", "dir"],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
        raw_dir = result.stdout.strip()
        if not raw_dir:
            return False
        tools_dir = Path(raw_dir).expanduser().resolve()
        Path(sys.prefix).resolve().relative_to(tools_dir)
    except (OSError, subprocess.SubprocessError, ValueError):
        return False
    return True


def _is_pipx_install() -> bool:
    for env_name in ("PIPX_LOCAL_VENVS", "PIPX_HOME"):
        raw = os.environ.get(env_name, "").strip()
        if raw and _prefix_inside(Path(raw)):
            return True
    try:
        prefix_posix = Path(sys.prefix).resolve().as_posix().lower()
    except OSError:
        prefix_posix = Path(sys.prefix).as_posix().lower()
    return "/pipx/venvs/" in prefix_posix


def _is_editable_install() -> bool:
    try:
        here = Path(__file__).resolve()
        if (
            here.parent.name == "noah_code"
            and here.parent.parent.name == "src"
            and (here.parent.parent.parent / "pyproject.toml").is_file()
        ):
            return True
    except OSError:
        pass
    try:
        direct_url = importlib.metadata.distribution(PACKAGE_NAME).read_text("direct_url.json")
        if direct_url:
            parsed = json.loads(direct_url)
            if isinstance(parsed, dict):
                dir_info = parsed.get("dir_info")
                if isinstance(dir_info, dict) and dir_info.get("editable") is True:
                    return True
    except (importlib.metadata.PackageNotFoundError, OSError, json.JSONDecodeError):
        pass
    return False


def detect_install_method(
    uv: Path | None = None,
    *,
    allow_uv_tool: bool = True,
) -> InstallMethod:
    """Best-effort detection of how noah-code was installed."""

    if _is_pipx_install():
        return "pipx"
    if allow_uv_tool:
        uv_tool_dir = os.environ.get("UV_TOOL_DIR", "").strip()
        if uv_tool_dir and _prefix_inside(Path(uv_tool_dir)):
            return "uv tool"
    if _is_editable_install():
        return "editable"
    if allow_uv_tool and is_uv_tool_install(uv):
        return "uv tool"
    return "pip"


def upgrade_command_hint(method: InstallMethod) -> str:
    """Return the exact upgrade command for an installation method."""

    return _UPGRADE_HINTS[method]


def describe_upgrade_plan() -> UpgradePlan:
    """Inspect how noah-code is installed and whether it can self-upgrade via uv.

    Note: may invoke ``uv tool dir`` when ``UV_TOOL_DIR`` is unset, so callers
    on an interactive UI loop should run this off the main thread.
    """

    uv = find_uv()
    method = detect_install_method(uv)
    can_self_upgrade = method == "uv tool" and uv is not None
    command = upgrade_command_hint(method)
    return UpgradePlan(
        method=method,
        can_self_upgrade=can_self_upgrade,
        command=command,
    )


def _daemon_meta_exists() -> bool:
    try:
        daemon_paths: Any = importlib.import_module("noah_code.daemon_paths")
        meta_path = daemon_paths.resolve_daemon_paths().meta_path
        if isinstance(meta_path, Path) and meta_path.is_file():
            return True
    except Exception:  # noqa: BLE001 - optional module
        pass

    candidates: list[Path] = []
    for env_name in ("NOAH_DAEMON_DIR", "NOAH_CODE_DAEMON_DIR"):
        raw = os.environ.get(env_name, "").strip()
        if raw:
            candidates.append(Path(raw).expanduser() / "daemon.json")
    xdg_runtime = os.environ.get("XDG_RUNTIME_DIR", "").strip()
    if xdg_runtime:
        candidates.append(Path(xdg_runtime).expanduser() / "noah-code" / "daemon.json")
    xdg_state = os.environ.get("XDG_STATE_HOME", "").strip()
    state_root = Path(xdg_state).expanduser() if xdg_state else Path.home() / ".local" / "state"
    candidates.append(state_root / "noah-code" / "run" / "daemon.json")
    return any(path.is_file() for path in candidates)


def _find_noah_binary() -> Path | None:
    prefix_bin = Path(sys.prefix) / "bin" / "noah"
    if prefix_bin.is_file() and os.access(prefix_bin, os.X_OK):
        return prefix_bin
    found = shutil.which("noah")
    return Path(found) if found else None


def _restart_daemon_after_upgrade() -> bool:
    """Best-effort daemon restart hook after a successful self-upgrade."""

    try:
        daemon_client: Any = importlib.import_module("noah_code.daemon_client")
    except ImportError:
        daemon_client = None

    restart_fn = getattr(daemon_client, "restart_daemon_if_idle", None)
    if callable(restart_fn):
        try:
            restart_fn()
            return True
        except Exception:  # noqa: BLE001 - restart failure must never fail upgrade
            return False

    if not _daemon_meta_exists():
        return False

    noah_bin = _find_noah_binary()
    if noah_bin is None:
        return False
    try:
        result = subprocess.run(
            [str(noah_bin), "daemon", "restart", "--if-running"],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
        return result.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def check_for_update(*, timeout: float = 5.0) -> UpdateStatus:
    request = urllib.request.Request(
        PYPI_METADATA_URL,
        headers={"Accept": "application/json", "User-Agent": f"noah-code/{__version__}"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
            raw = response.read(1_000_001)
    except (OSError, http.client.HTTPException) as exc:
        raise UpdateError(f"could not query PyPI: {exc}") from exc
    if len(raw) > 1_000_000:
        raise UpdateError("PyPI response exceeded 1 MB")
    try:
        payload = json.loads(raw)
        latest = payload["info"]["version"]
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        raise UpdateError("PyPI returned invalid package metadata") from exc
    if not isinstance(latest, str):
        raise UpdateError("PyPI returned an invalid version")
    status = UpdateStatus(current=__version__, latest=latest)
    _ = status.available  # validate both versions before returning
    return status


def upgrade(*, uv: Path | None = None, timeout: float = 300.0) -> str:
    executable = uv or find_uv()
    if executable is None:
        method = detect_install_method(None, allow_uv_tool=False)
        hint = upgrade_command_hint(method)
        raise UpdateError(
            f"uv was not found; this appears to be a {method} install — update it with: "
            f"{hint} (or reinstall noah-code with the documented installer)"
        )
    if not is_uv_tool_install(executable):
        method = detect_install_method(executable, allow_uv_tool=False)
        hint = upgrade_command_hint(method)
        raise UpdateError(
            f"this copy is not a uv tool install ({method} install); update it with: {hint}"
        )
    try:
        result = subprocess.run(
            [str(executable), "tool", "upgrade", "--no-build", PACKAGE_NAME],
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise UpdateError(f"could not run uv: {exc}") from exc
    output = "\n".join(part.strip() for part in (result.stdout, result.stderr) if part.strip())
    if result.returncode != 0:
        raise UpdateError(output or f"uv exited with status {result.returncode}")
    _restart_daemon_after_upgrade()
    return output or "uv completed the update"


def maybe_auto_update(
    *,
    interval_hours: int,
    timeout: float,
    config: object | None = None,
    check_enabled: bool | None = None,
) -> str | None:
    """Install a newer release at most once per interval for uv tool installs."""

    if update_checks_disabled(config=config, check_enabled=check_enabled):
        return None
    state = _read_state()
    now = time.time()
    auto_checked_at = state.get("auto_checked_at", 0)
    if isinstance(auto_checked_at, int | float) and now - auto_checked_at < interval_hours * 3600:
        return None
    uv = find_uv()
    if uv is None or not is_uv_tool_install(uv):
        return None

    lock = _acquire_auto_update_lock()
    if lock is None:
        return None  # another process is already updating
    try:
        next_state: dict[str, object] = {
            "auto_checked_at": now,
            "checked_at": now,
            "current": __version__,
        }
        try:
            status = check_for_update(timeout=timeout)
            next_state["latest"] = status.latest
            if not status.available:
                _preserve_dismissed_version(next_state, state)
                _write_state(next_state)
                return None
            output = upgrade(uv=uv)
            next_state["updated_to"] = status.latest
            _preserve_dismissed_version(next_state, state)
            _write_state(next_state)
            return (
                f"noah-code {status.current} was updated to {status.latest}; "
                "rerun your command to use the new version\n" + output
            )
        except UpdateError as exc:
            next_state["error"] = str(exc)
            _preserve_dismissed_version(next_state, state)
            _write_state(next_state)
            return None
    finally:
        _release_auto_update_lock(lock)


def _cached_status_from_state(state: dict[str, object]) -> UpdateStatus | None:
    latest = state.get("latest")
    if not isinstance(latest, str):
        return None
    try:
        cached = UpdateStatus(current=__version__, latest=latest)
        return cached if cached.available else None
    except UpdateError:
        return None


def read_cached_update_notice(
    *,
    config: object | None = None,
    check_enabled: bool | None = None,
) -> UpdateStatus | None:
    """Read any cached update availability purely from local update.json (0 network)."""

    if update_checks_disabled(config=config, check_enabled=check_enabled):
        return None
    return _cached_status_from_state(_read_state())


def maybe_check_for_update(
    *,
    interval_hours: int,
    timeout: float,
    config: object | None = None,
    check_enabled: bool | None = None,
) -> UpdateStatus | None:
    """Return an available update at most once per interval, reusing cached availability."""

    if update_checks_disabled(config=config, check_enabled=check_enabled):
        return None
    state = _read_state()
    now = time.time()
    checked_at = state.get("checked_at", 0)
    if isinstance(checked_at, int | float) and now - checked_at < interval_hours * 3600:
        return _cached_status_from_state(state)

    next_state: dict[str, object] = {"checked_at": now, "current": __version__}
    if "auto_checked_at" in state:
        next_state["auto_checked_at"] = state["auto_checked_at"]
    try:
        status = check_for_update(timeout=timeout)
        next_state["latest"] = status.latest
        _preserve_dismissed_version(next_state, state)
        _write_state(next_state)
        return status if status.available else None
    except UpdateError as exc:
        next_state["error"] = str(exc)
        _preserve_dismissed_version(next_state, state)
        _write_state(next_state)
        return None


def check_update_in_background(
    callback: Callable[[UpdateStatus], object],
    *,
    interval_hours: int = 24,
    timeout: float = 3.0,
    config: object | None = None,
    check_enabled: bool | None = None,
) -> threading.Thread | None:
    """Check for updates on a daemon thread so offline DNS stalls never block exit."""

    if update_checks_disabled(config=config, check_enabled=check_enabled):
        return None

    def _worker() -> None:
        try:
            status = maybe_check_for_update(
                interval_hours=interval_hours,
                timeout=timeout,
                config=config,
                check_enabled=check_enabled,
            )
            if status is not None:
                callback(status)
        except Exception:  # noqa: BLE001 - background checks must never crash the host
            return

    thread = threading.Thread(target=_worker, name="noah-update-check", daemon=True)
    thread.start()
    return thread
