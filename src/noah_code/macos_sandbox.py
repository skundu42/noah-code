"""Native macOS containment for NOOA's spawned CodeAct worker."""

from __future__ import annotations

import contextlib
import ctypes
import ctypes.util
import json
import os
import resource
import sys
import types
import unicodedata
from collections.abc import Iterable, Iterator
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any


class MacOSSandboxUnavailable(RuntimeError):
    """Raised when the native macOS sandbox cannot be installed."""


def _profile_path(path: str) -> str:
    """Quote an absolute path as a UTF-8 SBPL string literal."""
    return json.dumps(os.path.abspath(os.path.expanduser(path)), ensure_ascii=False)


def _expand_path_variants(path: str | Path, *, require_exists: bool = False) -> set[str]:
    raw = os.fspath(path)
    if not raw:
        return set()
    absolute = os.path.abspath(os.path.expanduser(raw))
    resolved = os.path.realpath(absolute)
    if require_exists and not os.path.exists(resolved):
        return set()
    candidates: set[str] = {absolute, resolved}
    current = absolute
    for _ in range(16):
        if not os.path.islink(current):
            break
        try:
            target = os.readlink(current)
        except OSError:
            break
        next_path = os.path.abspath(
            target if os.path.isabs(target) else os.path.join(os.path.dirname(current), target)
        )
        if next_path in candidates:
            break
        candidates.add(next_path)
        current = next_path
    variants: set[str] = set()
    for candidate in candidates:
        variants.update(
            {
                candidate,
                unicodedata.normalize("NFC", candidate),
                unicodedata.normalize("NFD", candidate),
            }
        )
    return variants


def _git_worktree_dirs(workspace_root: Path | str) -> list[Path]:
    """Return gitdir and commondir paths when ``workspace_root`` is a linked git worktree."""
    root = Path(workspace_root).expanduser().absolute()
    dot_git = root / ".git"
    if not dot_git.is_file() or dot_git.is_symlink():
        return []
    try:
        content = dot_git.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return []
    if not content.startswith("gitdir:"):
        return []
    raw_gitdir = content[len("gitdir:") :].strip()
    if not raw_gitdir:
        return []
    gitdir_abs = Path(raw_gitdir)
    if not gitdir_abs.is_absolute():
        gitdir_abs = root / gitdir_abs
    gitdir = gitdir_abs.resolve()
    home_resolved = Path.home().resolve()
    if (
        not gitdir.is_dir()
        or gitdir in {Path("/"), home_resolved}
        or not ((gitdir / "HEAD").is_file() or (gitdir / "commondir").is_file())
    ):
        return []
    dirs: list[Path] = [gitdir_abs]
    if gitdir != gitdir_abs:
        dirs.append(gitdir)

    commondir_file = gitdir / "commondir"
    if commondir_file.is_file() and not commondir_file.is_symlink():
        try:
            raw_common = commondir_file.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            raw_common = ""
        if raw_common:
            common_abs = Path(raw_common)
            if not common_abs.is_absolute():
                common_abs = gitdir / common_abs
            common = common_abs.resolve()
            if (
                common.is_dir()
                and common not in {Path("/"), home_resolved}
                and ((common / "HEAD").is_file() or (common / "objects").is_dir())
            ):
                if common_abs not in dirs:
                    dirs.append(common_abs)
                if common not in dirs:
                    dirs.append(common)
    return dirs


def build_macos_profile(read_paths: Iterable[str]) -> str:
    """Build a deny-by-default profile with read-only interpreter access.

    File metadata remains visible so Python can resolve imports and symlinks,
    while file contents are readable only below explicitly trusted runtime
    paths. The active repository is intentionally absent: workspace access must
    cross the parent-side approval broker.
    """
    roots: set[str] = set()
    for path in read_paths:
        if not path:
            continue
        roots.update(_expand_path_variants(path, require_exists=True))
    for system_path in (
        "/System/Library",
        "/usr/lib",
        "/private/var/db/dyld",
        "/usr/share/zoneinfo",
        "/var/db/timezone",
    ):
        roots.update(_expand_path_variants(system_path, require_exists=True))
    ancestors: set[str] = {"/"}
    for root in roots:
        parent = os.path.dirname(root)
        while parent and parent not in ancestors:
            ancestors.add(parent)
            next_parent = os.path.dirname(parent)
            if next_parent == parent:
                break
            parent = next_parent
    metadata_rules = "\n".join(f"    (literal {_profile_path(path)})" for path in sorted(ancestors))
    read_rules = "\n".join(f"    (subpath {_profile_path(path)})" for path in sorted(roots))
    return f"""(version 1)
(deny default)
(allow file-read-metadata
{metadata_rules}
{read_rules}
    (literal \"/dev/null\"))
(allow file-read-data
{read_rules}
    (literal \"/dev/null\"))
(allow file-write-data (literal \"/dev/null\"))
(allow file-ioctl (literal \"/dev/null\"))
(allow sysctl-read)
(allow mach-lookup)
(allow ipc-posix-shm)
(allow signal (target self))
"""


def build_macos_workspace_command_profile(workspace_root: Path | str) -> str:
    """Build a Seatbelt profile for workspace shell commands.

    Allows reading system/runtime paths and reading/writing ``workspace_root``
    and ``/tmp``, while explicitly denying access to ``~/.ssh``, ``~/.aws``,
    ``~/.gnupg``, and Noah's ``auth.json``.
    """

    import tempfile

    from noah_code.credentials import auth_file_path

    write_roots: set[str] = set()
    write_roots.update(_expand_path_variants(workspace_root, require_exists=False))
    for worktree_dir in _git_worktree_dirs(workspace_root):
        write_roots.update(_expand_path_variants(worktree_dir, require_exists=True))
    for tmp_candidate in ("/tmp", "/private/tmp"):
        write_roots.update(_expand_path_variants(tmp_candidate, require_exists=False))
    write_roots.update(_expand_path_variants(tempfile.gettempdir(), require_exists=True))

    read_roots: set[str] = set(write_roots)
    for core_system in (
        "/bin",
        "/sbin",
        "/usr",
        "/System",
        "/Library",
        "/etc",
        "/private/etc",
        "/private/var/db/dyld",
        "/dev",
    ):
        read_roots.update(_expand_path_variants(core_system, require_exists=False))
    for optional_runtime in (
        "/opt",
        "/usr/local",
        "/private/var/select",
        sys.prefix,
        sys.base_prefix,
        os.path.dirname(sys.executable),
    ):
        read_roots.update(_expand_path_variants(optional_runtime, require_exists=True))

    home = Path.home()
    denied_subpaths: set[str] = set()
    for secret_dir in (home / ".ssh", home / ".aws", home / ".gnupg"):
        denied_subpaths.update(_expand_path_variants(secret_dir, require_exists=False))

    denied_literals: set[str] = set()
    for secret_file in (
        auth_file_path(),
        home / ".local" / "share" / "noah-code" / "auth.json",
    ):
        denied_literals.update(_expand_path_variants(secret_file, require_exists=False))

    ancestors: set[str] = {"/"}
    for root in (*read_roots, *denied_subpaths, *denied_literals):
        parent = os.path.dirname(root)
        while parent and parent not in ancestors:
            ancestors.add(parent)
            next_parent = os.path.dirname(parent)
            if next_parent == parent:
                break
            parent = next_parent
    ancestors.difference_update(denied_subpaths)
    ancestors.difference_update(denied_literals)

    metadata_rules = "\n".join(f"    (literal {_profile_path(path)})" for path in sorted(ancestors))
    read_rules = "\n".join(f"    (subpath {_profile_path(path)})" for path in sorted(read_roots))
    write_rules = "\n".join(f"    (subpath {_profile_path(path)})" for path in sorted(write_roots))
    deny_rules = "\n".join(
        [
            *(f"    (subpath {_profile_path(path)})" for path in sorted(denied_subpaths)),
            *(f"    (literal {_profile_path(path)})" for path in sorted(denied_literals)),
        ]
    )
    return f"""(version 1)
(deny default)
(allow process-exec)
(allow process-fork)
(allow sysctl-read)
(allow mach-lookup)
(allow ipc-posix-shm)
(allow signal (target self))
(allow file-read-metadata
{metadata_rules}
{read_rules}
    (literal \"/dev/null\"))
(allow file-read*
{read_rules}
    (literal \"/dev/null\")
    (literal \"/dev/zero\")
    (literal \"/dev/random\")
    (literal \"/dev/urandom\"))
(allow file-write*
{write_rules}
    (literal \"/dev/null\")
    (literal \"/dev/zero\"))
(allow file-ioctl
    (literal \"/dev/null\")
    (literal \"/dev/tty\"))
(deny file-read*
{deny_rules})
(deny file-write*
{deny_rules})
"""


def _install_native_sandbox(profile: str) -> None:
    library = ctypes.util.find_library("sandbox")
    if not library:
        raise MacOSSandboxUnavailable("libsandbox is not available")
    sandbox = ctypes.CDLL(library)
    sandbox.sandbox_init.argtypes = [
        ctypes.c_char_p,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_char_p),
    ]
    sandbox.sandbox_init.restype = ctypes.c_int
    error = ctypes.c_char_p()
    result = sandbox.sandbox_init(profile.encode(), 0, ctypes.byref(error))
    if result == 0:
        return
    message = error.value.decode(errors="replace") if error.value else "unknown error"
    free_error = getattr(sandbox, "sandbox_free_error", None)
    if free_error is not None and error.value:
        free_error(error)
    raise MacOSSandboxUnavailable(f"sandbox_init failed: {message}")


def _apply_resource_limits(*, max_memory_mb: int, max_cpu_seconds: int) -> None:
    # macOS maps shared regions into a normal Python process at virtual sizes
    # far beyond RLIMIT_AS, while RLIMIT_DATA cannot be lowered reliably below
    # the inherited process footprint. Keep the parent-enforced wall timeout
    # and CPU limit; the argument remains explicit so this difference cannot be
    # mistaken for Linux's enforceable address-space cap.
    _ = max_memory_mb
    if max_cpu_seconds > 0:
        limit = max_cpu_seconds
        _, hard = resource.getrlimit(resource.RLIMIT_CPU)
        if hard != resource.RLIM_INFINITY:
            limit = min(limit, hard)
        resource.setrlimit(resource.RLIMIT_CPU, (limit, limit))


def _ensure_return_result(init: dict[str, Any]) -> None:
    """Rebind CodeAct's nested ``return_result`` after the pipe handshake."""

    builtins = init.setdefault("framework_builtins", {})
    if callable(builtins.get("return_result")):
        return
    call = builtins.get("_call")
    from nooa.strategies.codeact import _ReturnResultSignal
    from nooa.strategies.codeact_errors import positional_result

    def return_result(*args: Any, **kwargs: Any) -> None:
        if args:
            if len(args) > 1:
                raise ValueError("return_result() takes at most 1 positional argument")
            if kwargs:
                model_fields = getattr(getattr(call, "return_type", None), "model_fields", {})
                if "kind" not in model_fields:
                    raise ValueError("Cannot mix positional and keyword arguments")
                if "kind" in kwargs:
                    raise ValueError("return_result() got kind both positionally and by keyword")
                result = dict(kwargs)
                result["kind"] = args[0]
                raise _ReturnResultSignal(result=result)
            raise _ReturnResultSignal(result={"result": args[0]})
        positional = positional_result(kwargs, getattr(call, "return_type", None))
        raise _ReturnResultSignal(result=positional if positional is not None else kwargs)

    builtins["return_result"] = return_result


def _apply_env_allowlist(init: dict[str, Any]) -> None:
    """Scrub inherited process environment variables according to ``init['spec']``."""

    spec = init.get("spec")
    env_allowlist = getattr(spec, "env_allowlist", None)
    if env_allowlist is None:
        return
    from nooa.runtime.sandbox.guards import apply_env_allowlist

    apply_env_allowlist(tuple(env_allowlist))


class _WorkerBootstrapStub(types.ModuleType):
    """Minimal import-time placeholder for network/LLM libraries banned in the worker.

    ``nooa.strategies.codeact`` and ``nooa.decisions`` import ``litellm`` and
    ``httpx`` at module load time, even though the sandboxed worker has no
    network access and blocks those modules from cell code. Installing a
    temporary stub during worker bootstrap avoids importing ~1.2s of unused
    SDKs, and the stub is removed from ``sys.modules`` before Seatbelt or any
    cell code runs.
    """

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return type(name, (), {})


@contextlib.contextmanager
def _lean_worker_bootstrap() -> Iterator[None]:
    """Skip loading banned heavy network/LLM SDKs while bootstrapping the worker."""

    installed: list[str] = []
    if "litellm" not in sys.modules:
        stub = _WorkerBootstrapStub("litellm")
        stub.modify_params = True  # type: ignore[attr-defined]
        stub.disable_aiohttp_transport = True  # type: ignore[attr-defined]
        sys.modules["litellm"] = stub
        installed.append("litellm")
    if "httpx" not in sys.modules:
        sys.modules["httpx"] = _WorkerBootstrapStub("httpx")
        installed.append("httpx")
    try:
        yield
    finally:
        for name in installed:
            if isinstance(sys.modules.get(name), _WorkerBootstrapStub):
                sys.modules.pop(name, None)


def _preimport_worker_runtime() -> Any:
    """Import NOOA's worker and namespace dependencies before Seatbelt activates."""

    import nooa.agentdoc  # noqa: F401
    import nooa.agentdoc.introspect  # noqa: F401
    import nooa.agentdoc.visibility  # noqa: F401
    import nooa.runtime.actor  # noqa: F401
    import nooa.runtime.restrictions  # noqa: F401
    import nooa.runtime.sandbox.guards  # noqa: F401
    import nooa.runtime.sandbox.readonly  # noqa: F401
    import nooa.strategies.codeact  # noqa: F401
    import nooa.strategies.codeact_errors  # noqa: F401
    import nooa.strategies.current_call  # noqa: F401
    from nooa.runtime.namespace_providers import cell_namespace_names
    from nooa.runtime.sandbox.worker import worker_main

    # Warm any lazy namespace provider loaders before the filesystem locks down.
    with contextlib.suppress(Exception):
        cell_namespace_names()
    return worker_main


def macos_worker_main(
    conn: Connection,
    profile: str,
    max_memory_mb: int,
    max_cpu_seconds: int,
) -> None:  # pragma: no cover - executed in a spawned worker
    """Recv init after spawn, install irreversible guards, then enter NOOA's loop.

    Supports both cold startup (single ``init`` payload) and two-phase
    pre-warming (``init["prewarm"] = True``): in pre-warm mode, all imports,
    resource limits, Seatbelt confinement, and ``SANDBOX_ENV_ALLOWLIST``
    scrubbing run eagerly, the child signals ``{"type": "ready"}`` over
    msgpack, and then parks on ``conn.recv()`` waiting for either a turn-scoped
    ``{"op": "bind", ...}`` message or ``{"op": "shutdown"}``.
    """
    try:
        with _lean_worker_bootstrap():
            init = conn.recv()
            if not isinstance(init, dict):
                raise TypeError(f"sandbox worker init must be a dict, got {type(init).__name__}")
            from noah_code.nooa_compat import (
                install_cell_literal_preservation,
                install_sandbox_boundary_compat,
                set_sandbox_allowed_type_keys,
            )

            install_cell_literal_preservation()
            install_sandbox_boundary_compat()
            set_sandbox_allowed_type_keys(init.get("allowed_type_keys"))
            if not init.get("prewarm"):
                _ensure_return_result(init)
            worker_main = _preimport_worker_runtime()
        _apply_resource_limits(
            max_memory_mb=max_memory_mb,
            max_cpu_seconds=max_cpu_seconds,
        )
        _install_native_sandbox(profile)
        _apply_env_allowlist(init)
        if init.get("prewarm"):
            from nooa.runtime.sandbox import wire

            wire.send(conn, {"type": "ready"})
            try:
                bind = conn.recv()
            except (EOFError, OSError):
                return
            if not isinstance(bind, dict) or bind.get("op") == "shutdown":
                return
            if bind.get("op") != "bind":
                raise ValueError(f"unexpected prewarm op: {bind.get('op')!r}")
            bound_builtins = bind.get("framework_builtins")
            if isinstance(bound_builtins, dict):
                init["framework_builtins"] = dict(bound_builtins)
            if "allowed_type_keys" in bind:
                init["allowed_type_keys"] = bind["allowed_type_keys"]
                set_sandbox_allowed_type_keys(bind["allowed_type_keys"])
            if "max_error" in bind:
                init["max_error"] = bind["max_error"]
            if "error_tail" in bind:
                init["error_tail"] = bind["error_tail"]
            if "max_media" in bind:
                init["max_media"] = bind["max_media"]
            _ensure_return_result(init)
    except BaseException as exc:  # noqa: BLE001 - child must fail closed
        with contextlib.suppress(Exception):
            from nooa.runtime.sandbox import wire

            wire.send(conn, {"type": "fatal", "error": f"{type(exc).__name__}: {exc}"})
        os._exit(3)

    worker_main(conn, init)
