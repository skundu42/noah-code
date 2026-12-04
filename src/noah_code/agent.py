"""CodingAgent - InteractiveAgent for repository work."""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import inspect
import multiprocessing as mp
import os
import platform
import site
import sys
import sysconfig
import threading
import time
import types
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Annotated, Any, Literal

from nooa import Agent, Context, Skill, hidden, strategy
from nooa.agentdoc import spec
from nooa.config import CodeActConfig, LoopGuardConfig, PredictConfig
from nooa.context_blocks import ToolCallEvent
from nooa.context_blocks.formatter import MarkdownBlockFormatter
from nooa.errors.hints import RUN_COMMAND, register_hint
from nooa.interactive import Done, InteractiveAgent, NeedInput, Waiting
from nooa.runtime.channels import Channel
from nooa.runtime.restrictions import RESTRICTED_MODULES, RestrictionsConfig
from nooa.runtime.sandbox import wire, worker
from nooa.runtime.sandbox.config import FileRule, SandboxConfig, resolve_spec
from nooa.runtime.sandbox.executor import SandboxedExecutor
from nooa.runtime.sandbox.serialization import effective_error_limit
from nooa.storage.markers import nosnapshot
from nooa.strategies import CodeActStrategy
from nooa.strategies.current_call import CurrentCall
from nooa.tools import TodoManager
from nooa.tools._results import StreamDone, StreamEvent
from nooa.tools.shell_tools import ShellTools
from nooa.tools.todo import Todo, TodoComment

from noah_code import nooa_compat
from noah_code.approvals import ApprovalBroker
from noah_code.config import NoahCodeConfig
from noah_code.instructions import load_repo_instructions
from noah_code.macos_sandbox import build_macos_profile, macos_worker_main
from noah_code.permissions import PermissionEngine
from noah_code.predict import ISOLATED_PREDICT_CONTEXT, LeanPredictStrategy
from noah_code.snapshots import SnapshotJournal
from noah_code.tool_contracts import ToolContracts
from noah_code.tools.git_tools import GitTools
from noah_code.tools.github_tools import GithubTools
from noah_code.tools.lsp_tools import LSPTools
from noah_code.tools.media_tools import MediaTools
from noah_code.tools.memory_tools import MemoryTools
from noah_code.tools.plan_tools import PlanTools
from noah_code.tools.process_tools import ProcessTools
from noah_code.tools.question_tools import QuestionTools
from noah_code.tools.task_tools import TaskActivity, TaskResult, TaskTools
from noah_code.tools.web_tools import WebTools
from noah_code.tools.workspace_tools import WorkspaceMutationCoordinator, WorkspaceTools
from noah_code.workspace import Workspace

nooa_compat.install_cell_literal_preservation()
nooa_compat.install_sandbox_boundary_compat()


def _interpreter_read_rules() -> tuple[FileRule, ...]:
    """Paths needed by the sandboxed interpreter, excluding host data such as /etc."""
    candidates: list[str] = [
        sys.prefix,
        sys.base_prefix,
        sys.exec_prefix,
        os.path.dirname(sys.executable),
        os.path.dirname(os.path.realpath(sys.executable)),
    ]
    for key in ("stdlib", "platstdlib", "purelib", "platlib"):
        value = sysconfig.get_path(key)
        if value:
            candidates.append(value)
    with suppress(AttributeError):  # pragma: no cover - implementation-specific Python
        candidates.extend(site.getsitepackages())
    if getattr(site, "ENABLE_USER_SITE", False):
        with suppress(AttributeError):  # pragma: no cover - implementation-specific Python
            user_site = site.getusersitepackages()
            if user_site:
                candidates.append(user_site)
    if Path("/usr/share/zoneinfo").exists():
        candidates.append("/usr/share/zoneinfo")

    sys_name = platform.system()
    if sys_name == "Linux":
        for lib_dir in ("/lib", "/lib64", "/usr/lib", "/usr/lib64"):
            if Path(lib_dir).exists():
                candidates.append(lib_dir)
    elif sys_name == "Darwin":
        exec_roots = (
            str(Path(sys.base_prefix).expanduser().resolve()),
            os.path.realpath(sys.executable),
        )
        for prefix in ("/opt/homebrew", "/usr/local"):
            if any(root == prefix or root.startswith(prefix + "/") for root in exec_roots):
                for subdir in ("lib", "opt"):
                    candidate = f"{prefix}/{subdir}"
                    if Path(candidate).exists():
                        candidates.append(candidate)

    seen: set[str] = set()
    rules: list[FileRule] = []
    for raw in candidates:
        expanded = Path(raw).expanduser().absolute()
        for path in (str(expanded), str(expanded.resolve())):
            if path not in seen and Path(path).exists():
                seen.add(path)
                rules.append(FileRule(path=path, access="read"))
    if Path("/dev/null").exists():
        rules.append(FileRule(path="/dev/null", access="read_write"))
    return tuple(rules)


_LOCAL_MODEL_PREFIXES: tuple[str, ...] = (
    "ollama/",
    "ollama_chat/",
    "lm_studio/",
    "lmstudio/",
    "vllm/",
    "llamacpp/",
    "llama.cpp/",
    "local/",
)
_SMALL_CONTEXT_THRESHOLD = 32_768
_LOCAL_FALLBACK_CONTEXT_WINDOW = 32_768
_ADAPTIVE_COMPACTION_MAX_TOKENS = 400_000


def _is_local_model_name(model_name: str | None) -> bool:
    cleaned = (model_name or "").strip().lower()
    return any(cleaned.startswith(prefix) for prefix in _LOCAL_MODEL_PREFIXES)


def _resolve_model_name(config: NoahCodeConfig, llm: Any) -> str:
    llm_model = getattr(llm, "model", None)
    if isinstance(llm_model, str) and llm_model.strip() and llm_model.strip() != "fake-model":
        return llm_model.strip()
    return (config.model or "").strip()


def _llm_capabilities(llm: Any) -> Any:
    """Return attached ModelCapabilities from any wrapped or raw LLM client."""

    seen: set[int] = set()
    current = llm
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        caps = (
            getattr(current, "_model_capabilities", None)
            or getattr(current, "capabilities", None)
            or getattr(current, "model_capabilities", None)
        )
        if caps is not None:
            return caps
        current = getattr(current, "_inner", None)
    return None


def _effective_context_window(config: NoahCodeConfig, llm: Any) -> int | None:
    """Resolve the best available context window, staying compatible with optional capabilities."""

    raw_cw = getattr(llm, "context_window", None)
    if isinstance(raw_cw, int) and not isinstance(raw_cw, bool) and raw_cw > 0:
        return raw_cw

    caps = _llm_capabilities(llm)
    cap_cw = getattr(caps, "context_window", None) if caps is not None else None
    if isinstance(cap_cw, int) and not isinstance(cap_cw, bool) and cap_cw > 0:
        return cap_cw

    llm_model = getattr(llm, "model", None)
    model_name = (
        llm_model.strip()
        if isinstance(llm_model, str) and llm_model.strip() and llm_model.strip() != "fake-model"
        else (config.model.strip() if llm is None else "")
    )
    if model_name:
        with suppress(Exception):
            from noah_code import model_catalog

            resolver = getattr(model_catalog, "resolve_model_capabilities", None)
            if callable(resolver):
                resolved = resolver(model_name)
                resolved_cw = getattr(resolved, "context_window", None)
                if isinstance(resolved_cw, int) and resolved_cw > 0:
                    return resolved_cw
            known = model_catalog.known_context_window(model_name)
            if isinstance(known, int) and known > 0:
                return known
        if _is_local_model_name(model_name):
            return _LOCAL_FALLBACK_CONTEXT_WINDOW

    if _is_local_model_name(config.model) and (
        llm is None or getattr(llm, "model", None) in {None, "", "fake-model"}
    ):
        return _LOCAL_FALLBACK_CONTEXT_WINDOW
    return None


def _is_small_or_local_model(config: NoahCodeConfig, llm: Any) -> bool:
    """Detect small-context (<= 32k) or local models needing leaner prompts and extra retries."""

    caps = _llm_capabilities(llm)
    tier = getattr(caps, "model_tier", None) if caps is not None else None
    if isinstance(tier, str) and tier.lower() in {"small", "local"}:
        return True

    model_name = _resolve_model_name(config, llm)
    if _is_local_model_name(model_name):
        return True

    cw = _effective_context_window(config, llm)
    return cw is not None and cw <= _SMALL_CONTEXT_THRESHOLD


SANDBOX_ENV_ALLOWLIST: tuple[str, ...] = (
    "PATH",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "TERM",
    "TMPDIR",
    "PYTHONUTF8",
    "NO_COLOR",
)


def _codeact_config(config: NoahCodeConfig, llm: Any = None) -> CodeActConfig:
    unsafe = config.unsafe_inprocess_code_execution
    restricted_imports = (
        (RESTRICTED_MODULES - frozenset({"urllib", "http"}))
        | frozenset(
            {
                "urllib.request",
                "urllib.robotparser",
                "http.client",
                "http.server",
                "http.cookiejar",
                "nooa",
                "nooa_cli",
                "noah_code",
            }
        )
    )
    small_or_local = _is_small_or_local_model(config, llm)
    loop_guard = (
        LoopGuardConfig(repeat_threshold=4, window=12, max_outcome_chars=400)
        if small_or_local
        else LoopGuardConfig(repeat_threshold=6, window=15, max_outcome_chars=500)
    )
    return CodeActConfig(
        # None = no iteration cap; budgets (tokens/cost/time) remain the brakes.
        max_iterations=config.max_iterations,
        max_retries=6 if small_or_local else 3,
        max_result_retries=3,
        cell_timeout=config.cell_timeout,
        translate_tool_calls=True,
        loop_guard=loop_guard,
        execution_backend="inprocess" if unsafe else "sandbox",
        restrictions=RestrictionsConfig(restricted_imports=restricted_imports),
        sandbox=SandboxConfig(
            filesystem=True,
            workspace=None,
            allow=_interpreter_read_rules(),
            system_paths=False,
            network=False,
            env_allowlist=SANDBOX_ENV_ALLOWLIST,
            max_memory_mb=512,
            max_cpu_seconds=max(1, int(config.cell_timeout)),
            require=True,
        ),
    )


_SANDBOX_EXACT_PATHS: frozenset[tuple[str, ...]] = frozenset(
    {
        ("git", "diff"),
        ("git", "log"),
        ("git", "status"),
        ("github", "list"),
        ("github", "view"),
        ("github", "create"),
        ("github", "push"),
        ("github", "checkout"),
        ("github", "comment"),
        ("plan", "read"),
        ("plan", "write"),
        ("plan", "enter"),
        ("plan", "exit_to_build"),
        ("memory", "list"),
        ("memory", "save"),
        ("memory", "forget"),
        ("message",),
        ("mode",),
        ("workspace_root",),
        ("tools", "list"),
        ("tools", "help"),
        ("ws", "edit"),
        ("ws", "inspect"),
        ("ws", "checks"),
        ("ws", "apply_patch"),
        ("ws", "apply_unified_diff"),
        ("ws", "list"),
        ("ws", "list_files"),
        ("ws", "read"),
        ("ws", "read_output"),
        ("ws", "replace"),
        ("ws", "run"),
        ("ws", "search"),
        ("ws", "write"),
        ("ws", "write_file"),
        ("lsp", "call_hierarchy"),
        ("lsp", "changed_symbols"),
        ("lsp", "definition"),
        ("lsp", "diagnostics"),
        ("lsp", "document_symbols"),
        ("lsp", "hover"),
        ("lsp", "implementation"),
        ("lsp", "references"),
        ("lsp", "rename_apply"),
        ("lsp", "rename_preview"),
        ("lsp", "repository_map"),
        ("lsp", "workspace_symbols"),
        ("media", "consume"),
        ("media", "pending"),
        ("ask", "question"),
        ("ask", "questions"),
        ("web", "fetch"),
        ("web", "search"),
        ("task", "list"),
        ("task", "run"),
        ("task", "run_many"),
        ("task", "collaborate"),
        ("task", "orchestrate"),
        ("task", "team"),
        ("task", "start"),
        ("task", "follow_up"),
        ("task", "status"),
        ("task", "wait"),
        ("task", "cancel"),
        ("task", "diff"),
        ("task", "apply"),
        ("task", "cleanup"),
        ("skills", "list_skills"),
        ("skills", "activate"),
        ("processes", "input"),
        ("processes", "open_terminal"),
        ("processes", "terminal_run"),
        ("processes", "terminal_status"),
        ("processes", "close_terminal"),
        ("processes", "logs"),
        ("processes", "start"),
        ("processes", "status"),
        ("processes", "stop"),
        *(
            ("todos", name)
            for name in (
                "add",
                "get",
                "done",
                "complete",
                "reopen",
                "remove",
                "clear",
                "clear_done",
                "update",
                "activate",
                "deactivate",
                "active",
                "add_dep",
                "remove_dep",
                "set_var",
                "del_var",
                "get_var",
                "comment",
                "comments",
                "list_todos",
                "status",
                "to_dict",
                "from_dict",
            )
        ),
    }
)
_SANDBOX_VALUE_PATHS: frozenset[tuple[str, ...]] = frozenset({("mode",), ("workspace_root",)})


class _PermissionSandboxedExecutor(SandboxedExecutor):
    """Broker only permission-gated agent capabilities back into the parent."""

    _max_media: int = 100

    _EXACT_PATHS = _SANDBOX_EXACT_PATHS
    _VALUE_PATHS = _SANDBOX_VALUE_PATHS
    _READONLY_BLOCKED_PATHS = frozenset({
        ("lsp", "rename_apply"),
        ("plan", "write"),
        ("plan", "exit_to_build"),
        ("memory", "save"),
        ("memory", "forget"),
        ("task", "apply"),
        ("task", "cleanup"),
    })

    def __init__(
        self,
        agent: Any,
        config: SandboxConfig,
        *,
        cell_timeout: float | None,
        framework_builtins: dict[str, Any] | None = None,
        restrictions: Any = None,
        max_error: int | None = None,
        error_tail: int | None = None,
        max_media_attachments: int | None = None,
    ) -> None:
        super().__init__(
            agent,
            config,
            cell_timeout=cell_timeout,
            framework_builtins=framework_builtins,
            restrictions=restrictions,
            max_error=max_error,
            error_tail=error_tail,
            max_media_attachments=max_media_attachments,
        )
        self._codec = wire.Codec(_sandbox_codec_types(agent))
        self._inflight_task: asyncio.Task[Any] | None = None
        self._recv_generation: int = 0
        self._recv_active_lock = threading.Lock()
        self._recv_active_event: threading.Event | None = None
        self._req_generations: dict[int, int] = {}

    def _next_id(self) -> int:
        with suppress(RuntimeError):
            self._inflight_task = asyncio.current_task()
        req_id = super()._next_id()
        lock = getattr(self, "_recv_active_lock", None)
        if lock is not None:
            with lock:
                self._req_generations[req_id] = self._recv_generation
        return req_id

    def _recv_until_result(
        self, req_id: int, deadline: float | None, loop: asyncio.AbstractEventLoop
    ) -> dict[str, Any]:
        from nooa.runtime.sandbox.errors import WorkerDiedError

        lock = getattr(self, "_recv_active_lock", None)
        if lock is None:
            return super()._recv_until_result(req_id, deadline, loop)
        done = threading.Event()
        with lock:
            expected_gen = self._req_generations.pop(req_id, self._recv_generation)
            if expected_gen != self._recv_generation:
                raise WorkerDiedError("sandbox cell was cancelled")
            self._recv_active_event = done
        try:
            return super()._recv_until_result(req_id, deadline, loop)
        finally:
            done.set()
            with lock:
                if self._recv_active_event is done:
                    self._recv_active_event = None

    def _start_worker(self) -> None:
        parent_conn, child_conn = self._ctx.Pipe(duplex=True)
        init = {
            "agent": self._agent,
            "framework_builtins": self._framework_builtins,
            "restrictions": self._restrictions,
            "spec": self._spec,
            "max_error": self._max_error,
            "error_tail": self._error_tail,
            "max_media": self._max_media,
            "allowed_type_keys": frozenset(self._codec.types.keys()),
        }
        proc = self._ctx.Process(
            target=worker.worker_main,
            args=(child_conn, init),
            daemon=True,
            name="nooa-sandbox-worker",
        )
        proc.start()
        child_conn.close()
        self._conn = parent_conn
        self._proc = proc

    async def _cancel_active_worker(self) -> None:
        async with self._lock:
            active_done: threading.Event | None = None
            lock = getattr(self, "_recv_active_lock", None)
            if lock is not None:
                with lock:
                    self._recv_generation += 1
                    self._req_generations.clear()
                    active_done = self._recv_active_event
            proc = self._proc
            if proc is not None and proc.is_alive():
                with suppress(Exception):
                    proc.terminate()
            await self._aterminate_worker()
            if active_done is not None:
                await asyncio.to_thread(active_done.wait, 2.0)

    async def run_cell(self, code: str, *, execution_count: int = 1) -> Any:
        current = asyncio.current_task()
        try:
            return await super().run_cell(code, execution_count=execution_count)
        except asyncio.CancelledError:
            if getattr(self, "_inflight_task", None) is current:
                self._inflight_task = None
                await asyncio.shield(self._cancel_active_worker())
            raise
        finally:
            if getattr(self, "_inflight_task", None) is current:
                self._inflight_task = None

    @classmethod
    def _path_allowed(cls, path: tuple[str, ...]) -> bool:
        if not path or any(not part or part.startswith("_") for part in path):
            return False
        if path[0] == "v" and len(path) <= 2:
            return True
        return path in cls._EXACT_PATHS or any(
            allowed[: len(path)] == path for allowed in cls._EXACT_PATHS
        )

    def _approved_path(self, path: tuple[str, ...]) -> bool:
        if not path or any(not part or part.startswith("_") for part in path):
            return False
        if getattr(self._agent, "_readonly", False) and path in self._READONLY_BLOCKED_PATHS:
            return False
        approved_roots: set[str] = getattr(self._agent, "_sandbox_approved_roots", set())
        return self._path_allowed(path) or path[0] in approved_roots

    def _walk_path(self, path: list[str]) -> Any:
        if not self._approved_path(tuple(path)):
            display = ".".join(path) or "<root>"
            raise PermissionError(f"sandbox broker access denied: self.{display}")
        return super()._walk_path(path)

    async def _dispatch_tool_call(self, msg: dict[str, Any]) -> dict[str, Any]:
        path = msg.get("path")
        kind = msg.get("kind")
        normalized = (
            tuple(path)
            if isinstance(path, list) and all(isinstance(part, str) for part in path)
            else ()
        )
        state = len(normalized) == 2 and normalized[0] == "v"
        allowed = self._approved_path(normalized)
        if kind == "setattr":
            # Only variable reassignment mutates host state. Capability objects,
            # methods and private attributes must never be replaced by a cell.
            allowed = allowed and state and not callable(msg.get("value"))
        elif kind == "call":
            allowed = allowed and (
                normalized in self._EXACT_PATHS - self._VALUE_PATHS
                or (
                    len(normalized) > 1
                    and normalized[0] not in {"todos", "v"}
                    and normalized[0] in getattr(self._agent, "_sandbox_approved_roots", set())
                )
            )
        elif kind == "iter":
            allowed = allowed and state
        elif kind != "attr":
            allowed = False
        if not allowed:
            display = ".".join(normalized) or "<root>"
            return {
                "ok": False,
                "error_type": "PermissionError",
                "error": f"sandbox broker access denied: {kind} self.{display}",
            }
        if kind == "attr" and not state and normalized not in self._VALUE_PATHS:
            # Even a picklable capability stays behind the broker. Variables and
            # scalar metadata cross as copies; tools cross only as proxies.
            return {"ok": True, "result": None, "proxy": True}
        if kind == "call" and normalized == ("skills", "activate"):
            args = msg.get("args") or ()
            kwargs = msg.get("kwargs") or {}
            raw_names = (
                args[0]
                if args
                else kwargs.get("patterns")
                if "patterns" in kwargs
                else kwargs.get("names", ())
            )
            names = [raw_names] if isinstance(raw_names, str) else list(raw_names or ())
            engine = getattr(self._agent, "_engine", None) or getattr(self._agent, "engine", None)
            approvals = getattr(self._agent, "_approvals", None) or getattr(
                self._agent, "approvals", None
            )
            try:
                if engine is None or approvals is None:
                    raise PermissionError("sandbox skill activation requires a permission broker")
                for skill_name in names:
                    decision = engine.decide("skill", str(skill_name), tool="skill")
                    await approvals.require(decision)
            except Exception as exc:
                return {
                    "ok": False,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            response = await super()._dispatch_tool_call(msg)
            if response.get("ok"):
                approved = getattr(self._agent, "_sandbox_approved_roots", None)
                skills = getattr(self._agent, "skills", None)
                if isinstance(approved, set) and skills is not None:
                    for skill_name in names:
                        attr = nooa_compat.skill_attribute(skills, str(skill_name))
                        if attr:
                            approved.add(attr)
                emit_deltas = getattr(self._agent, "_emit_mutable_context_deltas", None)
                if callable(emit_deltas):
                    emit_deltas()
            return response
        response = await super()._dispatch_tool_call(msg)
        if kind == "call" and response.get("error_type") in {"TypeError", "ValueError"}:
            contracts = getattr(self._agent, "tools", None)
            if isinstance(contracts, ToolContracts):
                hint = contracts.hint(normalized)
                if hint:
                    response["call_hint"] = hint
        return response


_CORE_SANDBOX_DATA_TYPES: tuple[type, ...] = (
    Todo,
    TodoComment,
    Done,
    NeedInput,
    Waiting,
    TaskResult,
    TaskActivity,
    StreamEvent,
    StreamDone,
)


def _sandbox_codec_types(agent: Any) -> dict[str, type]:
    """Build the declared data-type allowlist for worker->parent msgpack decoding."""
    allowed_roots = {path[0] for path in _SANDBOX_EXACT_PATHS}
    approved_roots = set(getattr(agent, "_sandbox_approved_roots", set()) or ())
    attached_skills: list[Any] = []
    for root in sorted(allowed_roots | approved_roots):
        try:
            attr = getattr(agent, root)
        except Exception:
            continue
        if isinstance(attr, (Skill, TodoManager)):
            attached_skills.append(attr)
    return nooa_compat.collect_sandbox_data_types(
        agent,
        extra_types=_CORE_SANDBOX_DATA_TYPES,
        extra_objects=attached_skills,
    )


def _spawn_safe_local_agent(agent: Any) -> Any:
    """Empty instance of ``type(agent)`` for the spawned worker's local ``self``.

    The worker only needs the class (module globals and callable classification).
    Pickling the live agent into ``multiprocessing`` spawn copies Textual, MCP,
    and shell file descriptors into CPython's ``fds_to_keep`` list, which 3.12
    rejects as ``ValueError: bad value(s) in fds_to_keep``. Empty class stubs
    for attached skills restore async callable classification and ``doc(self)``
    parity without carrying any live instance state or FDs.
    """
    cls: Any = type(agent)
    try:
        stub = object.__new__(cls)
    except TypeError:
        stub = cls.__new__(cls)
    allowed_roots = {path[0] for path in _SANDBOX_EXACT_PATHS}
    approved_roots = set(getattr(agent, "_sandbox_approved_roots", set()) or ())
    value_roots = {path[0] for path in _SANDBOX_VALUE_PATHS}
    for root in sorted(allowed_roots | approved_roots):
        if root in value_roots or root == "v":
            continue
        try:
            attr = getattr(agent, root)
        except Exception:
            continue
        if not isinstance(attr, (Skill, TodoManager, ToolContracts)):
            continue
        attr_cls: Any = type(attr)
        try:
            attr_stub = object.__new__(attr_cls)
        except TypeError:
            continue
        if _pipe_picklable(attr_stub):
            with suppress(Exception):
                object.__setattr__(stub, root, attr_stub)
    return stub


_OMIT = object()
# ``spawnv_passfds`` is process-global; patch and restore it as one critical section.
_SPAWN_PASSFDS_LOCK = threading.RLock()


def _pipe_picklable(value: Any) -> bool:
    try:
        from multiprocessing.reduction import ForkingPickler

        ForkingPickler.dumps(value)
    except Exception:
        return False
    return True


def _spawn_safe_value(value: Any) -> Any:
    """Drop modules and other objects that cannot cross a spawn pipe."""

    if isinstance(value, types.ModuleType):
        return _OMIT
    if isinstance(value, CurrentCall):
        safe_kwargs = _spawn_safe_value(value.kwargs) if isinstance(value.kwargs, dict) else {}
        safe_param_specs = (
            _spawn_safe_value(value.param_specs) if isinstance(value.param_specs, dict) else {}
        )
        safe_return_type = value.return_type if _pipe_picklable(value.return_type) else None
        stripped = dataclasses.replace(
            value,
            args=(),
            kwargs=safe_kwargs if isinstance(safe_kwargs, dict) else {},
            return_type=safe_return_type,
            session_locals={},
            execution_locals={},
            param_specs=safe_param_specs if isinstance(safe_param_specs, dict) else {},
            execution_namespace=None,
            seeded_locals={},
            namespace_before={},
        )
        return stripped if _pipe_picklable(stripped) else _OMIT
    if isinstance(value, dict):
        return {
            key: item
            for key, item in ((name, _spawn_safe_value(item)) for name, item in value.items())
            if item is not _OMIT
        }
    if isinstance(value, list | tuple):
        items = [item for item in (_spawn_safe_value(item) for item in value) if item is not _OMIT]
        return type(value)(items)
    if _pipe_picklable(value):
        return value
    return _OMIT


def _spawn_safe_framework_builtins(builtins: dict[str, Any]) -> dict[str, Any]:
    """Keep only pipe-picklable CodeAct builtins.

    ``filter_mro_module_globals(type(agent))`` rebuilds imported modules in the
    worker. Nested ``return_result`` is rebound after the child receives init.
    """
    return {
        name: item
        for name, item in ((key, _spawn_safe_value(value)) for key, value in builtins.items())
        if item is not _OMIT
    }


@contextmanager
def _unique_spawn_passfds() -> Iterator[None]:
    """Keep only open, unique inherit-FDs; CPython 3.12 rejects the rest."""
    import multiprocessing.util as util
    import os

    with _SPAWN_PASSFDS_LOCK:
        original = util.spawnv_passfds

        def _inherit_fds(passfds: Any) -> tuple[int, ...]:
            kept: list[int] = []
            for fd in sorted({int(fd) for fd in passfds}):
                if fd < 0:
                    continue
                try:
                    os.fstat(fd)
                except OSError:
                    continue
                kept.append(fd)
            return tuple(kept)

        def _spawnv(path: Any, args: Any, passfds: Any) -> Any:
            return original(path, args, _inherit_fds(passfds))

        util.spawnv_passfds = _spawnv
        try:
            yield
        finally:
            util.spawnv_passfds = original


class _MacOSPermissionSandboxedExecutor(_PermissionSandboxedExecutor):
    """NOOA brokered worker contained with macOS's native sandbox profile."""

    def __init__(
        self,
        agent: Any,
        config: SandboxConfig,
        *,
        cell_timeout: float | None,
        framework_builtins: dict[str, Any] | None = None,
        restrictions: Any = None,
        max_error: int | None = None,
        error_tail: int | None = None,
        max_media_attachments: int | None = None,
    ) -> None:
        # NOOA probes specifically for Linux Landlock/seccomp. Preserve
        # its worker and broker implementation, but install equivalent native
        # macOS guards in the child before NOOA enters its execution loop.
        worker_config = config.model_copy(
            update={
                "filesystem": False,
                "network": True,
                "env_allowlist": config.env_allowlist,
                "max_memory_mb": 0,
                "max_cpu_seconds": 0,
            }
        )
        self._agent = agent
        self._config = worker_config
        self._cell_timeout = cell_timeout
        self._framework_builtins = framework_builtins or {}
        self._restrictions = restrictions
        self._max_error = effective_error_limit(max_error)
        self._error_tail = error_tail
        self._max_media = max_media_attachments if max_media_attachments is not None else 100
        self._spec = resolve_spec(worker_config)
        self._codec = wire.Codec(_sandbox_codec_types(agent))
        self._inflight_task: asyncio.Task[Any] | None = None
        self._recv_generation: int = 0
        self._recv_active_lock = threading.Lock()
        self._recv_active_event: threading.Event | None = None
        self._req_generations: dict[int, int] = {}
        self._degraded: list[str] = []
        # Forking a multithreaded Textual process can deadlock in inherited
        # locks and is deprecated on macOS/Python 3.12. This custom executor's
        # initialization payload is spawn-safe, so start a clean interpreter.
        self._ctx = mp.get_context("spawn")
        self._proc: mp.process.BaseProcess | None = None
        self._conn: Any = None
        self._lock = asyncio.Lock()
        self._req_id = 0
        self._closed = False
        self._disabled = False
        self._macos_profile = build_macos_profile(rule.path for rule in config.allow)
        self._macos_max_memory_mb = config.max_memory_mb
        self._macos_max_cpu_seconds = config.max_cpu_seconds

    def _start_worker(self) -> None:
        parent_conn, child_conn = self._ctx.Pipe(duplex=True)
        proc = self._ctx.Process(
            target=macos_worker_main,
            args=(
                child_conn,
                self._macos_profile,
                self._macos_max_memory_mb,
                self._macos_max_cpu_seconds,
            ),
            daemon=True,
            name="nooa-macos-sandbox-worker",
        )
        with _unique_spawn_passfds():
            proc.start()
        child_conn.close()
        self._conn = parent_conn
        self._proc = proc
        try:
            # Send the worker payload over the pipe after spawn. Pickling it as
            # Process args registers every Connection/socket in CPython's
            # fds_to_keep list (duplicates, closed handles, MCP stdio).
            parent_conn.send(
                {
                    "agent": _spawn_safe_local_agent(self._agent),
                    "framework_builtins": _spawn_safe_framework_builtins(self._framework_builtins),
                    "restrictions": self._restrictions,
                    "spec": self._spec,
                    "max_error": self._max_error,
                    "error_tail": self._error_tail,
                    "max_media": self._max_media,
                    "allowed_type_keys": frozenset(self._codec.types.keys()),
                }
            )
        except Exception:
            self._terminate_worker()
            raise


def _cache_first_block_order(base: list[str] | None) -> list[str]:
    """Stable-prefix-first ordering: static instructions before volatile blocks."""

    stable_blocks = (
        "repo_instructions",
        "agents",
        "skills",
        "subagent",
        "workspace",
    )
    return [
        *(block for block in (base or []) if block not in stable_blocks),
        *stable_blocks,
    ]


def _summarization_token_limit(config: NoahCodeConfig, llm: Any) -> int:
    """Resolve an adaptive history budget that scales smoothly with context_window.

    Preserves explicit ``summarization.max_tokens``, ``summarization.trigger_ratio``,
    and ``efficiency.context_token_budget`` overrides while allowing large-context
    models (128k-1M+) to utilize their window and protecting small/local models
    (8k-32k) from overflowing.
    """

    if config.summarization.max_tokens is not None:
        return config.summarization.max_tokens

    cw = _effective_context_window(config, llm)
    if cw is None:
        return config.efficiency.context_token_budget

    reserve = min(16_000, int(cw * 0.30))
    safe_ceiling = max(1, cw - reserve)
    if "trigger_ratio" in config.summarization.model_fields_set:
        target = min(int(cw * config.summarization.trigger_ratio), safe_ceiling)
    else:
        target = min(int(cw * 0.72), safe_ceiling, _ADAPTIVE_COMPACTION_MAX_TOKENS)

    target = max(1, target)
    if "context_token_budget" in config.efficiency.model_fields_set:
        return min(target, config.efficiency.context_token_budget)
    return target


_NOAH_CODEACT_INSTRUCTIONS = """## Noah CodeAct

Use `execute_python(code)` for work and `return_result(...)` to finish; plain
prose does neither. Cell state persists; parameters and `self` are preloaded.
Every `self.ws.*` call is async (`await` it). `self.message(text)` is
synchronous—never await it.

### Project Instructions (`AGENTS.md` / `CLAUDE.md`)

`# Repo Instructions` (`AGENTS.md`, `CLAUDE.md`, `.noah-code/instructions.md`)
and any `[Scoped directory instructions]` are authoritative project rules:
strictly follow their build/test commands, package manager, code style,
architecture, and constraints unless overruled by the user or safety policy.
More specific directory instructions refine broader outer instructions.

### Tools

- Inspect signatures and examples via `print(self.tools.help("ws"))`;
  `self.tools.list()` lists groups. On argument errors, read help first.
- Batch independent reads/searches in one cell via `await self.ws.inspect(files=[...], searches=[...])`
  or `await asyncio.gather(...)` instead of one call per turn.
- `await self.ws.list(pattern="**/*", path=".")` -> `list[str]`.
  `await self.ws.read(path, lines=None)` -> Match anchor with `.text`
  (`lines=60` reads first 60 lines). `search` returns Matches plus `.stdout`.
- Prefer `anchor = await self.ws.read(path)` then
  `await self.ws.replace(anchor, new_text)` over retyping whitespace.
  `self.ws.edit(path, old, new)` takes exactly three arguments; two-argument calls are invalid.
  Batch edits: `await self.ws.apply_patch([{"path": "a.py", "old": "return 1", "new": "return 2"}])`
  (`old=None` creates, `new=None` deletes); `self.ws.apply_unified_diff` takes git hunks.
- Run `await self.ws.run(command)` and check returncode/stdout/stderr.
  `read_only=True` skips approval only for commands the engine recognizes as
  read-only; it is rejected for pytest, uv, Python, builds, and mutations.
- Validate edits and inspect `await self.ws.checks()`; fix failures and rerun
  stale checks before DONE. If blocked, explain and return NeedInput.
- Long jobs: `self.processes` (`start/logs/status/input/stop` or
  `open_terminal/terminal_run/terminal_status/close_terminal`).
- Use `self.web.fetch/search` (read-only), `self.github` for PRs,
  `self.ask.question` for choices, `self.plan.write/enter/exit_to_build` for
  plans (never `set_mode`), and `self.memory.save` for standing conventions.
- Delegate bounded work via `self.task.run`, `run_many`, `collaborate`,
  `orchestrate(objective, subtasks, isolate=True)` for parallel multi-agent waves,
  `start(..., isolate=True)` (`status/wait/cancel/follow_up/diff/apply/cleanup`),
  or `self.task.team(objective, workflow="build")` (`review`/`investigate` are
  read-only; delegation alone is not completion).
- If `self.media` has pending images, `show()` each consumed image first.

### Workflow and safety

For conversational replies, call `self.message(...)` and finish. For coding,
use todos for multi-step work, preserve unrelated changes, and edit narrowly.
Never claim a command passed unless its successful result was observed.
In plan mode do not mutate; follow an active plan without expanding scope.
Do not commit, push, publish, or create external resources unless asked.
Do not read secrets or expose sensitive values. `--yolo` applies only when the
host was explicitly launched for a throwaway workspace.

Sandboxed cells forbid host/system imports (`os`, `glob`, `pathlib`, `sys`, `subprocess`,
`shutil`, `nooa`, `noah_code` — use `self.ws.*` instead), dynamic execution, `input`, and
attaching callables to `self`.

End with Done, NeedInput, or Waiting (`Waiting` requires a running job and `on=[...]`).
Call `return_result(Done(explanation="..."))`; never pass a bare string, which has
the wrong type.
"""

_NOAH_CODEACT_INSTRUCTIONS_COMPACT = """## Noah CodeAct

Use `execute_python(code)` for actions and `return_result(Done(explanation="..."))`
to finish (never pass a bare string). Every `self.ws.*` call is async (`await` it).
`self.message(text)` is synchronous—never await it.

### Key Tools
- `print(self.tools.help("ws"))` for exact signatures; `self.tools.list()` for groups.
- Batch reads/searches: `await self.ws.inspect(files=[...], searches=[...])` or `await asyncio.gather(...)`.
- Read/search: `anchor = await self.ws.read(path, lines=None)` (`.text`), `await self.ws.search(pattern)`, `await self.ws.list("**/*")`.
- Edit: `await self.ws.replace(anchor, new_text)`, `await self.ws.edit(path, old, new)` (3 args), `await self.ws.write(path, content)`, or `await self.ws.apply_patch([{"path": ..., "old": ..., "new": ...}])`.
- Shell: `res = await self.ws.run(cmd)` (`read_only=True` only for read-only commands; rejected for pytest/uv/builds). Check `res.returncode`, `res.stdout`, `res.stderr`.

### Rules
Follow `# Repo Instructions` and any `[Scoped directory instructions]`. Edit narrowly,
verify edits before `Done`, never claim unobserved passes, never read secrets, and do not
commit/push unless asked. Sandboxed cells forbid `os`/`glob`/`pathlib`/`sys`/`subprocess`/`nooa`/`noah_code` (use `self.ws.*`).
"""

_NOAH_EXECUTION_CONTEXT = """Inside `execute_python`, parameters and `self` are in scope and state persists
across cells. Available: `print`, `pprint`, `doc`, `return_result`, `Done`,
`NeedInput`, `Waiting`, `asyncio`, and `typing`. Inspect the API with
`print(self.tools.help("ws.read"))`; nested proxies hide signatures. Noah's
internal imports are not part of the agent-facing contract.
"""

_OBSERVABILITY_EVENT_TYPES = (
    "LLMCallStart",
    "LLMCallEnd",
    "LLMResponse",
    "Reasoning",
    "Error",
)


def _forward_observability_events(source: Any, target: Any) -> list[Any]:
    """Forward runtime evidence without copying model-visible history."""

    if source is target:
        return []

    def forward(event: Any) -> None:
        target.add(event, record=False)

    return [source.on(event_type, forward) for event_type in _OBSERVABILITY_EVENT_TYPES]


class _AuxiliaryPredictor(Agent):
    """Stateless one-shot helpers for non-coding model work."""

    def __init__(self, llm: Any, *, cache_namespace: str) -> None:
        super().__init__(llm=llm)
        self._agent_id = cache_namespace

    @strategy(
        LeanPredictStrategy(PredictConfig(output_serialization="tool_call")),
        context=ISOLATED_PREDICT_CONTEXT,
    )
    async def name_session(self, user_message: str) -> str:
        """Create a specific 2-5 word coding-session title. Return only the title.

        Do not include quotes, punctuation, generic words like "task", or claims
        beyond the user's request. Keep useful identifiers when present.
        """

        ...

    @strategy(
        LeanPredictStrategy(PredictConfig(output_serialization="tool_call")),
        context=ISOLATED_PREDICT_CONTEXT,
    )
    async def distill_result(self, transcript: str) -> str:
        """Compress one subagent transcript into an evidence-preserving parent report.

        Return only useful sections as short plain lines without markdown headers:
        Findings - concrete answers with exact paths and symbols.
        Changes - files edited and what changed.
        Validation - commands and exact observed outcomes.
        Open - unresolved problems or user questions.

        Omit empty sections, chatter, raw output, and superseded attempts. Never
        invent success. Preserve identifiers, commands, and numbers. Maximum 1200
        characters.
        """

        ...

    @strategy(
        LeanPredictStrategy(PredictConfig(output_serialization="tool_call")),
        context=ISOLATED_PREDICT_CONTEXT,
    )
    async def distill_memories(self, turn: str) -> str:
        """Extract only standing project conventions that should persist across sessions.

        Return EMPTY when there is none; otherwise return at most eight `MEMORY:`
        lines. Include conventions such as package managers, forbidden paths, or
        PR-title style. Never include secrets, task status, or one-off bugs.
        """

        ...


class _PermissionCodeActStrategy(CodeActStrategy):
    async def execute(self, runtime: Any, call: Any) -> Any:
        ledger = runtime.agent._coordinator.verification
        self._verification_since = time.time()
        self._verification_started_in_plan = runtime.agent.engine.mode == "plan"
        self._verification_revision = await ledger.revision() if ledger is not None else None
        return await super().execute(runtime, call)

    async def _process_tool_calls(
        self,
        tool_calls: list[Any],
        runtime: Any,
        builtins: dict[str, Any],
        session: Any,
        call: Any,
        return_type: Any,
        event_id: str,
        preserve_llm_response: bool = False,
    ) -> Any:
        prior_event_tags = set(runtime.event_manager.keys())
        result = await super()._process_tool_calls(
            tool_calls, runtime, builtins, session, call, return_type, event_id, preserve_llm_response
        )
        if not result.completed or not isinstance(result.final_value, Done):
            return result
        # Shared checkout changes/checks can belong to a concurrent parent.
        # A role forbidden to edit may finish by reporting those failures.
        if runtime.agent._readonly or (
            self._verification_started_in_plan and runtime.agent.engine.mode == "plan"
        ):
            return result
        ledger = runtime.agent._coordinator.verification
        if ledger is None:
            return result
        current = await ledger.revision()
        # A read-only investigation may legitimately finish by reporting failures.
        # Only hold edited work to validation observed during this same execution.
        if current is not None and current == self._verification_revision:
            return result
        blockers = await ledger.completion_blockers(since=self._verification_since)
        if blockers:
            from nooa.context_blocks import ResultStatus, ToolResult
            from nooa.events import Feedback

            evidence = "\n".join(
                f"- {row['state']}: {row['command'][:400]}" for row in blockers[:8]
            )
            deferred = (
                "Completion deferred: workspace changes have unresolved verification.\n"
                f"{evidence}\n"
                "Fix failures and rerun these checks against the current files. "
                "If blocked, report the reason and return NEED_INPUT. "
                "Use self.ws.checks() for details."
            )
            # NOOA records acceptance before returning the completion candidate.
            # Correct only return events produced by this batch, including the
            # synthetic event emitted for an inline/explicit Python return.
            for tag, event in runtime.event_manager.items():
                if (
                    tag not in prior_event_tags
                    and isinstance(event, ToolCallEvent)
                    and event.name == "return_result"
                ):
                    runtime.event_manager.update(
                        tag,
                        result=ToolResult(
                            tool_call_id=event.tool_call_id,
                            content=deferred,
                            result_status=ResultStatus.ERROR,
                        ),
                    )
            runtime.event_manager.add(Feedback(content=deferred))
            # Stay inside this session: do not reset iteration, token or time budgets.
            result.completed = False
            result.final_value = None
        return result

    async def strategy_instructions(self, runtime: Any) -> str:
        """Use one stable Noah-specific contract instead of generic duplicate guidance."""

        agent = getattr(runtime, "agent", None)
        config = getattr(agent, "_config", None)
        llm = getattr(agent, "_llm", None)
        if config is not None and _is_small_or_local_model(config, llm):
            return _NOAH_CODEACT_INSTRUCTIONS_COMPACT
        return _NOAH_CODEACT_INSTRUCTIONS

    def _translate_tool_call_to_code(
        self,
        tool_name: str,
        args: dict[str, Any],
        builtins: dict[str, Any],
        session: Any,
        runtime: Any,
    ) -> str | None:
        """Translate nested Noah skills and common coding-agent tool names into execute_python."""

        from noah_code.llm_replies import translate_tool_call_to_python

        allowed = _PermissionSandboxedExecutor._EXACT_PATHS - _PermissionSandboxedExecutor._VALUE_PATHS
        translated = translate_tool_call_to_python(
            tool_name,
            args,
            allowed_paths=allowed,
            agent=getattr(runtime, "agent", None),
        )
        if translated is not None:
            return translated

        # Fall back only to safe session callables/builtins, never arbitrary @hidden agent methods.
        call_target: str | None = None
        is_async = False
        if tool_name in builtins and callable(builtins.get(tool_name)):
            call_target = tool_name
            is_async = inspect.iscoroutinefunction(builtins[tool_name])
        elif tool_name in getattr(session, "session_locals", {}) and callable(
            session.session_locals.get(tool_name)
        ):
            call_target = tool_name
            is_async = inspect.iscoroutinefunction(session.session_locals[tool_name])
        if call_target is None:
            return None

        arg_parts: list[str] = []
        for k, v in args.items():
            if not isinstance(k, str) or not k.isidentifier():
                return None
            arg_parts.append(f"{k}={v!r}")
        args_str = ", ".join(arg_parts)
        call_expr = f"await {call_target}({args_str})" if is_async else f"{call_target}({args_str})"
        return f"result = {call_expr}\nprint(result)"

    async def execution_context(self, runtime: Any) -> str:
        """Expose the supported cell surface, not Noah's implementation imports."""

        _ = runtime
        return _NOAH_EXECUTION_CONTEXT

    async def sandbox_context(self, runtime: Any) -> str:
        """Describe actionable sandbox limits without volatile interpreter paths."""

        _ = runtime
        sandbox = self.config.sandbox
        return (
            "Code cells run in an isolated worker: "
            f"{self.config.cell_timeout:g}s wall-clock, "
            f"{sandbox.max_cpu_seconds:g}s CPU, {sandbox.max_memory_mb} MB memory. "
            "Direct workspace filesystem access and network sockets are unavailable; "
            "use `self.*` tools. Tool outputs and JSON-like values cross the sandbox cleanly; "
            "keep heavy live objects in cell variables. "
            "Treat `self.<attr>` values as copies: persist changes through methods or reassignment. "
            "Keep live objects in cell state and return compact summaries."
        )

    def _build_builtins(self, runtime: Any, call: Any) -> dict[str, Any]:
        builtins = super()._build_builtins(runtime, call)
        builtins["Done"] = Done
        builtins["NeedInput"] = NeedInput
        builtins["Waiting"] = Waiting
        return builtins

    def get_block_order(self) -> list[str]:
        """NOOA consults whichever strategy instance renders a request."""

        return _cache_first_block_order(super().get_block_order())

    def _create_sandbox_executor(self, runtime: Any, call: Any, builtins: dict[str, Any]) -> Any:
        framework_builtins = {**builtins, "_call": call}
        max_media = getattr(
            getattr(runtime.truncation_config, "media_capture", None),
            "max_attachments_per_execution",
            None,
        )
        executor_type = (
            _MacOSPermissionSandboxedExecutor
            if platform.system() == "Darwin"
            else _PermissionSandboxedExecutor
        )
        return executor_type(
            runtime.agent,
            self.config.sandbox,
            cell_timeout=self.config.cell_timeout,
            framework_builtins=framework_builtins,
            restrictions=self.config.restrictions,
            max_error=runtime.truncation_config.capture.max_error,
            error_tail=runtime.truncation_config.capture.tail,
            max_media_attachments=max_media,
        )


class _LeanPermissionCodeActStrategy(_PermissionCodeActStrategy):
    """Compact NOOA event rendering while retaining cross-turn history and cache boundaries."""

    @property
    def name(self) -> str:
        return "NOAH_LEAN_CODEACT"

    async def execute(self, runtime: Any, call: Any) -> Any:
        from noah_code import summarization as _summarization_mod

        formatter_cls = getattr(
            _summarization_mod, "CachedMarkdownBlockFormatter", MarkdownBlockFormatter
        )
        formatter: Any = formatter_cls()
        original = runtime.agent.render_config
        runtime.agent.render_config = original.model_copy(
            update={"block_formatter": formatter}
        )
        try:
            return await super().execute(runtime, call)
        finally:
            runtime.agent.render_config = original


class _AdaptivePermissionCodeActStrategy(_PermissionCodeActStrategy):
    """Resolve NOOA strategy limits from the live agent efficiency profile."""

    @property
    def name(self) -> str:
        return "NOAH_ADAPTIVE_CODEACT"

    async def execute(self, runtime: Any, call: Any) -> Any:
        config = runtime.agent._config
        strategy_type = (
            _LeanPermissionCodeActStrategy
            if config.efficiency.strategy == "lean"
            else _PermissionCodeActStrategy
        )
        delegate = strategy_type(config=_codeact_config(config, llm=runtime.agent._llm))
        return await delegate.execute(runtime, call)


class CodingAgent(InteractiveAgent):
    """Repository coding agent for noah-code.

    Inspect, plan, edit, and verify inside a single workspace. Prefer
    focused reads and Match-based edits. Never claim tests passed unless
    observed. Mode and permissions are enforced in tool code, not only prompts.
    """

    workspace_root: str = "."
    mode: Literal["build", "plan"] = "build"
    # Hide SnapshotVars dict-method boilerplate from doc(agent) while keeping snapshot persistence.
    vars: Annotated[Any, hidden]
    _config: Annotated[Any, hidden, nosnapshot]
    _engine: Annotated[Any, hidden, nosnapshot]
    _approvals: Annotated[Any, hidden, nosnapshot]
    _journal: Annotated[Any, hidden, nosnapshot]
    _runtime: Annotated[Any, hidden, nosnapshot]
    _coordinator: Annotated[Any, hidden, nosnapshot]
    _budget_guard: Annotated[Any, hidden, nosnapshot]
    _usage_tracker: Annotated[Any, hidden, nosnapshot]
    _lightweight_llm: Annotated[Any, hidden, nosnapshot]
    _system_messages_in: Annotated[Channel, hidden, nosnapshot]
    _summarizers: Annotated[list[Any], hidden, nosnapshot]
    _observability_event_manager: Annotated[Any, hidden, nosnapshot]
    _observability_unsubs: Annotated[list[Any], hidden, nosnapshot]
    _sandbox_approved_roots: Annotated[set[str], hidden, nosnapshot]
    _aux_predictors: Annotated[dict[str, Any], hidden, nosnapshot]
    _repo_instructions_hash: Annotated[str, hidden, nosnapshot] = ""
    _agents_list_hash: Annotated[str, hidden, nosnapshot] = ""
    _initial_skills_status: Annotated[str, hidden, nosnapshot] = ""
    _last_plan_emitted: Annotated[str | None, hidden, nosnapshot] = None
    _last_memory_emitted: Annotated[str | None, hidden, nosnapshot] = None
    _last_active_skills_emitted: Annotated[str | None, hidden, nosnapshot] = None
    _active_skills_value: Annotated[str, hidden, nosnapshot] = ""
    _owner_thread_id: Annotated[int, hidden, nosnapshot] = 0
    _current_run_id: Annotated[str | None, hidden, nosnapshot] = None
    producers: Annotated[Any, hidden, nosnapshot]
    user_messages: Annotated[Any, hidden, nosnapshot]
    tools: Annotated[ToolContracts, nosnapshot]

    def __init__(
        self,
        workspace: Workspace,
        config: NoahCodeConfig,
        *,
        llm: Any = None,
        lightweight_llm: Any = None,
        storage: Any = None,
        engine: PermissionEngine | None = None,
        approvals: ApprovalBroker | None = None,
        journal: SnapshotJournal | None = None,
        runtime: Any = None,
        coordinator: WorkspaceMutationCoordinator | None = None,
        budget_guard: Any = None,
        usage_tracker: Any = None,
        cache_namespace: str | None = None,
        observability_event_manager: Any = None,
        nested: bool = False,
        nested_prompt: str | None = None,
        **kwargs: Any,
    ) -> None:
        from noah_code.llm_replies import wrap_conversational_replies

        llm = wrap_conversational_replies(llm)
        super().__init__(llm=llm, storage=storage, **kwargs)
        self._owner_thread_id = threading.get_ident()
        self._system_messages_in = self.queue_manager.queue("system_messages")
        self.context["queues"] = None
        # CodingAgent.__doc__ is already rendered inside `# Self`; avoid sending it twice.
        self.context["system_prompt"] = None
        self.context["state"] = Context(expr="self._compact_state()")
        if cache_namespace:
            # NOOA derives prompt_cache_key from this id. A durable Noah
            # session therefore keeps provider cache affinity across restart.
            self._agent_id = cache_namespace
        self._lightweight_llm = lightweight_llm or self._llm
        self.workspace_root = str(workspace.root)
        self.mode = config.mode
        self._config = config
        self._nested = nested
        # A delegated read-only role cannot opt into build mode or mutate the
        # shared notes that remain writable for the top-level planning agent.
        self._readonly = nested and config.mode == "plan"

        self._engine = engine or PermissionEngine(
            config.permission_rules,
            mode=config.mode,
            auto_approve=config.auto_approve,
            yolo=config.yolo,
        )
        self._engine.mode = config.mode
        self._approvals = approvals or ApprovalBroker(
            self._engine,
            runtime=runtime,
            timeout_seconds=config.reliability.interaction_timeout_seconds,
        )
        self._approvals.set_runtime(
            runtime,
            timeout_seconds=config.reliability.interaction_timeout_seconds,
        )
        self._journal = journal or SnapshotJournal(
            blob_limit=config.undo_blob_limit, root=workspace.root
        )
        self._runtime = runtime
        self._coordinator = coordinator or WorkspaceMutationCoordinator()
        self._budget_guard = budget_guard
        self._usage_tracker = usage_tracker
        self._observability_event_manager = (
            observability_event_manager
            if observability_event_manager is not None
            else self.event_manager
        )
        self._observability_unsubs = _forward_observability_events(
            self.event_manager,
            self._observability_event_manager,
        )

        self.lsp = LSPTools(
            workspace,
            self._engine,
            self._approvals,
            enabled=config.lsp.enabled,
            timeout=config.lsp.timeout_seconds,
            server_overrides=config.lsp.servers,
            max_symbols=config.lsp.max_symbols,
            max_file_bytes=config.max_file_bytes,
        )

        shell = ShellTools(cwd=str(workspace.root))
        self._shell: Annotated[ShellTools, hidden] = shell

        self.ws = WorkspaceTools(
            workspace,
            shell,
            self._engine,
            self._approvals,
            self._journal,
            max_output_chars=config.max_output_chars,
            max_output_lines=config.efficiency.max_output_lines,
            max_search_results=config.efficiency.max_search_results,
            max_file_results=config.efficiency.max_file_results,
            output_retention_hours=config.efficiency.tool_output_retention_hours,
            default_timeout=config.command_timeout,
            lsp=self.lsp,
            runtime=runtime,
            coordinator=self._coordinator,
            verification_source=f"subagent:{self.agent_id}" if nested else "main",
            output_store_root=runtime.artifact_dir if runtime is not None else None,
            output_store_max_bytes=config.reliability.artifact_max_bytes,
        )
        self.processes = ProcessTools(
            self.ws,
            max_jobs=config.processes.max_jobs,
            max_runtime_seconds=config.processes.max_runtime_seconds,
            max_buffer_chars=config.processes.max_buffer_chars,
            stop_grace_seconds=config.processes.stop_grace_seconds,
            runtime=runtime,
        )
        self.ws.set_process_tools(self.processes)
        self.ws.set_cell_timeout(config.cell_timeout)
        self.todos = TodoManager()
        self.git = GitTools(self.ws)
        self.github = GithubTools(
            workspace.root,
            self._engine,
            self._approvals,
            runtime=runtime,
            coordinator=self._coordinator,
            workspace_tools=self.ws,
        )
        self.web = WebTools(self._engine, self._approvals)
        self.ask = QuestionTools(
            self._engine,
            self._approvals,
            runtime=runtime,
            timeout_seconds=config.reliability.interaction_timeout_seconds,
        )
        self.plan = PlanTools(
            workspace.root, self, self.ask, self._engine, readonly=self._readonly,
        )
        self.memory = MemoryTools(
            workspace.root,
            on_change=self.refresh_context_sources,
            readonly=self._readonly,
            engine=self._engine,
        )
        self.media = MediaTools()
        self._sandbox_approved_roots: set[str] = set()
        if not nested:
            self.task = TaskTools(
                workspace,
                self._engine,
                self._approvals,
                parent=self,
            )

        tool_roots: dict[str, Any] = {
            name: getattr(self, name)
            for name in (
                "ws", "git", "github", "lsp", "processes", "web", "ask",
                "plan", "memory", "media", "todos", "task",
            )
            if hasattr(self, name)
        }
        tool_roots["message"] = self.message
        self.tools = ToolContracts(
            tool_roots,
            allowed_paths=_PermissionSandboxedExecutor._EXACT_PATHS,
        )

        from noah_code.skills_setup import install_skills

        self._skills_status = "" if nested else install_skills(self, workspace.root, config)

        # Bounded live context - not full trees/diffs.
        #
        # Only cache-stable content lives in the static system prompt prefix.
        # Mutable state (active plan, project memory, dynamically activated skills,
        # todos, git, background jobs) is injected as append-only delta events so
        # edits, memory distillation, or skill activations never invalidate the
        # provider prompt cache.
        self.context["workspace"] = Context(
            expr="f'workspace={self.workspace_root}\\nmode={self.mode}'"
        )
        self._git_summary_value = self._git_summary()
        if nested_prompt:
            self.context["subagent"] = Context(nested_prompt, prefix=True)
        if not nested:
            agents_text = self.task.list()
            self._agents_list_hash = self._content_hash(agents_text)
            self.context["agents"] = Context(agents_text, prefix=True)
        if getattr(self, "skills", None) is not None:
            self._initial_skills_status = self.skills.status()
            self.context["skills"] = Context(self._initial_skills_status, prefix=True)
            # Freeze the initial skills catalog in the static prefix; dynamic
            # activations flow through append-only delta events instead.
            with suppress(Exception):
                self.skills._sync_context = self._on_skills_context_changed

        if config.summarization.policy != "none":
            from nooa.config.summarizer_config import TokenBudgetConfig

            from noah_code.summarization import CodingSessionSummarizer

            summarizer = CodingSessionSummarizer.install(
                self,
                config=TokenBudgetConfig(
                    max_tokens=_summarization_token_limit(config, self._llm),
                    preserve_recent=config.summarization.preserve_recent,
                    target_chars=config.summarization.target_chars,
                ),
            )
            summarizer._output_store = self.ws._output_store
            summarizer._agent_id = f"{self.agent_id}:summarize"
            nooa_compat.rebind_summarizer_llms(self, self._lightweight_llm)
            self._observability_unsubs.extend(
                _forward_observability_events(
                    summarizer.event_manager,
                    self._observability_event_manager,
                )
            )
        self._aux_predictors: dict[str, Any] = {}

        # Discover CLAUDE.md / AGENTS.md instructions without dumping trees.
        seen_inodes: set[tuple[int, int]] = set()
        self._repo_instructions_value = self._repo_instructions(seen_inodes=seen_inodes)
        self._repo_instructions_hash = self._content_hash(self._repo_instructions_value)
        self.context["repo_instructions"] = Context(
            self._repo_instructions_value,
            prefix=True,
        )
        self.ws.set_scoped_instruction_handler(
            self._on_scoped_instructions,
            seen_inodes=seen_inodes,
        )
        # Mutable context stays out of prefix=True and is delivered via append-only deltas.
        self._active_plan_value = self._active_plan()
        self._project_memory_value = self._project_memory()
        self._active_skills_value = self._active_skills_summary()
        self._last_plan_emitted = None
        self._last_memory_emitted = None
        # Startup-activated skills are already present in the frozen static # Skills block.
        self._last_active_skills_emitted = self._active_skills_value or None

    @staticmethod
    def _content_hash(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()

    def message(self, text: str, *, echo: bool = False) -> None:
        """Send self-contained Markdown to the user (`echo=True` also prints to cell output)."""
        super().message(text, echo=echo)

    @hidden
    def _compact_state(self) -> str:
        """Render only custom agent/user cell variables, omitting static tool bindings."""
        from nooa.agentdoc import pformat

        raw_vars = getattr(self, "vars", None)
        if not raw_vars:
            return ""
        custom = {
            key: value
            for key, value in dict(raw_vars).items()
            if key not in {"mode", "model"}
        }
        if not custom:
            return ""
        return str(pformat(custom, max_length=30, max_string=300, max_depth=3))

    @hidden
    def _on_scoped_instructions(self, note: str) -> None:
        """Append newly discovered subdirectory instructions without invalidating prefix cache."""
        from nooa.events import Feedback

        if note and not nooa_compat.in_summary_fork():
            self.event_manager.add(Feedback(content=note))

    @hidden
    def _active_skills_summary(self) -> str:
        """Summarize currently activated skills for append-only delta delivery."""
        registry = getattr(self, "skills", None)
        if registry is None:
            return ""
        activated = getattr(registry, "activated", None)
        if not callable(activated):
            return ""
        attr_map = getattr(registry, "_attr_map", {}) or {}
        lines: list[str] = []
        for name in sorted(activated()):
            if str(name).startswith("nemo."):
                continue
            attr = attr_map.get(name, "")
            skill = getattr(self, attr, None) if attr else None
            if skill is None:
                continue
            desc = str(getattr(skill, "description", "") or "").strip()
            if not desc:
                doc_str = type(skill).__doc__ or ""
                desc = doc_str.strip().split("\n")[0]
            label = f"self.{attr} — {desc[:80]}" if desc else f"self.{attr}"
            lines.append(f"  {label}")
        if not lines:
            return ""
        return "Active Skills (use via self.<attr>):\n" + "\n".join(lines)

    @hidden
    def _on_skills_context_changed(self) -> None:
        """Emit dynamically activated skills as append-only deltas without busting prefix cache."""
        self._active_skills_value = self._active_skills_summary()
        self._emit_mutable_context_deltas()

    @hidden
    def _emit_mutable_context_deltas(self, *, force: bool = False) -> bool:
        """Append changed plan, project memory, and active-skills updates as delta events."""
        from nooa.events import Feedback

        if nooa_compat.in_summary_fork():
            return False
        owner_thread = getattr(self, "_owner_thread_id", 0)
        if owner_thread and threading.get_ident() != owner_thread:
            # SQLiteEventBackend is bound to the owner thread; defer delta emission
            # until the next owner-thread inject_status_snapshot() / turn boundary.
            return False

        emitted = False
        entries: tuple[tuple[str, str, str, str], ...] = (
            ("active_plan", self._active_plan_value, "(no active plan)", "_last_plan_emitted"),
            (
                "project_memory",
                self._project_memory_value,
                "(no project memory yet)",
                "_last_memory_emitted",
            ),
            ("active_skills", self._active_skills_value, "", "_last_active_skills_emitted"),
        )
        for label, value, empty_sentinel, attr_name in entries:
            last = getattr(self, attr_name, None)
            is_empty = not value or value == empty_sentinel
            if is_empty:
                # Only emit a clear delta if non-empty content was previously emitted.
                if last is not None and last != empty_sentinel:
                    setattr(self, attr_name, empty_sentinel)
                    self.event_manager.add(
                        Feedback(content=f"[context update: {label}]\n{empty_sentinel or '(none)'}")
                    )
                    emitted = True
                continue
            if force or value != last:
                setattr(self, attr_name, value)
                self.event_manager.add(Feedback(content=f"[context update: {label}]\n{value}"))
                emitted = True
        return emitted

    @hidden
    def refresh_context_sources(self) -> None:
        """Refresh static instructions only on hash change and emit mutable updates as deltas."""

        self.context["system_prompt"] = None
        self.context["state"] = Context(expr="self._compact_state()")
        # Drop legacy prefix entries if restored from an older session snapshot.
        existing_keys = set(self.context_manager.keys())
        if "active_plan" in existing_keys:
            self.context["active_plan"] = None
        if "project_memory" in existing_keys:
            self.context["project_memory"] = None

        self._git_summary_value = self._git_summary()
        static_flags = getattr(self.context_manager, "_static", {}) or {}
        if not self._nested and hasattr(self, "task"):
            agents_text = self.task.list()
            agents_hash = self._content_hash(agents_text)
            live_agents_hash = (
                self._content_hash(str(self.context["agents"]))
                if "agents" in existing_keys
                else ""
            )
            if (
                "agents" not in existing_keys
                or not static_flags.get("agents")
                or agents_hash != live_agents_hash
            ):
                self._agents_list_hash = agents_hash
                self.context["agents"] = Context(agents_text, prefix=True)

        if getattr(self, "skills", None) is not None and (
            "skills" not in existing_keys or not static_flags.get("skills")
        ):
            frozen_skills = self._initial_skills_status or self.skills.status()
            self._initial_skills_status = frozen_skills
            self.context["skills"] = Context(frozen_skills, prefix=True)

        seen_inodes: set[tuple[int, int]] = set()
        current = self._repo_instructions(seen_inodes=seen_inodes)
        current_hash = self._content_hash(current)
        live_repo_hash = (
            self._content_hash(str(self.context["repo_instructions"]))
            if "repo_instructions" in existing_keys
            else ""
        )
        if (
            "repo_instructions" not in existing_keys
            or not static_flags.get("repo_instructions")
            or current_hash != live_repo_hash
        ):
            self._repo_instructions_value = current
            self._repo_instructions_hash = current_hash
            self.context["repo_instructions"] = Context(current, prefix=True)
        self.ws._surfaced_instruction_inodes.update(seen_inodes)

        self._active_plan_value = self._active_plan()
        self._project_memory_value = self._project_memory()
        self._active_skills_value = self._active_skills_summary()
        self._emit_mutable_context_deltas()

    @hidden
    def inject_status_snapshot(self, *, force: bool = False) -> bool:
        """Append volatile workspace state to the event stream.

        Appending keeps the request prefix byte-stable: providers cache the
        unchanged head and only process the new tail. Returns True when a
        snapshot was injected. ``force`` injects even when nothing changed
        since the last snapshot (used at turn starts after resume).
        """

        from nooa.events import Feedback

        self._active_plan_value = self._active_plan()
        self._project_memory_value = self._project_memory()
        self._active_skills_value = self._active_skills_summary()
        deltas_injected = self._emit_mutable_context_deltas(force=force)

        sections: list[str] = []
        git_summary = self._git_summary_value
        if git_summary and not git_summary.startswith("(not a git repo"):
            sections.append(f"[git]\n{git_summary}")
        todos_status = self.todos.status()
        if todos_status and todos_status != "(no todos)":
            sections.append(f"[todos]\n{todos_status}")
        jobs_summary = self.processes.summary()
        if jobs_summary and jobs_summary != "(no background jobs)":
            sections.append(f"[background_jobs]\n{jobs_summary}")
        snapshot = "\n\n".join(sections)
        if len(snapshot) > 2000:
            snapshot = snapshot[:1990] + "\n…"
        if not snapshot:
            return deltas_injected
        if not force and snapshot == getattr(self, "_last_status_snapshot", None):
            return deltas_injected
        self._last_status_snapshot = snapshot
        self.event_manager.add(Feedback(content=f"[workspace status]\n{snapshot}"))
        return True

    @hidden
    def sync_model_limits(self) -> None:
        """Keep the configured compaction ratio after a live model switch."""

        from nooa.config.summarizer_config import TokenBudgetConfig

        maximum = _summarization_token_limit(self._config, self._llm)
        for summarizer in nooa_compat.summarizers(self):
            current = summarizer.config
            summarizer.config = TokenBudgetConfig(
                max_tokens=maximum,
                preserve_recent=current.preserve_recent,
                target_chars=current.target_chars,
            )

    @hidden
    def set_main_llm(self, llm: Any, *, lightweight_follows_main: bool) -> None:
        """Switch the primary model and keep compaction routing coherent."""

        from noah_code.llm_replies import wrap_conversational_replies

        llm = wrap_conversational_replies(llm)
        self._llm = llm
        if lightweight_follows_main:
            self._lightweight_llm = llm
            self._aux_predictors.clear()
            nooa_compat.rebind_summarizer_llms(self, llm)
        self.sync_model_limits()

    @hidden
    def set_efficiency_profile(self, profile: str) -> None:
        """Apply a live tool-output efficiency profile."""

        if profile not in {"fast", "balanced", "deep"}:
            raise ValueError("profile must be fast, balanced, or deep")
        self._config.efficiency.profile = profile
        self.ws.set_efficiency_profile(profile)

    @hidden
    async def compact_history(self) -> bool:
        """Compact the oldest eligible history now, at an explicit turn boundary."""

        return await nooa_compat.compact_summarizers(self)

    @hidden
    async def _run_auxiliary_predict(self, route: str, value: str) -> str:
        """Run one helper against fresh history and a stable session-local cache route."""

        predictors = getattr(self, "_aux_predictors", None)
        if not isinstance(predictors, dict):
            predictors = {}
            self._aux_predictors = predictors
        predictor = predictors.get(route)
        if predictor is None or predictor._llm is not self._lightweight_llm:
            predictor = _AuxiliaryPredictor(
                self._lightweight_llm,
                cache_namespace=f"{self.agent_id}:aux:{route}",
            )
            predictors[route] = predictor
        predictor.event_manager.clear()
        unsubs = _forward_observability_events(
            predictor.event_manager,
            self._observability_event_manager,
        )
        try:
            method = getattr(predictor, route)
            return str(await method(value))
        finally:
            for unsubscribe in unsubs:
                unsubscribe()
            predictor.event_manager.clear()

    @hidden
    async def name_session(self, user_message: str) -> str:
        """Generate a compact title without adding helper events to coding history."""

        return await self._run_auxiliary_predict("name_session", user_message)

    @hidden
    async def distill_result(self, transcript: str) -> str:
        """Condense a large child result without inheriting the child's work history."""

        return await self._run_auxiliary_predict("distill_result", transcript)

    @hidden
    def _git_summary(self) -> str:
        import subprocess

        unavailable = "(not a git repo or empty status)"
        try:
            status = subprocess.run(
                ["git", "status", "--short", "--branch"],
                cwd=self.workspace_root,
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if status.returncode != 0:
                return unavailable
            return (status.stdout or "").strip() or unavailable
        except (OSError, subprocess.SubprocessError):
            return unavailable

    @hidden
    def _repo_instructions(
        self, *, seen_inodes: set[tuple[int, int]] | None = None
    ) -> str:
        return load_repo_instructions(
            Path(self.workspace_root).resolve(),
            seen_inodes=seen_inodes,
        )

    @hidden
    def _active_plan(self) -> str:
        from noah_code.project_notes import PlanStore

        text = PlanStore(Path(self.workspace_root)).read().strip()
        if not text:
            return "(no active plan)"
        if len(text) > 4000:
            text = text[:4000] + "\n...(truncated)..."
        return f"## Active plan (.noah-code/plan.md)\n{text}\n\nFollow this plan in build mode. Do not expand scope."

    @hidden
    def _project_memory(self) -> str:
        from noah_code.project_notes import MemoryStore

        text = MemoryStore(Path(self.workspace_root)).read().strip()
        if not text:
            return "(no project memory yet)"
        if len(text) > 4000:
            text = text[:4000] + "\n...(truncated)..."
        return f"## Project memory (.noah-code/memory.md)\n{text}"

    @hidden
    def absorb_memories(self, raw: str) -> list[str]:
        from noah_code.project_notes import MemoryStore, parse_distilled_memories

        return MemoryStore(Path(self.workspace_root)).merge(parse_distilled_memories(raw))

    @hidden
    async def distill_memories(self, turn: str) -> str:
        """Extract durable conventions without polluting the coding conversation."""

        return await self._run_auxiliary_predict("distill_memories", turn)

    @hidden
    @property
    def engine(self) -> PermissionEngine:
        return self._engine

    @hidden
    @property
    def approvals(self) -> ApprovalBroker:
        return self._approvals

    @hidden
    @property
    def journal(self) -> SnapshotJournal:
        return self._journal

    @hidden
    @property
    def model_capabilities(self) -> Any:
        caps = _llm_capabilities(getattr(self, "_llm", None))
        if caps is not None:
            return caps
        with suppress(Exception):
            from noah_code.model_catalog import resolve_model_capabilities

            return resolve_model_capabilities(
                _resolve_model_name(self._config, getattr(self, "_llm", None))
            )
        return None

    @hidden
    def sandbox_isolation_status(self) -> dict[str, Any]:
        """Read-only summary of CodeAct sandbox and env-scrubbing posture for host/UI status."""
        cfg = _codeact_config(self._config, llm=getattr(self, "_llm", None))
        sandbox = cfg.sandbox
        env_allowlist = (
            tuple(sandbox.env_allowlist) if sandbox.env_allowlist is not None else None
        )
        enabled = cfg.execution_backend == "sandbox"
        if not enabled:
            mode = "inprocess (unsafe)"
        elif platform.system() == "Darwin":
            mode = "macos-seatbelt"
        else:
            mode = "linux-landlock"
        return {
            "enabled": enabled,
            "execution_backend": cfg.execution_backend,
            "mode": mode,
            "require": bool(sandbox.require),
            "filesystem": bool(sandbox.filesystem),
            "network": bool(sandbox.network),
            "env_scrubbing": bool(enabled and env_allowlist is not None),
            "env_allowlist": list(env_allowlist) if env_allowlist is not None else [],
            "max_memory_mb": int(sandbox.max_memory_mb),
            "max_cpu_seconds": int(sandbox.max_cpu_seconds),
            "max_result_retries": cfg.max_result_retries,
        }

    @hidden
    def set_mode(self, mode: Literal["build", "plan"]) -> None:
        if self._readonly and mode != "plan":
            raise PermissionError("read-only subagents cannot switch to build mode")
        self.mode = mode
        self._engine.mode = mode
        self.v.mode = mode

    @hidden
    @strategy(
        _AdaptivePermissionCodeActStrategy(
            config=CodeActConfig(max_iterations=40, cell_timeout=120.0)
        )
    )
    async def handle(self, notification: dict[str, list]) -> Done | NeedInput | Waiting:
        """Handle one conversational turn for a coding task.

        Process every notification item as one turn. Follow the Noah CodeAct
        contract and repository context, fulfill the requested end state, and
        return Done, NeedInput, or Waiting with a concise explanation.
        """
        ...

    @hidden
    async def close_tools(self) -> None:
        """Close every owned shell, LSP server, MCP session, and background process."""

        task_tools = getattr(self, "task", None)
        try:
            if task_tools is not None:
                await task_tools.close()
        finally:
            try:
                for unsubscribe in self._observability_unsubs:
                    unsubscribe()
                self._observability_unsubs.clear()
            finally:
                coros: list[Any] = [self.processes.close(), self.lsp.close(), self.ws.close()]
                with suppress(ImportError):
                    from noah_code import mcp_setup

                    close_mcp = getattr(mcp_setup, "close_mcp_servers", None)
                    if callable(close_mcp):
                        coros.append(close_mcp(self))
                await asyncio.gather(*coros, return_exceptions=True)


register_hint(RUN_COMMAND, "use `await self.ws.run(cmd)`", owner=CodingAgent)
# InteractiveAgent.v -> SnapshotVars is inherited as a @property; hide it from doc(agent)
# so SnapshotVars dict-method boilerplate does not inflate every system prompt.
spec(CodingAgent, "v", hidden=True)
