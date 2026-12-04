"""Single seam for NOOA internals that have no public API yet.

Every private-attribute reach-through into the framework lives here so an
upgrade only requires auditing this one module. Pinned upstream: nooa==0.0.13.
"""

from __future__ import annotations

import dataclasses
import enum
import inspect
import io
import pathlib
import pprint
import threading
import tokenize
from collections.abc import Callable, Iterable, Mapping
from functools import wraps
from importlib.metadata import version
from typing import Any

from pydantic import BaseModel

_stream_install_lock = threading.Lock()
_stream_observer_installed = False
_responses_stream_observer_installed = False
_cell_indent_installed = False
_sandbox_boundary_installed = False
_worker_allowed_type_keys: frozenset[str] | None = None

_NOAH_MATCH = 100
_NOAH_FILE_WRITE = 101
_NOAH_SHELL_RESULT = 102
_NOAH_WORKSPACE_TEXT = 103
_NOAH_EXT_CODES = frozenset(
    {_NOAH_MATCH, _NOAH_FILE_WRITE, _NOAH_SHELL_RESULT, _NOAH_WORKSPACE_TEXT}
)
_IMPLICIT_DISPLAY_LIMIT = 16_000

_NOAH_FS_MODULES = frozenset({"glob", "pathlib", "os", "shutil", "tempfile"})
_NOAH_WEB_MODULES = frozenset({"requests", "httpx", "aiohttp", "urllib", "http"})
_NOAH_DB_MODULES = frozenset({"sqlite3", "psycopg2", "pymongo"})
_NOAH_INTERNAL_MODULES = frozenset(
    {"nooa", "nooa_cli", "noah_code", "sys", "ctypes", "openai", "anthropic", "litellm"}
)
_NOAH_HTTP_ORIG_MODULES = frozenset(
    {"socket", "telnetlib", "http.client", "urllib.request", "xmlrpc.client"}
)


def _indent_cell_preserving_literals(code: str, prefix: str) -> str:
    """Indent statements without changing characters inside multiline literals.

    NOOA's sandbox adds an async function/try wrapper around source. Physical
    continuation lines inside a string already belong to the opening statement;
    adding indentation to those lines mutates file contents passed to tools.
    Keep source line counts intact so NOOA's existing traceback offsets work.
    """

    protected: set[int] = set()
    fstring_starts: list[int] = []
    fstring_start = getattr(tokenize, "FSTRING_START", None)
    fstring_end = getattr(tokenize, "FSTRING_END", None)
    for token in tokenize.generate_tokens(io.StringIO(code).readline):
        if token.type == tokenize.STRING:
            protected.update(range(token.start[0] + 1, token.end[0] + 1))
        elif token.type == fstring_start:
            fstring_starts.append(token.start[0])
        elif token.type == fstring_end and fstring_starts:
            start = fstring_starts.pop()
            protected.update(range(start + 1, token.end[0] + 1))
    return "\n".join(
        line if index in protected or not line else prefix + line
        for index, line in enumerate(code.split("\n"), start=1)
    )


def install_cell_literal_preservation() -> None:
    """Patch NOOA 0.0.13's sandbox-only textual indentation defect once.

    Install in the parent before Linux forks and in the macOS spawned worker
    before OS guards. The in-process actor already uses token-aware indentation.
    No dependency files or execution/permission policies are changed.
    """

    global _cell_indent_installed
    with _stream_install_lock:
        if _cell_indent_installed:
            return
        if version("nooa") != "0.0.13":
            raise RuntimeError("cell literal preservation requires audited nooa==0.0.13")
        from nooa.runtime.sandbox import cell_core

        if tuple(inspect.signature(cell_core._indent).parameters) != ("code", "prefix"):
            raise RuntimeError("NOOA sandbox source wrapping changed; audit literal preservation")
        cell_core._indent = _indent_cell_preserving_literals
        _cell_indent_installed = True


def set_sandbox_allowed_type_keys(keys: Iterable[str] | None) -> None:
    """Configure parent-declared data-type keys for worker implicit-return checks."""

    global _worker_allowed_type_keys
    _worker_allowed_type_keys = None if keys is None else frozenset(str(key) for key in keys)


def collect_sandbox_data_types(
    agent: Any,
    *,
    extra_types: Iterable[type] = (),
    extra_objects: Iterable[Any] = (),
) -> dict[str, type]:
    """Collect declared agent and attached-skill data types for ``wire.Codec``.

    Extends ``wire.agent_types(agent)`` with explicit core data types and public
    method annotations from attached skill instances, closed over field
    annotations. Only NOOA-recognized data types (Pydantic models, dataclasses,
    enums, NamedTuples) are ever added — never arbitrary classes.
    """

    from nooa.runtime.sandbox import wire

    found: dict[str, type] = dict(wire.agent_types(agent))
    seeds: list[Any] = list(extra_types)
    for obj in extra_objects:
        if obj is None:
            continue
        cls = obj if isinstance(obj, type) else type(obj)
        for klass in cls.__mro__:
            if klass is object:
                continue
            for name, member in vars(klass).items():
                if not name.startswith("_") and callable(member):
                    seeds.extend(wire._annotated_types(member))
    while seeds:
        candidate = seeds.pop()
        if (
            isinstance(candidate, type)
            and wire._is_data_type(candidate)
            and wire.type_key(candidate) not in found
        ):
            found[wire.type_key(candidate)] = candidate
            seeds.extend(wire._annotated_types(candidate))
    return found


def _safe_display_fallback(value: Any, *, limit: int = _IMPLICIT_DISPLAY_LIMIT) -> str:
    """Render a non-wire implicit expression into a bounded display string."""

    try:
        rendered = pprint.pformat(value)
    except Exception:
        try:
            rendered = repr(value)
        except Exception:
            rendered = f"<{type(value).__name__}>"
    text = str.__str__(rendered) if isinstance(rendered, str) else f"<{type(value).__name__}>"
    if len(text) > limit:
        suffix = "... [truncated]"
        return text[: max(0, limit - len(suffix))] + suffix
    return text


def install_sandbox_boundary_compat() -> None:
    """Patch NOOA 0.0.13's sandbox wire codec, implicit returns, and validator hints once.

    Install in the parent before Linux forks and in the macOS spawned worker
    before OS guards are activated (so tool classes are already imported in
    memory). Preserves msgpack-only worker->parent decoding (never unpickles),
    strict ``return_result(...)`` validation, and ``show(Image(...))`` capture.
    """

    global _sandbox_boundary_installed
    with _stream_install_lock:
        if _sandbox_boundary_installed:
            return
        if version("nooa") != "0.0.13":
            raise RuntimeError("sandbox boundary compat requires audited nooa==0.0.13")

        from nooa.events import _NO_RETURN, ExecutionResult
        from nooa.runtime import code_validator
        from nooa.runtime.restrictions import match_blocked_module
        from nooa.runtime.sandbox import executor, serialization, wire, worker
        from nooa.runtime.sandbox.errors import CellSerializationError
        from nooa.tools.shell_tools import FileWrite, Match, ShellResult

        from noah_code.tools.workspace_tools import SearchResult, WorkspaceMatch, WorkspaceText

        orig_encode = wire.Codec._encode
        orig_decode = wire.Codec._decode
        orig_result_to_dto = serialization.result_to_dto
        orig_dto_to_result = serialization.dto_to_result
        orig_run_one = worker._run_one
        orig_worker_main = worker.worker_main
        orig_worker_error_formatter = worker._WORKER_ERROR_FORMATTER
        orig_module_fix_hint = code_validator._module_fix_hint

        if (
            tuple(inspect.signature(orig_encode).parameters) != ("self", "obj")
            or tuple(inspect.signature(orig_decode).parameters) != ("self", "code", "data")
            or tuple(inspect.signature(orig_result_to_dto).parameters)
            != ("result", "error_formatter", "max_error", "tail_chars")
            or tuple(inspect.signature(orig_dto_to_result).parameters)
            != ("dto", "signal_factory", "codec")
            or tuple(inspect.signature(orig_run_one).parameters)
            != (
                "loop",
                "namespace",
                "request",
                "_serialize",
                "_error_formatter",
                "max_error",
                "tail_chars",
                "max_media",
            )
            or tuple(inspect.signature(orig_worker_main).parameters) != ("conn", "init")
            or tuple(inspect.signature(orig_module_fix_hint).parameters)
            != ("module_name", "shell", "call", "denied", "unavailable")
        ):
            raise RuntimeError(
                "NOOA sandbox boundary internals changed; audit sandbox boundary compat"
            )

        match_classes: dict[str, type[Match]] = {
            "nooa.tools.shell_tools:Match": Match,
            "noah_code.tools.workspace_tools:WorkspaceMatch": WorkspaceMatch,
        }
        shell_result_classes: dict[str, type[ShellResult]] = {
            "nooa.tools.shell_tools:ShellResult": ShellResult,
            "noah_code.tools.workspace_tools:SearchResult": SearchResult,
        }
        typed_ext_codes = frozenset({wire._ENUM, wire._MODEL, wire._DATACLASS, wire._NAMEDTUPLE})

        def _plain_str(value: Any) -> Any:
            return str.__str__(value) if isinstance(value, str) else value

        def _plain_int(value: Any) -> Any:
            return (
                int.__int__(value)
                if isinstance(value, int) and not isinstance(value, bool)
                else value
            )

        def _plain_num(value: Any) -> Any:
            if isinstance(value, bool):
                return value
            if isinstance(value, int):
                return int.__int__(value)
            if isinstance(value, float):
                return float.__float__(value)
            return value

        def _plain_list(value: Any) -> Any:
            return list(value) if isinstance(value, list) else value

        @wraps(orig_encode)
        def _patched_encode(self: Any, obj: Any) -> Any:
            if isinstance(obj, Match):
                cls_key = (
                    "noah_code.tools.workspace_tools:WorkspaceMatch"
                    if isinstance(obj, WorkspaceMatch)
                    else "nooa.tools.shell_tools:Match"
                )
                return self._ext(
                    _NOAH_MATCH,
                    [
                        cls_key,
                        _plain_str(obj.path),
                        _plain_int(obj.start),
                        _plain_int(obj.end),
                        _plain_str(obj.text),
                        _plain_str(obj.resolved_path),
                    ],
                )
            if isinstance(obj, FileWrite):
                return self._ext(
                    _NOAH_FILE_WRITE,
                    [
                        _plain_str(obj.path),
                        _plain_str(obj.message),
                        _plain_str(obj.diff),
                        _plain_str(obj.new_text),
                    ],
                )
            if isinstance(obj, ShellResult):
                cls_key = (
                    "noah_code.tools.workspace_tools:SearchResult"
                    if isinstance(obj, SearchResult)
                    else "nooa.tools.shell_tools:ShellResult"
                )
                return self._ext(
                    _NOAH_SHELL_RESULT,
                    [
                        cls_key,
                        _plain_str(obj.stdout),
                        _plain_str(obj.stderr),
                        _plain_int(obj.returncode),
                        None if obj.matches is None else _plain_list(obj.matches),
                        obj.timed_out,
                        None
                        if obj.timeout_seconds is None
                        else _plain_num(obj.timeout_seconds),
                    ],
                )
            if isinstance(obj, WorkspaceText):
                return self._ext(_NOAH_WORKSPACE_TEXT, str.__str__(obj))
            if (
                isinstance(obj, Mapping)
                and not isinstance(obj, (dict, BaseModel, enum.Enum, type))
                and not dataclasses.is_dataclass(obj)
            ):
                return dict(obj.items())
            try:
                return orig_encode(self, obj)
            except TypeError:
                if isinstance(obj, str):
                    return str.__str__(obj)
                if isinstance(obj, bytes):
                    return bytes(memoryview(obj))
                if isinstance(obj, (bytearray, memoryview)):
                    return bytes(obj)
                if isinstance(obj, int) and not isinstance(obj, bool):
                    return int.__int__(obj)
                if isinstance(obj, float):
                    return float.__float__(obj)
                raise

        @wraps(orig_decode)
        def _patched_decode(self: Any, code: int, data: bytes) -> Any:
            if code not in _NOAH_EXT_CODES:
                return orig_decode(self, code, data)
            payload = self.loads(data)
            if code == _NOAH_MATCH:
                if not isinstance(payload, (list, tuple)) or len(payload) != 6:
                    raise CellSerializationError("malformed match record in sandbox message")
                cls_key, path, start, end, text, resolved_path = payload
                match_cls = match_classes.get(cls_key) if type(cls_key) is str else None
                if (
                    match_cls is None
                    or type(path) is not str
                    or type(start) is not int
                    or type(end) is not int
                    or type(text) is not str
                    or type(resolved_path) is not str
                    or not resolved_path
                    or "\x00" in resolved_path
                    or not pathlib.Path(resolved_path).is_absolute()
                ):
                    raise CellSerializationError("malformed match record in sandbox message")
                try:
                    return match_cls(path, start, end, text, resolved_path=resolved_path)
                except Exception as exc:
                    raise CellSerializationError(
                        f"malformed match record in sandbox message ({exc})"
                    ) from exc
            if code == _NOAH_FILE_WRITE:
                if not isinstance(payload, (list, tuple)) or len(payload) != 4:
                    raise CellSerializationError("malformed file write record in sandbox message")
                path, message, diff, new_text = payload
                if (
                    type(path) is not str
                    or type(message) is not str
                    or type(diff) is not str
                    or type(new_text) is not str
                ):
                    raise CellSerializationError("malformed file write record in sandbox message")
                return FileWrite(path, message, diff=diff, new_text=new_text)
            if code == _NOAH_SHELL_RESULT:
                if not isinstance(payload, (list, tuple)) or len(payload) != 7:
                    raise CellSerializationError("malformed shell result record in sandbox message")
                cls_key, stdout, stderr, returncode, matches, timed_out, timeout_seconds = payload
                shell_cls = shell_result_classes.get(cls_key) if type(cls_key) is str else None
                if (
                    shell_cls is None
                    or type(stdout) is not str
                    or type(stderr) is not str
                    or type(returncode) is not int
                    or type(timed_out) is not bool
                    or (
                        timeout_seconds is not None
                        and type(timeout_seconds) not in (int, float)
                    )
                    or (
                        matches is not None
                        and (
                            type(matches) is not list
                            or not all(isinstance(item, Match) for item in matches)
                        )
                    )
                ):
                    raise CellSerializationError("malformed shell result record in sandbox message")
                return shell_cls(
                    stdout,
                    stderr,
                    returncode,
                    matches=matches,
                    timed_out=timed_out,
                    timeout_seconds=timeout_seconds,
                )
            if type(payload) is not str:
                raise CellSerializationError("malformed workspace text record in sandbox message")
            return WorkspaceText(payload)

        class _AllowedKeysCodec(wire.Codec):
            def __init__(self, allowed_keys: frozenset[str]) -> None:
                super().__init__()
                self._allowed_keys = allowed_keys

            def _ext(self, code: int, payload: Any) -> Any:
                if code in typed_ext_codes:
                    key = payload[0] if isinstance(payload, (list, tuple)) and payload else None
                    if not isinstance(key, str) or key not in self._allowed_keys:
                        raise TypeError(f"{key!r} is not declared for sandbox transport")
                return super()._ext(code, payload)

        @wraps(orig_result_to_dto)
        def _patched_result_to_dto(
            result: Any,
            *,
            error_formatter: Any = None,
            max_error: int | None = None,
            tail_chars: int | None = None,
        ) -> Any:
            if (
                getattr(result, "error", None) is None
                and getattr(result, "signal", None) is None
                and getattr(result, "returned_value", _NO_RETURN) is not _NO_RETURN
                and not getattr(result, "explicit_return", False)
            ):
                rv = result.returned_value
                allowed = _worker_allowed_type_keys
                encoder: wire.Codec = (
                    _AllowedKeysCodec(allowed) if allowed is not None else serialization._CODEC
                )
                try:
                    encoded = encoder.dumps(rv)
                except Exception:
                    encoded = serialization._CODEC.dumps(_safe_display_fallback(rv))
                return serialization.ResultDTO(
                    stdout=result.stdout or "",
                    stderr=result.stderr or "",
                    truncation_reasons=list(result.truncation_reasons),
                    images=list(result.images or []),
                    wrapper_line_offset=getattr(result, "wrapper_line_offset", 0),
                    defined_method_names=sorted(getattr(result, "defined_methods", {}) or {}),
                    returned_value=encoded,
                    has_return=True,
                    explicit_return=False,
                )
            return orig_result_to_dto(
                result,
                error_formatter=error_formatter,
                max_error=max_error,
                tail_chars=tail_chars,
            )

        @wraps(orig_dto_to_result)
        def _patched_dto_to_result(
            dto: Any,
            *,
            signal_factory: Any = None,
            codec: Any = None,
        ) -> Any:
            if (
                getattr(dto, "error", None) is None
                and getattr(dto, "signal", None) is None
                and getattr(dto, "has_return", False)
                and not getattr(dto, "explicit_return", False)
            ):
                active_codec = codec or serialization._CODEC
                try:
                    returned_value = active_codec.loads(dto.returned_value)
                except CellSerializationError as exc:
                    notice = str(exc)
                    if len(notice) > 300:
                        notice = notice[:297] + "..."
                    returned_value = f"<implicit return value omitted: {notice}>"
                return ExecutionResult(
                    stdout=dto.stdout,
                    stderr=dto.stderr,
                    truncation_reasons=dto.truncation_reasons,
                    error=None,
                    signal=None,
                    defined_methods={},
                    returned_value=returned_value,
                    explicit_return=False,
                    captured_locals={},
                    images=dto.images,
                    wrapper_line_offset=dto.wrapper_line_offset,
                )
            return orig_dto_to_result(dto, signal_factory=signal_factory, codec=codec)

        @wraps(orig_run_one)
        def _patched_run_one(
            loop: Any,
            namespace: dict[str, Any],
            request: dict[str, Any],
            _serialize: Any = None,
            _error_formatter: Any = orig_worker_error_formatter,
            *,
            max_error: int | None = None,
            tail_chars: int | None = None,
            max_media: int | None = None,
        ) -> Any:
            serialize_fn = _patched_result_to_dto if _serialize is None else _serialize
            return orig_run_one(
                loop,
                namespace,
                request,
                _serialize=serialize_fn,
                _error_formatter=_error_formatter,
                max_error=max_error,
                tail_chars=tail_chars,
                max_media=max_media,
            )

        @wraps(orig_worker_main)
        def _patched_worker_main(conn: Any, init: dict[str, Any]) -> None:
            if isinstance(init, dict):
                set_sandbox_allowed_type_keys(init.get("allowed_type_keys"))
                existing_builtins = init.get("framework_builtins")
                if existing_builtins is None or (
                    isinstance(existing_builtins, dict)
                    and not callable(existing_builtins.get("return_result"))
                ):
                    from noah_code.macos_sandbox import _ensure_return_result

                    init = dict(init)
                    init["framework_builtins"] = (
                        dict(existing_builtins) if isinstance(existing_builtins, dict) else {}
                    )
                    _ensure_return_result(init)
            else:
                set_sandbox_allowed_type_keys(None)
            orig_worker_main(conn, init)

        @wraps(orig_module_fix_hint)
        def _patched_module_fix_hint(
            module_name: str,
            shell: str | None,
            call: str | None = None,
            denied: frozenset[str] = frozenset(),
            unavailable: frozenset[str] = frozenset(),
        ) -> str | None:
            hint = orig_module_fix_hint(
                module_name,
                shell,
                call=call,
                denied=denied,
                unavailable=unavailable,
            )
            is_noah = shell is None or "self.ws.run" in shell
            if hint is not None:
                if (
                    is_noah
                    and match_blocked_module(module_name, _NOAH_HTTP_ORIG_MODULES) is not None
                    and "self.web.fetch" not in hint
                ):
                    return (
                        "use `await self.web.fetch(url)` or `await self.web.search(query)`, "
                        f"or {hint}"
                    )
                return hint
            if not is_noah:
                return None
            if match_blocked_module(module_name, _NOAH_FS_MODULES) is not None:
                return (
                    "use `await self.ws.list(...)`, `await self.ws.read(...)`, "
                    "`await self.ws.search(...)`, `await self.ws.edit(...)`, "
                    "`await self.ws.write(...)`, or `await self.ws.run(cmd)`"
                )
            if match_blocked_module(module_name, _NOAH_WEB_MODULES) is not None:
                return (
                    "use `await self.web.fetch(url)` or `await self.web.search(query)` "
                    "(or curl via `await self.ws.run(cmd)`)"
                )
            if match_blocked_module(module_name, _NOAH_DB_MODULES) is not None:
                return "use `await self.ws.run(cmd)` for local database queries"
            if match_blocked_module(module_name, _NOAH_INTERNAL_MODULES) is not None:
                return (
                    "use `self.*` tools (`print(self.tools.list())`); "
                    "host/internal modules are unavailable in sandboxed cells"
                )
            return None

        wire.Codec._encode = _patched_encode
        wire.Codec._decode = _patched_decode
        serialization.result_to_dto = _patched_result_to_dto
        worker.result_to_dto = _patched_result_to_dto
        worker._run_one = _patched_run_one
        worker.worker_main = _patched_worker_main
        executor.worker_main = _patched_worker_main
        serialization.dto_to_result = _patched_dto_to_result
        executor.dto_to_result = _patched_dto_to_result
        code_validator._module_fix_hint = _patched_module_fix_hint
        _sandbox_boundary_installed = True


def install_completion_stream_observer(observer: Callable[[Any], Any]) -> None:
    """Observe NOOA's completion iterators without replacing its response parser.

    NOOA 0.0.13 exposes no per-chunk callback. Its two collectors are the narrow
    interception point: the observer returns the same response or a transparent
    iterator, and the original collector still assembles usage and tool calls.
    Install once; the observer itself must use call-local context, never global
    callback state. Re-audit this seam before changing the pinned NOOA version.
    """

    global _stream_observer_installed
    with _stream_install_lock:
        if _stream_observer_installed:
            return
        if version("nooa") != "0.0.13":
            raise RuntimeError("model streaming requires the audited nooa==0.0.13 collectors")
        from nooa.unifiedllm import unifiedllm

        sync_collect = unifiedllm._collect_sync
        async_collect = unifiedllm._collect_async
        if (
            tuple(inspect.signature(sync_collect).parameters) != ("raw",)
            or tuple(inspect.signature(async_collect).parameters) != ("raw",)
            or not inspect.iscoroutinefunction(async_collect)
        ):
            raise RuntimeError("NOOA completion collectors changed; audit model streaming")

        @wraps(sync_collect)
        def collect_sync(raw: Any) -> Any:
            return sync_collect(observer(raw))

        @wraps(async_collect)
        async def collect_async(raw: Any) -> Any:
            return await async_collect(observer(raw))

        unifiedllm._collect_sync = collect_sync
        unifiedllm._collect_async = collect_async
        _stream_observer_installed = True


class _LiteLLMResponsesProxy:
    """Forward module lookups to ``litellm`` while collecting Responses streams."""

    def __init__(
        self,
        module: Any,
        sync_collector: Callable[[Any], Any],
        async_collector: Callable[[Any], Any],
    ) -> None:
        object.__setattr__(self, "_module", module)
        object.__setattr__(self, "_sync_collector", sync_collector)
        object.__setattr__(self, "_async_collector", async_collector)

    def responses(self, *args: Any, **kwargs: Any) -> Any:
        raw = self._module.responses(*args, **kwargs)
        return self._sync_collector(raw)

    async def aresponses(self, *args: Any, **kwargs: Any) -> Any:
        raw = await self._module.aresponses(*args, **kwargs)
        return await self._async_collector(raw)

    def __getattr__(self, name: str) -> Any:
        return getattr(object.__getattribute__(self, "_module"), name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(object.__getattribute__(self, "_module"), name, value)


def install_responses_stream_observer(
    sync_collector: Callable[[Any], Any],
    async_collector: Callable[[Any], Any],
) -> None:
    """Observe NOOA's ResponsesClient streams while preserving its response parser."""

    global _responses_stream_observer_installed
    with _stream_install_lock:
        if _responses_stream_observer_installed:
            return
        if version("nooa") != "0.0.13":
            raise RuntimeError("model streaming requires the audited nooa==0.0.13 collectors")
        import litellm as real_litellm
        from nooa.unifiedllm import unifiedllm

        if not inspect.iscoroutinefunction(async_collector):
            raise RuntimeError("Responses async stream collector must be a coroutine function")
        unifiedllm.litellm = _LiteLLMResponsesProxy(
            real_litellm,
            sync_collector,
            async_collector,
        )
        _responses_stream_observer_installed = True


def queue_user_message(agent: Any, text: str) -> None:
    """InteractiveAgent consumes prompts through a private in-process queue."""

    agent._user_messages_in.put(text)


def queue_system_message(agent: Any, text: str) -> None:
    """Wake an InteractiveAgent with a host-owned lifecycle notification."""

    agent._system_messages_in.put(text)


def skill_attribute(skills: Any, registry_name: str) -> str | None:
    """Agent attribute name a registry skill was installed under."""

    attr_map = getattr(skills, "_attr_map", {}) or {}
    value = attr_map.get(registry_name)
    return str(value) if value else None


def summarizers(agent: Any) -> list[Any]:
    """Installed history-summarizer instances."""

    return list(getattr(agent, "_summarizers", []) or [])


async def compact_summarizers(agent: Any) -> bool:
    """Run one summarization pass across eligible summarizers."""

    compacted = False
    for summarizer in summarizers(agent):
        tags = summarizer.target_event_manager.keys()
        preserve = summarizer.config.preserve_recent
        if summarizer._pending_task is not None or len(tags) <= preserve:
            continue
        summarizer._schedule_summarization(tags[0], tags[-(preserve + 1)])
        if summarizer._pending_task is not None:
            await summarizer._pending_task
            had_summary = summarizer._pending_summary is not None
            summarizer._apply_pending_summary()
            compacted = compacted or had_summary
    return compacted


def rebind_summarizer_llms(agent: Any, llm: Any) -> None:
    """Route every summarizer's model calls to the new client when applicable."""

    for summarizer in summarizers(agent):
        set_llm = getattr(summarizer, "set_llm", None)
        if callable(set_llm):
            set_llm(llm)
        elif hasattr(summarizer, "_llm"):
            summarizer._llm = llm


def evicted_output_chars(agent: Any) -> int:
    """Total chars reclaimed by pointer eviction across installed summarizers."""

    total = 0
    for summarizer in summarizers(agent):
        total += int(getattr(summarizer, "evicted_output_chars", 0) or 0)
    return total


def in_summary_fork() -> bool:
    """Return True inside NOOA's best-effort history summarization fork."""

    from nooa.agents.summarization import summary_fork_active

    return bool(summary_fork_active())


def init_llm_wrapper(wrapper: Any, delegate: Any) -> None:
    """Populate UnifiedLLM internal attributes on delegate wrappers."""

    from nooa.unifiedllm.unifiedllm import ReasoningConfig

    object.__setattr__(
        wrapper,
        "_reasoning_config",
        getattr(delegate, "_reasoning_config", None) or ReasoningConfig(),
    )
    object.__setattr__(wrapper, "reasoning_level", getattr(delegate, "reasoning_level", None))
    object.__setattr__(wrapper, "structured_output_mode", getattr(delegate, "structured_output_mode", None))
    object.__setattr__(wrapper, "media_inputs", getattr(delegate, "media_inputs", ()))
    object.__setattr__(wrapper, "_media_exclusions", (None, set()))
    retry_config = getattr(delegate, "retry_config", None)
    if retry_config is not None and hasattr(retry_config, "model_copy"):
        retry_config = retry_config.model_copy()
    object.__setattr__(wrapper, "retry_config", retry_config)
    object.__setattr__(wrapper, "_context_window", getattr(delegate, "_context_window", None))
    object.__setattr__(
        wrapper,
        "_registry_context_route",
        getattr(delegate, "_registry_context_route", None),
    )
    object.__setattr__(wrapper, "config", dict(getattr(delegate, "config", None) or {}))
    object.__setattr__(wrapper, "_registry_config", getattr(delegate, "_registry_config", None))
    object.__setattr__(wrapper, "cache_breakpoint", getattr(delegate, "cache_breakpoint", None))
    object.__setattr__(wrapper, "_http", getattr(delegate, "_http", None))
