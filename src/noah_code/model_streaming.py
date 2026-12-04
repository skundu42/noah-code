"""Ordered, opt-in model deltas from NOOA's actual LiteLLM response stream.

Use ``with model_stream(callback):`` around agent execution. Callbacks receive
provisional provider text; only NOOA's final parsed response belongs in history.
Each ``start`` replaces provisional output for that call (including internal
provider retries). ``finish`` means the final response parsed successfully.
An outer retry may have a new call ID. Callbacks are synchronous and should
enqueue UI events, not block. They run in the calling thread/event loop.

Both CompletionClient and ResponsesClient support streaming; fake and custom
clients keep their existing behavior. No output is simulated.
"""

from __future__ import annotations

import logging
import sys
import threading
import time
from collections.abc import AsyncIterable, AsyncIterator, Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from litellm import CustomStreamWrapper as _CustomStreamWrapperBase
    from nooa.unifiedllm.unifiedllm import UnifiedLLM as _UnifiedLLMBase
else:
    _CustomStreamWrapperBase = object
    _UnifiedLLMBase = object

logger = logging.getLogger(__name__)
_LAZY_CLASS_LOCK = threading.Lock()


def _litellm() -> Any:
    """Return a monkeypatched module-level ``litellm`` or import it lazily."""

    override = globals().get("litellm")
    if override is not None:
        return override
    import litellm

    return litellm

StreamKind = Literal[
    "start", "text", "reasoning", "tool_progress", "finish", "error", "cancel"
]

_RESPONSES_REASONING_DELTAS = frozenset(
    {
        "response.reasoning_summary_text.delta",
        "response.reasoning_text.delta",
        "response.reasoning.delta",
    }
)
_RESPONSES_TERMINAL_EVENTS = frozenset(
    {
        "response.completed",
        "response.incomplete",
        "response.done",
    }
)
_THINKING_BLOCK_TYPES = frozenset({"thinking", "reasoning", "reasoning_text", "reasoning.text"})
_SKIPPED_REASONING_TYPES = frozenset({"reasoning.encrypted", "redacted_thinking", "encrypted"})

_TOOL_PROGRESS_CHAR_THRESHOLD = 128
_TOOL_PROGRESS_STEP_CHARS = 256
_TOOL_PROGRESS_INTERVAL_SECONDS = 0.5


@dataclass(frozen=True)
class ModelStreamEvent:
    kind: StreamKind
    call_id: str
    model: str
    attempt: int
    text: str = ""
    error_type: str = ""


@dataclass
class StreamChunkCounter:
    """Lightweight per-call stream chunk/character tally for budget wrappers."""

    chunks: int = 0
    chars: int = 0

    def record(self, text: str = "") -> None:
        self.chunks += 1
        self.chars += len(text)


@dataclass
class _Observer:
    callback: Callable[[ModelStreamEvent], None]
    active: bool = True
    warned: bool = False


_observer: ContextVar[_Observer | None] = ContextVar("noah_model_observer", default=None)
_call: ContextVar[_Call | None] = ContextVar("noah_model_call", default=None)
_chunk_counter: ContextVar[StreamChunkCounter | None] = ContextVar(
    "noah_stream_chunk_counter", default=None
)


@contextmanager
def stream_chunk_counter() -> Iterator[StreamChunkCounter]:
    """Count streamed chunks in the active call without enabling streaming itself."""

    counter = StreamChunkCounter()
    token = _chunk_counter.set(counter)
    try:
        yield counter
    finally:
        _chunk_counter.reset(token)


@contextmanager
def model_stream(callback: Callable[[ModelStreamEvent], None] | None) -> Iterator[None]:
    """Scope output observation; ``None`` suppresses inherited parent observers.

    Context follows asyncio tasks and ``asyncio.to_thread``. Nested callers may
    replace it, e.g. to label subagent output or suppress compaction/title calls.
    Tasks outliving the scope cannot keep sending output to a closed UI.
    """

    observer = _Observer(callback) if callback is not None else None
    token = _observer.set(observer)
    try:
        yield
    finally:
        if observer is not None:
            observer.active = False
        _observer.reset(token)


@contextmanager
def external_model_stream(
    model: str, *, enabled: bool = True
) -> Iterator[Callable[[StreamKind, str], None]]:
    """Observe genuine deltas from a non-LiteLLM transport in the same UI scope."""

    import asyncio
    from uuid import uuid4

    observer = _observer.get()
    call = (
        _Call(observer, model, uuid4().hex, attempt=1)
        if enabled and observer is not None and observer.active
        else None
    )

    def emit(kind: StreamKind, text: str = "") -> None:
        if kind in {"text", "reasoning", "tool_progress"}:
            counter = _chunk_counter.get()
            if counter is not None:
                counter.record(text)
        if call is not None:
            call.emit(kind, text)

    emit("start")
    try:
        yield emit
    except asyncio.CancelledError:
        emit("cancel")
        raise
    except Exception as exc:
        if call is not None:
            call.emit("error", error_type=type(exc).__name__)
        raise
    else:
        emit("finish")


@dataclass
class _Call:
    observer: _Observer
    model: str
    call_id: str
    attempt: int = 0
    raw_stream: Any = None
    cancelled: bool = False
    tool_names: dict[int | str, str] = field(default_factory=dict)
    tool_arg_chars: int = 0
    last_tool_progress_chars: int = 0
    last_tool_progress_at: float = 0.0
    emitted_tool_progress: bool = False

    def begin_attempt(self, raw_stream: Any) -> None:
        self.raw_stream = raw_stream
        self.attempt += 1
        self.tool_names.clear()
        self.tool_arg_chars = 0
        self.last_tool_progress_chars = 0
        self.last_tool_progress_at = 0.0
        self.emitted_tool_progress = False
        self.emit("start")

    def emit(self, kind: StreamKind, text: str = "", error_type: str = "") -> None:
        if not self.observer.active:
            return
        try:
            self.observer.callback(
                ModelStreamEvent(kind, self.call_id, self.model, self.attempt, text, error_type)
            )
        except Exception:  # noqa: BLE001 - display observers must not break a model call
            if not self.observer.warned:
                logger.warning("Model stream observer failed; model execution continues")
                self.observer.warned = True

    def _record_tool_delta(
        self, tool_key: int | str, tool_name: str | None, arg_delta: str
    ) -> str:
        if tool_name:
            self.tool_names[tool_key] = tool_name
        if not arg_delta:
            return ""
        now = time.monotonic()
        if self.last_tool_progress_at == 0.0:
            self.last_tool_progress_at = now
        self.tool_arg_chars += len(arg_delta)
        elapsed = now - self.last_tool_progress_at
        if not self.emitted_tool_progress:
            should_emit = (
                self.tool_arg_chars >= _TOOL_PROGRESS_CHAR_THRESHOLD
                or elapsed >= _TOOL_PROGRESS_INTERVAL_SECONDS
            )
        else:
            should_emit = (
                self.tool_arg_chars - self.last_tool_progress_chars >= _TOOL_PROGRESS_STEP_CHARS
                or elapsed >= _TOOL_PROGRESS_INTERVAL_SECONDS
            )
        if should_emit:
            self.emitted_tool_progress = True
            self.last_tool_progress_chars = self.tool_arg_chars
            self.last_tool_progress_at = now
            active_name = self.tool_names.get(tool_key) or tool_name or "tool call"
            self.emit("tool_progress", f"Streaming {active_name} ({self.tool_arg_chars:,} chars)…")
        return arg_delta

    def chunk(self, chunk: Any) -> str:
        choices = _field(chunk, "choices") or []
        # NOOA's parser consumes choices[0], so do not interleave other choices.
        if not choices:
            return ""
        choice = next((item for item in choices if _field(item, "index", 0) == 0), None)
        if choice is None:
            return ""
        delta = _field(choice, "delta")
        if delta is None:
            return ""
        emitted: list[str] = []
        if reasoning_text := _extract_reasoning_text(delta):
            emitted.append(reasoning_text)
            self.emit("reasoning", reasoning_text)
        if text := _extract_content_text(_field(delta, "content")):
            emitted.append(text)
            self.emit("text", text)
        tool_calls = _field(delta, "tool_calls")
        if isinstance(tool_calls, list):
            for idx, item in enumerate(tool_calls):
                tool_key = _field(item, "index", idx)
                if not isinstance(tool_key, (int, str)):
                    tool_key = idx
                fn = _field(item, "function")
                raw_name = _field(fn, "name") if fn is not None else _field(item, "name")
                tool_name = raw_name if isinstance(raw_name, str) and raw_name else None
                raw_args = _field(fn, "arguments") if fn is not None else _field(item, "arguments")
                arg_delta = raw_args if isinstance(raw_args, str) else ""
                recorded = self._record_tool_delta(tool_key, tool_name, arg_delta)
                if recorded:
                    emitted.append(recorded)
        return "".join(emitted)

    def responses_event(self, event: Any) -> str:
        event_type = _field(event, "type")
        if event_type in _RESPONSES_REASONING_DELTAS:
            if text := _reasoning_block_text(_field(event, "delta")):
                self.emit("reasoning", text)
                return text
        elif event_type == "response.output_text.delta" and (
            text := _extract_content_text(_field(event, "delta"))
        ):
            self.emit("text", text)
            return text
        elif event_type == "response.output_item.added":
            item = _field(event, "item")
            if _field(item, "type") == "function_call":
                name = _field(item, "name")
                if isinstance(name, str) and name:
                    item_id = _field(item, "id")
                    output_index = _field(event, "output_index")
                    if isinstance(item_id, str) and item_id:
                        self.tool_names[item_id] = name
                    if isinstance(output_index, int):
                        self.tool_names[output_index] = name
        elif event_type == "response.function_call_arguments.delta":
            raw_delta = _field(event, "delta")
            arg_delta = raw_delta if isinstance(raw_delta, str) else ""
            item_id = _field(event, "item_id")
            output_index = _field(event, "output_index")
            tool_key: int | str = (
                item_id
                if isinstance(item_id, str) and item_id
                else (output_index if isinstance(output_index, int) else 0)
            )
            tool_name = self.tool_names.get(tool_key)
            if tool_name is None and isinstance(output_index, int):
                tool_name = self.tool_names.get(output_index)
            return self._record_tool_delta(tool_key, tool_name, arg_delta)
        return ""


def _field(value: Any, name: str, default: Any = None) -> Any:
    return value.get(name, default) if isinstance(value, Mapping) else getattr(value, name, default)


def _reasoning_block_text(value: Any) -> str:
    """Extract human-readable reasoning text from provider delta blocks."""

    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "".join(_reasoning_block_text(item) for item in value)
    if isinstance(value, Mapping) or hasattr(value, "__dict__"):
        block_type = _field(value, "type")
        if isinstance(block_type, str) and block_type.lower() in _SKIPPED_REASONING_TYPES:
            return ""
        for attr in ("thinking", "text", "summary"):
            candidate = _field(value, attr)
            if isinstance(candidate, str) and candidate:
                return candidate
            if isinstance(candidate, list):
                nested = _reasoning_block_text(candidate)
                if nested:
                    return nested
    return ""


def _extract_reasoning_text(delta: Any) -> str:
    """Extract reasoning text once across standard, Anthropic, and OpenRouter fields."""

    for attr in ("reasoning_content", "reasoning", "thinking_blocks", "thinking", "reasoning_details"):
        value = _field(delta, attr)
        if value is not None:
            extracted = _reasoning_block_text(value)
            if extracted:
                return extracted
    content = _field(delta, "content")
    if isinstance(content, list):
        thinking_parts = [
            _reasoning_block_text(item)
            for item in content
            if isinstance(block_type := _field(item, "type"), str)
            and block_type.lower() in _THINKING_BLOCK_TYPES
        ]
        joined = "".join(thinking_parts)
        if joined:
            return joined
    return ""


def _extract_content_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: list[str] = []
        for item in value:
            block_type = _field(item, "type")
            if isinstance(block_type, str) and (
                block_type.lower() in _THINKING_BLOCK_TYPES
                or block_type.lower() in _SKIPPED_REASONING_TYPES
            ):
                continue
            text = _field(item, "text")
            if isinstance(text, str):
                parts.append(text)
        return "".join(parts)
    return ""


def _text(value: Any) -> str:
    return _extract_content_text(value)


def _is_stream_options_rejection(exc: BaseException) -> bool:
    """Return True when a provider rejected ``stream_options`` / ``include_usage``."""

    status = getattr(exc, "status_code", None)
    if status is None:
        response = getattr(exc, "response", None)
        status = getattr(response, "status_code", None)
    if status is not None:
        try:
            if int(status) not in {400, 422}:
                return False
        except (TypeError, ValueError):
            pass
    text = str(exc).lower()
    return "stream_options" in text or "include_usage" in text


def _close_stream_sync(raw: Any) -> None:
    for target in (raw, getattr(raw, "response", None)):
        if target is None:
            continue
        close = getattr(target, "close", None)
        if callable(close):
            with suppress(Exception):
                close()


async def _close_stream_async(raw: Any) -> None:
    for target in (raw, getattr(raw, "response", None)):
        if target is None:
            continue
        aclose = getattr(target, "aclose", None)
        close = getattr(target, "close", None)
        if callable(aclose):
            with suppress(Exception):
                await aclose()
        elif callable(close):
            with suppress(Exception):
                close()


class _ObservedStreamImpl(_CustomStreamWrapperBase):
    """Iterator-only facade accepted by NOOA's existing isinstance check.

    The provider's original wrapper owns transport, logging, and accounting.
    Every yielded chunk is passed through by identity, without modifying tool
    arguments, usage, or provider metadata.
    """

    def __init__(self, raw: Any, call: _Call | None) -> None:
        self._raw = raw
        self._call = call

    def __iter__(self) -> Iterator[Any]:
        counter = _chunk_counter.get()
        try:
            for chunk in self._raw:
                emitted = self._call.chunk(chunk) if self._call is not None else ""
                if counter is not None:
                    counter.record(emitted)
                yield chunk
        except BaseException:
            _close_stream_sync(self._raw)
            raise

    async def __aiter__(self) -> AsyncIterator[Any]:
        import asyncio

        counter = _chunk_counter.get()
        try:
            async for chunk in self._raw:
                if self._call is not None and self._call.cancelled:
                    raise asyncio.CancelledError
                emitted = self._call.chunk(chunk) if self._call is not None else ""
                if counter is not None:
                    counter.record(emitted)
                yield chunk
        except BaseException:
            await _close_stream_async(self._raw)
            raise


def _get_observed_stream_class() -> type[Any]:
    cached = globals().get("_ObservedStream")
    if cached is not None:
        return cached
    with _LAZY_CLASS_LOCK:
        cached = globals().get("_ObservedStream")
        if cached is not None:
            return cached
        import types

        custom_stream_wrapper = _litellm().CustomStreamWrapper
        observed_cls: type[Any] = types.new_class(
            "_ObservedStream",
            (_ObservedStreamImpl, custom_stream_wrapper),
            exec_body=lambda ns: ns.update(
                {
                    "__doc__": _ObservedStreamImpl.__doc__,
                    "__module__": __name__,
                    "__qualname__": "_ObservedStream",
                }
            ),
        )
        globals()["_ObservedStream"] = observed_cls
        return observed_cls


def _observe(raw: Any) -> Any:
    call = _call.get()
    counter = _chunk_counter.get()
    # OpenInference's LiteLLM instrumentation returns a plain generator,
    # while NOOA 0.0.13 only recognizes CustomStreamWrapper as a stream.
    # Keep the provider iterator intact behind the collector-compatible facade.
    custom_stream_wrapper = _litellm().CustomStreamWrapper
    if not isinstance(raw, (custom_stream_wrapper, AsyncIterator, Iterator)):
        return raw
    if call is not None and call.observer.active:
        call.begin_attempt(raw)
    else:
        call = None
        if isinstance(raw, custom_stream_wrapper) and counter is None:
            return raw
    return _get_observed_stream_class()(raw, call)


def _is_responses_stream(raw: Any) -> bool:
    if raw is None or isinstance(raw, (Mapping, str, bytes)):
        return False
    pydantic_mod = sys.modules.get("pydantic")
    base_model = getattr(pydantic_mod, "BaseModel", None) if pydantic_mod is not None else None
    if isinstance(base_model, type) and isinstance(raw, base_model):
        return False
    if hasattr(raw, "output") and hasattr(raw, "status"):
        return False
    return isinstance(raw, (AsyncIterator, Iterator, AsyncIterable, Iterable))


def _extract_completed_responses_object(raw: Any, terminal: Any) -> Any:
    if terminal is not None:
        return terminal
    getter = getattr(raw, "_get_completed_response_object", None)
    if callable(getter):
        candidate = getter()
        if candidate is not None:
            return candidate
    completed_event = getattr(raw, "completed_response", None)
    if completed_event is not None:
        candidate = _field(completed_event, "response")
        if candidate is not None:
            return candidate
    raise ValueError("Responses stream ended without a completed response")


def _merge_stream_hidden_params(raw: Any, response: Any) -> Any:
    raw_hidden = getattr(raw, "_hidden_params", None)
    resp_hidden = getattr(response, "_hidden_params", None)
    if isinstance(raw_hidden, Mapping) and isinstance(resp_hidden, dict):
        for key, value in raw_hidden.items():
            resp_hidden.setdefault(key, value)
    return response


def _collect_responses_sync(raw: Any) -> Any:
    if not _is_responses_stream(raw):
        return raw
    call = _call.get()
    counter = _chunk_counter.get()
    if call is not None and call.observer.active:
        call.begin_attempt(raw)
    else:
        call = None

    terminal: Any = None
    try:
        for event in raw:
            emitted = call.responses_event(event) if call is not None else ""
            if counter is not None:
                counter.record(emitted)
            event_type = _field(event, "type")
            if event_type in _RESPONSES_TERMINAL_EVENTS:
                candidate = _field(event, "response")
                if candidate is not None:
                    terminal = candidate
            elif hasattr(event, "output") and hasattr(event, "status"):
                terminal = event
    except BaseException:
        _close_stream_sync(raw)
        raise

    completed = _extract_completed_responses_object(raw, terminal)
    return _merge_stream_hidden_params(raw, completed)


async def _collect_responses_async(raw: Any) -> Any:
    import asyncio

    if not _is_responses_stream(raw):
        return raw
    call = _call.get()
    counter = _chunk_counter.get()
    if call is not None and call.observer.active:
        call.begin_attempt(raw)
    else:
        call = None

    terminal: Any = None
    try:
        if isinstance(raw, AsyncIterable):
            async for event in raw:
                if call is not None and call.cancelled:
                    raise asyncio.CancelledError
                emitted = call.responses_event(event) if call is not None else ""
                if counter is not None:
                    counter.record(emitted)
                event_type = _field(event, "type")
                if event_type in _RESPONSES_TERMINAL_EVENTS:
                    candidate = _field(event, "response")
                    if candidate is not None:
                        terminal = candidate
                elif hasattr(event, "output") and hasattr(event, "status"):
                    terminal = event
        else:
            for event in raw:
                if call is not None and call.cancelled:
                    raise asyncio.CancelledError
                emitted = call.responses_event(event) if call is not None else ""
                if counter is not None:
                    counter.record(emitted)
                event_type = _field(event, "type")
                if event_type in _RESPONSES_TERMINAL_EVENTS:
                    candidate = _field(event, "response")
                    if candidate is not None:
                        terminal = candidate
                elif hasattr(event, "output") and hasattr(event, "status"):
                    terminal = event
    except BaseException:
        await _close_stream_async(raw)
        raise

    completed = _extract_completed_responses_object(raw, terminal)
    return _merge_stream_hidden_params(raw, completed)


class _StreamingLLMImpl(_UnifiedLLMBase):
    """Delegate parsing to NOOA, enabling its streaming transport only in scope."""

    def __init__(self, inner: Any) -> None:
        from noah_code import nooa_compat
        from noah_code.nooa_compat import (
            install_completion_stream_observer,
            install_responses_stream_observer,
        )

        self._inner = inner
        self._stream_options_disabled = False
        nooa_compat.init_llm_wrapper(self, inner)
        install_completion_stream_observer(_observe)
        install_responses_stream_observer(_collect_responses_sync, _collect_responses_async)

    @property
    def model(self) -> Any:
        return getattr(self._inner, "model", None)

    @property
    def context_window(self) -> Any:
        return getattr(self._inner, "context_window", None)

    def get_context_limits(
        self, overrides: dict[str, Any] | None = None, *, fallback_reserve: int = 0
    ) -> Any:
        return self._inner.get_context_limits(overrides, fallback_reserve=fallback_reserve)

    def _supports_stream_options(self, kwargs: Mapping[str, Any]) -> bool:
        from nooa.unifiedllm import ResponsesClient

        if self._stream_options_disabled or isinstance(self._inner, ResponsesClient):
            return False
        if kwargs.get("api_base") or kwargs.get("base_url"):
            return False
        caps = getattr(self, "_model_capabilities", None) or getattr(
            self._inner, "_model_capabilities", None
        )
        if caps is not None:
            return bool(getattr(caps, "supports_stream_options", True))
        inner_config = getattr(self._inner, "config", None)
        has_custom_base = isinstance(inner_config, Mapping) and bool(
            inner_config.get("api_base") or inner_config.get("base_url")
        )
        model_name = str(getattr(self._inner, "model", "") or "")
        provider_hint = (
            "custom"
            if has_custom_base and not model_name.lower().startswith(("ollama/", "ollama_chat/"))
            else None
        )
        from noah_code.model_catalog import resolve_model_capabilities

        return resolve_model_capabilities(
            model_name, provider_id=provider_hint
        ).supports_stream_options

    @contextmanager
    def _scope(
        self, kwargs: dict[str, Any]
    ) -> Iterator[tuple[_Call | None, bool]]:
        observer = _observer.get()
        if observer is None or not observer.active or kwargs.get("stream") is False:
            # Suppress an outer call's state if this invocation is nested.
            token = _call.set(None)
            try:
                yield None, False
            finally:
                _call.reset(token)
            return

        import asyncio
        from uuid import uuid4

        kwargs["stream"] = True
        injected_stream_options = False
        if "stream_options" not in kwargs and self._supports_stream_options(kwargs):
            kwargs["stream_options"] = {"include_usage": True}
            injected_stream_options = True
        call = _Call(observer, str(getattr(self._inner, "model", "unknown")), uuid4().hex)
        token = _call.set(call)
        try:
            yield call, injected_stream_options
        except asyncio.CancelledError:
            call.cancelled = True
            if call.attempt:
                call.emit("cancel")
            raise
        except Exception as exc:
            if call.attempt:
                call.emit("error", error_type=type(exc).__name__)
            raise
        else:
            if call.attempt:
                call.emit("finish")
        finally:
            _call.reset(token)

    def _media_recovery_attempts(self) -> int:
        # Delegate rejected-media recovery to the inner client (or outer ResilientLLM).
        return 0

    async def _acall_once(
        self, messages: list[dict], tools: Any = None, output_model: Any = None, **kwargs: Any
    ) -> Any:
        import asyncio

        call_kwargs = dict(kwargs)
        with self._scope(call_kwargs) as (call, injected_stream_options):
            try:
                return await self._inner.acall(
                    messages, tools=tools, output_model=output_model, **call_kwargs
                )
            except asyncio.CancelledError:
                if call is not None:
                    call.cancelled = True
                    if call.raw_stream is not None:
                        await _close_stream_async(call.raw_stream)
                raise
            except Exception as exc:  # noqa: BLE001 - provider exceptions vary
                if not (
                    injected_stream_options
                    and (call is None or call.attempt == 0)
                    and _is_stream_options_rejection(exc)
                ):
                    raise
                self._stream_options_disabled = True
                logger.warning(
                    "Model %s rejected stream_options; retrying stream without include_usage",
                    self.model,
                )
                retry_kwargs = dict(kwargs)
                retry_kwargs.pop("stream_options", None)
                retry_kwargs["stream"] = True
                return await self._inner.acall(
                    messages, tools=tools, output_model=output_model, **retry_kwargs
                )

    def _call_once(
        self, messages: list[dict], tools: Any = None, output_model: Any = None, **kwargs: Any
    ) -> Any:
        call_kwargs = dict(kwargs)
        with self._scope(call_kwargs) as (call, injected_stream_options):
            try:
                return self._inner.call(
                    messages, tools=tools, output_model=output_model, **call_kwargs
                )
            except Exception as exc:  # noqa: BLE001 - provider exceptions vary
                if not (
                    injected_stream_options
                    and (call is None or call.attempt == 0)
                    and _is_stream_options_rejection(exc)
                ):
                    raise
                self._stream_options_disabled = True
                logger.warning(
                    "Model %s rejected stream_options; retrying stream without include_usage",
                    self.model,
                )
                retry_kwargs = dict(kwargs)
                retry_kwargs.pop("stream_options", None)
                retry_kwargs["stream"] = True
                return self._inner.call(
                    messages, tools=tools, output_model=output_model, **retry_kwargs
                )

    def count_tokens(self, text: str) -> int:
        return self._inner.count_tokens(text)

    def get_model_info(self) -> Any:
        return self._inner.get_model_info()

    async def aclose(self) -> None:
        aclose = getattr(self._inner, "aclose", None)
        if callable(aclose):
            await aclose()
        else:
            await super().aclose()

    def close(self) -> None:
        close = getattr(self._inner, "close", None)
        if callable(close):
            close()
        else:
            super().close()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _get_streaming_llm_class() -> type[Any]:
    cached = globals().get("StreamingLLM")
    if cached is not None:
        return cached
    with _LAZY_CLASS_LOCK:
        cached = globals().get("StreamingLLM")
        if cached is not None:
            return cached
        from nooa.unifiedllm.unifiedllm import UnifiedLLM

        class StreamingLLM(_StreamingLLMImpl, UnifiedLLM):
            """Delegate parsing to NOOA, enabling its streaming transport only in scope."""

        StreamingLLM.__module__ = __name__
        StreamingLLM.__qualname__ = "StreamingLLM"
        globals()["StreamingLLM"] = StreamingLLM
        return StreamingLLM


if TYPE_CHECKING:

    class _ObservedStream(_ObservedStreamImpl):
        pass

    class StreamingLLM(_StreamingLLMImpl):
        pass


def __getattr__(name: str) -> Any:
    if name == "StreamingLLM":
        return _get_streaming_llm_class()
    if name == "_ObservedStream":
        return _get_observed_stream_class()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def with_model_streaming(client: Any) -> Any:
    """Wrap supported NOOA clients; preserve unsupported/test clients unchanged."""

    if isinstance(client, _StreamingLLMImpl):
        return client
    existing = globals().get("StreamingLLM")
    if existing is not None and isinstance(client, existing):
        return client
    if "nooa.unifiedllm" not in sys.modules:
        return client
    from nooa.unifiedllm import CompletionClient, ResponsesClient

    if isinstance(client, (CompletionClient, ResponsesClient)):
        return _get_streaming_llm_class()(client)
    return client
