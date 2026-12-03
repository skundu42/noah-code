"""Single seam for NOOA internals that have no public API yet.

Every private-attribute reach-through into the framework lives here so an
upgrade only requires auditing this one module. Pinned upstream: nooa==0.0.13.
"""

from __future__ import annotations

import inspect
import io
import threading
import tokenize
from collections.abc import Callable
from functools import wraps
from importlib.metadata import version
from typing import Any

_stream_install_lock = threading.Lock()
_stream_observer_installed = False
_responses_stream_observer_installed = False
_cell_indent_installed = False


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
