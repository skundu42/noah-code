"""Safe model-client construction around NOOA's LiteLLM registry."""

from __future__ import annotations

import contextlib
import logging
import math
import os
import random
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from nooa.unifiedllm.unifiedllm import UnifiedLLM as _UnifiedLLMBase

    from noah_code.config import RetryConfig
    from noah_code.model_catalog import ModelCapabilities
else:
    _UnifiedLLMBase = object

logger = logging.getLogger(__name__)

_REASONING_LADDER: tuple[str, ...] = ("none", "minimal", "low", "medium", "high", "xhigh")
_REPLY_CAP_KEYS = ("max_tokens", "max_completion_tokens", "max_output_tokens")
_DEFAULT_MEDIA_RECOVERY_ATTEMPTS = 3
_MEDIA_KINDS: tuple[str, ...] = ("image", "audio", "video", "pdf")
_attempt_client: ContextVar[Any] = ContextVar("noah_resilient_attempt_client", default=None)
# Scoped by the active CodeAct turn. Retry candidates may have different capabilities.
simple_lookup: ContextVar[bool] = ContextVar("noah_simple_lookup", default=False)


def _request_options(client: Any, options: dict[str, Any], tools: Any) -> dict[str, Any]:
    """Lower reasoning only for supported, otherwise unconfigured lookup calls."""
    if not simple_lookup.get() or not tools or "reasoning_effort" in options:
        return options
    config = getattr(client, "config", None)
    if isinstance(config, Mapping) and config.get("reasoning_effort"):
        return options
    caps = getattr(client, "_model_capabilities", None) or getattr(client, "capabilities", None)
    if caps is None or not getattr(caps, "supports_reasoning", False):
        return options
    for effort in ("minimal", "low"):
        if effort in (getattr(caps, "supported_reasoning_efforts", None) or ()):
            return {**options, "reasoning_effort": effort}
    return options


_RESILIENT_CLASS_LOCK = threading.Lock()


def _litellm() -> Any:
    """Return a monkeypatched module-level ``litellm`` or import it lazily."""

    override = globals().get("litellm")
    if override is not None:
        return override
    import litellm

    return litellm


def _adapt_reasoning_effort(normalized: str, supported: tuple[str, ...]) -> str | None:
    if not supported:
        return None
    if normalized in supported:
        return normalized
    if normalized == "none":
        # When a model cannot explicitly disable reasoning, omit reasoning_effort
        # rather than forcing an elevated reasoning budget.
        return None
    target_idx = _REASONING_LADDER.index(normalized)
    indexed = [
        (_REASONING_LADDER.index(level), level)
        for level in supported
        if level in _REASONING_LADDER and level != "none"
    ]
    if not indexed:
        return None
    if normalized == "xhigh":
        below = [pair for pair in indexed if pair[0] <= target_idx]
        return max(below)[1] if below else min(indexed)[1]
    if normalized == "minimal":
        above = [pair for pair in indexed if pair[0] >= target_idx]
        return min(above)[1] if above else max(indexed)[1]
    return min(indexed, key=lambda pair: (abs(pair[0] - target_idx), -pair[0]))[1]


def reasoning_overrides(
    effort: str | None,
    *,
    model: str | None = None,
    provider_id: str | None = None,
    capabilities: ModelCapabilities | None = None,
    max_tokens: int | None = None,
) -> dict[str, Any]:
    """Translate Noah's reasoning effort into provider-safe NOOA/LiteLLM kwargs.

    When ``model``, ``provider_id``, or ``capabilities`` is supplied, unsupported
    efforts are safely clamped or omitted and ``min_reasoning_max_tokens`` is
    enforced when needed.
    """

    from noah_code.config import REASONING_EFFORTS

    normalized = (effort or "default").strip().lower()
    if normalized not in REASONING_EFFORTS:
        raise ValueError(
            "reasoning effort must be default, none, minimal, low, medium, high, or xhigh"
        )
    if normalized == "default":
        return {}
    if model is None and provider_id is None and capabilities is None:
        return {"reasoning_effort": normalized}

    from noah_code.model_catalog import resolve_model_capabilities

    caps = capabilities or resolve_model_capabilities(model or "", provider_id=provider_id)
    if not caps.supports_reasoning:
        return {}
    adapted = _adapt_reasoning_effort(normalized, caps.supported_reasoning_efforts)
    if adapted is None:
        return {}

    result: dict[str, Any] = {"reasoning_effort": adapted}
    if adapted != "none" and caps.min_reasoning_max_tokens is not None:
        floor = caps.min_reasoning_max_tokens
        if caps.max_output_tokens is not None:
            floor = min(floor, caps.max_output_tokens)
        if caps.context_window is not None and caps.context_window > 0:
            floor = min(floor, max(1, caps.context_window // 2))
        if floor > 0 and (max_tokens is None or max_tokens < floor):
            cap_key = "max_output_tokens" if caps.client_type == "responses" else "max_tokens"
            result[cap_key] = floor
    return result


def get_llm_client(name: str, **overrides: Any) -> Any:
    """Build a client while preventing custom-endpoint credential fallback.

    NOOA intentionally falls back to LiteLLM's default ``OPENAI_API_KEY`` when
    a registry alias's custom ``api_key_env`` is absent. For Noah-generated
    aliases that could send an unrelated OpenAI credential to a third-party
    endpoint, fail closed instead. Explicit no-auth aliases receive a harmless
    placeholder so LiteLLM never consults the OpenAI environment fallback.
    """

    if name.startswith("antigravity/"):
        from noah_code.antigravity import ROUTE, AntigravitySession

        if name != ROUTE:
            raise ValueError(f"Use {ROUTE} and choose your model in Antigravity CLI")
        return AntigravitySession()

    if name.startswith("codex/"):
        from noah_code.codex_client import CodexClient

        return CodexClient(name, **overrides)

    from noah_code.credentials import hydrate_provider_credentials_for_model

    hydrate_provider_credentials_for_model(name)

    # LiteLLM prints a red provider-documentation banner directly to stderr
    # during some successful OpenRouter capability probes. Keep real
    # exceptions intact while preventing that debug-only output from corrupting
    # Noah's console and Textual renderers.
    _litellm().suppress_debug_info = True

    from nooa.unifiedllm import get_llm_client as nooa_get_llm_client
    from nooa.unifiedllm import get_registry_config

    from noah_code.model_catalog import resolve_model_capabilities

    config = get_registry_config(name)
    if config.get("noah_no_auth") is True:
        overrides.setdefault("api_key", "noah-no-auth")
    elif api_key_env := config.get("api_key_env"):
        if not isinstance(api_key_env, str) or not os.environ.get(api_key_env):
            raise ValueError(
                f"model alias {name!r} requires environment variable {api_key_env!r}; "
                "Noah will not fall back to another provider's credential"
            )
    elif config.get("api_base") and "api_key" not in overrides:
        raise ValueError(
            f"custom model alias {name!r} must declare api_key_env or noah_no_auth; "
            "Noah will not guess which credential is safe for that endpoint"
        )

    effective_model = str(config.get("model_name") or name)
    has_custom_base = bool(
        config.get("api_base") or overrides.get("api_base") or overrides.get("base_url")
    )
    provider_hint = (
        "custom"
        if has_custom_base and not effective_model.lower().startswith(("ollama/", "ollama_chat/"))
        else None
    )
    capabilities = resolve_model_capabilities(effective_model, provider_id=provider_hint)

    if (
        "client_type" not in overrides
        and not config.get("client_type")
        and capabilities.client_type == "responses"
    ):
        overrides["client_type"] = "responses"

    if not capabilities.supports_sampling:
        for parameter in ("temperature", "top_p", "seed", "top_k", "logprobs", "top_logprobs"):
            overrides.pop(parameter, None)

    # NOOA defaults to text-only. Respect explicit alias restrictions and avoid
    # inferring media support for custom endpoints from a similar model name.
    if not has_custom_base and not config and "media_inputs" not in overrides:
        from noah_code.model_catalog import known_context_window

        if capabilities.media_inputs and known_context_window(effective_model):
            overrides["media_inputs"] = list(capabilities.media_inputs)

    if "reasoning_effort" in overrides:
        raw_effort = overrides.pop("reasoning_effort")
        if isinstance(raw_effort, str):
            existing_cap: int | None = None
            for cap_key in _REPLY_CAP_KEYS:
                candidate = overrides.get(cap_key)
                if candidate is None:
                    candidate = config.get(cap_key)
                if isinstance(candidate, int) and candidate > 0:
                    existing_cap = candidate
                    break
            adapted = reasoning_overrides(
                raw_effort,
                model=effective_model,
                provider_id=provider_hint,
                capabilities=capabilities,
                max_tokens=existing_cap,
            )
            if any(k in adapted for k in _REPLY_CAP_KEYS):
                for cap_key in _REPLY_CAP_KEYS:
                    overrides.pop(cap_key, None)
            overrides.update(adapted)

    from noah_code.model_streaming import with_model_streaming

    raw_client = nooa_get_llm_client(name, **overrides)
    resolved_cw = capabilities.context_window
    if getattr(raw_client, "context_window", None) is None and resolved_cw is not None:
        with contextlib.suppress(AttributeError, TypeError):
            object.__setattr__(raw_client, "_context_window", resolved_cw)
    with contextlib.suppress(AttributeError, TypeError):
        object.__setattr__(raw_client, "_model_capabilities", capabilities)
    client = with_model_streaming(raw_client)
    if getattr(client, "context_window", None) is None and resolved_cw is not None:
        with contextlib.suppress(AttributeError, TypeError):
            object.__setattr__(client, "_context_window", resolved_cw)
    with contextlib.suppress(AttributeError, TypeError):
        object.__setattr__(client, "_model_capabilities", capabilities)
    return client


_TRANSIENT_STATUS_CODES = frozenset({408, 409, 425, 429, 500, 502, 503, 504})
_FAILOVER_STATUS_CODES = frozenset({402, 404, 410, 422})
_TRANSIENT_MARKERS = (
    "rate limit",
    "too many requests",
    "temporarily unavailable",
    "service unavailable",
    "connection reset",
    "connection refused",
    "connection aborted",
    "connection closed",
    "remote protocol",
    "server disconnected",
    "gateway timeout",
    "bad gateway",
    "overloaded",
    "timeout",
    "timed out",
)
_FAILOVER_MARKERS = (
    "model not found",
    "model_not_found",
    "does not exist",
    "model is not available",
    "model unavailable",
    "not a valid model id",
    "no endpoints found",
    "deprecated",
    "decommissioned",
    "insufficient credits",
    "insufficient quota",
    "exceeded your current quota",
    "payment required",
    "billing hard limit",
    "unsupported parameter",
    "unsupported param",
    "unrecognized request argument",
    "unknown parameter",
    "extra inputs are not permitted",
    "not supported for this model",
    "does not support",
)
_NON_RETRYABLE_MARKERS = (
    "context length",
    "context window",
    "maximum context",
    "invalid api key",
    "authentication",
    "unauthorized",
    "permission denied",
    "content policy",
    "invalid request",
)
_HARD_NON_FAILOVER_MARKERS = (
    "context length",
    "context window",
    "maximum context",
    "invalid api key",
    "authentication",
    "unauthorized",
    "permission denied",
    "content policy",
)
_LOCAL_PROGRAMMING_ERRORS = (TypeError, ValueError, KeyError, AttributeError)


def _extract_status_code(exc: BaseException) -> int | None:
    status = getattr(exc, "status_code", None)
    if status is None:
        response = getattr(exc, "response", None)
        status = getattr(response, "status_code", None)
    if status is None:
        return None
    try:
        return int(status)
    except (TypeError, ValueError):
        return None


def is_media_rejection_error(exc: BaseException) -> bool:
    """Return True when the provider explicitly rejected an attached media item."""

    from nooa.unifiedllm.media_inputs import (
        explicitly_rejected,
        unsupported_attachment_format,
    )

    if unsupported_attachment_format(exc):
        return True
    return any(explicitly_rejected(exc, kind) for kind in _MEDIA_KINDS)


def is_transient_llm_error(exc: BaseException) -> bool:
    """Classify failures which are safe to retry before a response exists."""

    from nooa.unifiedllm.media_inputs import unsupported_attachment_format

    if unsupported_attachment_format(exc):
        return False
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    status = _extract_status_code(exc)
    if status is not None:
        return status in _TRANSIENT_STATUS_CODES
    if isinstance(exc, _LOCAL_PROGRAMMING_ERRORS):
        return False
    text = str(exc).lower()
    if any(marker in text for marker in _NON_RETRYABLE_MARKERS):
        return False
    return any(marker in text for marker in _TRANSIENT_MARKERS)


def is_failover_llm_error(exc: BaseException) -> bool:
    """Classify non-transient model/provider failures that should immediately fail over."""

    from nooa.unifiedllm.media_inputs import image_limit

    if is_media_rejection_error(exc) or image_limit(exc) is not None:
        return False
    status = _extract_status_code(exc)
    text = str(exc).lower()
    if status is not None:
        if status in _FAILOVER_STATUS_CODES:
            return True
        if status == 400:
            if any(marker in text for marker in _HARD_NON_FAILOVER_MARKERS):
                return False
            return any(marker in text for marker in _FAILOVER_MARKERS)
        return False
    if isinstance(exc, _LOCAL_PROGRAMMING_ERRORS):
        return False
    if any(marker in text for marker in _HARD_NON_FAILOVER_MARKERS):
        return False
    return any(marker in text for marker in _FAILOVER_MARKERS)


def _unwrap_llm(client: Any) -> Any:
    """Follow ``_inner`` links to the concrete leaf LLM client."""

    seen: set[int] = set()
    current = client
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        nxt = getattr(current, "_inner", None)
        if nxt is None:
            return current
        current = nxt
    return current


def _disable_inner_retries(client: Any) -> None:
    """Disable NOOA's inner retry loop when ResilientLLM owns retry/failover."""

    from nooa.unifiedllm.retry_config import RetryConfig as NooaRetryConfig

    seen: set[int] = set()
    current: Any = client
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if hasattr(current, "retry_config"):
            with contextlib.suppress(AttributeError, TypeError):
                current.retry_config = NooaRetryConfig(
                    max_retries=0, rate_limit_extra_retries=0
                )
        current = getattr(current, "_inner", None)


async def _aclose_client_tree(client: Any, seen: set[int]) -> None:
    import inspect

    current = client
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        aclose = getattr(current, "aclose", None)
        if callable(aclose):
            with contextlib.suppress(Exception):
                result = aclose()
                if inspect.isawaitable(result):
                    await result
        else:
            http = getattr(current, "_http", None)
            http_aclose = getattr(http, "aclose", None) if http is not None else None
            if callable(http_aclose):
                with contextlib.suppress(Exception):
                    result = http_aclose()
                    if inspect.isawaitable(result):
                        await result
        current = getattr(current, "_inner", None)


def _close_client_tree(client: Any, seen: set[int]) -> None:
    import inspect

    current = client
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        close = getattr(current, "close", None)
        if callable(close) and not inspect.iscoroutinefunction(close):
            with contextlib.suppress(Exception):
                close()
        else:
            http = getattr(current, "_http", None)
            http_close = getattr(http, "close", None) if http is not None else None
            if callable(http_close) and not inspect.iscoroutinefunction(http_close):
                with contextlib.suppress(Exception):
                    http_close()
        current = getattr(current, "_inner", None)


class _ResilientLLMImpl(_UnifiedLLMBase):
    """Provider-aware retries, sticky circuit-breaker cooldown, and ordered failover.

    Model calls are side-effect free from Noah's perspective, so a failure
    before a valid response may be retried. Tool calls emitted by a successful
    response are outside this wrapper and are never replayed here.
    """

    def __init__(
        self,
        primary: Any,
        config: RetryConfig,
        *,
        fallbacks: Sequence[Any] = (),
        on_retry: Callable[[dict[str, Any]], None] | None = None,
        on_media_recovery: Callable[[dict[str, Any]], None] | None = None,
        media_recovery_attempts: int = _DEFAULT_MEDIA_RECOVERY_ATTEMPTS,
        cooldown_seconds: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        from noah_code import nooa_compat

        self._clients = (primary, *fallbacks)
        for wrapped in self._clients:
            _disable_inner_retries(wrapped)
        self._config = config
        self._on_retry = on_retry
        self._on_media_recovery = on_media_recovery
        self._media_recovery_attempts_budget = max(0, int(media_recovery_attempts))
        self._media_recovery_count = 0
        self._cooldown_seconds = max(0.0, float(cooldown_seconds))
        self._clock = clock
        self._active_index = 0
        self._cooldown_until: list[float] = [0.0] * len(self._clients)
        self._consecutive_failures: list[int] = [0] * len(self._clients)
        nooa_compat.init_llm_wrapper(self, primary)

    @property
    def media_recovery_count(self) -> int:
        return self._media_recovery_count

    def set_on_media_recovery(
        self, callback: Callable[[dict[str, Any]], None] | None
    ) -> None:
        self._on_media_recovery = callback

    def _media_recovery_attempts(self) -> int:
        # Inner clients have retry_config.max_retries=0 so ResilientLLM owns
        # retries; keep rejected-media recovery enabled at this wrapper layer.
        return self._media_recovery_attempts_budget

    def _exclude_rejected_media(
        self,
        messages: Any,
        kwargs: dict[str, Any],
        exc: Exception,
        staged: list[tuple[set, Any]],
    ) -> bool:
        target = _attempt_client.get()
        _attempt_client.set(None)
        if target is None:
            target = self.active_client
        leaf = _unwrap_llm(target)
        exclude = getattr(leaf, "_exclude_rejected_media", None)
        if not callable(exclude):
            return False
        before = len(staged)
        excluded = bool(exclude(messages, kwargs, exc, staged))
        if excluded:
            newly_staged = staged[before:]
            first_key = newly_staged[0][1] if newly_staged else None
            kind = str(first_key[0]) if isinstance(first_key, tuple) and first_key else "media"
            replaced_count = len(newly_staged)
            self._media_recovery_count += 1
            self._report_media_recovery(target, kind, replaced_count, exc)
        return excluded

    @property
    def active_client(self) -> Any:
        return self._clients[self._active_index]

    @property
    def model(self) -> Any:
        return getattr(self.active_client, "model", None)

    @property
    def context_window(self) -> Any:
        return getattr(self.active_client, "context_window", None)

    @property
    def capabilities(self) -> ModelCapabilities | None:
        from noah_code.model_catalog import ModelCapabilities

        caps = (
            getattr(self.active_client, "_model_capabilities", None)
            or getattr(self.active_client, "capabilities", None)
            or getattr(self.active_client, "model_capabilities", None)
        )
        return caps if isinstance(caps, ModelCapabilities) else None

    @property
    def model_capabilities(self) -> ModelCapabilities | None:
        return self.capabilities

    def get_context_limits(
        self, overrides: dict[str, Any] | None = None, *, fallback_reserve: int = 0
    ) -> Any:
        get_limits = getattr(self.active_client, "get_context_limits", None)
        if callable(get_limits):
            return get_limits(overrides, fallback_reserve=fallback_reserve)
        return super().get_context_limits(overrides, fallback_reserve=fallback_reserve)

    def _candidate_order(self) -> list[tuple[int, bool]]:
        """Return ``(client_index, is_half_open_probe)`` ordered by priority and health."""

        now = self._clock()
        healthy = [
            idx for idx in range(len(self._clients)) if self._cooldown_until[idx] <= now
        ]
        if healthy:
            return [(idx, self._consecutive_failures[idx] > 0) for idx in healthy]
        ordered = sorted(
            range(len(self._clients)),
            key=lambda idx: (self._cooldown_until[idx], idx),
        )
        return [(idx, True) for idx in ordered]

    def _mark_success(self, client_index: int) -> None:
        self._active_index = client_index
        self._cooldown_until[client_index] = 0.0
        self._consecutive_failures[client_index] = 0

    def _trip_cooldown(self, client_index: int) -> None:
        self._consecutive_failures[client_index] += 1
        if self._cooldown_seconds <= 0.0 or len(self._clients) <= 1:
            return
        factor = 2 ** min(self._consecutive_failures[client_index] - 1, 3)
        duration = min(self._cooldown_seconds * factor, max(self._cooldown_seconds, 600.0))
        self._cooldown_until[client_index] = self._clock() + duration

    async def _acall_once(
        self,
        messages: list[dict],
        tools: Any = None,
        output_model: Any = None,
        **kwargs: Any,
    ) -> Any:
        import asyncio

        last_error: BaseException | None = None
        call_kwargs = dict(kwargs)
        call_kwargs.setdefault("timeout", self._config.request_timeout_seconds)
        candidates = self._candidate_order()
        for position, (client_index, is_probe) in enumerate(candidates):
            client = self._clients[client_index]
            has_more_clients = position < len(candidates) - 1
            attempts = 1 if (is_probe and has_more_clients) else self._config.max_attempts
            for attempt in range(1, attempts + 1):
                _attempt_client.set(client)
                try:
                    call = client.acall(
                        messages,
                        tools=tools,
                        output_model=output_model,
                        **_request_options(client, call_kwargs, tools),
                    )
                    response = await asyncio.wait_for(
                        call,
                        timeout=self._config.request_timeout_seconds,
                    )
                    _attempt_client.set(None)
                    self._mark_success(client_index)
                    return response
                except asyncio.CancelledError:
                    _attempt_client.set(None)
                    raise
                except Exception as exc:  # noqa: BLE001 - provider exceptions vary
                    last_error = exc
                    transient = is_transient_llm_error(exc)
                    failover_only = (not transient) and is_failover_llm_error(exc)
                    if failover_only:
                        if not has_more_clients:
                            if self._media_recovery_attempts_budget == 0:
                                _attempt_client.set(None)
                            raise
                        self._trip_cooldown(client_index)
                        self._report_retry(client, attempt, client_index, 0.0, exc)
                        break
                    if not transient:
                        if self._media_recovery_attempts_budget == 0:
                            _attempt_client.set(None)
                        raise
                    final_attempt = attempt >= attempts
                    if final_attempt and not has_more_clients:
                        if self._media_recovery_attempts_budget == 0:
                            _attempt_client.set(None)
                        raise
                    delay = 0.0 if final_attempt else self._delay(attempt, exc)
                    self._report_retry(client, attempt, client_index, delay, exc)
                    if delay:
                        await asyncio.sleep(delay)
                    if final_attempt:
                        self._trip_cooldown(client_index)
                        break
        assert last_error is not None
        raise last_error

    def _call_once(
        self,
        messages: list[dict],
        tools: Any = None,
        output_model: Any = None,
        **kwargs: Any,
    ) -> Any:
        last_error: BaseException | None = None
        call_kwargs = dict(kwargs)
        call_kwargs.setdefault("timeout", self._config.request_timeout_seconds)
        candidates = self._candidate_order()
        for position, (client_index, is_probe) in enumerate(candidates):
            client = self._clients[client_index]
            has_more_clients = position < len(candidates) - 1
            attempts = 1 if (is_probe and has_more_clients) else self._config.max_attempts
            for attempt in range(1, attempts + 1):
                _attempt_client.set(client)
                try:
                    response = client.call(
                        messages,
                        tools=tools,
                        output_model=output_model,
                        **_request_options(client, call_kwargs, tools),
                    )
                    _attempt_client.set(None)
                    self._mark_success(client_index)
                    return response
                except Exception as exc:  # noqa: BLE001 - provider exceptions vary
                    last_error = exc
                    transient = is_transient_llm_error(exc)
                    failover_only = (not transient) and is_failover_llm_error(exc)
                    if failover_only:
                        if not has_more_clients:
                            if self._media_recovery_attempts_budget == 0:
                                _attempt_client.set(None)
                            raise
                        self._trip_cooldown(client_index)
                        self._report_retry(client, attempt, client_index, 0.0, exc)
                        break
                    if not transient:
                        if self._media_recovery_attempts_budget == 0:
                            _attempt_client.set(None)
                        raise
                    final_attempt = attempt >= attempts
                    if final_attempt and not has_more_clients:
                        if self._media_recovery_attempts_budget == 0:
                            _attempt_client.set(None)
                        raise
                    delay = 0.0 if final_attempt else self._delay(attempt, exc)
                    self._report_retry(client, attempt, client_index, delay, exc)
                    if delay:
                        time.sleep(delay)
                    if final_attempt:
                        self._trip_cooldown(client_index)
                        break
        assert last_error is not None
        raise last_error

    def _delay(self, attempt: int, exc: BaseException) -> float:
        retry_after = _retry_after_seconds(exc)
        if retry_after is not None:
            return min(retry_after, self._config.request_timeout_seconds)
        base = min(
            self._config.base_delay_seconds * (2 ** max(attempt - 1, 0)),
            self._config.max_delay_seconds,
        )
        jitter = base * self._config.jitter_ratio
        return max(0.0, base + random.uniform(-jitter, jitter))

    def _report_retry(
        self,
        client: Any,
        attempt: int,
        fallback_index: int,
        delay: float,
        exc: BaseException,
    ) -> None:
        if self._on_retry is None:
            return
        self._on_retry(
            {
                "model": str(getattr(client, "model", "unknown")),
                "attempt": attempt,
                "fallback_index": fallback_index,
                "delay_seconds": round(delay, 3),
                "error": type(exc).__name__,
            }
        )

    def _report_media_recovery(
        self,
        client: Any,
        kind: str,
        replaced_count: int,
        exc: BaseException,
    ) -> None:
        if self._on_media_recovery is None:
            return
        try:
            self._on_media_recovery(
                {
                    "model": str(getattr(client, "model", "unknown")),
                    "kind": kind,
                    "replaced_count": replaced_count,
                    "total_recoveries": self._media_recovery_count,
                    "error": type(exc).__name__,
                }
            )
        except Exception:  # noqa: BLE001 - telemetry/UI hooks must never break a model call
            logger.warning("Media recovery observer failed; model execution continues")

    def count_tokens(self, text: str) -> int:
        return self.active_client.count_tokens(text)

    def get_model_info(self) -> Any:
        return self.active_client.get_model_info()

    async def aclose(self) -> None:
        seen: set[int] = set()
        for client in self._clients:
            await _aclose_client_tree(client, seen)

    def close(self) -> None:
        seen: set[int] = set()
        for client in self._clients:
            _close_client_tree(client, seen)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.active_client, name)


def _get_resilient_llm_class() -> type[Any]:
    cached = globals().get("ResilientLLM")
    if cached is not None:
        return cached
    with _RESILIENT_CLASS_LOCK:
        cached = globals().get("ResilientLLM")
        if cached is not None:
            return cached
        from nooa.unifiedllm.unifiedllm import UnifiedLLM

        class ResilientLLM(_ResilientLLMImpl, UnifiedLLM):
            """Provider-aware retries, sticky circuit-breaker cooldown, and ordered failover.

            Model calls are side-effect free from Noah's perspective, so a failure
            before a valid response may be retried. Tool calls emitted by a successful
            response are outside this wrapper and are never replayed here.
            """

        ResilientLLM.__module__ = __name__
        ResilientLLM.__qualname__ = "ResilientLLM"
        globals()["ResilientLLM"] = ResilientLLM
        return ResilientLLM


if TYPE_CHECKING:

    class ResilientLLM(_ResilientLLMImpl):
        pass


def __getattr__(name: str) -> Any:
    if name == "ResilientLLM":
        return _get_resilient_llm_class()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _lookup_retry_after(headers: Any) -> Any:
    if isinstance(headers, Mapping):
        direct = headers.get("retry-after")
        if direct is not None:
            return direct
        direct = headers.get("Retry-After")
        if direct is not None:
            return direct
        for key, value in headers.items():
            if isinstance(key, str) and key.lower() == "retry-after":
                return value
        return None
    getter = getattr(headers, "get", None)
    if callable(getter):
        return getter("retry-after") or getter("Retry-After")
    return None


def _retry_after_seconds(exc: BaseException, *, now: datetime | None = None) -> float | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) or getattr(exc, "headers", None)
    if not headers:
        return None
    raw = _lookup_retry_after(headers)
    if raw is None:
        return None
    try:
        numeric = float(raw)
        if math.isfinite(numeric):
            return max(numeric, 0.0)
    except (TypeError, ValueError):
        pass
    if isinstance(raw, str):
        import email.utils

        try:
            parsed = email.utils.parsedate_to_datetime(raw.strip())
        except (TypeError, ValueError, IndexError, OverflowError):
            return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        reference = now or datetime.now(UTC)
        return max((parsed - reference).total_seconds(), 0.0)
    return None
