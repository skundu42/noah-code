"""Privacy-first OpenTelemetry for Noah's agent lifecycle.

NOOA owns detailed OpenInference spans for model and tool execution. This
module adds Noah's orchestration boundary, standard GenAI metrics, structured
OTLP events, and a final exporter-side privacy/size guard.
"""

from __future__ import annotations

import contextlib
import os
import sys
import threading
import time
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from noah_code import __version__

if TYPE_CHECKING:
    from noah_code.config import TracingConfig

_INSTRUMENTATION_NAME = "noah_code.agent"
_AGENT_NAME = "noah-code"
_MAX_PENDING_TELEMETRY = 256
_MAX_TRACE_SESSIONS = 1024

_CONTENT_ATTRIBUTES = frozenset(
    {
        "agent.args",
        "agent.kwargs",
        "agent.result",
        "error.message",
        "exception.message",
        "exception.stacktrace",
        "gen_ai.input.messages",
        "gen_ai.output.messages",
        "gen_ai.system_instructions",
        "gen_ai.tool.call.arguments",
        "gen_ai.tool.call.result",
        "gen_ai.tool.definitions",
        "input.value",
        "output.value",
        "tool.arguments",
        "tool.result",
        "tool_call.function.arguments",
        "tool_call.function.output",
    }
)
_CONTENT_PREFIXES = (
    "llm.input_messages.",
    "llm.output_messages.",
    "llm.prompt_template.variables.",
)
_RESOURCE_DENY_ATTRIBUTES = frozenset({"host.id", "host.name", "hostname"})
_RESOURCE_DENY_PREFIXES = ("git.",)
_PRIORITY_ATTRIBUTES = (
    "session.id",
    "gen_ai.conversation.id",
    "gen_ai.operation.name",
    "gen_ai.provider.name",
    "gen_ai.request.model",
    "gen_ai.response.model",
    "gen_ai.agent.name",
    "gen_ai.agent.id",
    "openinference.span.kind",
    "error.type",
    "tool.name",
    "gen_ai.tool.name",
    "gen_ai.tool.call.id",
    "noah.run.id",
)
_TOKEN_BUCKETS = (
    1,
    4,
    16,
    64,
    256,
    1024,
    4096,
    16384,
    65536,
    262144,
    1048576,
    4194304,
    16777216,
    67108864,
)
_DURATION_BUCKETS = (0.01, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300)


def _is_content_attribute(name: str) -> bool:
    return name in _CONTENT_ATTRIBUTES or name.startswith(_CONTENT_PREFIXES)


def _bounded_value(value: Any, limit: int) -> Any:
    if isinstance(value, str):
        from noah_code.redaction import redact_secrets

        cleaned = redact_secrets(value)
        return cleaned if len(cleaned) <= limit else cleaned[: max(limit - 1, 0)] + "…"
    if isinstance(value, tuple):
        return tuple(_bounded_value(item, limit) for item in value)
    if isinstance(value, list):
        return [_bounded_value(item, limit) for item in value]
    return value


def filtered_span_attributes(
    attributes: Mapping[str, Any] | None,
    *,
    capture_content: bool,
    max_attributes: int,
    max_attribute_length: int,
) -> dict[str, Any]:
    """Apply the final content denylist and OTel attribute bounds."""

    if not attributes:
        return {}
    eligible = {
        str(key): _bounded_value(value, max_attribute_length)
        for key, value in attributes.items()
        if capture_content or not _is_content_attribute(str(key))
    }
    if len(eligible) <= max_attributes:
        return eligible
    ordered: dict[str, Any] = {}
    for key in _PRIORITY_ATTRIBUTES:
        if key in eligible:
            ordered[key] = eligible[key]
    for key, value in eligible.items():
        if len(ordered) >= max_attributes:
            break
        ordered.setdefault(key, value)
    return ordered


def filtered_resource_attributes(
    attributes: Mapping[str, Any] | None,
    *,
    max_attributes: int,
    max_attribute_length: int,
) -> dict[str, Any]:
    """Bound resource metadata and remove host/repository identifiers."""

    if not attributes:
        return {}
    filtered = (
        (str(key), _bounded_value(value, max_attribute_length))
        for key, value in attributes.items()
        if str(key) not in _RESOURCE_DENY_ATTRIBUTES
        and not str(key).startswith(_RESOURCE_DENY_PREFIXES)
    )
    return dict(list(filtered)[:max_attributes])


class _FilteredReadableSpan:
    def __init__(
        self,
        span: Any,
        attributes: Mapping[str, Any],
        *,
        capture_content: bool,
        max_attributes: int,
        max_attribute_length: int,
    ) -> None:
        from opentelemetry.sdk.resources import Resource

        self._span = span
        self.name = _bounded_value(getattr(span, "name", ""), max_attribute_length)
        self.attributes = attributes
        self.events = tuple(
            _FilteredAttributeCarrier(
                event,
                capture_content=capture_content,
                max_attributes=max_attributes,
                max_attribute_length=max_attribute_length,
                bound_name=True,
            )
            for event in getattr(span, "events", ())
        )
        self.links = tuple(
            _FilteredAttributeCarrier(
                link,
                capture_content=capture_content,
                max_attributes=max_attributes,
                max_attribute_length=max_attribute_length,
            )
            for link in getattr(span, "links", ())
        )
        status = getattr(span, "status", None)
        self.status = _FilteredStatus(
            status,
            capture_content=capture_content,
            max_attribute_length=max_attribute_length,
        )
        resource = getattr(span, "resource", None)
        self.resource = Resource(
            attributes=filtered_resource_attributes(
                getattr(resource, "attributes", None),
                max_attributes=max_attributes,
                max_attribute_length=max_attribute_length,
            ),
            schema_url=getattr(resource, "schema_url", None),
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(self._span, name)


class _FilteredAttributeCarrier:
    def __init__(
        self,
        value: Any,
        *,
        capture_content: bool,
        max_attributes: int,
        max_attribute_length: int,
        bound_name: bool = False,
    ) -> None:
        self._value = value
        self.attributes = filtered_span_attributes(
            getattr(value, "attributes", None),
            capture_content=capture_content,
            max_attributes=max_attributes,
            max_attribute_length=max_attribute_length,
        )
        if bound_name:
            self.name = _bounded_value(getattr(value, "name", ""), max_attribute_length)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._value, name)


class _FilteredStatus:
    def __init__(
        self,
        status: Any,
        *,
        capture_content: bool,
        max_attribute_length: int,
    ) -> None:
        self._status = status
        self.status_code = getattr(status, "status_code", None)
        description = getattr(status, "description", None)
        self.description = (
            _bounded_value(description, max_attribute_length) if capture_content else None
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(self._status, name)


class PrivacyFilteringSpanExporter:
    """Exporter adapter that keeps all trace destinations privacy-equivalent."""

    synchronous = False

    def __init__(
        self,
        inner: Any,
        *,
        capture_content: bool,
        max_attributes: int,
        max_attribute_length: int,
    ) -> None:
        self.inner = inner
        self.capture_content = capture_content
        self.max_attributes = max_attributes
        self.max_attribute_length = max_attribute_length

    def export(self, spans: Sequence[Any]) -> Any:
        filtered = tuple(
            _FilteredReadableSpan(
                span,
                filtered_span_attributes(
                    getattr(span, "attributes", None),
                    capture_content=self.capture_content,
                    max_attributes=self.max_attributes,
                    max_attribute_length=self.max_attribute_length,
                ),
                capture_content=self.capture_content,
                max_attributes=self.max_attributes,
                max_attribute_length=self.max_attribute_length,
            )
            for span in spans
        )
        return self.inner.export(filtered)

    def shutdown(self) -> Any:
        return self.inner.shutdown()

    def force_flush(self, timeout_millis: int = 30_000) -> bool:
        flush = getattr(self.inner, "force_flush", None)
        return bool(flush(timeout_millis)) if callable(flush) else True

    def describe(self) -> str:
        describe = getattr(self.inner, "describe", None)
        target = describe() if callable(describe) else type(self.inner).__name__
        content = "content=bounded" if self.capture_content else "content=off"
        return f"{target} ({content})"


@dataclass(frozen=True)
class ResolvedOtlpEndpoint:
    """Result of resolving an OTLP endpoint through NOOA's HTTPS-fallback probe."""

    configured: str | None
    resolved: str | None
    reachable: bool | None
    upgraded_to_https: bool = False


def resolve_otlp_target(
    endpoint: str | None,
    *,
    timeout: float | None = None,
) -> ResolvedOtlpEndpoint:
    """Resolve an OTLP endpoint using ``nooa.tracing.resolve_otlp_endpoint``.

    Upgrades ``http://`` endpoints to ``https://`` when the collector answers
    that it speaks HTTPS only. Falls back to the configured endpoint when the
    endpoint is currently unreachable or when ``nooa[tracing]`` is unavailable.
    """

    cleaned = str(endpoint or "").strip()
    if not cleaned:
        return ResolvedOtlpEndpoint(None, None, None, False)
    try:
        from nooa.tracing import resolve_otlp_endpoint
    except ImportError:
        return ResolvedOtlpEndpoint(cleaned, cleaned, None, False)
    try:
        probed = resolve_otlp_endpoint(cleaned, timeout=timeout)
    except Exception:  # noqa: BLE001 - best-effort probe
        return ResolvedOtlpEndpoint(cleaned, cleaned, False, False)
    if probed:
        upgraded = cleaned.startswith("http://") and probed.startswith("https://")
        return ResolvedOtlpEndpoint(cleaned, probed, True, upgraded)
    return ResolvedOtlpEndpoint(cleaned, cleaned, False, False)


def _signal_endpoint(base: str, signal: str) -> str:
    """Turn an OTLP/HTTP base endpoint into a signal-specific endpoint."""

    from urllib.parse import urlsplit, urlunsplit

    parsed = urlsplit(base)
    path = parsed.path.rstrip("/")
    for known in ("traces", "metrics", "logs"):
        suffix = f"/v1/{known}"
        if path.endswith(suffix):
            path = path[: -len(suffix)]
            break
    path = f"{path}/v1/{signal}" if path else f"/v1/{signal}"
    return urlunsplit((parsed.scheme, parsed.netloc, path, parsed.query, parsed.fragment))


def _otlp_configured(config: TracingConfig) -> bool:
    return any(_signal_otlp_configured(config, signal) for signal in ("traces", "metrics", "logs"))


def _signal_otlp_configured(config: TracingConfig, signal: str) -> bool:
    common = config.otlp_endpoint or os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT")
    return bool(common or os.getenv(f"OTEL_EXPORTER_OTLP_{signal.upper()}_ENDPOINT"))


def _resolve_config_otlp_endpoints(
    config: TracingConfig,
) -> tuple[str | None, dict[str, str], bool | None, bool]:
    """Resolve configured/env OTLP endpoints (with HTTPS fallback) once per setup."""

    probe_timeout = min(max(config.export_timeout_millis / 1000.0, 0.1), 2.0)
    raw_base = config.otlp_endpoint or os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT")
    base_resolution = resolve_otlp_target(raw_base, timeout=probe_timeout) if raw_base else None

    endpoints: dict[str, str] = {}
    reachable: bool | None = base_resolution.reachable if base_resolution is not None else None
    upgraded = base_resolution.upgraded_to_https if base_resolution is not None else False
    primary: str | None = base_resolution.resolved if base_resolution is not None else None

    for signal in ("traces", "logs", "metrics"):
        signal_env = (
            None
            if config.otlp_endpoint
            else os.getenv(f"OTEL_EXPORTER_OTLP_{signal.upper()}_ENDPOINT")
        )
        if signal_env:
            res = resolve_otlp_target(signal_env, timeout=probe_timeout)
            if res.resolved:
                endpoints[signal] = res.resolved
                if primary is None:
                    primary = res.resolved
                if res.reachable is True:
                    reachable = True
                elif reachable is None and res.reachable is False:
                    reachable = False
                upgraded = upgraded or res.upgraded_to_https
        elif base_resolution is not None and base_resolution.resolved:
            endpoints[signal] = _signal_endpoint(base_resolution.resolved, signal)

    return primary, endpoints, reachable, upgraded


def _provider_name(model: str) -> str:
    prefix = model.partition("/")[0].lower().replace("_", ".")
    aliases = {
        "azure": "azure.ai.openai",
        "bedrock": "aws.bedrock",
        "gemini": "gcp.gen_ai",
        "vertex.ai": "gcp.vertex_ai",
    }
    return aliases.get(prefix, prefix or "unknown")


@dataclass
class TurnObservation:
    span: Any
    context_token: Any
    started_at: float
    mode: str
    recovery: bool


class AgentTelemetry:
    """Best-effort telemetry facade; failures never affect agent execution."""

    def __init__(self) -> None:
        self.enabled = False
        self.info = "disabled"
        self.session_id = ""
        self.model = ""
        self.capture_content = False
        self.resolved_otlp_endpoint: str | None = None
        self.otlp_endpoints: dict[str, str] = {}
        self.otlp_reachable: bool | None = None
        self.otlp_upgraded_to_https = False
        self._tracer: Any = None
        self._logger: Any = None
        self._logger_provider: Any = None
        self._meter_provider: Any = None
        self._registered_exporters: list[Any] = []
        self._capture_max_attributes = 128
        self._capture_max_attribute_length = 4096
        self._llm_started: dict[tuple[str, int], deque[float]] = {}
        self._llm_finished: dict[tuple[str, int], deque[tuple[float, bool, str]]] = {}
        self._tool_started: dict[str, tuple[float, str]] = {}
        self._turn_duration: Any = None
        self._llm_duration: Any = None
        self._token_usage: Any = None
        self._cost: Any = None
        self._retries: Any = None
        self._tool_count: Any = None
        self._tool_duration: Any = None
        self._harness_totals: dict[str, Any] = _empty_harness_totals()

    def record_harness_metrics(self, metrics: Any) -> None:
        """Accumulate counters from a completed NOOA ``HarnessMetrics`` instance."""

        _merge_harness_totals(self._harness_totals, _extract_harness_metrics(metrics))

    def harness_metrics_snapshot(
        self,
        *,
        agent: Any | None = None,
        metrics: Any | None = None,
    ) -> dict[str, Any]:
        """Return a structured NOOA 0.0.13 harness + MCP + OTLP telemetry snapshot."""

        return harness_metrics_snapshot(metrics=metrics, telemetry=self, agent=agent)

    def start_turn(
        self,
        *,
        run_id: str | None,
        mode: str,
        recovery: bool,
    ) -> TurnObservation | None:
        if not self.enabled or self._tracer is None:
            return None
        try:
            from opentelemetry import context, trace
            from opentelemetry.trace import SpanKind

            attrs: dict[str, Any] = {
                "gen_ai.operation.name": "invoke_agent",
                "gen_ai.agent.name": _AGENT_NAME,
                "gen_ai.conversation.id": self.session_id,
                "session.id": self.session_id,
                "noah.agent.mode": mode,
                "noah.agent.recovery": recovery,
            }
            if run_id:
                attrs["noah.run.id"] = run_id
            span = self._tracer.start_span(
                f"invoke_agent {_AGENT_NAME}",
                kind=SpanKind.INTERNAL,
                attributes=attrs,
            )
            if self.session_id:
                trace_id = _span_trace_id(span)
                if trace_id:
                    _register_trace_session(trace_id, self.session_id)
            token = context.attach(trace.set_span_in_context(span))
            observation = TurnObservation(span, token, time.perf_counter(), mode, recovery)
            self.event(
                "gen_ai.agent.invocation.started",
                {"gen_ai.operation.name": "invoke_agent", "noah.agent.mode": mode},
            )
            return observation
        except Exception:
            return None

    def end_turn(
        self,
        observation: TurnObservation | None,
        *,
        outcome: str,
        error_type: str = "",
    ) -> None:
        if observation is None:
            return
        duration = max(time.perf_counter() - observation.started_at, 0.0)
        attrs: dict[str, Any] = {
            "gen_ai.operation.name": "invoke_agent",
            "gen_ai.agent.name": _AGENT_NAME,
            "noah.agent.mode": observation.mode,
            "noah.agent.outcome": outcome,
            "noah.agent.recovery": observation.recovery,
        }
        if error_type:
            attrs["error.type"] = error_type
        try:
            from opentelemetry.trace import Status, StatusCode

            observation.span.set_attribute("noah.agent.outcome", outcome)
            if error_type:
                observation.span.set_attribute("error.type", error_type)
                observation.span.set_status(Status(StatusCode.ERROR))
            elif outcome == "completed":
                observation.span.set_status(Status(StatusCode.OK))
            self.event("gen_ai.agent.invocation.completed", {**attrs, "duration": duration})
            if self._turn_duration is not None:
                self._turn_duration.record(duration, attrs)
        except Exception:
            pass
        finally:
            with contextlib.suppress(Exception):
                observation.span.end()
            with contextlib.suppress(Exception):
                from opentelemetry import context

                context.detach(observation.context_token)

    def _accept_event_session(self, event: Any) -> bool:
        if not self.session_id:
            return True
        event_sid = str(
            getattr(event, "session_id", "") or getattr(event, "conversation_id", "") or ""
        )
        return not event_sid or event_sid == self.session_id

    def llm_start(self, event: Any) -> None:
        if not self._accept_event_session(event):
            return
        key = self._event_key(event)
        if key not in self._llm_started:
            while len(self._llm_started) >= _MAX_PENDING_TELEMETRY:
                self._llm_started.pop(next(iter(self._llm_started)))
            self._llm_started[key] = deque(maxlen=_MAX_PENDING_TELEMETRY)
        self._llm_started[key].append(time.perf_counter())
        self.event(
            "gen_ai.client.inference.started",
            {
                "gen_ai.operation.name": "chat",
                "noah.generation.id": key[0],
                "noah.generation.turn": key[1],
            },
        )

    def llm_end(self, event: Any) -> None:
        if not self._accept_event_session(event):
            return
        key = self._event_key(event)
        starts = self._llm_started.get(key)
        if not starts:
            return
        started = starts.popleft()
        if not starts:
            self._llm_started.pop(key, None)
        success = bool(getattr(event, "success", True))
        error_type = str(getattr(event, "exception_type", "") or "")
        if key not in self._llm_finished:
            while len(self._llm_finished) >= _MAX_PENDING_TELEMETRY:
                self._llm_finished.pop(next(iter(self._llm_finished)))
            self._llm_finished[key] = deque(maxlen=_MAX_PENDING_TELEMETRY)
        self._llm_finished[key].append(
            (max(time.perf_counter() - started, 0.0), success, error_type)
        )
        if not success:
            self._record_llm_completion(key, self.model, 0, 0, 0, 0, 0.0)

    def llm_complete(self, event: Any) -> None:
        if not self._accept_event_session(event):
            return
        key = self._event_key(event)
        usage = getattr(event, "usage", None)

        def _pick(*names: str, default: Any = 0) -> Any:
            for source in (usage, event):
                if source is None:
                    continue
                for name in names:
                    value = source.get(name) if isinstance(source, dict) else getattr(source, name, None)
                    if value is not None:
                        return value
            return default

        self._record_llm_completion(
            key,
            str(getattr(event, "model_name", "") or self.model),
            int(_pick("input_tokens", "prompt_tokens") or 0),
            int(_pick("output_tokens", "completion_tokens") or 0),
            int(_pick("cached_input_tokens", "cached_tokens") or 0),
            int(_pick("reasoning_tokens") or 0),
            float(_pick("cost_usd", "cost", default=0.0) or 0.0),
        )

    def retry(self, payload: Mapping[str, Any]) -> None:
        attrs = {
            "gen_ai.operation.name": "chat",
            "gen_ai.request.model": str(payload.get("model", self.model)),
            "gen_ai.provider.name": _provider_name(str(payload.get("model", self.model))),
            "error.type": str(payload.get("error", "unknown")),
            "noah.retry.attempt": int(payload.get("attempt", 0) or 0),
            "noah.retry.fallback_index": int(payload.get("fallback_index", 0) or 0),
            "noah.retry.delay": float(payload.get("delay_seconds", 0.0) or 0.0),
        }
        try:
            if self._retries is not None:
                self._retries.add(1, attrs)
            self.event("gen_ai.client.inference.retry", attrs)
        except Exception:
            pass

    def tool_start(self, tool_name: str, call_id: str) -> None:
        if call_id:
            self._tool_started.pop(call_id, None)
            while len(self._tool_started) >= _MAX_PENDING_TELEMETRY:
                self._tool_started.pop(next(iter(self._tool_started)))
            self._tool_started[call_id] = (time.perf_counter(), tool_name)
        self.event(
            "gen_ai.tool.execution.started",
            {
                "gen_ai.operation.name": "execute_tool",
                "gen_ai.tool.name": tool_name,
                "gen_ai.tool.call.id": call_id,
            },
        )

    def tool_finish(self, tool_name: str, call_id: str, status: str) -> None:
        started = self._tool_started.pop(call_id, None)
        if started is not None:
            duration = max(time.perf_counter() - started[0], 0.0)
            tool_name = started[1]
        else:
            duration = 0.0
        outcome = "error" if status in {"error", "failed", "fail"} else "ok"
        attrs = {
            "gen_ai.operation.name": "execute_tool",
            "gen_ai.tool.name": tool_name,
            "noah.tool.outcome": outcome,
        }
        try:
            if self._tool_count is not None:
                self._tool_count.add(1, attrs)
            if self._tool_duration is not None and started is not None:
                self._tool_duration.record(duration, attrs)
            self.event(
                "gen_ai.tool.execution.completed",
                {**attrs, "gen_ai.tool.call.id": call_id, "duration": duration},
            )
        except Exception:
            pass

    def event(self, name: str, attributes: Mapping[str, Any] | None = None) -> None:
        """Emit a trace event and an OTLP log with the current trace context."""

        if not self.enabled:
            return
        raw_attrs = dict(attributes or {})
        raw_attrs.setdefault("gen_ai.agent.name", _AGENT_NAME)
        raw_attrs.setdefault("gen_ai.conversation.id", self.session_id)
        attrs = filtered_span_attributes(
            raw_attrs,
            capture_content=self.capture_content,
            max_attributes=self._capture_max_attributes,
            max_attribute_length=self._capture_max_attribute_length,
        )
        try:
            from opentelemetry import trace

            span = trace.get_current_span()
            if span.is_recording() and _span_matches_session(span, self.session_id):
                span.add_event(name, attributes=attrs)
        except Exception:
            pass
        if self._logger is None:
            return
        try:
            from opentelemetry import context
            from opentelemetry._logs import LogRecord, SeverityNumber

            is_error = bool(attrs.get("error.type"))
            self._logger.emit(
                LogRecord(
                    timestamp=time.time_ns(),
                    observed_timestamp=time.time_ns(),
                    context=context.get_current(),
                    severity_text="ERROR" if is_error else "INFO",
                    severity_number=SeverityNumber.ERROR if is_error else SeverityNumber.INFO,
                    body=name,
                    attributes=attrs,
                    event_name=name,
                )
            )
        except Exception:
            pass

    def shutdown(self, timeout_millis: int = 5_000) -> None:
        if self.session_id:
            _unregister_session_exporters(self.session_id, self._registered_exporters, timeout_millis)
        for provider in (self._logger_provider, self._meter_provider):
            if provider is None:
                continue
            with contextlib.suppress(Exception):
                provider.force_flush(timeout_millis)
            with contextlib.suppress(Exception):
                provider.shutdown()

    @staticmethod
    def _event_key(event: Any) -> tuple[str, int]:
        return (
            str(getattr(event, "generation_id", "") or ""),
            int(getattr(event, "turn_number", 0) or 0),
        )

    def _record_llm_completion(
        self,
        key: tuple[str, int],
        model: str,
        input_tokens: int,
        output_tokens: int,
        cached_tokens: int,
        reasoning_tokens: int,
        cost_usd: float,
    ) -> None:
        finished = self._llm_finished.get(key)
        if finished:
            duration, success, error_type = finished.popleft()
            if not finished:
                self._llm_finished.pop(key, None)
        else:
            duration, success, error_type = (0.0, True, "")
        attrs: dict[str, Any] = {
            "gen_ai.operation.name": "chat",
            "gen_ai.provider.name": _provider_name(model),
            "gen_ai.request.model": model,
        }
        if not success:
            attrs["error.type"] = error_type or "unknown"
        try:
            if self._llm_duration is not None and duration:
                self._llm_duration.record(duration, attrs)
            if self._token_usage is not None:
                if input_tokens:
                    self._token_usage.record(input_tokens, {**attrs, "gen_ai.token.type": "input"})
                if output_tokens:
                    self._token_usage.record(
                        output_tokens, {**attrs, "gen_ai.token.type": "output"}
                    )
            if self._cost is not None and cost_usd > 0:
                self._cost.add(cost_usd, attrs)
            self.event(
                "gen_ai.client.inference.completed",
                {
                    **attrs,
                    "duration": duration,
                    "gen_ai.usage.input_tokens": input_tokens,
                    "gen_ai.usage.output_tokens": output_tokens,
                    "gen_ai.usage.cache_read.input_tokens": cached_tokens,
                    "gen_ai.usage.reasoning.output_tokens": reasoning_tokens,
                    "noah.gen_ai.cost": cost_usd,
                },
            )
        except Exception:
            pass


_ROUTER_LOCK = threading.Lock()
_SESSION_EXPORTERS: dict[str, list[Any]] = {}
_TRACE_SESSIONS: dict[int, str] = {}
_SESSION_HARNESS_COUNTERS: dict[str, dict[str, Any]] = {}
_LAST_OTLP_STATUS: dict[str, Any] = {
    "otlp_endpoint": None,
    "otlp_endpoints": {},
    "otlp_reachable": None,
    "otlp_upgraded_to_https": False,
}
_ROUTER_EXPORTER: Any = None

_HARNESS_INT_KEYS = (
    "length_recoveries",
    "loop_guard_nudges",
    "loop_guard_stops",
    "media_rejected_retries",
    "media_image_limit_collapses",
    "media_image_limit_events_collapsed",
    "mcp_result_errors",
    "return_result_invalid_retries",
    "exec_python_total",
    "exec_python_success",
    "exec_errors",
    "validation_errors",
    "llm_api_errors",
    "empty_responses",
    "context_blocks_evicted",
    "context_events_collapsed",
    "context_tokens_archived",
    "turn_count",
)
_HARNESS_LIST_KEYS = (
    "length_continuation_models",
    "media_rejected_kinds",
    "mcp_result_error_calls",
)
_MAX_HARNESS_LIST_ITEMS = 64


def _empty_harness_totals() -> dict[str, Any]:
    totals: dict[str, Any] = {key: 0 for key in _HARNESS_INT_KEYS}
    for key in _HARNESS_LIST_KEYS:
        totals[key] = []
    return totals


def _merge_harness_totals(dest: dict[str, Any], delta: Mapping[str, Any]) -> None:
    for key in _HARNESS_INT_KEYS:
        value = delta.get(key, 0)
        if isinstance(value, int | float) and not isinstance(value, bool):
            dest[key] = int(dest.get(key, 0)) + int(value)
    for key in _HARNESS_LIST_KEYS:
        items = delta.get(key)
        if isinstance(items, Sequence) and not isinstance(items, str | bytes):
            target_list = dest.setdefault(key, [])
            for item in items:
                if len(target_list) >= _MAX_HARNESS_LIST_ITEMS:
                    break
                target_list.append(str(item))


def _extract_harness_metrics(metrics: Any) -> dict[str, Any]:
    """Read core, media, and MCP counters from a NOOA ``HarnessMetrics`` without mutating it."""

    totals = _empty_harness_totals()
    if metrics is None:
        return totals
    harness_mod = sys.modules.get("nooa.runtime.harness_metrics")
    if harness_mod is None:
        return totals
    harness_cls = getattr(harness_mod, "HarnessMetrics", None)
    if not isinstance(harness_cls, type) or not isinstance(metrics, harness_cls):
        return totals

    totals["length_recoveries"] = int(getattr(metrics, "length_continuation_count", 0) or 0)
    totals["length_continuation_models"] = [
        str(m) for m in (getattr(metrics, "length_continuation_models", ()) or ())
    ]
    totals["loop_guard_nudges"] = int(getattr(metrics, "loop_guard_nudges_count", 0) or 0)
    totals["loop_guard_stops"] = int(getattr(metrics, "loop_guard_stops_count", 0) or 0)
    totals["return_result_invalid_retries"] = len(
        getattr(metrics, "return_result_invalid_retries", ()) or ()
    )
    totals["exec_python_total"] = int(getattr(metrics, "exec_python_total", 0) or 0)
    totals["exec_python_success"] = int(getattr(metrics, "exec_python_success", 0) or 0)
    totals["exec_errors"] = len(getattr(metrics, "exec_errors", ()) or ())
    totals["validation_errors"] = len(getattr(metrics, "validation_errors", ()) or ())
    totals["llm_api_errors"] = len(getattr(metrics, "llm_api_errors", ()) or ())
    totals["empty_responses"] = int(getattr(metrics, "empty_response_count", 0) or 0)
    totals["context_blocks_evicted"] = int(
        getattr(metrics, "context_limits_blocks_evicted", 0) or 0
    )
    totals["context_events_collapsed"] = int(
        getattr(metrics, "context_limits_events_collapsed", 0) or 0
    )
    totals["context_tokens_archived"] = int(
        getattr(metrics, "context_limits_tokens_archived", 0) or 0
    )
    totals["turn_count"] = int(getattr(metrics, "turn_count", 0) or 0)

    # Read registered extensions read-only from `_extensions` so inspecting never mutates `metrics`.
    extensions = getattr(metrics, "_extensions", {})
    if isinstance(extensions, Mapping):
        media_mod = sys.modules.get("nooa.runtime.media_recovery")
        media_cls = getattr(media_mod, "MediaHarnessMetrics", None) if media_mod is not None else None
        if media_cls is not None:
            media_ext = extensions.get(media_cls)
            if media_ext is not None:
                rejected = list(getattr(media_ext, "rejected_retries", ()) or ())
                collapses = list(getattr(media_ext, "image_limit_collapses", ()) or ())
                totals["media_rejected_retries"] = len(rejected)
                totals["media_rejected_kinds"] = [str(kind) for kind in rejected]
                totals["media_image_limit_collapses"] = len(collapses)
                totals["media_image_limit_events_collapsed"] = int(
                    getattr(media_ext, "image_limit_events_collapsed", 0) or 0
                )
        mcp_mod = sys.modules.get("nooa.mcp.metrics")
        mcp_cls = getattr(mcp_mod, "McpHarnessMetrics", None) if mcp_mod is not None else None
        if mcp_cls is not None:
            mcp_ext = extensions.get(mcp_cls)
            if mcp_ext is not None:
                calls = [str(call) for call in (getattr(mcp_ext, "result_errors", ()) or ())]
                totals["mcp_result_errors"] = len(calls)
                totals["mcp_result_error_calls"] = calls

    return totals


def _extract_harness_span_attributes(attrs: Mapping[str, Any]) -> dict[str, Any] | None:
    """Extract NOOA ``harness.*`` attributes flushed onto a span."""

    if not attrs or not any(str(k).startswith("harness.") for k in attrs):
        return None
    mapping = {
        "harness.length_continuation.count": "length_recoveries",
        "harness.loop_guard_nudges.count": "loop_guard_nudges",
        "harness.loop_guard_stops.count": "loop_guard_stops",
        "harness.media.rejected_retry.count": "media_rejected_retries",
        "harness.media.image_limit_collapsed.count": "media_image_limit_collapses",
        "harness.media.image_limit_collapsed.events": "media_image_limit_events_collapsed",
        "harness.mcp.result_error.count": "mcp_result_errors",
        "harness.return_result_invalid.count": "return_result_invalid_retries",
        "harness.exec_python.total": "exec_python_total",
        "harness.exec_python.success": "exec_python_success",
        "harness.exec_error.count": "exec_errors",
        "harness.validation_error.count": "validation_errors",
        "harness.llm_api_error.count": "llm_api_errors",
        "harness.empty_response.count": "empty_responses",
        "harness.context_limits.blocks_evicted": "context_blocks_evicted",
        "harness.context_limits.events_collapsed": "context_events_collapsed",
        "harness.context_limits.tokens_archived": "context_tokens_archived",
        "harness.turn_count": "turn_count",
    }
    list_mapping = {
        "harness.length_continuation.models": "length_continuation_models",
        "harness.media.rejected_retry.kinds": "media_rejected_kinds",
        "harness.mcp.result_error.calls": "mcp_result_error_calls",
    }
    extracted = _empty_harness_totals()
    found = False
    for span_key, target_key in mapping.items():
        val = attrs.get(span_key)
        if isinstance(val, int | float) and not isinstance(val, bool) and val:
            extracted[target_key] = int(val)
            found = True
    for span_key, target_key in list_mapping.items():
        val = attrs.get(span_key)
        if isinstance(val, Sequence) and not isinstance(val, str | bytes) and val:
            extracted[target_key] = [str(item) for item in val]
            found = True
    return extracted if found else None


def _record_session_harness_span(session_id: str, attrs: Mapping[str, Any]) -> None:
    if not session_id:
        return
    delta = _extract_harness_span_attributes(attrs)
    if delta is None:
        return
    with _ROUTER_LOCK:
        bucket = _SESSION_HARNESS_COUNTERS.get(session_id)
        if bucket is None:
            while len(_SESSION_HARNESS_COUNTERS) >= _MAX_TRACE_SESSIONS:
                _SESSION_HARNESS_COUNTERS.pop(next(iter(_SESSION_HARNESS_COUNTERS)))
            bucket = _empty_harness_totals()
            _SESSION_HARNESS_COUNTERS[session_id] = bucket
        _merge_harness_totals(bucket, delta)


def _agent_media_recovery_count(agent: Any | None) -> int:
    if agent is None:
        return 0
    seen: set[int] = set()
    cursor: Any = getattr(agent, "_llm", None)
    best = 0
    while cursor is not None and id(cursor) not in seen:
        seen.add(id(cursor))
        val = getattr(cursor, "media_recovery_count", None)
        if isinstance(val, int) and not isinstance(val, bool):
            best = max(best, val)
        cursor = getattr(cursor, "_inner", None) or getattr(cursor, "inner", None)
    return best


def harness_metrics_snapshot(
    *,
    metrics: Any | None = None,
    telemetry: AgentTelemetry | None = None,
    agent: Any | None = None,
    config: TracingConfig | None = None,
) -> dict[str, Any]:
    """Return a structured NOOA 0.0.13 ``HarnessMetrics`` + ``McpHarnessMetrics`` + OTLP snapshot.

    Safe to call at any time — including outside an active generation turn or
    when optional tracing/MCP extras are not installed or not exporting.
    """

    available = False
    active_session = False
    live_metrics: Any = None
    try:
        from nooa.runtime.harness_metrics import HarnessMetrics, get_harness_metrics

        available = True
        if metrics is not None:
            live_metrics = metrics
            active_session = isinstance(metrics, HarnessMetrics)
        else:
            current = get_harness_metrics()
            if isinstance(current, HarnessMetrics):
                live_metrics = current
                active_session = True
    except ImportError:
        pass

    totals = _empty_harness_totals()
    if telemetry is not None:
        _merge_harness_totals(totals, telemetry._harness_totals)
        if telemetry.session_id:
            with _ROUTER_LOCK:
                routed_bucket = _SESSION_HARNESS_COUNTERS.get(telemetry.session_id)
                if routed_bucket is not None:
                    _merge_harness_totals(totals, routed_bucket)
    if live_metrics is not None:
        _merge_harness_totals(totals, _extract_harness_metrics(live_metrics))

    # Merge Noah ResilientLLM rejected-media recovery count when an agent is supplied.
    llm_media_recoveries = _agent_media_recovery_count(agent)
    if llm_media_recoveries > totals["media_rejected_retries"]:
        totals["media_rejected_retries"] = llm_media_recoveries

    # Merge MCP server health (application-level tool_errors vs transport_errors vs result_errors).
    mcp_calls = 0
    mcp_tool_errors = 0
    mcp_result_errors = int(totals["mcp_result_errors"])
    mcp_transport_errors = 0
    mcp_reconnects = 0
    mcp_result_error_calls: list[str] = list(totals["mcp_result_error_calls"])
    mcp_servers: dict[str, dict[str, Any]] = {}
    with contextlib.suppress(Exception):
        from noah_code.mcp_setup import mcp_health_totals

        mcp_totals = mcp_health_totals(agent)
        mcp_calls = int(mcp_totals.get("calls", 0) or 0)
        mcp_tool_errors = int(mcp_totals.get("tool_errors", 0) or 0)
        mcp_result_errors = max(mcp_result_errors, int(mcp_totals.get("result_errors", 0) or 0))
        mcp_transport_errors = int(mcp_totals.get("transport_errors", 0) or 0)
        mcp_reconnects = int(mcp_totals.get("reconnects", 0) or 0)
        for call in mcp_totals.get("result_error_calls", ()):
            text = str(call)
            if text and text not in mcp_result_error_calls:
                mcp_result_error_calls.append(text)
        raw_servers = mcp_totals.get("servers", {})
        if isinstance(raw_servers, dict):
            mcp_servers = raw_servers

    # OTLP endpoint & tracing status
    if telemetry is not None:
        tracing_enabled = bool(telemetry.enabled)
        tracing_info = str(telemetry.info)
        otlp_endpoint = telemetry.resolved_otlp_endpoint
        otlp_endpoints = dict(telemetry.otlp_endpoints)
        otlp_reachable = telemetry.otlp_reachable
        otlp_upgraded = bool(telemetry.otlp_upgraded_to_https)
    else:
        with _ROUTER_LOCK:
            last_otlp = dict(_LAST_OTLP_STATUS)
        tracing_enabled = False
        tracing_info = "disabled"
        otlp_endpoint = last_otlp.get("otlp_endpoint")
        otlp_endpoints = dict(last_otlp.get("otlp_endpoints") or {})
        otlp_reachable = last_otlp.get("otlp_reachable")
        otlp_upgraded = bool(last_otlp.get("otlp_upgraded_to_https", False))
        if config is not None and config.otlp_endpoint:
            otlp_endpoint = config.otlp_endpoint
        elif otlp_endpoint is None:
            env_ep = (
                os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT")
                or os.getenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT")
                or os.getenv("OTLP_ENDPOINT")
            )
            if env_ep:
                otlp_endpoint = env_ep

    loop_nudges = int(totals["loop_guard_nudges"])
    loop_stops = int(totals["loop_guard_stops"])
    media_rejected = int(totals["media_rejected_retries"])
    media_collapses = int(totals["media_image_limit_collapses"])

    return {
        "available": available,
        "active_session": active_session,
        "tracing_enabled": tracing_enabled,
        "tracing_info": tracing_info,
        "otlp_endpoint": otlp_endpoint,
        "otlp_endpoints": otlp_endpoints,
        "otlp_reachable": otlp_reachable,
        "otlp_upgraded_to_https": otlp_upgraded,
        "length_recoveries": int(totals["length_recoveries"]),
        "length_continuation_models": list(totals["length_continuation_models"]),
        "loop_guard_nudges": loop_nudges,
        "loop_guard_stops": loop_stops,
        "loop_guard_events": loop_nudges + loop_stops,
        "media_rejected_retries": media_rejected,
        "media_rejected_kinds": list(totals["media_rejected_kinds"]),
        "media_image_limit_collapses": media_collapses,
        "media_image_limit_events_collapsed": int(totals["media_image_limit_events_collapsed"]),
        "media_recoveries": media_rejected + media_collapses,
        "mcp_calls": mcp_calls,
        "mcp_tool_errors": mcp_tool_errors,
        "mcp_result_errors": mcp_result_errors,
        "mcp_transport_errors": mcp_transport_errors,
        "mcp_reconnects": mcp_reconnects,
        "mcp_result_error_calls": mcp_result_error_calls,
        "mcp_servers": mcp_servers,
        "return_result_invalid_retries": int(totals["return_result_invalid_retries"]),
        "exec_python_total": int(totals["exec_python_total"]),
        "exec_python_success": int(totals["exec_python_success"]),
        "exec_errors": int(totals["exec_errors"]),
        "validation_errors": int(totals["validation_errors"]),
        "llm_api_errors": int(totals["llm_api_errors"]),
        "empty_responses": int(totals["empty_responses"]),
        "context_blocks_evicted": int(totals["context_blocks_evicted"]),
        "context_events_collapsed": int(totals["context_events_collapsed"]),
        "context_tokens_archived": int(totals["context_tokens_archived"]),
        "turn_count": int(totals["turn_count"]),
    }


def _span_trace_id(span: Any) -> int:
    ctx = getattr(span, "context", None)
    if ctx is None:
        get_ctx = getattr(span, "get_span_context", None)
        if callable(get_ctx):
            with contextlib.suppress(Exception):
                ctx = get_ctx()
    raw = getattr(ctx, "trace_id", 0) if ctx is not None else 0
    return int(raw) if isinstance(raw, int) else 0


def _register_trace_session(trace_id: int, session_id: str) -> None:
    if not trace_id or not session_id:
        return
    with _ROUTER_LOCK:
        _TRACE_SESSIONS.pop(trace_id, None)
        while len(_TRACE_SESSIONS) >= _MAX_TRACE_SESSIONS:
            _TRACE_SESSIONS.pop(next(iter(_TRACE_SESSIONS)))
        _TRACE_SESSIONS[trace_id] = session_id


def _resolve_span_session(
    span: Any, trace_sessions: Mapping[int, str] | None = None
) -> str:
    trace_id = _span_trace_id(span)
    if trace_id:
        if trace_sessions is not None and trace_id in trace_sessions:
            return trace_sessions[trace_id]
        with _ROUTER_LOCK:
            mapped = _TRACE_SESSIONS.get(trace_id)
        if mapped:
            return mapped
    attrs = getattr(span, "attributes", None) or {}
    conv_id = attrs.get("gen_ai.conversation.id")
    if conv_id:
        return str(conv_id)
    agent_id = str(attrs.get("gen_ai.agent.id") or attrs.get("agent.id") or "")
    if agent_id.startswith("noah:"):
        candidate = agent_id.removeprefix("noah:").split(":", 1)[0]
        if candidate:
            return candidate
    sid = attrs.get("session.id")
    return str(sid) if sid else ""


def _span_matches_session(span: Any, expected_session_id: str) -> bool:
    if not expected_session_id:
        return True
    owner = _resolve_span_session(span)
    return not owner or owner == expected_session_id


class _SessionStampedSpan:
    """Ensure routed spans carry their true session.id for OtlpJsonFileExporter."""

    def __init__(self, span: Any, session_id: str) -> None:
        self._span = span
        base_attrs = dict(getattr(span, "attributes", None) or {})
        base_attrs["session.id"] = session_id
        base_attrs.setdefault("gen_ai.conversation.id", session_id)
        self.attributes = base_attrs

    def __getattr__(self, name: str) -> Any:
        return getattr(self._span, name)


class _SessionRoutingSpanExporter:
    """Route spans by verified session ownership so concurrent sessions never cross-contaminate."""

    synchronous = False

    def export(self, spans: Sequence[Any]) -> Any:
        from opentelemetry.sdk.trace.export import SpanExportResult

        buckets: dict[str, list[Any]] = {}
        with _ROUTER_LOCK:
            snapshot = {sid: list(items) for sid, items in _SESSION_EXPORTERS.items()}
            trace_sessions = dict(_TRACE_SESSIONS)
        if not snapshot:
            return SpanExportResult.SUCCESS
        fallback_sid = next(iter(snapshot)) if len(snapshot) == 1 else ""
        for span in spans:
            sid = _resolve_span_session(span, trace_sessions)
            if not sid:
                sid = fallback_sid
            if sid and sid in snapshot:
                attrs = getattr(span, "attributes", None) or {}
                _record_session_harness_span(sid, attrs)
                routed = (
                    span
                    if attrs.get("session.id") == sid
                    else _SessionStampedSpan(span, sid)
                )
                buckets.setdefault(sid, []).append(routed)
        result = SpanExportResult.SUCCESS
        for sid, group in buckets.items():
            for exporter in snapshot.get(sid, ()):
                try:
                    exported = exporter.export(group)
                    if exported is not None and exported != SpanExportResult.SUCCESS:
                        result = exported
                except Exception:  # noqa: BLE001
                    result = SpanExportResult.FAILURE
        return result

    def shutdown(self) -> None:
        with _ROUTER_LOCK:
            all_exporters = [exp for items in _SESSION_EXPORTERS.values() for exp in items]
            _SESSION_EXPORTERS.clear()
            _TRACE_SESSIONS.clear()
            _SESSION_HARNESS_COUNTERS.clear()
        for exporter in all_exporters:
            with contextlib.suppress(Exception):
                exporter.shutdown()

    def force_flush(self, timeout_millis: int = 30_000) -> bool:
        with _ROUTER_LOCK:
            all_exporters = [exp for items in _SESSION_EXPORTERS.values() for exp in items]
        ok = True
        for exporter in all_exporters:
            flush = getattr(exporter, "force_flush", None)
            if callable(flush):
                with contextlib.suppress(Exception):
                    ok = bool(flush(timeout_millis)) and ok
        return ok


def _unregister_session_exporters(
    session_id: str, expected: list[Any], timeout_millis: int
) -> None:
    with _ROUTER_LOCK:
        registered = _SESSION_EXPORTERS.get(session_id)
        if registered is not None and (not expected or registered == expected):
            exporters = _SESSION_EXPORTERS.pop(session_id)
            _SESSION_HARNESS_COUNTERS.pop(session_id, None)
        else:
            exporters = []
    for exporter in exporters:
        flush = getattr(exporter, "force_flush", None)
        if callable(flush):
            with contextlib.suppress(Exception):
                flush(timeout_millis)
        with contextlib.suppress(Exception):
            exporter.shutdown()


def setup_agent_telemetry(
    config: TracingConfig,
    *,
    session_id: str,
    model: str,
    jsonl_dir: str | None,
) -> AgentTelemetry:
    """Configure NOOA traces plus Noah logs/metrics. Never raises."""

    global _ROUTER_EXPORTER
    telemetry = AgentTelemetry()
    telemetry.session_id = session_id
    telemetry.model = model
    telemetry.capture_content = config.capture_content
    telemetry._capture_max_attributes = config.max_span_attributes
    telemetry._capture_max_attribute_length = config.max_attribute_length
    if not config.enabled:
        return telemetry

    otlp_enabled = _otlp_configured(config)
    jsonl_active = bool(config.jsonl_enabled and jsonl_dir)
    if not jsonl_active and not otlp_enabled:
        with _ROUTER_LOCK:
            _LAST_OTLP_STATUS.update(
                {
                    "otlp_endpoint": None,
                    "otlp_endpoints": {},
                    "otlp_reachable": None,
                    "otlp_upgraded_to_https": False,
                }
            )
        content_status = "bounded" if config.capture_content else "off"
        telemetry.info = f"disabled; content={content_status}"
        return telemetry

    try:
        import io

        from nooa.tracing import enable_tracing, exporters, set_session

        set_session(session_id)
        destinations: list[str] = []
        span_exporters: list[Any] = []
        if jsonl_active and jsonl_dir:
            local = exporters.jsonl(trace_dir=jsonl_dir)
            span_exporters.append(_filtered_exporter(local, config))
            destinations.append(f"jsonl={jsonl_dir}/{session_id}.jsonl")

        if otlp_enabled:
            (
                primary_otlp,
                resolved_endpoints,
                otlp_reachable,
                otlp_upgraded,
            ) = _resolve_config_otlp_endpoints(config)
            telemetry.resolved_otlp_endpoint = primary_otlp
            telemetry.otlp_endpoints = resolved_endpoints
            telemetry.otlp_reachable = otlp_reachable
            telemetry.otlp_upgraded_to_https = otlp_upgraded
            with _ROUTER_LOCK:
                _LAST_OTLP_STATUS.update(
                    {
                        "otlp_endpoint": primary_otlp,
                        "otlp_endpoints": dict(resolved_endpoints),
                        "otlp_reachable": otlp_reachable,
                        "otlp_upgraded_to_https": otlp_upgraded,
                    }
                )
        else:
            with _ROUTER_LOCK:
                _LAST_OTLP_STATUS.update(
                    {
                        "otlp_endpoint": None,
                        "otlp_endpoints": {},
                        "otlp_reachable": None,
                        "otlp_upgraded_to_https": False,
                    }
                )
        resource = filtered_resource_attributes(
            {
                "service.name": _AGENT_NAME,
                "service.version": __version__,
                "gen_ai.agent.name": _AGENT_NAME,
            },
            max_attributes=config.max_span_attributes,
            max_attribute_length=config.max_attribute_length,
        )
        if _signal_otlp_configured(config, "traces"):
            try:
                from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

                trace_endpoint = telemetry.otlp_endpoints.get("traces") or (
                    _signal_endpoint(config.otlp_endpoint, "traces")
                    if config.otlp_endpoint
                    else None
                )
                remote = OTLPSpanExporter(endpoint=trace_endpoint)
                span_exporters.append(_filtered_exporter(remote, config))
                display_target = (
                    telemetry.resolved_otlp_endpoint
                    or trace_endpoint
                    or config.otlp_endpoint
                    or "environment"
                )
                suffix = " (https-fallback)" if telemetry.otlp_upgraded_to_https else ""
                destinations.append(f"otlp={display_target}{suffix}")
            except Exception as exc:
                destinations.append(f"otlp-traces=unavailable({type(exc).__name__})")

        if span_exporters:
            with _ROUTER_LOCK:
                previous = _SESSION_EXPORTERS.pop(session_id, [])
                _SESSION_EXPORTERS[session_id] = span_exporters
                install_router = _ROUTER_EXPORTER is None
                if install_router:
                    _ROUTER_EXPORTER = _SessionRoutingSpanExporter()
                router = _ROUTER_EXPORTER
            for old in previous:
                with contextlib.suppress(Exception):
                    old.shutdown()
            telemetry._registered_exporters = span_exporters
            if install_router:
                with contextlib.redirect_stdout(io.StringIO()):
                    enable_tracing(exporters=[router], extra_resource_attrs=resource)
            # First-time NOOA setup installs a generated default session after
            # exporters are configured. Restore Noah's durable session route.
            set_session(session_id)

        from opentelemetry import trace

        telemetry._tracer = trace.get_tracer(_INSTRUMENTATION_NAME, __version__)
        content_status = "bounded" if config.capture_content else "off"
        telemetry.info = f"{'; '.join(destinations) or 'disabled'}; content={content_status}"
        if otlp_enabled:
            with contextlib.suppress(Exception):
                _setup_otlp_logs_and_metrics(telemetry, config, resource)
        telemetry.enabled = bool(
            span_exporters or telemetry._logger_provider or telemetry._meter_provider
        )
        return telemetry
    except Exception as exc:
        telemetry.info = f"unavailable ({type(exc).__name__})"
        return telemetry


def _filtered_exporter(inner: Any, config: TracingConfig) -> PrivacyFilteringSpanExporter:
    return PrivacyFilteringSpanExporter(
        inner,
        capture_content=config.capture_content,
        max_attributes=config.max_span_attributes,
        max_attribute_length=config.max_attribute_length,
    )


def _setup_otlp_logs_and_metrics(
    telemetry: AgentTelemetry,
    config: TracingConfig,
    resource_attributes: Mapping[str, Any],
) -> None:
    from opentelemetry.sdk.resources import Resource

    resource = Resource.create(dict(resource_attributes))
    if config.logs_enabled and _signal_otlp_configured(config, "logs"):
        from opentelemetry.exporter.otlp.proto.http._log_exporter import OTLPLogExporter
        from opentelemetry.sdk._logs import LoggerProvider
        from opentelemetry.sdk._logs.export import BatchLogRecordProcessor

        endpoint = telemetry.otlp_endpoints.get("logs") or (
            _signal_endpoint(config.otlp_endpoint, "logs") if config.otlp_endpoint else None
        )
        logger_provider = LoggerProvider(resource=resource)
        logger_provider.add_log_record_processor(
            BatchLogRecordProcessor(
                OTLPLogExporter(endpoint=endpoint),
                schedule_delay_millis=1000,
                max_queue_size=2048,
                max_export_batch_size=256,
                export_timeout_millis=config.export_timeout_millis,
            )
        )
        telemetry._logger_provider = logger_provider
        telemetry._logger = logger_provider.get_logger(_INSTRUMENTATION_NAME, __version__)

    if config.metrics_enabled and _signal_otlp_configured(config, "metrics"):
        from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
        from opentelemetry.sdk.metrics import MeterProvider
        from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
        from opentelemetry.sdk.metrics.view import (
            ExplicitBucketHistogramAggregation,
            View,
        )

        endpoint = telemetry.otlp_endpoints.get("metrics") or (
            _signal_endpoint(config.otlp_endpoint, "metrics") if config.otlp_endpoint else None
        )
        reader = PeriodicExportingMetricReader(
            OTLPMetricExporter(endpoint=endpoint),
            export_interval_millis=config.metric_export_interval_millis,
            export_timeout_millis=config.export_timeout_millis,
        )
        meter_provider = MeterProvider(
            resource=resource,
            metric_readers=[reader],
            views=[
                View(
                    instrument_name="gen_ai.client.token.usage",
                    aggregation=ExplicitBucketHistogramAggregation(_TOKEN_BUCKETS),
                ),
                View(
                    instrument_name="gen_ai.client.operation.duration",
                    aggregation=ExplicitBucketHistogramAggregation(_DURATION_BUCKETS),
                ),
                View(
                    instrument_name="gen_ai.invoke_agent.duration",
                    aggregation=ExplicitBucketHistogramAggregation(_DURATION_BUCKETS),
                ),
                View(
                    instrument_name="noah.agent.tool.duration",
                    aggregation=ExplicitBucketHistogramAggregation(_DURATION_BUCKETS),
                ),
            ],
        )
        meter = meter_provider.get_meter(_INSTRUMENTATION_NAME, __version__)
        telemetry._meter_provider = meter_provider
        telemetry._turn_duration = meter.create_histogram(
            "gen_ai.invoke_agent.duration", unit="s", description="Agent invocation duration."
        )
        telemetry._llm_duration = meter.create_histogram(
            "gen_ai.client.operation.duration", unit="s", description="Model operation duration."
        )
        telemetry._token_usage = meter.create_histogram(
            "gen_ai.client.token.usage", unit="{token}", description="Input and output tokens used."
        )
        telemetry._cost = meter.create_counter(
            "noah.gen_ai.cost", unit="USD", description="Estimated model cost."
        )
        telemetry._retries = meter.create_counter(
            "noah.agent.retries", unit="{retry}", description="Model retry attempts."
        )
        telemetry._tool_count = meter.create_counter(
            "noah.agent.tool.executions", unit="{execution}", description="Tool executions."
        )
        telemetry._tool_duration = meter.create_histogram(
            "noah.agent.tool.duration", unit="s", description="Tool execution duration."
        )
