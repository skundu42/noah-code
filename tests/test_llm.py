from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from noah_code.budget import wrap_with_budget
from noah_code.config import BudgetConfig, RetryConfig
from noah_code.llm import (
    ResilientLLM,
    _retry_after_seconds,
    get_llm_client,
    is_failover_llm_error,
    is_transient_llm_error,
    reasoning_overrides,
)


def test_reasoning_overrides_omits_provider_default() -> None:
    assert reasoning_overrides("default") == {}
    assert reasoning_overrides("high") == {"reasoning_effort": "high"}
    with pytest.raises(ValueError, match="reasoning effort"):
        reasoning_overrides("unlimited")


def test_client_construction_suppresses_litellm_debug_banners(monkeypatch) -> None:
    import litellm

    downstream = MagicMock(return_value="client")
    monkeypatch.setattr(litellm, "suppress_debug_info", False)
    monkeypatch.setattr("nooa.unifiedllm.get_registry_config", lambda _name: {})
    monkeypatch.setattr("nooa.unifiedllm.get_llm_client", downstream)

    assert get_llm_client("openrouter/example/model") == "client"
    assert litellm.suppress_debug_info is True


def test_custom_alias_fails_closed_when_named_credential_is_missing(monkeypatch) -> None:
    monkeypatch.delenv("COMPANY_LLM_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-fall-back")
    downstream = MagicMock()
    monkeypatch.setattr(
        "nooa.unifiedllm.get_registry_config",
        lambda _name: {
            "api_base": "https://llm.example.com/v1",
            "api_key_env": "COMPANY_LLM_API_KEY",
        },
    )
    monkeypatch.setattr("nooa.unifiedllm.get_llm_client", downstream)

    with pytest.raises(ValueError, match="will not fall back"):
        get_llm_client("company-llm")

    downstream.assert_not_called()


def test_no_auth_alias_uses_harmless_placeholder_instead_of_openai_key(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-be-forwarded")
    downstream = MagicMock(return_value="client")
    monkeypatch.setattr(
        "nooa.unifiedllm.get_registry_config",
        lambda _name: {
            "api_base": "http://localhost:8000/v1",
            "noah_no_auth": True,
        },
    )
    monkeypatch.setattr("nooa.unifiedllm.get_llm_client", downstream)

    assert get_llm_client("local-llm") == "client"
    downstream.assert_called_once_with("local-llm", api_key="noah-no-auth")


def test_custom_alias_without_explicit_auth_policy_fails_closed(monkeypatch) -> None:
    monkeypatch.setattr(
        "nooa.unifiedllm.get_registry_config",
        lambda _name: {"api_base": "https://llm.example.com/v1"},
    )
    downstream = MagicMock()
    monkeypatch.setattr("nooa.unifiedllm.get_llm_client", downstream)

    with pytest.raises(ValueError, match="must declare api_key_env or noah_no_auth"):
        get_llm_client("ambiguous-gateway")

    downstream.assert_not_called()


class _SequenceClient:
    def __init__(self, *outcomes: object, model: str = "test/model") -> None:
        self.outcomes = list(outcomes)
        self.model = model
        self.calls = 0

    async def acall(self, *_args, **_kwargs):
        outcome = self.outcomes[self.calls]
        self.calls += 1
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    def call(self, *_args, **_kwargs):
        outcome = self.outcomes[self.calls]
        self.calls += 1
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


def _retry_config(*, attempts: int = 3) -> RetryConfig:
    return RetryConfig(
        max_attempts=attempts,
        base_delay_seconds=0,
        max_delay_seconds=0.1,
        jitter_ratio=0,
        request_timeout_seconds=2,
    )


@pytest.mark.asyncio
async def test_resilient_llm_retries_transient_async_failure() -> None:
    expected = SimpleNamespace(content="ok")
    client = _SequenceClient(TimeoutError("provider timed out"), expected)
    retries: list[dict] = []
    resilient = ResilientLLM(client, _retry_config(), on_retry=retries.append)

    assert await resilient.acall([]) is expected
    assert client.calls == 2
    assert retries == [
        {
            "model": "test/model",
            "attempt": 1,
            "fallback_index": 0,
            "delay_seconds": 0.0,
            "error": "TimeoutError",
        }
    ]


@pytest.mark.asyncio
async def test_resilient_llm_fails_over_after_primary_retries() -> None:
    primary = _SequenceClient(
        ConnectionError("connection reset"),
        ConnectionError("connection reset"),
        model="primary",
    )
    expected = SimpleNamespace(content="fallback")
    fallback = _SequenceClient(expected, model="fallback")
    resilient = ResilientLLM(primary, _retry_config(attempts=2), fallbacks=[fallback])

    assert await resilient.acall([]) is expected
    assert primary.calls == 2
    assert fallback.calls == 1


@pytest.mark.asyncio
async def test_resilient_llm_does_not_retry_non_transient_error() -> None:
    client = _SequenceClient(ValueError("invalid request: unsupported schema"), "unused")
    resilient = ResilientLLM(client, _retry_config())

    with pytest.raises(ValueError, match="invalid request"):
        await resilient.acall([])
    assert client.calls == 1


def test_resilient_llm_retries_synchronous_failure() -> None:
    expected = SimpleNamespace(content="ok")
    client = _SequenceClient(ConnectionError("connection closed"), expected)

    assert ResilientLLM(client, _retry_config()).call([]) is expected
    assert client.calls == 2


def test_retried_call_counts_cost_once_for_the_successful_attempt() -> None:
    response = SimpleNamespace(
        usage={"prompt_tokens": 5, "completion_tokens": 2},
        raw_response=SimpleNamespace(_hidden_params={"response_cost": 0.42}),
    )
    client = _SequenceClient(TimeoutError("provider timed out"), response)
    resilient = ResilientLLM(client, _retry_config())
    budgeted, guard = wrap_with_budget(resilient, BudgetConfig(max_cost_usd=1.0))

    assert budgeted.call([]) is response
    assert client.calls == 2  # one transient failure, then the successful attempt
    assert response.usage["cost_usd"] == 0.42
    assert guard.status()["cost_usd"] == 0.42  # not 0.84: the retry is not double-counted


@pytest.mark.parametrize(
    "exc",
    [
        TypeError("acall() got an unexpected keyword argument 'timeout'"),
        ValueError("request timeout must be positive"),
        KeyError("rate limit"),
        AttributeError("object has no attribute 'timeout'"),
    ],
)
def test_local_programming_errors_are_not_classified_as_transient(exc: BaseException) -> None:
    assert is_transient_llm_error(exc) is False


def test_http_status_code_on_value_error_is_still_honored() -> None:
    class StatusValueError(ValueError):
        status_code = 429

    assert is_transient_llm_error(StatusValueError("rate limited")) is True


def test_retry_after_supports_numeric_and_rfc7231_http_date_and_caps_at_request_timeout() -> None:
    from datetime import UTC, datetime, timedelta
    from email.utils import format_datetime

    now = datetime(2026, 11, 16, 12, 0, 0, tzinfo=UTC)
    future_header = format_datetime(now + timedelta(seconds=2), usegmt=True)

    date_exc = RuntimeError("429 Too Many Requests")
    date_exc.response = SimpleNamespace(status_code=429, headers={"Retry-After": future_header})  # type: ignore[attr-defined]
    parsed = _retry_after_seconds(date_exc, now=now)
    assert parsed == 2.0

    num_exc = RuntimeError("429 Too Many Requests")
    num_exc.response = SimpleNamespace(status_code=429, headers={"retry-after": "1.25"})  # type: ignore[attr-defined]
    resilient = ResilientLLM(
        _SequenceClient(SimpleNamespace(content="ok")),
        RetryConfig(
            max_attempts=3,
            base_delay_seconds=0.05,
            max_delay_seconds=0.1,
            jitter_ratio=0,
            request_timeout_seconds=2.0,
        ),
    )
    # Explicit Retry-After (1.25s) exceeds max_delay_seconds (0.1s) and is honored up to request_timeout_seconds (2.0s)
    assert resilient._delay(1, num_exc) == 1.25

    huge_exc = RuntimeError("429 Too Many Requests")
    huge_exc.response = SimpleNamespace(status_code=429, headers={"Retry-After": "999"})  # type: ignore[attr-defined]
    assert resilient._delay(1, huge_exc) == 2.0


@pytest.mark.asyncio
async def test_resilient_llm_aclose_closes_primary_and_fallbacks() -> None:
    closed: list[str] = []

    class ClosableClient:
        def __init__(self, name: str) -> None:
            self.model = name

        async def aclose(self) -> None:
            closed.append(self.model)

    resilient = ResilientLLM(
        ClosableClient("primary"),
        _retry_config(),
        fallbacks=[ClosableClient("fallback-1"), ClosableClient("fallback-2")],
    )
    await resilient.aclose()
    assert closed == ["primary", "fallback-1", "fallback-2"]


def test_reasoning_overrides_adapts_effort_and_min_max_tokens_per_model() -> None:
    # Clamps xhigh -> high and applies min_reasoning_max_tokens on Anthropic
    assert reasoning_overrides("xhigh", model="anthropic/claude-sonnet-4-6") == {
        "reasoning_effort": "high",
        "max_tokens": 16_384,
    }
    # Preserves higher caller max_tokens without overriding it
    assert reasoning_overrides("high", model="anthropic/claude-sonnet-4-6", max_tokens=32_000) == {
        "reasoning_effort": "high",
    }
    # Clamps minimal -> low on o3 and omits unsupported "none"
    assert reasoning_overrides("minimal", model="openai/o3") == {
        "reasoning_effort": "low",
        "max_tokens": 16_384,
    }
    assert reasoning_overrides("none", model="openai/o3") == {}
    # Responses API models use max_output_tokens for the reasoning floor
    assert reasoning_overrides("xhigh", model="openai/gpt-5.3-codex") == {
        "reasoning_effort": "xhigh",
        "max_output_tokens": 16_384,
    }
    # Gemini 2.5 Flash supports "none" without bumping max_tokens
    assert reasoning_overrides("none", model="gemini/gemini-2.5-flash") == {
        "reasoning_effort": "none",
    }
    # Non-reasoning, DeepSeek direct, and local Ollama models omit reasoning_effort
    assert reasoning_overrides("high", model="openai/gpt-4o-mini") == {}
    assert reasoning_overrides("high", model="deepseek/deepseek-reasoner") == {}
    assert reasoning_overrides("xhigh", model="ollama/qwen3:8b") == {}


def test_get_llm_client_routes_responses_models_to_responses_client(monkeypatch) -> None:
    from nooa.unifiedllm import ResponsesClient

    monkeypatch.setenv("OPENAI_API_KEY", "test-only")
    client = get_llm_client("openai/gpt-5.3-codex")
    assert isinstance(client._inner, ResponsesClient)
    assert client.context_window == 272_000

    o3_pro = get_llm_client("openai/o3-pro")
    assert isinstance(o3_pro._inner, ResponsesClient)


def test_get_llm_client_sanitizes_reasoning_and_hydrates_local_context(monkeypatch) -> None:
    downstream = MagicMock(return_value=SimpleNamespace(model="ollama/local-test", context_window=None))
    monkeypatch.setattr("nooa.unifiedllm.get_registry_config", lambda _name: {})
    monkeypatch.setattr("nooa.unifiedllm.get_llm_client", downstream)

    client = get_llm_client("ollama/local-test", reasoning_effort="xhigh")
    # Unsupported reasoning_effort is stripped before hitting local Ollama endpoint.
    downstream.assert_called_once_with("ollama/local-test")
    assert client._context_window == 32_768


class _StatusError(RuntimeError):
    def __init__(self, message: str, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code


@pytest.mark.parametrize(
    "exc",
    [
        _StatusError("payment required", 402),
        _StatusError("model not found", 404),
        _StatusError("unsupported parameter: reasoning_effort", 400),
        RuntimeError("model is not available in your region"),
        RuntimeError("insufficient credits on account"),
    ],
)
def test_is_failover_llm_error_recognizes_quota_missing_and_unsupported_params(
    exc: BaseException,
) -> None:
    assert is_failover_llm_error(exc) is True


def test_is_failover_llm_error_rejects_context_and_auth_and_local_errors() -> None:
    assert is_failover_llm_error(_StatusError("maximum context length exceeded", 400)) is False
    assert is_failover_llm_error(_StatusError("invalid api key", 401)) is False
    assert is_failover_llm_error(ValueError("unsupported parameter")) is False


class _RichClient(_SequenceClient):
    def __init__(
        self,
        *outcomes: object,
        model: str,
        context_window: int,
        token_multiplier: int = 1,
    ) -> None:
        super().__init__(*outcomes, model=model)
        self.context_window = context_window
        self._token_multiplier = token_multiplier

    def count_tokens(self, text: str) -> int:
        return len(text) * self._token_multiplier

    def get_model_info(self) -> dict[str, str]:
        return {"model": self.model}


@pytest.mark.asyncio
async def test_resilient_llm_fails_over_immediately_on_404_and_delegates_active_client() -> None:
    primary = _RichClient(
        _StatusError("model not found", 404),
        SimpleNamespace(content="never-called"),
        model="openai/missing-model",
        context_window=128_000,
        token_multiplier=1,
    )
    expected = SimpleNamespace(content="from-fallback")
    fallback = _RichClient(
        expected,
        model="anthropic/claude-sonnet-4-6",
        context_window=1_000_000,
        token_multiplier=2,
    )
    resilient = ResilientLLM(primary, _retry_config(attempts=5), fallbacks=[fallback])

    assert resilient.model == "openai/missing-model"
    assert resilient.context_window == 128_000

    assert await resilient.acall([]) is expected
    # 404 fails over immediately without burning 5 retries on primary.
    assert primary.calls == 1
    assert fallback.calls == 1
    # Dynamic delegation reflects the active fallback client.
    assert resilient.model == "anthropic/claude-sonnet-4-6"
    assert resilient.context_window == 1_000_000
    assert resilient.count_tokens("abc") == 6
    assert resilient.get_model_info() == {"model": "anthropic/claude-sonnet-4-6"}


@pytest.mark.asyncio
async def test_resilient_llm_circuit_breaker_cooldown_skips_dead_primary_and_recovers() -> None:
    now = [100.0]
    ok1 = SimpleNamespace(content="fb-1")
    ok2 = SimpleNamespace(content="fb-2")
    ok3 = SimpleNamespace(content="fb-3")
    recovered = SimpleNamespace(content="primary-back")

    primary = _RichClient(
        _StatusError("payment required", 402),
        ConnectionError("still down on half-open probe"),
        recovered,
        model="primary",
        context_window=200_000,
    )
    fallback = _RichClient(
        ok1,
        ok2,
        ok3,
        model="fallback",
        context_window=100_000,
    )
    resilient = ResilientLLM(
        primary,
        _retry_config(attempts=4),
        fallbacks=[fallback],
        cooldown_seconds=30.0,
        clock=lambda: now[0],
    )

    # Turn 1: primary hits 402 -> immediate failover, trips 30s cooldown.
    assert await resilient.acall([]) is ok1
    assert primary.calls == 1
    assert fallback.calls == 1

    # Turn 2 (10s later, inside cooldown): primary is skipped completely (0 calls!).
    now[0] = 110.0
    assert await resilient.acall([]) is ok2
    assert primary.calls == 1
    assert fallback.calls == 2

    # Turn 3 (35s later, cooldown expired): half-open probe makes only 1 attempt on primary.
    now[0] = 135.0
    assert await resilient.acall([]) is ok3
    assert primary.calls == 2
    assert fallback.calls == 3

    # Turn 4 (after backed-off 60s cooldown expires): primary succeeds and becomes active again.
    now[0] = 200.0
    assert await resilient.acall([]) is recovered
    assert primary.calls == 3
    assert resilient.model == "primary"
    assert resilient.context_window == 200_000


def test_resilient_llm_sync_failover_on_unsupported_param_and_cooldown() -> None:
    now = [10.0]
    primary = _RichClient(
        _StatusError("unsupported parameter: reasoning_effort", 400),
        model="primary",
        context_window=128_000,
    )
    ok1 = SimpleNamespace(content="fb-sync-1")
    ok2 = SimpleNamespace(content="fb-sync-2")
    fallback = _RichClient(ok1, ok2, model="fallback", context_window=256_000)
    resilient = ResilientLLM(
        primary,
        _retry_config(attempts=3),
        fallbacks=[fallback],
        cooldown_seconds=60.0,
        clock=lambda: now[0],
    )

    assert resilient.call([]) is ok1
    assert primary.calls == 1
    assert resilient.model == "fallback"

    now[0] = 20.0
    assert resilient.call([]) is ok2
    assert primary.calls == 1
    assert fallback.calls == 2
