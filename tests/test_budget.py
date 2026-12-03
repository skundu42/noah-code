"""Budget guard and client-wrapper enforcement tests."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import pytest

from noah_code.budget import (
    BudgetExceeded,
    BudgetGuard,
    SharedBudgetLLM,
    wrap_with_budget,
)
from noah_code.config import BudgetConfig
from noah_code.event_bridge import install_event_bridge
from noah_code.usage import UsageTracker


@dataclass
class FakeResponse:
    usage: dict[str, Any] | None = None
    raw_response: Any = None


@dataclass
class FakeLLM:
    calls: int = 0
    responses: list[FakeResponse] = field(default_factory=list)

    @property
    def model(self) -> str:
        return "fake-model"

    async def acall(self, messages, tools=None, output_model=None, **kwargs) -> Any:
        self.calls += 1
        return self.responses[min(self.calls - 1, len(self.responses) - 1)]


def test_guard_is_inactive_without_limits() -> None:
    client, guard = wrap_with_budget(FakeLLM(), BudgetConfig())
    assert guard.active is False
    assert isinstance(client, FakeLLM)


def test_token_cap_breaches_after_response() -> None:
    llm = FakeLLM(responses=[FakeResponse(usage={"prompt_tokens": 60, "completion_tokens": 60})])
    client, guard = wrap_with_budget(llm, BudgetConfig(max_tokens=100))
    with pytest.raises(BudgetExceeded, match="token limit exceeded"):
        asyncio.run(client.acall([{"role": "user", "content": "hi"}]))
    assert llm.calls == 1
    assert "token limit" in (guard.exceeded or "")


def test_breach_is_sticky_and_blocks_subsequent_calls() -> None:
    llm = FakeLLM(
        responses=[
            FakeResponse(usage={"prompt_tokens": 50, "completion_tokens": 0}),
            FakeResponse(usage={"prompt_tokens": 10, "completion_tokens": 0}),
        ]
    )
    client, _guard = wrap_with_budget(llm, BudgetConfig(max_tokens=55))
    asyncio.run(client.acall([]))  # 50/55: ok
    with pytest.raises(BudgetExceeded):
        asyncio.run(client.acall([]))  # second call breaches (60 > 55)
    with pytest.raises(BudgetExceeded):
        asyncio.run(client.acall([]))  # sticky: blocked before calling through
    assert llm.calls == 2


def test_shared_guard_spans_both_clients() -> None:
    config = BudgetConfig(max_tokens=70)
    first, guard = wrap_with_budget(FakeLLM(responses=[FakeResponse({"prompt_tokens": 40})]), config)
    second = SharedBudgetLLM(FakeLLM(responses=[FakeResponse({"prompt_tokens": 40})]), guard)
    asyncio.run(first.acall([]))
    with pytest.raises(BudgetExceeded):
        asyncio.run(second.acall([]))


def test_cost_cap_reports_currency() -> None:
    guard = BudgetGuard(BudgetConfig(max_cost_usd=1.0))
    guard.add_usage(cost_usd=1.5)
    with pytest.raises(BudgetExceeded, match=r"cost limit exceeded"):
        guard.enforce()


def test_response_cost_flows_from_raw_hidden_params_into_guard_and_usage() -> None:
    raw = SimpleNamespace(_hidden_params={"response_cost": 0.42})
    llm = FakeLLM(
        responses=[
            FakeResponse(
                usage={"prompt_tokens": 10, "completion_tokens": 5},
                raw_response=raw,
            )
        ]
    )
    usage = UsageTracker()
    client, guard = wrap_with_budget(llm, BudgetConfig(max_cost_usd=1.0))

    response = asyncio.run(client.acall([{"role": "user", "content": "hi"}]))

    assert response.usage is not None
    assert response.usage["cost_usd"] == 0.42
    assert guard.status()["cost_usd"] == 0.42
    # NOOA's runtime rebuilds LLMComplete from response.usage; mirror that here.
    usage.llm_complete(SimpleNamespace(cost_usd=response.usage["cost_usd"]))
    assert usage.snapshot().cost_usd == 0.42


def test_cost_cap_blocks_the_next_call_before_hitting_the_provider() -> None:
    raw = SimpleNamespace(_hidden_params={"response_cost": 0.42})
    llm = FakeLLM(responses=[FakeResponse(usage={"prompt_tokens": 1}, raw_response=raw)])
    client, guard = wrap_with_budget(llm, BudgetConfig(max_cost_usd=0.10))

    with pytest.raises(BudgetExceeded, match="cost limit exceeded"):
        asyncio.run(client.acall([]))  # breach surfaces immediately after the response
    with pytest.raises(BudgetExceeded, match="cost limit exceeded"):
        asyncio.run(client.acall([]))  # sticky: rejected before the provider is hit
    assert llm.calls == 1
    assert "cost limit" in (guard.exceeded or "")


def test_response_without_cost_info_yields_zero_cost() -> None:
    llm = FakeLLM(responses=[FakeResponse(usage={"prompt_tokens": 3, "completion_tokens": 4})])
    client, guard = wrap_with_budget(llm, BudgetConfig(max_cost_usd=0.10))

    response = asyncio.run(client.acall([]))

    assert response.usage is not None
    assert response.usage["cost_usd"] == 0.0
    assert guard.status()["cost_usd"] == 0.0


def test_cost_falls_back_to_litellm_completion_cost(monkeypatch) -> None:
    import litellm

    monkeypatch.setattr(litellm, "completion_cost", lambda **kwargs: 0.07)
    raw = SimpleNamespace(_hidden_params={})
    llm = FakeLLM(responses=[FakeResponse(usage={"prompt_tokens": 9}, raw_response=raw)])
    client, guard = wrap_with_budget(llm, BudgetConfig(max_cost_usd=1.0))

    asyncio.run(client.acall([]))

    assert guard.status()["cost_usd"] == 0.07


def test_cost_extraction_failure_never_breaks_the_turn(monkeypatch) -> None:
    import litellm

    def _explode(**kwargs: Any) -> float:
        raise RuntimeError("no pricing data")

    monkeypatch.setattr(litellm, "completion_cost", _explode)
    raw = SimpleNamespace(_hidden_params={})
    llm = FakeLLM(responses=[FakeResponse(usage={"prompt_tokens": 9}, raw_response=raw)])
    client, guard = wrap_with_budget(llm, BudgetConfig(max_cost_usd=1.0))

    response = asyncio.run(client.acall([]))

    assert response.usage is not None
    assert response.usage["cost_usd"] == 0.0
    assert guard.status()["cost_usd"] == 0.0


def test_cost_is_stamped_without_active_caps_for_usage_reporting() -> None:
    raw = SimpleNamespace(_hidden_params={"response_cost": 0.42})
    llm = FakeLLM(responses=[FakeResponse(usage={"prompt_tokens": 7}, raw_response=raw)])
    client, guard = wrap_with_budget(llm, BudgetConfig(), prefix_observer=UsageTracker())
    assert guard.active is False

    response = asyncio.run(client.acall([{"role": "user", "content": "hi"}]))

    assert response.usage is not None
    assert response.usage["cost_usd"] == 0.42


def test_provider_cost_sync_is_idempotent_and_enforces_cap() -> None:
    guard = BudgetGuard(BudgetConfig(max_cost_usd=1.0))
    guard.sync_cost_usd(0.75)
    guard.sync_cost_usd(0.75)
    assert guard.status()["cost_usd"] == 0.75

    with pytest.raises(BudgetExceeded, match=r"cost limit exceeded"):
        guard.sync_cost_usd(1.25)
    assert guard.exceeded is not None


@pytest.mark.asyncio
async def test_llm_cost_event_blocks_next_call_before_provider() -> None:
    class EventManager:
        def __init__(self) -> None:
            self.handlers: dict[str, Any] = {}

        def on(self, event_type: str, handler: Any):
            self.handlers[event_type] = handler
            return lambda: None

    llm = FakeLLM(
        responses=[
            FakeResponse(usage={"prompt_tokens": 1}),
            FakeResponse(usage={"prompt_tokens": 1}),
        ]
    )
    client, guard = wrap_with_budget(llm, BudgetConfig(max_cost_usd=0.10))
    usage = UsageTracker()
    manager = EventManager()
    install_event_bridge(
        type("Agent", (), {"event_manager": manager})(),
        lambda _event: None,
        usage,
        guard,
    )

    await client.acall([])
    manager.handlers["LLMResponse"](
        type("CostEvent", (), {"cost_usd": 0.25})()
    )
    with pytest.raises(BudgetExceeded, match="cost limit exceeded"):
        await client.acall([])
    assert llm.calls == 1


def test_wall_clock_cap() -> None:
    import time

    guard = BudgetGuard(BudgetConfig(max_seconds=0.05))
    time.sleep(0.1)
    with pytest.raises(BudgetExceeded, match="time limit"):
        guard.enforce()


def test_status_reports_limits_and_totals() -> None:
    guard = BudgetGuard(BudgetConfig(max_tokens=1000, max_cost_usd=2.0))
    guard.add_usage(prompt_tokens=100, completion_tokens=50, cost_usd=0.25)
    status = guard.status()
    assert status["total_tokens"] == 150
    assert status["limits"]["max_tokens"] == 1000
    assert status["exceeded"] is None


def test_nan_cost_cannot_disable_the_cap() -> None:
    guard = BudgetGuard(BudgetConfig(max_cost_usd=1.0))
    guard.add_usage(cost_usd=float("nan"))
    assert guard.status()["cost_usd"] == 0.0

    guard.add_usage(cost_usd=0.5)
    with pytest.raises(BudgetExceeded, match="cost limit exceeded"):
        guard.sync_cost_usd(1.25)


def test_infinite_reported_cost_fails_closed() -> None:
    guard = BudgetGuard(BudgetConfig(max_cost_usd=1.0))
    guard.add_usage(cost_usd=float("inf"))
    with pytest.raises(BudgetExceeded, match="cost limit exceeded"):
        guard.enforce()


def test_non_finite_token_counts_do_not_crash_accounting() -> None:
    guard = BudgetGuard(BudgetConfig(max_tokens=100))
    guard.add_usage(prompt_tokens=float("nan"), completion_tokens=float("inf"))
    assert guard.total_tokens == 0


def test_load_state_ignores_non_finite_cost() -> None:
    guard = BudgetGuard(BudgetConfig(max_cost_usd=1.0))
    guard.load_state({"cost_usd": float("nan"), "prompt_tokens": 10})
    assert guard.status()["cost_usd"] == 0.0
    assert guard.status()["prompt_tokens"] == 10


def test_response_cost_nan_is_stamped_as_zero() -> None:
    llm = FakeLLM(
        responses=[FakeResponse(usage={"prompt_tokens": 2, "cost_usd": float("nan")})]
    )
    client, guard = wrap_with_budget(llm, BudgetConfig(max_cost_usd=1.0))

    response = asyncio.run(client.acall([]))

    assert response.usage is not None
    assert response.usage["cost_usd"] == 0.0
    assert guard.status()["cost_usd"] == 0.0


@pytest.mark.asyncio
async def test_deadline_cancels_inflight_and_queued_provider_calls() -> None:
    started_first = asyncio.Event()
    started_second = asyncio.Event()
    cancelled = asyncio.Event()

    class HangingLLM:
        def __init__(self, flag: asyncio.Event) -> None:
            self.flag = flag

        async def acall(self, *_args, **_kwargs):
            self.flag.set()
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

    first, guard = wrap_with_budget(
        HangingLLM(started_first), BudgetConfig(max_seconds=0.05)
    )
    second = SharedBudgetLLM(HangingLLM(started_second), guard)
    queued_inner = FakeLLM(responses=[FakeResponse()])
    queued = SharedBudgetLLM(queued_inner, guard)
    pending_first = asyncio.create_task(first.acall([]))
    pending_second = asyncio.create_task(second.acall([]))
    await asyncio.gather(started_first.wait(), started_second.wait())
    results = await asyncio.wait_for(
        asyncio.gather(pending_first, pending_second, return_exceptions=True), timeout=1
    )

    assert all(isinstance(result, BudgetExceeded) for result in results)
    assert cancelled.is_set()
    assert guard.remaining_seconds() == 0
    with pytest.raises(BudgetExceeded, match="time limit"):
        await queued.acall([])
    assert queued_inner.calls == 0


@pytest.mark.asyncio
async def test_parallel_subagent_calls_execute_concurrently_under_shared_budget() -> None:
    both_inflight = asyncio.Barrier(2)

    class ConcurrentLLM:
        async def acall(self, *_args, **_kwargs):
            await asyncio.wait_for(both_inflight.wait(), timeout=0.5)
            return FakeResponse(usage={"prompt_tokens": 20, "completion_tokens": 10})

    first, guard = wrap_with_budget(
        ConcurrentLLM(), BudgetConfig(max_tokens=100, max_seconds=5)
    )
    second = SharedBudgetLLM(ConcurrentLLM(), guard)
    await asyncio.gather(first.acall([]), second.acall([]))
    assert guard.total_tokens == 60


def test_init_llm_wrapper_preserves_context_window_and_route_metadata() -> None:
    from nooa.unifiedllm.retry_config import RetryConfig as NooaRetryConfig

    from noah_code import nooa_compat

    retry_cfg = NooaRetryConfig(max_retries=2, rate_limit_extra_retries=1)
    delegate = SimpleNamespace(
        model="openai/gpt-5",
        _context_window=272_000,
        _registry_context_route=("openai/gpt-5", {"api_base": "https://api.example"}, "responses"),
        media_inputs=("image",),
        retry_config=retry_cfg,
    )
    wrapper = SimpleNamespace()
    nooa_compat.init_llm_wrapper(wrapper, delegate)
    assert wrapper._context_window == 272_000
    assert wrapper._registry_context_route == delegate._registry_context_route
    assert wrapper.media_inputs == ("image",)
    assert wrapper._media_exclusions == (None, set())
    assert wrapper.retry_config is not retry_cfg
    assert wrapper.retry_config.max_retries == 2


@pytest.mark.asyncio
async def test_provider_timeout_before_deadline_keeps_original_error() -> None:
    class TimeoutLLM:
        async def acall(self, *_args, **_kwargs):
            raise TimeoutError("provider timeout")

    client, guard = wrap_with_budget(TimeoutLLM(), BudgetConfig(max_seconds=10))
    with pytest.raises(TimeoutError, match="provider timeout"):
        await client.acall([])
    assert guard.exceeded is None


def test_sync_provider_receives_remaining_session_deadline() -> None:
    class SyncLLM:
        def call(self, *_args, **kwargs):
            assert 0 < kwargs["timeout"] <= 1
            return FakeResponse()

    client, _guard = wrap_with_budget(SyncLLM(), BudgetConfig(max_seconds=1))
    client.call([], timeout=180)


@pytest.mark.asyncio
@pytest.mark.parametrize("configured_timeout", [0.01, 180])
async def test_async_provider_receives_remaining_session_deadline(
    configured_timeout: float,
) -> None:
    class AsyncLLM:
        async def acall(self, *_args, **kwargs):
            assert 0 < kwargs["timeout"] <= min(configured_timeout, 1)
            return FakeResponse()

    client, _guard = wrap_with_budget(AsyncLLM(), BudgetConfig(max_seconds=1))
    await client.acall([], timeout=configured_timeout)
