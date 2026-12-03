from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Iterator
from typing import Any

import httpx
import litellm
import pytest
from litellm.types.llms.openai import ResponsesAPIResponse
from litellm.types.utils import ModelResponseStream
from nooa.unifiedllm import CompletionClient, FakeLLMClient, ResponsesClient
from nooa.unifiedllm.retry_config import RetryConfig
from pydantic import BaseModel

from noah_code.model_streaming import ModelStreamEvent, model_stream, with_model_streaming

_STREAM_WAIT_TIMEOUT = 15.0


class _Chunks(litellm.CustomStreamWrapper):
    def __init__(
        self,
        chunks: list[Any],
        *,
        gate: asyncio.Event | None = None,
        error: Exception | None = None,
    ) -> None:
        self.chunks = chunks
        self.gate = gate
        self.error = error
        self.closed = False

    def __iter__(self) -> Iterator[Any]:
        yield from self.chunks
        if self.error:
            raise self.error

    async def __aiter__(self) -> AsyncIterator[Any]:
        for index, chunk in enumerate(self.chunks):
            if index == 1 and self.gate is not None:
                await self.gate.wait()
            await asyncio.sleep(0)
            yield chunk
        if self.error:
            raise self.error

    async def aclose(self) -> None:
        self.closed = True

    def close(self) -> None:
        self.closed = True


def _chunk(
    text: str | None = None,
    *,
    reasoning: str | None = None,
    tool_calls: list[dict] | None = None,
    finish: str | None = None,
) -> ModelResponseStream:
    delta: dict[str, Any] = {"role": "assistant"}
    if text is not None:
        delta["content"] = text
    if reasoning is not None:
        delta["reasoning_content"] = reasoning
    if tool_calls is not None:
        delta["tool_calls"] = tool_calls
    return ModelResponseStream(
        id="chatcmpl-test",
        model="openai/test",
        created=1,
        choices=[{"index": 0, "delta": delta, "finish_reason": finish}],
    )


def _usage() -> ModelResponseStream:
    return ModelResponseStream(
        id="chatcmpl-test",
        model="openai/test",
        created=1,
        choices=[],
        usage={"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14},
    )


def _client(*, retries: int = 0):
    return with_model_streaming(
        CompletionClient(
            "openai/test",
            api_key="test-only",
            retry_config=RetryConfig(
                max_retries=retries,
                rate_limit_extra_retries=0,
                base_delay=0,
                max_delay=0,
                jitter_factor=0,
            ),
        )
    )


@pytest.mark.asyncio
async def test_real_deltas_arrive_before_completion_and_preserve_parsed_response(monkeypatch):
    class Answer(BaseModel):
        result: int

    gate = asyncio.Event()
    saw_reasoning = asyncio.Event()
    events: list[ModelStreamEvent] = []
    requests: list[dict] = []
    raw = _Chunks(
        [
            _chunk(reasoning="Checking"),
            _chunk('{"result":'),
            _chunk("42}", finish="stop"),
            _usage(),
        ],
        gate=gate,
    )

    async def completion(**kwargs):
        requests.append(kwargs)
        return raw

    def observe(event):
        events.append(event)
        if event.kind == "reasoning":
            saw_reasoning.set()

    monkeypatch.setattr(litellm, "acompletion", completion)
    with model_stream(observe):
        task = asyncio.create_task(_client().acall([], output_model=Answer))
        await asyncio.wait_for(saw_reasoning.wait(), _STREAM_WAIT_TIMEOUT)
        assert not task.done()
        assert [(e.kind, e.text) for e in events] == [("start", ""), ("reasoning", "Checking")]
        gate.set()
        response = await task

    assert response.parsed == Answer(result=42)
    assert response.content == '{"result":42}'
    assert response.reasoning == "Checking"
    assert response.usage is not None
    assert response.usage.total_tokens == 14
    assert response.raw_response.choices[0].message.content == '{"result":42}'
    assert response.finish_reason == "stop"
    assert [e.kind for e in events] == ["start", "reasoning", "text", "text", "finish"]
    assert len({e.call_id for e in events}) == 1
    assert requests[0]["stream"] is True
    assert requests[0]["stream_options"] == {"include_usage": True}


def test_sync_stream_keeps_tool_fragments_and_usage_intact(monkeypatch):
    raw = _Chunks(
        [
            _chunk(reasoning="Need a tool"),
            _chunk(
                tool_calls=[
                    {
                        "index": 0,
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": '{"path":'},
                    }
                ]
            ),
            _chunk(
                tool_calls=[{"index": 0, "function": {"arguments": '"x.py"}'}}], finish="tool_calls"
            ),
            _usage(),
        ]
    )
    monkeypatch.setattr(litellm, "completion", lambda **kwargs: raw)
    events = []
    with model_stream(events.append):
        response = _client().call([])
    assert response.finish_reason == "tool_calls"
    assert response.tool_calls[0].id == "call_1"
    assert response.tool_calls[0].name == "lookup"
    assert response.tool_calls[0].arguments == '{"path":"x.py"}'
    assert response.usage is not None
    assert response.usage.input_tokens == 10
    assert [e.kind for e in events] == ["start", "reasoning", "finish"]


@pytest.mark.asyncio
async def test_concurrent_calls_and_nested_observers_do_not_cross_streams(monkeypatch):
    async def completion(**kwargs):
        text = kwargs["messages"][0]["content"]
        return _Chunks([_chunk(text), _chunk("!", finish="stop")])

    monkeypatch.setattr(litellm, "acompletion", completion)
    client = _client()
    left, right, outer = [], [], []

    async def run(text, events):
        with model_stream(events.append):
            return await client.acall([{"role": "user", "content": text}])

    with model_stream(outer.append):
        results = await asyncio.gather(run("left", left), run("right", right))
    assert [r.content for r in results] == ["left!", "right!"]
    assert "".join(e.text for e in left) == "left!"
    assert "".join(e.text for e in right) == "right!"
    assert left[0].call_id != right[0].call_id
    assert outer == []


@pytest.mark.asyncio
async def test_internal_provider_retry_starts_new_attempt_without_mixing_output(monkeypatch):
    failed = _Chunks([_chunk("discard me")], error=ConnectionError("connection reset"))
    streams = iter([failed, _Chunks([_chunk("success", finish="stop"), _usage()])])

    async def completion(**kwargs):
        return next(streams)

    monkeypatch.setattr(litellm, "acompletion", completion)
    events = []
    with model_stream(events.append):
        response = await _client(retries=1).acall([])
    assert response.content == "success"
    assert failed.closed
    assert [(e.kind, e.attempt) for e in events] == [
        ("start", 1),
        ("text", 1),
        ("start", 2),
        ("text", 2),
        ("finish", 2),
    ]
    assert len({e.call_id for e in events}) == 1


@pytest.mark.asyncio
async def test_cancellation_closes_transport_and_does_not_emit_finish(monkeypatch):
    gate = asyncio.Event()
    started = asyncio.Event()
    stream = _Chunks([_chunk("partial"), _chunk("never")], gate=gate)

    async def completion(**kwargs):
        return stream

    events = []

    def observe(event):
        events.append(event)
        if event.kind == "text":
            started.set()

    monkeypatch.setattr(litellm, "acompletion", completion)
    with model_stream(observe):
        task = asyncio.create_task(_client().acall([]))
        await asyncio.wait_for(started.wait(), _STREAM_WAIT_TIMEOUT)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert stream.closed
    assert [e.kind for e in events] == ["start", "text", "cancel"]


@pytest.mark.asyncio
async def test_explicitly_disabled_and_out_of_scope_calls_are_not_changed(monkeypatch):
    requests = []
    response = litellm.ModelResponse(
        choices=[{"message": {"role": "assistant", "content": "done"}, "finish_reason": "stop"}],
    )

    async def completion(**kwargs):
        requests.append(kwargs)
        return response

    monkeypatch.setattr(litellm, "acompletion", completion)
    client = _client()
    events = []
    await client.acall([])
    with model_stream(events.append):
        with model_stream(None):
            await client.acall([])
        await client.acall([], stream=False)
        # A provider that returns a non-stream response must not get fake deltas.
        await client.acall([])
    assert events == []
    assert "stream" not in requests[0]
    assert "stream" not in requests[1]
    assert requests[2]["stream"] is False
    assert requests[3]["stream"] is True


def test_observer_failure_cannot_corrupt_model_response(monkeypatch, caplog):
    monkeypatch.setattr(
        litellm,
        "completion",
        lambda **kwargs: _Chunks(
            [
                _chunk("hello"),
                _chunk(" world", finish="stop"),
            ]
        ),
    )

    def broken(event):
        raise RuntimeError("UI gone")

    with model_stream(broken):
        assert _client().call([]).content == "hello world"
    assert caplog.text.count("Model stream observer failed") == 1


def test_unsupported_client_is_not_wrapped():
    client = FakeLLMClient()
    assert with_model_streaming(client) is client


def test_collector_seam_rejects_unaudited_nooa(monkeypatch):
    from noah_code import nooa_compat

    monkeypatch.setattr(nooa_compat, "_stream_observer_installed", False)
    monkeypatch.setattr(nooa_compat, "_responses_stream_observer_installed", False)
    monkeypatch.setattr(nooa_compat, "_cell_indent_installed", False)
    monkeypatch.setattr(nooa_compat, "version", lambda name: "0.0.12")
    with pytest.raises(RuntimeError, match="audited nooa==0.0.13"):
        nooa_compat.install_completion_stream_observer(lambda response: response)
    with pytest.raises(RuntimeError, match="audited nooa==0.0.13"):
        nooa_compat.install_responses_stream_observer(lambda raw: raw, _noop_async_collector)
    with pytest.raises(RuntimeError, match="audited nooa==0.0.13"):
        nooa_compat.install_cell_literal_preservation()


async def _noop_async_collector(raw: Any) -> Any:
    return raw


def test_parse_failure_emits_error_instead_of_finish(monkeypatch):
    class Answer(BaseModel):
        value: int

    monkeypatch.setattr(
        litellm,
        "completion",
        lambda **kwargs: _Chunks(
            [
                _chunk('{"value":"not an int"}', finish="stop"),
            ]
        ),
    )
    events = []
    with model_stream(events.append), pytest.raises(ValueError):
        _client().call([], output_model=Answer)
    assert [e.kind for e in events] == ["start", "text", "error"]
    assert events[-1].error_type


@pytest.mark.asyncio
async def test_worker_thread_inherits_observation_scope(monkeypatch):
    monkeypatch.setattr(
        litellm,
        "completion",
        lambda **kwargs: _Chunks(
            [
                _chunk("thread", finish="stop"),
            ]
        ),
    )
    events = []
    with model_stream(events.append):
        response = await asyncio.to_thread(_client().call, [])
    assert response.content == "thread"
    assert [e.kind for e in events] == ["start", "text", "finish"]


@pytest.mark.asyncio
async def test_tasks_outliving_observer_scope_cannot_write_to_closed_consumer(monkeypatch):
    gate = asyncio.Event()
    started = asyncio.Event()

    async def completion(**kwargs):
        return _Chunks([_chunk("first"), _chunk("late", finish="stop")], gate=gate)

    def observe(event):
        events.append(event)
        if event.kind == "text":
            started.set()

    monkeypatch.setattr(litellm, "acompletion", completion)
    events = []
    with model_stream(observe):
        task = asyncio.create_task(_client().acall([]))
        await asyncio.wait_for(started.wait(), _STREAM_WAIT_TIMEOUT)
    gate.set()
    assert (await task).content == "firstlate"
    assert [e.kind for e in events] == ["start", "text"]


@pytest.mark.asyncio
async def test_traced_real_litellm_sse_preserves_deltas_tools_and_usage():
    """Exercise the installed SDK, LiteLLM, tracing wrapper, and NOOA parser."""
    import litellm.main  # noqa: F401 - pre-load LiteLLM runtime outside timed wait_for
    from openai import AsyncOpenAI
    from openinference.instrumentation.litellm import LiteLLMInstrumentor
    from opentelemetry.sdk.trace import TracerProvider

    gate = asyncio.Event()
    observed = asyncio.Event()
    events = []
    requests = []
    chunks = [
        _chunk(reasoning="Inspecting"),
        _chunk(
            tool_calls=[
                {
                    "index": 0,
                    "id": "call_real",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": '{"path":'},
                }
            ]
        ),
        _chunk(
            tool_calls=[
                {
                    "index": 0,
                    "function": {"arguments": '"source.py"}'},
                }
            ],
            finish="tool_calls",
        ),
        _usage(),
    ]

    class WireStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            for index, chunk in enumerate(chunks):
                if index == 1:
                    await gate.wait()
                yield b"data: " + chunk.model_dump_json(exclude_none=True).encode() + b"\n\n"
            yield b"data: [DONE]\n\n"

    def handle(request):
        requests.append(json.loads(request.content))
        return httpx.Response(
            200,
            stream=WireStream(),
            headers={"Content-Type": "text/event-stream"},
        )

    def observe(event):
        events.append(event)
        if event.kind == "reasoning":
            observed.set()

    instrumentor = LiteLLMInstrumentor()
    already_instrumented = instrumentor.is_instrumented_by_opentelemetry
    provider = TracerProvider()
    if not already_instrumented:
        instrumentor.instrument(tracer_provider=provider)
    client = _client()
    try:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
            sdk = AsyncOpenAI(
                api_key="test-only",
                base_url="https://model.invalid/v1",
                http_client=http,
            )
            with model_stream(observe):
                job = asyncio.create_task(
                    client.acall(
                        [{"role": "user", "content": "Inspect source.py"}],
                        client=sdk,
                    )
                )
                try:
                    await asyncio.wait_for(observed.wait(), _STREAM_WAIT_TIMEOUT)
                    assert not job.done()
                    gate.set()
                    response = await job
                finally:
                    if not job.done():
                        job.cancel()
                    await asyncio.gather(job, return_exceptions=True)
    finally:
        await client.aclose()
        if not already_instrumented:
            instrumentor.uninstrument()
        provider.shutdown()

    assert response.reasoning == "Inspecting"
    assert response.tool_calls[0].id == "call_real"
    assert response.tool_calls[0].name == "lookup"
    assert response.tool_calls[0].arguments == '{"path":"source.py"}'
    assert response.usage is not None
    assert response.usage.input_tokens == 10
    assert response.usage.output_tokens == 4
    assert [e.kind for e in events] == ["start", "reasoning", "finish"]
    assert len(requests) == 1
    assert requests[0]["stream"] is True
    assert requests[0]["stream_options"] == {"include_usage": True}


def test_plain_sync_generator_is_collected_with_tracing_shape(monkeypatch):
    monkeypatch.setattr(
        litellm,
        "completion",
        lambda **kwargs: iter([_chunk("traced", finish="stop"), _usage()]),
    )
    events = []
    with model_stream(events.append):
        response = _client().call([])
    assert response.content == "traced"
    assert response.usage is not None
    assert response.usage.total_tokens == 14
    assert [e.kind for e in events] == ["start", "text", "finish"]


@pytest.mark.asyncio
async def test_traced_response_still_parses_if_observer_scope_ends_before_http_returns(monkeypatch):
    pending = asyncio.Event()
    release = asyncio.Event()

    async def chunks():
        yield _chunk("late response", finish="stop")
        yield _usage()

    async def completion(**kwargs):
        pending.set()
        await release.wait()
        return chunks()

    monkeypatch.setattr(litellm, "acompletion", completion)
    events = []
    with model_stream(events.append):
        task = asyncio.create_task(_client().acall([]))
        await asyncio.wait_for(pending.wait(), _STREAM_WAIT_TIMEOUT)
    release.set()
    response = await task
    assert response.content == "late response"
    assert response.usage is not None
    assert response.usage.total_tokens == 14
    assert events == []


class _ResponsesEvents:
    def __init__(
        self,
        items: list[dict[str, Any]],
        *,
        gate: asyncio.Event | None = None,
    ) -> None:
        self.items = items
        self.gate = gate
        self.response = type(
            "FakeHTTPResponse",
            (),
            {"closed": False, "close": self._close, "aclose": self._aclose},
        )()

    def _close(self) -> None:
        self.response.closed = True

    async def _aclose(self) -> None:
        self.response.closed = True

    def __iter__(self) -> Iterator[dict[str, Any]]:
        yield from self.items

    async def __aiter__(self) -> AsyncIterator[dict[str, Any]]:
        for index, item in enumerate(self.items):
            if index == 1 and self.gate is not None:
                await self.gate.wait()
            await asyncio.sleep(0)
            yield item


def _responses_client(*, retries: int = 0):
    return with_model_streaming(
        ResponsesClient(
            "openai/gpt-5",
            api_key="test-only",
            retry_config=RetryConfig(
                max_retries=retries,
                rate_limit_extra_retries=0,
                base_delay=0,
                max_delay=0,
                jitter_factor=0,
            ),
        )
    )


@pytest.mark.asyncio
async def test_responses_client_streams_deltas_and_preserves_structured_output_and_usage(
    monkeypatch,
):
    class Answer(BaseModel):
        result: int

    gate = asyncio.Event()
    saw_reasoning = asyncio.Event()
    events: list[ModelStreamEvent] = []
    requests: list[dict[str, Any]] = []
    final_response = ResponsesAPIResponse(
        id="resp_1",
        object="response",
        created_at=1,
        status="completed",
        model="gpt-5",
        output=[
            {
                "id": "rs_1",
                "type": "reasoning",
                "summary": [{"type": "summary_text", "text": "Thinking via Responses"}],
                "encrypted_content": "enc_payload",
            },
            {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": '{"result":42}', "annotations": []}],
            },
        ],
        usage={"input_tokens": 12, "output_tokens": 6, "total_tokens": 18},
    )
    stream = _ResponsesEvents(
        [
            {"type": "response.reasoning_summary_text.delta", "delta": "Thinking via Responses"},
            {"type": "response.output_text.delta", "delta": '{"result":'},
            {"type": "response.output_text.delta", "delta": "42}"},
            {"type": "response.completed", "response": final_response},
        ],
        gate=gate,
    )

    async def aresponses(**kwargs):
        requests.append(kwargs)
        return stream

    def observe(event: ModelStreamEvent) -> None:
        events.append(event)
        if event.kind == "reasoning":
            saw_reasoning.set()

    monkeypatch.setattr(litellm, "aresponses", aresponses)
    client = _responses_client()
    try:
        with model_stream(observe):
            task = asyncio.create_task(
                client.acall([{"role": "user", "content": "Solve"}], output_model=Answer)
            )
            await asyncio.wait_for(saw_reasoning.wait(), _STREAM_WAIT_TIMEOUT)
            assert not task.done()
            assert [(e.kind, e.text) for e in events] == [
                ("start", ""),
                ("reasoning", "Thinking via Responses"),
            ]
            gate.set()
            response = await task
    finally:
        await client.aclose()

    assert response.parsed == Answer(result=42)
    assert response.content == '{"result":42}'
    assert response.reasoning == "Thinking via Responses"
    assert response.replay_scope is not None
    assert response.usage is not None
    assert response.usage.input_tokens == 12
    assert response.usage.output_tokens == 6
    assert [e.kind for e in events] == ["start", "reasoning", "text", "text", "finish"]
    assert requests[0]["stream"] is True
    assert "stream_options" not in requests[0]


def test_responses_client_sync_tool_call_and_cancellation_preserve_semantics(monkeypatch):
    final_response = ResponsesAPIResponse(
        id="resp_tool",
        object="response",
        created_at=1,
        status="completed",
        model="gpt-5",
        output=[
            {
                "id": "rs_tool",
                "type": "reasoning",
                "summary": [{"type": "summary_text", "text": "Need lookup"}],
                "encrypted_content": "enc_tool",
            },
            {
                "id": "fc_1",
                "type": "function_call",
                "call_id": "call_resp_1",
                "name": "lookup",
                "arguments": '{"path":"a.py"}',
                "status": "completed",
            },
        ],
        usage={"input_tokens": 9, "output_tokens": 3, "total_tokens": 12},
    )
    stream = _ResponsesEvents(
        [
            {"type": "response.reasoning_summary_text.delta", "delta": "Need lookup"},
            {"type": "response.function_call_arguments.delta", "delta": '{"path":'},
            {"type": "response.function_call_arguments.delta", "delta": '"a.py"}'},
            {"type": "response.completed", "response": final_response},
        ]
    )
    monkeypatch.setattr(litellm, "responses", lambda **kwargs: stream)
    events: list[ModelStreamEvent] = []
    client = _responses_client()
    try:
        with model_stream(events.append):
            response = client.call([{"role": "user", "content": "Check a.py"}])
    finally:
        client.close()

    assert response.finish_reason == "tool_calls"
    assert response.tool_calls[0].id == "call_resp_1"
    assert response.tool_calls[0].name == "lookup"
    assert response.tool_calls[0].arguments == '{"path":"a.py"}'
    assert [e.kind for e in events] == ["start", "reasoning", "finish"]


@pytest.mark.asyncio
async def test_responses_client_cancellation_closes_underlying_http_response(monkeypatch):
    gate = asyncio.Event()
    started = asyncio.Event()
    stream = _ResponsesEvents(
        [
            {"type": "response.output_text.delta", "delta": "partial"},
            {"type": "response.output_text.delta", "delta": "never"},
        ],
        gate=gate,
    )

    async def aresponses(**kwargs):
        return stream

    events: list[ModelStreamEvent] = []

    def observe(event: ModelStreamEvent) -> None:
        events.append(event)
        if event.kind == "text":
            started.set()

    monkeypatch.setattr(litellm, "aresponses", aresponses)
    client = _responses_client()
    try:
        with model_stream(observe):
            task = asyncio.create_task(client.acall([{"role": "user", "content": "Hi"}]))
            await asyncio.wait_for(started.wait(), _STREAM_WAIT_TIMEOUT)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
    finally:
        await client.aclose()

    assert stream.response.closed is True
    assert [e.kind for e in events] == ["start", "text", "cancel"]


@pytest.mark.asyncio
async def test_stream_options_gated_by_capabilities_for_local_and_custom_models(monkeypatch):
    requests: list[dict[str, Any]] = []

    async def completion(**kwargs):
        requests.append(kwargs)
        return _Chunks([_chunk("local-ok", finish="stop")])

    monkeypatch.setattr(litellm, "acompletion", completion)

    ollama_client = with_model_streaming(
        CompletionClient(
            "ollama/qwen3:8b",
            api_key="noah-no-auth",
            retry_config=RetryConfig(max_retries=0, rate_limit_extra_retries=0),
        )
    )
    custom_client = with_model_streaming(
        CompletionClient(
            "openai/my-local-model",
            api_key="noah-no-auth",
            api_base="http://localhost:8000/v1",
            retry_config=RetryConfig(max_retries=0, rate_limit_extra_retries=0),
        )
    )
    events: list[ModelStreamEvent] = []
    with model_stream(events.append):
        assert (await ollama_client.acall([])).content == "local-ok"
        assert (await custom_client.acall([])).content == "local-ok"

    assert len(requests) == 2
    assert requests[0]["stream"] is True
    assert "stream_options" not in requests[0]
    assert requests[1]["stream"] is True
    assert "stream_options" not in requests[1]


@pytest.mark.asyncio
async def test_stream_options_rejection_falls_back_gracefully_and_remembers(monkeypatch):
    requests: list[dict[str, Any]] = []

    class UnsupportedStreamOptionsError(RuntimeError):
        status_code = 400

    async def completion(**kwargs):
        requests.append(dict(kwargs))
        if "stream_options" in kwargs:
            raise UnsupportedStreamOptionsError(
                "Unrecognized request argument supplied: stream_options"
            )
        return _Chunks([_chunk("recovered", finish="stop")])

    monkeypatch.setattr(litellm, "acompletion", completion)
    client = _client()
    events: list[ModelStreamEvent] = []
    with model_stream(events.append):
        resp1 = await client.acall([])
        resp2 = await client.acall([])

    assert resp1.content == "recovered"
    assert resp2.content == "recovered"
    # First call tried stream_options, got 400, retried without; second call skipped stream_options.
    assert len(requests) == 3
    assert "stream_options" in requests[0]
    assert "stream_options" not in requests[1]
    assert "stream_options" not in requests[2]
    assert [e.kind for e in events] == ["start", "text", "finish", "start", "text", "finish"]


def test_sync_stream_options_rejection_falls_back_gracefully(monkeypatch):
    requests: list[dict[str, Any]] = []

    def completion(**kwargs):
        requests.append(dict(kwargs))
        if "stream_options" in kwargs:
            raise RuntimeError("include_usage is not supported on this endpoint")
        return _Chunks([_chunk("sync-ok", finish="stop")])

    monkeypatch.setattr(litellm, "completion", completion)
    client = _client()
    events: list[ModelStreamEvent] = []
    with model_stream(events.append):
        resp = client.call([])

    assert resp.content == "sync-ok"
    assert len(requests) == 2
    assert "stream_options" in requests[0]
    assert "stream_options" not in requests[1]
    assert [e.kind for e in events] == ["start", "text", "finish"]


def test_anthropic_thinking_and_openrouter_reasoning_details_emit_reasoning_deltas(monkeypatch):
    def _raw_chunk(delta: dict[str, Any], finish: str | None = None) -> ModelResponseStream:
        return ModelResponseStream(
            id="chatcmpl-think",
            model="anthropic/claude-sonnet-4-6",
            created=1,
            choices=[{"index": 0, "delta": delta, "finish_reason": finish}],
        )

    raw = _Chunks(
        [
            # Anthropic LiteLLM thinking_blocks shape
            _raw_chunk(
                {
                    "role": "assistant",
                    "thinking_blocks": [{"type": "thinking", "thinking": "Checking imports. "}],
                }
            ),
            # Direct thinking field shape
            _raw_chunk({"role": "assistant", "thinking": "Inspecting parser. "}),
            # OpenRouter reasoning_details shape (encrypted items must be ignored)
            _raw_chunk(
                {
                    "role": "assistant",
                    "reasoning_details": [
                        {"type": "reasoning.text", "text": "Found bug. "},
                        {"type": "reasoning.summary", "summary": "Patch ready."},
                        {"type": "reasoning.encrypted", "data": "OPAQUE_ENCRYPTED_TOKEN"},
                    ],
                }
            ),
            # No duplicate when both reasoning_content and thinking_blocks appear together
            _raw_chunk(
                {
                    "role": "assistant",
                    "reasoning_content": " Deduped.",
                    "thinking_blocks": [{"type": "thinking", "thinking": " Deduped."}],
                }
            ),
            _raw_chunk({"role": "assistant", "content": "Done!"}, finish="stop"),
            _usage(),
        ]
    )
    monkeypatch.setattr(litellm, "completion", lambda **kwargs: raw)
    events: list[ModelStreamEvent] = []
    with model_stream(events.append):
        response = _client().call([])

    assert response.content == "Done!"
    reasoning_text = "".join(e.text for e in events if e.kind == "reasoning")
    assert reasoning_text == "Checking imports. Inspecting parser. Found bug. Patch ready. Deduped."
    assert "OPAQUE_ENCRYPTED_TOKEN" not in reasoning_text


def test_long_tool_call_argument_streaming_emits_progress_events_and_preserves_args(monkeypatch):
    long_code_part_1 = "x = " + ("a" * 160)
    long_code_part_2 = " + " + ("b" * 300)
    arg_1 = json.dumps({"code": long_code_part_1})[:-2]
    arg_2 = long_code_part_2 + '"}'
    raw = _Chunks(
        [
            _chunk(
                tool_calls=[
                    {
                        "index": 0,
                        "id": "call_long",
                        "type": "function",
                        "function": {"name": "execute_python", "arguments": arg_1},
                    }
                ]
            ),
            _chunk(
                tool_calls=[
                    {
                        "index": 0,
                        "function": {"arguments": arg_2},
                    }
                ],
                finish="tool_calls",
            ),
            _usage(),
        ]
    )
    monkeypatch.setattr(litellm, "completion", lambda **kwargs: raw)
    events: list[ModelStreamEvent] = []
    with model_stream(events.append):
        response = _client().call([])

    assert response.finish_reason == "tool_calls"
    assert response.tool_calls[0].name == "execute_python"
    assert response.tool_calls[0].arguments == arg_1 + arg_2
    progress_events = [e for e in events if e.kind == "tool_progress"]
    assert len(progress_events) >= 2
    assert all("execute_python" in e.text for e in progress_events)


def test_responses_long_tool_call_emits_progress_events(monkeypatch):
    arg_1 = '{"code": "' + ("a" * 180)
    arg_2 = ("b" * 280) + '"}'
    final_response = ResponsesAPIResponse(
        id="resp_long_tool",
        object="response",
        created_at=1,
        status="completed",
        model="gpt-5",
        output=[
            {
                "id": "fc_long",
                "type": "function_call",
                "call_id": "call_resp_long",
                "name": "execute_python",
                "arguments": arg_1 + arg_2,
                "status": "completed",
            },
        ],
        usage={"input_tokens": 10, "output_tokens": 20, "total_tokens": 30},
    )
    stream = _ResponsesEvents(
        [
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {"id": "fc_long", "type": "function_call", "name": "execute_python"},
            },
            {
                "type": "response.function_call_arguments.delta",
                "item_id": "fc_long",
                "output_index": 0,
                "delta": arg_1,
            },
            {
                "type": "response.function_call_arguments.delta",
                "item_id": "fc_long",
                "output_index": 0,
                "delta": arg_2,
            },
            {"type": "response.completed", "response": final_response},
        ]
    )
    monkeypatch.setattr(litellm, "responses", lambda **kwargs: stream)
    events: list[ModelStreamEvent] = []
    client = _responses_client()
    try:
        with model_stream(events.append):
            response = client.call([{"role": "user", "content": "Edit file"}])
    finally:
        client.close()

    assert response.tool_calls[0].arguments == arg_1 + arg_2
    progress_events = [e for e in events if e.kind == "tool_progress"]
    assert len(progress_events) >= 2
    assert all("execute_python" in e.text for e in progress_events)
