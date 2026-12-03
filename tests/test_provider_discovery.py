from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from noah_code.model_catalog import (
    clear_runtime_model_capabilities,
    resolve_model_capabilities,
)
from noah_code.provider_discovery import (
    catalog_models,
    clear_ollama_show_cache,
    detect_local_runtimes,
    discover_models,
    probe_ollama_model_details,
)


@pytest.fixture(autouse=True)
def isolated_catalog(monkeypatch, tmp_path) -> None:
    clear_ollama_show_cache()
    clear_runtime_model_capabilities()
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    for name in (
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
        "OPENAI_API_BASE",
        "OPENROUTER_API_KEY",
        "OPENROUTER_API_BASE",
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "ANTHROPIC_API_BASE",
        "ANTHROPIC_BASE_URL",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "GEMINI_API_BASE",
        "GOOGLE_API_BASE",
        "GROQ_API_KEY",
        "GROQ_API_BASE",
        "DEEPSEEK_API_KEY",
        "DEEPSEEK_API_BASE",
        "MISTRAL_API_KEY",
        "MISTRAL_API_BASE",
        "XAI_API_KEY",
        "XAI_API_BASE",
        "TOGETHERAI_API_KEY",
        "TOGETHERAI_API_BASE",
        "TOGETHER_API_BASE",
        "OLLAMA_API_BASE",
        "LM_STUDIO_API_BASE",
        "VLLM_API_BASE",
        "LLAMACPP_API_BASE",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(
        "noah_code.provider_discovery._bundled_catalog",
        lambda: {
            "gpt-test": {"litellm_provider": "openai", "mode": "chat", "max_input_tokens": 32000},
            "image-test": {"litellm_provider": "openai", "mode": "image_generation"},
            "anthropic/claude-test": {"litellm_provider": "anthropic", "mode": "chat"},
            "anthropic/no-tools": {
                "litellm_provider": "anthropic",
                "mode": "chat",
                "supports_function_calling": False,
            },
            "gemini/gemini-2.5-pro": {
                "litellm_provider": "gemini",
                "mode": "chat",
                "max_input_tokens": 1_048_576,
            },
            "groq/llama-3.3-70b": {"litellm_provider": "groq", "mode": "chat"},
            "deepseek/deepseek-chat": {"litellm_provider": "deepseek", "mode": "chat"},
            "mistral/devstral-2512": {"litellm_provider": "mistral", "mode": "chat"},
            "xai/grok-4": {"litellm_provider": "xai", "mode": "chat"},
            "together_ai/Qwen/Qwen3-Coder": {"litellm_provider": "together_ai", "mode": "chat"},
        },
    )


def test_bundled_catalog_excludes_non_chat_and_explicitly_unsupported_tools() -> None:
    assert [item.id for item in catalog_models("openai")] == ["gpt-test"]
    assert [item.id for item in catalog_models("anthropic")] == ["claude-test"]
    assert "access not checked" in catalog_models("openai")[0].description
    assert catalog_models("ollama") == ()
    assert catalog_models("azure") == ()


async def test_ollama_discovers_installed_tags_and_preserves_endpoint_path(monkeypatch) -> None:
    monkeypatch.setenv("OLLAMA_API_BASE", "http://localhost:11434/proxy/v1/")
    seen_urls: list[str] = []

    def request(req: httpx.Request) -> httpx.Response:
        seen_urls.append(str(req.url))
        assert "authorization" not in req.headers
        if str(req.url) == "http://localhost:11434/proxy/api/tags":
            return httpx.Response(
                200,
                json={
                    "models": [
                        {"model": "qwen-test:latest", "digest": "sha256:abc"},
                        {"name": "qwen-test:latest", "digest": "sha256:abc"},
                        {"name": "bad\nmodel"},
                    ]
                },
            )
        assert str(req.url) == "http://localhost:11434/proxy/api/show"
        assert req.method == "POST"
        return httpx.Response(
            200,
            json={
                "model_info": {"qwen3.context_length": 131_072},
                "capabilities": ["completion", "tools", "vision", "thinking"],
            },
        )

    result = await discover_models("ollama", transport=httpx.MockTransport(request))
    assert result.source == "endpoint"
    assert [item.id for item in result.models] == ["qwen-test:latest"]
    assert "131,072 input tokens" in result.models[0].description
    assert "tools, vision, thinking" in result.models[0].description
    assert seen_urls == [
        "http://localhost:11434/proxy/api/tags",
        "http://localhost:11434/proxy/api/show",
    ]
    # Runtime capability cache is populated for subsequent resolve_model_capabilities calls.
    caps = resolve_model_capabilities("ollama/qwen-test:latest")
    assert caps.context_window == 131_072
    assert caps.supports_function_calling is True
    assert caps.supports_reasoning is True
    assert caps.media_inputs == ("image",)


@pytest.mark.parametrize("use_custom_key", [False, True])
async def test_custom_endpoint_never_inherits_openai_credentials(
    monkeypatch, use_custom_key
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated-secret")
    monkeypatch.setenv("LOCAL_MODEL_KEY", "local-secret")

    def request(req: httpx.Request) -> httpx.Response:
        assert str(req.url) == "http://localhost:1234/v1/models"
        assert req.headers.get("authorization") == (
            "Bearer local-secret" if use_custom_key else None
        )
        return httpx.Response(200, json={"data": [{"id": "org/coder"}]})

    result = await discover_models(
        "custom",
        base_url="http://localhost:1234/v1",
        api_key_env="LOCAL_MODEL_KEY" if use_custom_key else None,
        transport=httpx.MockTransport(request),
    )
    assert result.models[0].id == "org/coder"
    assert "secret" not in repr(result)


async def test_missing_custom_key_does_not_send_an_unauthenticated_request(monkeypatch) -> None:
    monkeypatch.delenv("MISSING_MODEL_KEY", raising=False)

    def request(req: httpx.Request) -> httpx.Response:
        pytest.fail("Missing explicit credential must stop discovery")

    result = await discover_models(
        "custom",
        base_url="http://localhost:1234/v1",
        api_key_env="MISSING_MODEL_KEY",
        transport=httpx.MockTransport(request),
    )
    assert result.models == ()
    assert "Set MISSING_MODEL_KEY" in result.message


async def test_openai_uses_saved_key_and_filters_known_non_chat_models(monkeypatch) -> None:
    from noah_code.credentials import store_provider_api_key

    store_provider_api_key("openai", "saved-secret")
    monkeypatch.setenv("OPENAI_API_KEY", "old-environment-secret")

    def request(req: httpx.Request) -> httpx.Response:
        assert str(req.url) == "https://api.openai.com/v1/models"
        assert req.headers["authorization"] == "Bearer saved-secret"
        return httpx.Response(
            200,
            json={"data": [{"id": "gpt-test"}, {"id": "new-private-model"}, {"id": "image-test"}]},
        )

    result = await discover_models("openai", transport=httpx.MockTransport(request))
    assert [model.id for model in result.models] == ["gpt-test", "new-private-model"]
    assert "secret" not in repr(result)


async def test_overridden_openai_endpoint_requires_explicit_custom_setup(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "openai-secret")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://gateway.example/v1")

    def request(req: httpx.Request) -> httpx.Response:
        pytest.fail("Provider credentials must not be sent to the override during discovery")

    result = await discover_models("openai", transport=httpx.MockTransport(request))
    assert result.source == "catalog"
    assert "Advanced" in result.message


@pytest.mark.parametrize(
    ("status", "message"),
    [
        (401, "API key"),
        (403, "permission"),
        (404, "base URL"),
        (429, "rate limited"),
        (500, "HTTP 500"),
    ],
)
async def test_http_errors_return_safe_actionable_catalog_fallback(
    monkeypatch, status, message
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "secret-value")
    transport = httpx.MockTransport(
        lambda req: httpx.Response(status, text="secret-value in error body")
    )
    result = await discover_models("openai", transport=transport)
    assert result.source == "catalog"
    assert [model.id for model in result.models] == ["gpt-test"]
    assert message in result.message
    assert "secret-value" not in repr(result)
    assert "access is not checked" in result.message


async def test_redirect_is_not_followed_or_given_credentials(monkeypatch) -> None:
    monkeypatch.setenv("MODEL_KEY", "secret-value")
    seen = []

    def request(req: httpx.Request) -> httpx.Response:
        seen.append(req.url)
        return httpx.Response(302, headers={"Location": "https://other.example/models"})

    result = await discover_models(
        "custom",
        base_url="https://model.example/v1",
        api_key_env="MODEL_KEY",
        transport=httpx.MockTransport(request),
    )
    assert len(seen) == 1
    assert result.models == ()
    assert "refused a redirect" in result.message


@pytest.mark.parametrize("body", [b"not JSON", b"[]", b'{"data":{}}'])
async def test_malformed_inventory_keeps_manual_entry_available(body) -> None:
    result = await discover_models(
        "custom",
        base_url="http://localhost:8000/v1",
        transport=httpx.MockTransport(lambda req: httpx.Response(200, content=body)),
    )
    assert result.models == ()
    assert result.source == "unavailable"


async def test_response_and_model_count_are_bounded() -> None:
    oversized = httpx.MockTransport(lambda req: httpx.Response(200, content=b"x" * 1_000_001))
    result = await discover_models(
        "custom", base_url="http://localhost:8000/v1", transport=oversized
    )
    assert "too large" in result.message
    payload = json.dumps({"data": [{"id": f"model-{index}"} for index in range(700)]}).encode()
    many = httpx.MockTransport(lambda req: httpx.Response(200, content=payload))
    result = await discover_models("custom", base_url="http://localhost:8000/v1", transport=many)
    assert len(result.models) == 500


async def test_total_deadline_cancels_a_slow_request() -> None:
    cancelled = asyncio.Event()

    async def request(req: httpx.Request) -> httpx.Response:
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()
        return httpx.Response(200, json={"data": []})

    result = await discover_models(
        "custom",
        base_url="http://localhost:8000/v1",
        timeout=0.05,
        transport=httpx.MockTransport(request),
    )
    assert "timed out" in result.message
    assert cancelled.is_set()


async def test_user_cancellation_is_not_converted_to_catalog_fallback() -> None:
    started = asyncio.Event()

    async def request(req: httpx.Request) -> httpx.Response:
        started.set()
        await asyncio.Event().wait()
        return httpx.Response(200, json={"data": []})

    task = asyncio.create_task(
        discover_models(
            "custom", base_url="http://localhost:8000/v1", transport=httpx.MockTransport(request)
        )
    )
    await asyncio.wait_for(started.wait(), 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


async def test_ollama_show_caching_num_ctx_override_and_fault_tolerance() -> None:
    show_calls = 0

    def request(req: httpx.Request) -> httpx.Response:
        nonlocal show_calls
        if str(req.url).endswith("/api/tags"):
            return httpx.Response(
                200,
                json={
                    "models": [
                        {"model": "llama-custom:8b", "digest": "d1"},
                        {"model": "broken-show:7b", "digest": "d2"},
                    ]
                },
            )
        show_calls += 1
        body = json.loads(req.content)
        if body["name"] == "llama-custom:8b":
            return httpx.Response(
                200,
                json={
                    "parameters": "temperature 0.7\nnum_ctx 16384\n",
                    "model_info": {"llama.context_length": 131_072},
                    "capabilities": ["completion", "tools"],
                },
            )
        return httpx.Response(500, text="internal error")

    transport = httpx.MockTransport(request)
    first = await discover_models("ollama", transport=transport)
    assert first.source == "endpoint"
    by_id = {m.id: m.description for m in first.models}
    # Modelfile num_ctx overrides architectural context_length.
    assert "16,384 input tokens" in by_id["llama-custom:8b"]
    assert "tools" in by_id["llama-custom:8b"]
    # Failed /api/show still returns the model cleanly.
    assert by_id["broken-show:7b"] == "Installed in Ollama · tool support not checked"
    assert show_calls == 2

    # Second probe for the cached digest hits cache without another HTTP call.
    details = await probe_ollama_model_details(
        "llama-custom:8b", cache_version="d1", transport=transport
    )
    assert details is not None
    assert details.context_length == 16_384
    assert show_calls == 2


async def test_detect_local_runtimes_discovers_vllm_lmstudio_llamacpp_and_skips_offline() -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if url == "http://localhost:1234/v1/models":
            return httpx.Response(
                200,
                json={"data": [{"id": "qwen2.5-coder-14b", "loaded_context_length": 32_768}]},
            )
        if url == "http://localhost:8000/v1/models":
            return httpx.Response(
                200,
                json={"data": [{"id": "Qwen/Qwen3-Coder", "max_model_len": 131_072}]},
            )
        if url == "http://localhost:8080/v1/models":
            raise httpx.ConnectError("Connection refused", request=req)
        return httpx.Response(404)

    runtimes = await detect_local_runtimes(transport=httpx.MockTransport(handler))
    assert [rt.runtime for rt in runtimes] == ["lmstudio", "vllm"]
    assert runtimes[0].models[0].id == "qwen2.5-coder-14b"
    assert "32,768 input tokens" in runtimes[0].models[0].description
    assert runtimes[1].models[0].id == "Qwen/Qwen3-Coder"
    assert "131,072 input tokens" in runtimes[1].models[0].description
    assert resolve_model_capabilities("vllm/Qwen/Qwen3-Coder").context_window == 131_072

    # Also test llama.cpp meta.n_ctx_train extraction via direct discover_models("llamacpp")
    def llamacpp_handler(req: httpx.Request) -> httpx.Response:
        assert str(req.url) == "http://localhost:8080/v1/models"
        return httpx.Response(
            200,
            json={"data": [{"id": "local.gguf", "meta": {"n_ctx_train": 65_536}}]},
        )

    llama_result = await discover_models("llamacpp", transport=httpx.MockTransport(llamacpp_handler))
    assert llama_result.source == "endpoint"
    assert "65,536 input tokens" in llama_result.models[0].description
    assert resolve_model_capabilities("llamacpp/local.gguf").context_window == 65_536


async def test_live_cloud_discovery_for_anthropic_gemini_groq_deepseek_mistral_xai_together(
    monkeypatch,
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-secret")
    monkeypatch.setenv("GEMINI_API_KEY", "gm-secret")
    monkeypatch.setenv("GROQ_API_KEY", "gsk-secret")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "ds-secret")
    monkeypatch.setenv("MISTRAL_API_KEY", "ms-secret")
    monkeypatch.setenv("XAI_API_KEY", "xai-secret")
    monkeypatch.setenv("TOGETHERAI_API_KEY", "tg-secret")

    def handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if url == "https://api.anthropic.com/v1/models":
            assert req.headers["x-api-key"] == "sk-ant-secret"
            assert req.headers["anthropic-version"] == "2023-06-01"
            assert "authorization" not in req.headers
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"id": "claude-sonnet-4-6", "display_name": "Claude Sonnet 4.6"},
                        {"id": "claude-test"},
                    ]
                },
            )
        if url == "https://generativelanguage.googleapis.com/v1beta/models":
            assert req.headers["x-goog-api-key"] == "gm-secret"
            assert "gm-secret" not in url
            return httpx.Response(
                200,
                json={
                    "models": [
                        {
                            "name": "models/gemini-2.5-pro",
                            "displayName": "Gemini 2.5 Pro",
                            "inputTokenLimit": 1_048_576,
                            "supportedGenerationMethods": ["generateContent"],
                        },
                        {
                            "name": "models/text-embedding-004",
                            "supportedGenerationMethods": ["embedContent"],
                        },
                    ]
                },
            )
        if url == "https://api.groq.com/openai/v1/models":
            assert req.headers["authorization"] == "Bearer gsk-secret"
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"id": "llama-3.3-70b", "active": True, "context_window": 131_072},
                        {"id": "retired-model", "active": False},
                        {"id": "whisper-large-v3", "active": True},
                    ]
                },
            )
        if url == "https://api.deepseek.com/v1/models":
            assert req.headers["authorization"] == "Bearer ds-secret"
            return httpx.Response(
                200,
                json={"data": [{"id": "deepseek-chat"}, {"id": "deepseek-reasoner"}]},
            )
        if url == "https://api.mistral.ai/v1/models":
            assert req.headers["authorization"] == "Bearer ms-secret"
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": "devstral-2512",
                            "max_context_length": 262_144,
                            "capabilities": {"completion_chat": True, "function_calling": True},
                        },
                        {
                            "id": "mistral-embed",
                            "capabilities": {"completion_chat": False, "function_calling": False},
                        },
                    ]
                },
            )
        if url == "https://api.x.ai/v1/models":
            assert req.headers["authorization"] == "Bearer xai-secret"
            return httpx.Response(200, json={"data": [{"id": "grok-4"}, {"id": "grok-2-image"}]})
        if url == "https://api.together.xyz/v1/models":
            assert req.headers["authorization"] == "Bearer tg-secret"
            # Together returns a top-level JSON list.
            return httpx.Response(
                200,
                json=[
                    {"id": "Qwen/Qwen3-Coder", "type": "chat", "context_length": 262_144},
                    {"id": "BAAI/bge-large", "type": "embedding"},
                ],
            )
        raise AssertionError(f"Unexpected URL: {url}")

    transport = httpx.MockTransport(handler)

    ant = await discover_models("anthropic", transport=transport)
    assert ant.source == "endpoint"
    assert [m.id for m in ant.models] == ["claude-sonnet-4-6", "claude-test"]

    gem = await discover_models("gemini", transport=transport)
    assert gem.source == "endpoint"
    assert [m.id for m in gem.models] == ["gemini-2.5-pro"]
    assert "1,048,576 input tokens" in gem.models[0].description

    groq = await discover_models("groq", transport=transport)
    assert groq.source == "endpoint"
    assert [m.id for m in groq.models] == ["llama-3.3-70b"]

    ds = await discover_models("deepseek", transport=transport)
    assert ds.source == "endpoint"
    assert [m.id for m in ds.models] == ["deepseek-chat", "deepseek-reasoner"]

    mis = await discover_models("mistral", transport=transport)
    assert mis.source == "endpoint"
    assert [m.id for m in mis.models] == ["devstral-2512"]
    assert "262,144 input tokens" in mis.models[0].description

    xai = await discover_models("xai", transport=transport)
    assert xai.source == "endpoint"
    assert [m.id for m in xai.models] == ["grok-4"]

    tog = await discover_models("together", transport=transport)
    assert tog.source == "endpoint"
    assert [m.id for m in tog.models] == ["Qwen/Qwen3-Coder"]

    # Offline / error falls back cleanly to bundled catalog without leaking API keys.
    offline = httpx.MockTransport(lambda req: httpx.Response(503, text="sk-ant-secret boom"))
    fallback = await discover_models("anthropic", transport=offline)
    assert fallback.source == "catalog"
    assert [m.id for m in fallback.models] == ["claude-test"]
    assert "sk-ant-secret" not in repr(fallback)
